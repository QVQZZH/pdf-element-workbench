from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

import httpx
import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from app.schemas import FieldInput, ModelConfig
from app.services.store import CachedDocument, TextChunk

logger = logging.getLogger(__name__)

# Built-in domain priors for common Chinese commercial contract / bidding terms (instant 0ms baseline)
DOMAIN_PRIORS: dict[str, dict[str, list[str] | str]] = {
    "金额": {
        "aliases": ["总金额", "合同总价", "签约总价", "含税总价", "中标金额", "人民币", "大写", "小写", "万元", "¥", "价款"],
        "exclude": ["注册资本", "处罚", "罚款"],
        "sections": ["合同价款", "协议书", "报价", "投标人须知前附表", "价格"],
        "category": "amount",
    },
    "保证金": {
        "aliases": ["投标保证金", "履约保证金", "质保金", "押金", "担保金额"],
        "exclude": ["合同总价", "预算金额", "最高限价"],
        "sections": ["保证金", "投标人须知前附表", "履约担保"],
        "category": "amount",
    },
    "预算": {
        "aliases": ["预算金额", "采购预算", "项目预算", "概算", "财政预算"],
        "exclude": ["保证金", "违约金"],
        "sections": ["招标公告", "采购需求", "投标人须知前附表"],
        "category": "amount",
    },
    "限价": {
        "aliases": ["最高投标限价", "最高限价", "拦标价", "控制价", "上限价"],
        "exclude": ["保证金", "违约金"],
        "sections": ["招标公告", "投标人须知前附表"],
        "category": "amount",
    },
    "甲方": {
        "aliases": ["甲方", "采购人", "招标人", "发包人", "委托方", "买方", "出租方", "需方"],
        "exclude": ["乙方", "代理机构"],
        "sections": ["协议书", "招标公告", "签字", "盖章"],
        "category": "entity",
    },
    "乙方": {
        "aliases": ["乙方", "中标人", "供应商", "承包人", "受托方", "卖方", "承租方", "供方"],
        "exclude": ["甲方", "招标人"],
        "sections": ["协议书", "中标通知", "签字", "盖章"],
        "category": "entity",
    },
    "代理": {
        "aliases": ["采购代理机构", "招标代理机构", "代理机构", "代理公司"],
        "exclude": ["采购人", "供应商"],
        "sections": ["招标公告", "联系方式", "投标人须知前附表"],
        "category": "entity",
    },
    "公司": {
        "aliases": ["有限公司", "有限责任公司", "股份有限公司", "研究院", "集团", "单位名称"],
        "exclude": [],
        "sections": ["协议书", "签字", "盖章", "联系方式"],
        "category": "entity",
    },
    "地址": {
        "aliases": ["地址", "住所", "实施地点", "交付地点", "交货地点", "开标地点", "通讯地址", "坐落"],
        "exclude": ["网址", "邮箱"],
        "sections": ["联系方式", "交付", "签字", "招标公告", "投标人须知前附表"],
        "category": "location",
    },
    "姓名": {
        "aliases": ["联系人", "项目经理", "项目负责人", "法定代表人", "授权代表", "经办人", "签字"],
        "exclude": [],
        "sections": ["联系方式", "签字", "项目团队", "招标公告"],
        "category": "person",
    },
    "人": {
        "aliases": ["联系人", "负责人", "项目经理", "法定代表人", "委托代理人"],
        "exclude": [],
        "sections": ["联系方式", "签字", "招标公告"],
        "category": "person",
    },
    "质保": {
        "aliases": ["质保期", "免费质保", "维保期", "质量保证期", "保修期", "服务期", "履约期限", "工期"],
        "exclude": [],
        "sections": ["质量保证", "售后服务", "履行期限", "交付"],
        "category": "term",
    },
    "违约": {
        "aliases": ["违约金", "违约责任", "逾期", "赔偿", "滞纳金"],
        "exclude": [],
        "sections": ["违约责任", "争议解决"],
        "category": "term",
    },
    "付款": {
        "aliases": ["付款方式", "支付方式", "结算方式", "预付款", "进度款", "尾款", "开票"],
        "exclude": [],
        "sections": ["合同价款", "支付", "结算"],
        "category": "term",
    },
}

_EXPANSION_CACHE: dict[tuple[str, str, str], FieldQueryProfile] = {}

AMOUNT_PATTERN_RE = re.compile(
    r"(?:¥|￥|人民币|RMB|\d{1,3}(?:,\d{3})+(?:\.\d{2})?|[壹贰叁肆伍陆柒捌玖拾佰仟万亿]+元)"
)
COMPANY_PATTERN_RE = re.compile(
    r"[\u4e00-\u9fa5]{2,20}(?:有限公司|有限责任公司|股份有限公司|研究院|中心|局|委员会|集团)"
)


@dataclass
class FieldQueryProfile:
    field: FieldInput
    aliases: list[str] = field(default_factory=list)
    exclude_hints: list[str] = field(default_factory=list)
    section_hints: list[str] = field(default_factory=list)
    category: str = "general"


def _tokenize_zh(text: str) -> list[str]:
    tokens = [t.strip().lower() for t in jieba.cut_for_search(text) if t.strip()]
    return tokens or list(text.lower())


def _heuristic_expand(field_input: FieldInput) -> FieldQueryProfile:
    aliases: list[str] = [field_input.name]
    exclude_hints: list[str] = []
    section_hints: list[str] = []
    category = "general"

    combined = f"{field_input.name} {field_input.hint}"
    for key, prior in DOMAIN_PRIORS.items():
        if key in combined:
            aliases.extend(prior["aliases"])  # type: ignore[arg-type]
            exclude_hints.extend(prior["exclude"])  # type: ignore[arg-type]
            section_hints.extend(prior["sections"])  # type: ignore[arg-type]
            if category == "general":
                category = str(prior["category"])

    # Also parse user's hint for explicit exclusions ("排除xxx", "不含xxx")
    for m in re.finditer(r"(?:排除|不含|非|不要)([^，,。；;、\s]{2,12})", field_input.hint):
        exclude_hints.append(m.group(1))

    # Extract meaningful hint tokens as extra aliases (excluding negative clauses)
    positive_hint = re.sub(r"(?:排除|不含|非|不要)[^，,。；;]*", "", field_input.hint)
    for tok in re.split(r"[，,。；;、/\s]+", positive_hint):
        tok = tok.strip()
        if 2 <= len(tok) <= 14:
            aliases.append(tok)

    return FieldQueryProfile(
        field=field_input,
        aliases=list(dict.fromkeys(aliases)),
        exclude_hints=list(dict.fromkeys(exclude_hints)),
        section_hints=list(dict.fromkeys(section_hints)),
        category=category,
    )


async def expand_fields_with_llm(
    fields: list[FieldInput],
    model_cfg: ModelConfig,
) -> list[FieldQueryProfile]:
    """
    Step 2A: Expand arbitrary user-defined fields into semantic aliases, distractor exclusions,
    section hints, and grouping categories using 1 fast batched LLM call (with LRU cache).
    """
    profiles: dict[str, FieldQueryProfile] = {}
    uncached: list[FieldInput] = []

    for f in fields:
        cache_key = (f.name.strip(), f.hint.strip(), model_cfg.llm_model)
        if cache_key in _EXPANSION_CACHE:
            cached = _EXPANSION_CACHE[cache_key]
            profiles[f.field_id] = FieldQueryProfile(
                field=f,
                aliases=list(cached.aliases),
                exclude_hints=list(cached.exclude_hints),
                section_hints=list(cached.section_hints),
                category=cached.category,
            )
        else:
            uncached.append(f)

    if uncached and model_cfg.engine_mode == "openai" and model_cfg.llm_base_url.strip():
        try:
            url = model_cfg.llm_base_url.rstrip("/")
            if not url.endswith("/chat/completions"):
                url = f"{url}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if model_cfg.llm_api_key:
                headers["Authorization"] = f"Bearer {model_cfg.llm_api_key}"

            field_desc = [
                {"field_id": f.field_id, "name": f.name, "hint": f.hint}
                for f in uncached
            ]
            prompt = (
                "你是中文商业合同与招投标文档检索专家。请为下面每个需要提取的动态字段生成检索画像，严格输出 JSON：\n"
                '{"items": [{"field_id": "...", "aliases": ["同义词/常见合同写法(3-6个)"], '
                '"exclude_hints": ["易混淆干扰词(0-4个)"], "section_hints": ["常见章节标题(2-4个)"], '
                '"category": "amount|entity|person|location|date|term|general"}]}\n'
                f"待扩展字段：{json.dumps(field_desc, ensure_ascii=False)}"
            )
            payload: dict = {
                "model": model_cfg.llm_model,
                "temperature": 0.0,
                "max_tokens": 1024,
                "messages": [
                    {"role": "system", "content": "只输出合法 JSON 对象，不要解释或使用 markdown 代码块。"},
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"},
            }
            if model_cfg.disable_thinking:
                if "dashscope" in url.lower():
                    payload["enable_thinking"] = False
                else:
                    payload["chat_template_kwargs"] = {"enable_thinking": False}

            async with httpx.AsyncClient(timeout=httpx.Timeout(25.0, connect=12.0), follow_redirects=True) as client:
                resp = await client.post(url, json=payload, headers=headers)
                if resp.status_code >= 400:
                    # Retry without response_format / thinking flags for wider OpenAI-compat servers
                    payload.pop("response_format", None)
                    payload.pop("enable_thinking", None)
                    payload.pop("chat_template_kwargs", None)
                    resp = await client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                raw_content = resp.json()["choices"][0]["message"]["content"]
                m = re.search(r"\{.*\}", raw_content, re.S)
                parsed = json.loads(m.group(0) if m else raw_content)
                by_id = {item["field_id"]: item for item in parsed.get("items", []) if "field_id" in item}

                for f in uncached:
                    base = _heuristic_expand(f)
                    if f.field_id in by_id:
                        it = by_id[f.field_id]
                        merged = FieldQueryProfile(
                            field=f,
                            aliases=list(dict.fromkeys([f.name, *(it.get("aliases") or []), *base.aliases])),
                            exclude_hints=list(dict.fromkeys([*(it.get("exclude_hints") or []), *base.exclude_hints])),
                            section_hints=list(dict.fromkeys([*(it.get("section_hints") or []), *base.section_hints])),
                            category=str(it.get("category") or base.category),
                        )
                    else:
                        merged = base
                    profiles[f.field_id] = merged
                    _EXPANSION_CACHE[(f.name.strip(), f.hint.strip(), model_cfg.llm_model)] = merged
        except Exception as exc:
            logger.info("LLM query expansion skipped/fallback to domain priors: %s", exc)

    # Ensure every field has a profile
    for f in fields:
        if f.field_id not in profiles:
            profiles[f.field_id] = _heuristic_expand(f)

    return [profiles[f.field_id] for f in fields]


async def _fetch_embeddings(
    texts: list[str],
    model_cfg: ModelConfig,
) -> np.ndarray | None:
    if not model_cfg.embedding_base_url.strip() or not texts:
        return None
    url = model_cfg.embedding_base_url.rstrip("/")
    if not url.endswith("/embeddings"):
        url = f"{url}/embeddings"
    headers = {"Content-Type": "application/json"}
    if model_cfg.embedding_api_key:
        headers["Authorization"] = f"Bearer {model_cfg.embedding_api_key}"

    vectors: list[list[float]] = []
    batch_size = 64
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            for i in range(0, len(texts), batch_size):
                batch = [t[:1500] for t in texts[i : i + batch_size]]
                resp = await client.post(
                    url,
                    json={"model": model_cfg.embedding_model, "input": batch},
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json().get("data", [])
                data.sort(key=lambda item: item.get("index", 0))
                vectors.extend(item["embedding"] for item in data)
        mat = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
        return mat / norms
    except Exception as exc:
        logger.warning("In-memory dense embedding skipped (%s), using BM25 + structural retrieval.", exc)
        return None


async def _rerank_chunks(
    query: str,
    candidate_chunks: list[TextChunk],
    model_cfg: ModelConfig,
    top_n: int,
) -> list[TextChunk]:
    if not model_cfg.reranker_url.strip() or len(candidate_chunks) <= top_n:
        return candidate_chunks[:top_n]
    url = model_cfg.reranker_url.rstrip("/")
    if not url.endswith("/rerank"):
        url = f"{url}/rerank"
    headers = {"Content-Type": "application/json"}
    if model_cfg.reranker_api_key:
        headers["Authorization"] = f"Bearer {model_cfg.reranker_api_key}"

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                url,
                json={
                    "model": model_cfg.reranker_model,
                    "query": query,
                    "documents": [c.text[:1200] for c in candidate_chunks],
                    "top_n": top_n,
                },
                headers=headers,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            ranked: list[TextChunk] = []
            for r in results:
                idx = int(r["index"])
                if 0 <= idx < len(candidate_chunks):
                    ranked.append(candidate_chunks[idx])
            if ranked:
                return ranked[:top_n]
    except Exception as exc:
        logger.warning("Reranker call skipped (%s), keeping RRF ranking.", exc)

    return candidate_chunks[:top_n]


async def retrieve_candidates_for_fields(
    doc: CachedDocument,
    profiles: list[FieldQueryProfile],
    model_cfg: ModelConfig,
    top_k: int = 5,
) -> dict[str, list[TextChunk]]:
    """
    Step 2B & 2C: No-vector-DB 3-way hybrid retrieval + optional Reranker.
    1. Structural router (Head 3 pages + Tail 3 pages + TOC matched chapters)
    2. BM25 sparse search over chunked text with expanded Chinese aliases
    3. Optional in-memory dense embedding dot-product (computed once per doc & cached)
    4. RRF fusion + optional Cross-Encoder reranking
    """
    chunks = doc.chunks
    if not chunks:
        return {p.field.field_id: [] for p in profiles}

    # Build BM25 index in memory (< 15ms for 100 pages)
    corpus_tokens = [_tokenize_zh(f"{c.section_title} {c.text}") for c in chunks]
    bm25 = BM25Okapi(corpus_tokens)

    # Optional in-memory dense embedding matrix (cached across incremental extractions!)
    chunk_mat: np.ndarray | None = None
    query_mat: np.ndarray | None = None
    if model_cfg.embedding_base_url.strip():
        emb_key = (model_cfg.embedding_base_url.strip(), model_cfg.embedding_model.strip())
        chunk_mat = doc.chunk_embeddings.get(emb_key)
        if chunk_mat is None:
            chunk_mat = await _fetch_embeddings(
                [f"{c.section_title}\n{c.text}" for c in chunks],
                model_cfg,
            )
            if chunk_mat is not None:
                doc.chunk_embeddings[emb_key] = chunk_mat
        if chunk_mat is not None:
            query_texts = [
                f"{p.field.name} {p.field.hint} {' '.join(p.aliases[:6])}"
                for p in profiles
            ]
            query_mat = await _fetch_embeddings(query_texts, model_cfg)

    total_pages = doc.stats.total_pages
    head_tail_pages = set(range(1, min(4, total_pages + 1))) | set(
        range(max(1, total_pages - 2), total_pages + 1)
    )

    results: dict[str, list[TextChunk]] = {}

    for p_idx, profile in enumerate(profiles):
        # 1. BM25 scores
        q_str = f"{profile.field.name} {profile.field.hint} {' '.join(profile.aliases)}"
        q_tokens = _tokenize_zh(q_str)
        bm25_scores = bm25.get_scores(q_tokens)

        # Direct exact-substring alias bonus + category soft signal
        lexical_bonus = np.zeros(len(chunks), dtype=np.float32)
        for i, ch in enumerate(chunks):
            txt = f"{ch.section_title} {ch.text}"
            hits = sum(1 for al in profile.aliases if al and al in txt)
            if hits:
                lexical_bonus[i] += min(hits * 2.5, 10.0)
            if profile.field.name in txt:
                lexical_bonus[i] += 5.0
            # Soft feature boost (never hard filter!)
            if profile.category == "amount" and AMOUNT_PATTERN_RE.search(ch.text):
                lexical_bonus[i] += 2.0
            elif profile.category == "entity" and COMPANY_PATTERN_RE.search(ch.text):
                lexical_bonus[i] += 1.5
            # Soft penalty only if chunk exclusively talks about an excluded distractor
            for ex in profile.exclude_hints:
                if ex and ex in ch.text and profile.field.name not in ch.text:
                    lexical_bonus[i] -= 1.2

        sparse_combined = bm25_scores + lexical_bonus
        sparse_rank = np.argsort(-sparse_combined)

        # 2. Structural & TOC routing bonus
        toc_pages: set[int] = set()
        for entry in doc.toc:
            if any(hint in entry.title for hint in profile.section_hints) or profile.field.name in entry.title:
                toc_pages.update({entry.page_no, min(entry.page_no + 1, total_pages)})

        # 3. Dense similarity rank (if enabled)
        dense_rank_map: dict[int, int] = {}
        if chunk_mat is not None and query_mat is not None and p_idx < len(query_mat):
            sims = chunk_mat @ query_mat[p_idx]
            dense_order = np.argsort(-sims)
            for r_pos, c_idx in enumerate(dense_order):
                dense_rank_map[int(c_idx)] = r_pos + 1

        # 4. RRF fusion
        rrf_scores = np.zeros(len(chunks), dtype=np.float32)
        k_rrf = 30.0
        for r_pos, c_idx in enumerate(sparse_rank):
            rrf_scores[int(c_idx)] += 1.0 / (k_rrf + r_pos + 1)

        for c_idx, r_pos in dense_rank_map.items():
            rrf_scores[c_idx] += 1.15 / (k_rrf + r_pos)

        for i, ch in enumerate(chunks):
            if ch.page_no in toc_pages:
                rrf_scores[i] += 0.025
            elif ch.page_no in head_tail_pages and profile.category in ("entity", "person", "location", "amount"):
                rrf_scores[i] += 0.012

        top_pool_idx = np.argsort(-rrf_scores)[: max(top_k * 3, 12)]
        pool_chunks = [chunks[int(i)] for i in top_pool_idx]

        # 5. Optional Reranker精排
        rerank_query = f"{profile.field.name}（{profile.field.hint}）" if profile.field.hint else profile.field.name
        selected = await _rerank_chunks(rerank_query, pool_chunks, model_cfg, top_n=top_k)
        results[profile.field.field_id] = selected

    return results
