from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

import httpx
import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from app.schemas import FieldInput, ModelConfig, SuggestFieldsResponse
from app.services.parser import compact_cjk_text, ensure_document_indexed
from app.services.store import CachedDocument, TextChunk

logger = logging.getLogger(__name__)

PALETTE = [
    "#F59E0B",
    "#2563EB",
    "#0D9488",
    "#7C3AED",
    "#059669",
    "#DC2626",
    "#EA580C",
    "#0284C7",
]

# Matches REAL instantiated currency amounts (with actual digits or Chinese numerals, NEVER blank "人民币（大写）元(¥)")
REAL_AMOUNT_RE = re.compile(
    r"(?:(?:¥|￥|RMB|人民币)\s*\d[\d,]*(?:\.\d+)?|\d{2,}[\d,]*(?:\.\d+)?\s*(?:万元|亿元|元)|[壹贰叁肆伍陆柒捌玖拾佰仟]{2,}[万亿]?[元圆])"
)
COMPANY_PATTERN_RE = re.compile(
    r"[\u4e00-\u9fa5]{2,22}(?:有限公司|有限责任公司|股份有限公司|研究院|中心|局|委员会|集团|事务所|院|部)"
)

# Baseline domain priors (used as additive safety net alongside Document-Grounded LLM Planner)
DOMAIN_PRIORS: dict[str, dict[str, list[str] | str]] = {
    "金额": {
        "aliases": ["合同总价", "总金额", "含税总金额", "签约合同价", "含税总价", "中标金额", "价款"],
        "sections": ["合同价款", "协议书", "招标公告", "投标人须知前附表", "报价"],
        "category": "amount",
    },
    "估算": {
        "aliases": ["合同估算价", "估算价", "总投资", "最高投标限价", "预算金额"],
        "sections": ["招标公告", "项目概况", "投标人须知前附表"],
        "category": "amount",
    },
    "限价": {
        "aliases": ["最高投标限价", "最高限价", "拦标价", "招标控制价", "控制价", "合同估算价"],
        "sections": ["投标人须知前附表", "招标公告", "投标报价"],
        "category": "amount",
    },
    "预算": {
        "aliases": ["预算金额", "采购预算", "项目预算", "合同估算价", "财政资金"],
        "sections": ["招标公告", "采购需求", "投标人须知前附表"],
        "category": "amount",
    },
    "保证金": {
        "aliases": ["投标保证金", "履约保证金", "质量保证金", "质保金", "押金", "实际缴纳"],
        "sections": ["投标人须知前附表", "招标公告", "保证金", "缺陷责任期"],
        "category": "amount",
    },
    "甲方": {
        "aliases": ["甲方", "招标人", "采购人", "发包人", "项目业主", "委托方", "买方", "出租方"],
        "sections": ["协议书", "招标公告", "投标人须知前附表", "签署"],
        "category": "entity",
    },
    "招标人": {
        "aliases": ["招标人", "采购人", "项目业主", "发包人", "甲方"],
        "sections": ["招标公告", "投标人须知前附表"],
        "category": "entity",
    },
    "乙方": {
        "aliases": ["乙方", "供应商", "承包人", "中标人", "受托方", "卖方", "承租方"],
        "sections": ["协议书", "中标", "签署"],
        "category": "entity",
    },
    "代理": {
        "aliases": ["招标代理机构", "招标代理人", "采购代理机构", "代理机构"],
        "sections": ["招标公告", "投标人须知前附表", "联系方式"],
        "category": "entity",
    },
    "地址": {
        "aliases": ["建设地点", "交付地址", "实施地点", "履约地点", "交货地点", "项目地点", "开标地点", "地址", "坐落"],
        "sections": ["项目概况", "招标公告", "投标人须知前附表", "交付"],
        "category": "location",
    },
    "地点": {
        "aliases": ["建设地点", "实施地点", "交付地点", "交货地点", "开标地点", "履约地址"],
        "sections": ["招标公告", "投标人须知前附表", "交付"],
        "category": "location",
    },
    "姓名": {
        "aliases": ["联系人", "项目经理", "项目负责人", "技术负责人", "法定代表人", "授权代表"],
        "sections": ["联系方式", "投标人须知前附表", "签署", "项目团队"],
        "category": "person",
    },
    "联系人": {
        "aliases": ["联系人", "项目负责人", "项目经理", "经办人", "法定代表人"],
        "sections": ["联系方式", "投标人须知前附表", "招标公告", "签署"],
        "category": "person",
    },
    "负责人": {
        "aliases": ["项目负责人", "项目经理", "技术负责人", "联系人", "授权代表"],
        "sections": ["投标人须知前附表", "联系方式", "签署"],
        "category": "person",
    },
    "质保": {
        "aliases": ["保修期", "工程保修期", "质保期", "免费质保", "缺陷责任期", "维保期", "服务期", "计划工期"],
        "sections": ["专用合同条款", "保修", "缺陷责任期", "质量保证", "售后服务"],
        "category": "term",
    },
    "保修": {
        "aliases": ["工程保修期", "保修期", "保修责任", "缺陷责任期", "质保期"],
        "sections": ["专用合同条款", "保修"],
        "category": "term",
    },
    "工期": {
        "aliases": ["计划工期", "工期", "交付期限", "服务期限", "履行期限", "日历天"],
        "sections": ["招标公告", "投标人须知前附表", "专用合同条款"],
        "category": "term",
    },
    "截止": {
        "aliases": ["投标截止时间", "递交投标文件截止", "开标时间", "截止日期"],
        "sections": ["招标公告", "投标人须知前附表"],
        "category": "date",
    },
    "资质": {
        "aliases": ["资质要求", "资格要求", "施工总承包", "安全生产许可证", "职称"],
        "sections": ["招标公告", "投标人须知前附表", "资格审查"],
        "category": "term",
    },
}


@dataclass
class FieldQueryProfile:
    field: FieldInput
    adapted_intent: str = ""
    aliases: list[str] = field(default_factory=list)
    exclude_hints: list[str] = field(default_factory=list)
    section_hints: list[str] = field(default_factory=list)
    target_pages: list[int] = field(default_factory=list)
    category: str = "general"


def tokenize_hybrid_zh(text: str) -> list[str]:
    """
    Zero-shot resilient Chinese tokenizer:
    Combines jieba search words + CJK character 2-grams on de-spaced text so rare domain phrases,
    compound terms ("最高投标限价", "合同估算价", "缺陷责任期"), and split spacing ("招 标 人") always match!
    """
    compact = compact_cjk_text(text).lower()
    words = [t.strip() for t in jieba.cut_for_search(compact) if len(t.strip()) >= 2 or t.strip().isalnum()]
    # Extract CJK character bigrams for morphological recall
    cjk_runs = re.findall(r"[\u4e00-\u9fa5]{2,}", compact)
    bigrams: list[str] = []
    for run in cjk_runs:
        for i in range(len(run) - 1):
            bigrams.append(run[i : i + 2])
    combined = words + bigrams
    return combined if combined else list(compact[:64])


def _detect_is_unsigned_bidding_doc(doc: CachedDocument) -> bool:
    head_text = f"{doc.filename}\n{doc.profile.opening_preview[:1800]}"
    has_bid_markers = any(
        kw in head_text
        for kw in ("招标文件", "招标公告", "投标人须知", "竞争性磋商", "询价文件", "谈判文件", "采购文件")
    )
    has_signed_contract_markers = any(
        kw in head_text for kw in ("合同编号", "签约地点", "经甲乙双方协商")
    )
    return has_bid_markers and not has_signed_contract_markers


def _heuristic_plan_for_doc(doc: CachedDocument, field_input: FieldInput) -> FieldQueryProfile:
    is_bidding = _detect_is_unsigned_bidding_doc(doc)
    if is_bidding and not doc.stats.detected_doc_type:
        doc.stats.detected_doc_type = "招投标/采购文件（未签约阶段）"
    elif not doc.stats.detected_doc_type:
        doc.stats.detected_doc_type = "商业合同/业务文档"

    aliases: list[str] = [field_input.name]
    # Split composite field names like "质保期/服务期限" or "核心金额（合同总价/估算价）" into sub-phrases
    for part in re.split(r"[/／、()（）｜|\s]+", field_input.name):
        part = part.strip()
        if len(part) >= 2:
            aliases.append(part)

    exclude_hints: list[str] = []
    section_hints: list[str] = []
    category = "general"
    adapted_intent = field_input.hint

    combined = f"{field_input.name} {field_input.hint}"
    for key, prior in DOMAIN_PRIORS.items():
        if key in combined:
            aliases.extend(prior["aliases"])  # type: ignore[arg-type]
            section_hints.extend(prior["sections"])  # type: ignore[arg-type]
            if category == "general":
                category = str(prior["category"])

    # Parse user's explicit negative exclusions (supports lists like "排除预算金额、最高限价和保证金")
    for m in re.finditer(r"(?:排除|不含|不包括|不要)([^。；;\n]{2,45})", field_input.hint):
        clause = m.group(1).strip()
        for raw_ex in re.split(r"[、，,和及与或/\s]+", clause):
            ex_term = raw_ex.strip()
            if len(ex_term) < 2:
                continue
            # CRITICAL ZERO-SHOT ADAPTATION:
            # If document is an unsigned Bidding Document (招标文件) and user used default "合同总金额" template
            # which says "排除预算金额", do NOT exclude 预算/限价/估算价 because those ARE the contract amounts in a tender!
            if is_bidding and any(k in field_input.name for k in ("合同", "总金额", "总价", "金额")) and any(
                w in ex_term for w in ("预算", "限价", "估算")
            ):
                continue
            exclude_hints.append(ex_term)
            if ex_term == "最高限价":
                exclude_hints.append("最高投标限价")

    if is_bidding:
        if any(k in field_input.name for k in ("合同总金额", "合同金额", "合同总价", "核心金额")):
            aliases = ["合同估算价", "最高投标限价", "招标控制价", "采购预算", "预算金额", *aliases]
            adapted_intent = (
                "本文档为未签约的招标/采购文件，尚无已签署合同总价；请优先提取【合同估算价】、【最高投标限价/控制价】或【项目预算金额】并注明性质，排除投标保证金与空白合同样本。"
            )
        elif "乙方" in field_input.name and "代理" not in field_input.name:
            adapted_intent = (
                "本文档为招标文件（未开标签约），若文中无明确中标乙方/承包人，则应判定为 not_found 并说明尚无中标乙方（切勿将空白合同模板当作乙方；可在原因中附注招标代理机构名称）。"
            )

    # Extract positive hint keywords
    positive_hint = re.sub(r"(?:排除|不含|非|不要)[^，,。；;]*", "", field_input.hint)
    for tok in re.split(r"[，,。；;、/\s]+", positive_hint):
        tok = tok.strip()
        if 2 <= len(tok) <= 14:
            aliases.append(tok)

    # Map section_hints against actual document TOC & section_outline to predict target_pages!
    target_pages: list[int] = []
    search_terms = [*section_hints, *[a for a in aliases if len(a) >= 2]]
    for line in doc.profile.section_outline:
        m = re.match(r"P(\d+):\s*(.+)", line)
        if not m:
            continue
        pno, sec_title = int(m.group(1)), m.group(2)
        if "通用合同条款" in sec_title or "投标文件格式" in sec_title:
            continue
        if any(st in sec_title for st in search_terms[:10]):
            target_pages.append(pno)

    for entry in doc.toc:
        if "通用合同条款" in entry.title or "投标文件格式" in entry.title:
            continue
        if any(st in entry.title for st in search_terms[:10]):
            target_pages.append(entry.page_no)

    return FieldQueryProfile(
        field=field_input,
        adapted_intent=adapted_intent,
        aliases=list(dict.fromkeys(aliases)),
        exclude_hints=list(dict.fromkeys(exclude_hints)),
        section_hints=list(dict.fromkeys(section_hints)),
        target_pages=sorted(set(target_pages))[:8],
        category=category,
    )


async def plan_fields_for_document(
    doc: CachedDocument,
    fields: list[FieldInput],
    model_cfg: ModelConfig,
) -> list[FieldQueryProfile]:
    """
    Step 2A (Zero-Shot Document-Grounded Query Planner):
    Reads the document's actual opening pages + physical-page Section Outline + user fields in ONE fast call,
    adapting every field (even completely novel 0-shot custom fields!) to this specific PDF's terminology & page structure.
    """
    base_profiles = {f.field_id: _heuristic_plan_for_doc(doc, f) for f in fields}

    if model_cfg.engine_mode != "openai" or not model_cfg.llm_base_url.strip():
        return [base_profiles[f.field_id] for f in fields]

    url = model_cfg.llm_base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if model_cfg.llm_api_key:
        headers["Authorization"] = f"Bearer {model_cfg.llm_api_key.strip()}"

    field_desc = [{"field_id": f.field_id, "name": f.name, "hint": f.hint} for f in fields]
    outline_preview = "\n".join(doc.profile.section_outline[:45]) or "（无显式章节标题）"
    opening_preview = doc.profile.opening_preview[:1800] or "（前序页无文本）"

    prompt = (
        "你是零样本（Zero-Shot）复杂文档结构分析与检索规划专家。请结合【当前文档真实摘要与章节目录】，"
        "为用户待提取的每个字段制定精准的文档内检索规划，严格输出 JSON。\n\n"
        f"文件名：{doc.filename}（共 {doc.stats.total_pages} 页）\n"
        f"=== 文档前序页真实内容摘要 ===\n{opening_preview}\n\n"
        f"=== 文档物理页码章节地图 ===\n{outline_preview}\n\n"
        f"=== 用户待提取字段 ===\n{json.dumps(field_desc, ensure_ascii=False)}\n\n"
        "关键规划准则：\n"
        "1. 先判断本文档真实类型与阶段（例如：已签署合同 vs 未开标的公开招标文件 vs 采购需求/报告/保单等）。\n"
        "2. 零样本语义自适应（极其重要）：若用户使用了某类通用字段名，在本文档中有特定等价表述，必须在 aliases 和 adapted_intent 中完成桥接！\n"
        "   - 例如本文若是未签约的《招标文件》，用户要提“合同总金额”，此时并无已签合同价，必须自动将其映射为提取本文的【合同估算价、最高投标限价、招标控制价或项目预算金额】（切勿把估算价/最高限价排除！），同时排除投标保证金和第四章/第八章中的空白合同/担保样本；\n"
        "   - 若本文是未开标的《招标文件》，用户要提“乙方公司名称”，因尚未开标无中标乙方，应在 adapted_intent 中注明：仅当文中确实出现已确定乙方/承包人时才提取，切勿把招标代理机构误当乙方（可在未检出原因中提示招标代理机构名称），更严禁提取空白协议模板；\n"
        "   - 对于任意冷门自定义字段（如资质要求、工期、安全生产费、违约金、联系人、建设地点、保修期等），请根据上方【章节地图】直接推断最可能出现的物理页码填入 target_pages（注意优先选《招标公告》《投标人须知前附表》《专用合同条款》，避开泛指的《通用合同条款》和末尾空白《投标文件格式》）。\n\n"
        "请严格按以下 JSON 格式输出：\n"
        "{\n"
        '  "doc_type": "识别出的文档具体类型（如：水利工程施工公开招标文件）",\n'
        '  "items": [\n'
        "    {\n"
        '      "field_id": "原样返回",\n'
        '      "adapted_intent": "针对本文档的精准提取指导与防踩坑说明（1-2句话）",\n'
        '      "aliases": ["本文档最可能使用的精确术语1", "术语2", "术语3", "术语4", "术语5"],\n'
        '      "exclude_hints": ["真正的干扰项（如空白样本、无关费用）"],\n'
        '      "target_pages": [5, 6, 9, 14],\n'
        '      "category": "amount|entity|person|location|date|term|general"\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    payload: dict = {
        "model": model_cfg.llm_model,
        "temperature": 0.0,
        "max_tokens": 1400,
        "messages": [
            {"role": "system", "content": "只输出合法 JSON 对象，不要解释或输出 markdown 代码块。"},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    if model_cfg.disable_thinking:
        if "dashscope" in url.lower():
            payload["enable_thinking"] = False
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=12.0), follow_redirects=True) as client:
            resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                payload.pop("response_format", None)
                payload.pop("enable_thinking", None)
                payload.pop("chat_template_kwargs", None)
                resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            raw_content = resp.json()["choices"][0]["message"]["content"]
            raw_content = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.S).strip()
            m = re.search(r"\{.*\}", raw_content, re.S)
            parsed = json.loads(m.group(0) if m else raw_content)

            if parsed.get("doc_type"):
                doc.stats.detected_doc_type = str(parsed["doc_type"]).strip()

            by_id = {
                str(it["field_id"]): it
                for it in (parsed.get("items") or [])
                if isinstance(it, dict) and "field_id" in it
            }

            for f in fields:
                base = base_profiles[f.field_id]
                it = by_id.get(f.field_id)
                if not it:
                    continue
                llm_pages = [
                    int(p)
                    for p in (it.get("target_pages") or [])
                    if isinstance(p, (int, float)) and 1 <= int(p) <= doc.stats.total_pages
                ]
                base_profiles[f.field_id] = FieldQueryProfile(
                    field=f,
                    adapted_intent=str(it.get("adapted_intent") or base.adapted_intent).strip(),
                    aliases=list(dict.fromkeys([*(it.get("aliases") or []), f.name, *base.aliases])),
                    exclude_hints=list(dict.fromkeys([*(it.get("exclude_hints") or [])])),
                    section_hints=base.section_hints,
                    target_pages=list(dict.fromkeys([*llm_pages, *base.target_pages]))[:10],
                    category=str(it.get("category") or base.category),
                )
    except Exception as exc:
        logger.warning("Zero-shot LLM query planner fallback to document-aware heuristics: %s", exc)

    return [base_profiles[f.field_id] for f in fields]


async def _fetch_embeddings(texts: list[str], model_cfg: ModelConfig) -> np.ndarray | None:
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
        logger.warning("Dense embedding skipped (%s), using hybrid word+bigram BM25.", exc)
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
                    "documents": [c.compact_text[:1200] for c in candidate_chunks],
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
        logger.warning("Reranker skipped (%s), keeping fused ranking.", exc)

    return candidate_chunks[:top_n]


async def retrieve_candidates_for_fields(
    doc: CachedDocument,
    profiles: list[FieldQueryProfile],
    model_cfg: ModelConfig,
    top_k: int = 6,
    exclude_chunk_ids_by_field: dict[str, set[str]] | None = None,
) -> dict[str, list[TextChunk]]:
    """
    Step 2B & 2C: Zero-Shot 4-Channel Hybrid Retrieval with Blank-Template Immunity:
      1. Cached Dual Word + CJK Bigram BM25 over de-spaced text
      2. Planner-predicted TOC target page neighborhood + Golden Summary Zone boost
      3. Concrete Data Density bonus vs. Blank-Template / Generic-Boilerplate heavy penalty
      4. Optional Dense Embedding + Reranker fusion
    """
    chunks = doc.chunks
    if not chunks:
        return {p.field.field_id: [] for p in profiles}

    if not doc.word_corpus or len(doc.word_corpus) != len(chunks):
        doc.word_corpus = [tokenize_hybrid_zh(f"{c.section_title} {c.compact_text}") for c in chunks]
    bm25 = BM25Okapi(doc.word_corpus)

    chunk_mat: np.ndarray | None = None
    query_mat: np.ndarray | None = None
    if model_cfg.embedding_base_url.strip():
        emb_key = (model_cfg.embedding_base_url.strip(), model_cfg.embedding_model.strip())
        chunk_mat = doc.chunk_embeddings.get(emb_key)
        if chunk_mat is None:
            chunk_mat = await _fetch_embeddings(
                [f"{c.section_title}\n{c.compact_text}" for c in chunks],
                model_cfg,
            )
            if chunk_mat is not None:
                doc.chunk_embeddings[emb_key] = chunk_mat
        if chunk_mat is not None:
            query_texts = [
                f"{p.field.name} {p.adapted_intent} {' '.join(p.aliases[:8])}"
                for p in profiles
            ]
            query_mat = await _fetch_embeddings(query_texts, model_cfg)

    results: dict[str, list[TextChunk]] = {}

    for p_idx, profile in enumerate(profiles):
        excluded_ids = (exclude_chunk_ids_by_field or {}).get(profile.field.field_id, set())

        q_str = f"{profile.field.name} {profile.adapted_intent} {' '.join(profile.aliases[:10])}"
        q_tokens = tokenize_hybrid_zh(q_str)
        bm25_scores = np.asarray(bm25.get_scores(q_tokens), dtype=np.float32)
        # Normalize BM25 roughly to [0, 12] scale so structural & template priors blend predictably
        max_bm25 = float(np.max(bm25_scores)) if len(bm25_scores) else 1.0
        if max_bm25 > 1e-5:
            bm25_norm = (bm25_scores / max_bm25) * 12.0
        else:
            bm25_norm = bm25_scores

        # Build target page neighborhood from Planner + TOC
        hot_pages_exact = set(profile.target_pages)
        hot_pages_near: set[int] = set()
        for tp in profile.target_pages:
            for delta in (-1, 0, 1, 2, 3):
                if 1 <= tp + delta <= doc.stats.total_pages:
                    hot_pages_near.add(tp + delta)

        structural_bonus = np.zeros(len(chunks), dtype=np.float32)
        clean_aliases = [compact_cjk_text(a).strip() for a in profile.aliases if len(a.strip()) >= 2]
        clean_field_name = compact_cjk_text(profile.field.name).strip()

        for i, ch in enumerate(chunks):
            if ch.chunk_id in excluded_ids:
                structural_bonus[i] = -1e6
                continue

            txt = f"{ch.section_title} {ch.compact_text}"

            # 1. Alias & exact term hits on de-spaced CJK text
            distinct_hits = sum(1 for al in clean_aliases if al in txt)
            if distinct_hits:
                structural_bonus[i] += min(distinct_hits * 2.8, 12.0)
            if clean_field_name and clean_field_name in txt:
                structural_bonus[i] += 4.5

            # 2. Category value instantiation check (rewards real numbers/entities, NOT blank lines!)
            if profile.category == "amount":
                if REAL_AMOUNT_RE.search(ch.compact_text):
                    structural_bonus[i] += 4.2
                else:
                    # Mentions "金额/总价" without any concrete number -> likely boilerplate clause!
                    structural_bonus[i] -= 2.5
            elif profile.category == "entity" and COMPANY_PATTERN_RE.search(ch.compact_text):
                structural_bonus[i] += 2.2

            # 3. Blank Template & Generic Boilerplate Immunity (critical fix for 250-page tenders/contracts!)
            if ch.is_blank_template:
                structural_bonus[i] -= 13.0
            if "通用合同条款" in ch.section_title or "由合同当事人在专用合同条款中约定" in ch.compact_text:
                structural_bonus[i] -= 5.5
            if "专用合同条款" in ch.section_title:
                structural_bonus[i] += 2.2

            # 4. Planner Target Page & Golden Summary Zone boost
            p_set = {ch.page_no} | ({ch.secondary_page_no} if ch.secondary_page_no else set())
            if p_set & hot_pages_exact:
                structural_bonus[i] += 4.0
            elif p_set & hot_pages_near:
                structural_bonus[i] += 2.2

            if ch.is_summary_zone and not ch.is_blank_template:
                structural_bonus[i] += 2.4 + max(0.0, ch.data_density) * 0.3

            # 5. Distractor penalty (only when primary aliases aren't also present)
            for ex in profile.exclude_hints:
                c_ex = compact_cjk_text(ex).strip()
                if c_ex and len(c_ex) >= 2 and c_ex in ch.compact_text and clean_field_name not in ch.compact_text:
                    structural_bonus[i] -= 1.8

        total_sparse = bm25_norm + structural_bonus
        if chunk_mat is not None and query_mat is not None and p_idx < len(query_mat):
            sims = chunk_mat @ query_mat[p_idx]
            total_sparse = total_sparse + sims * 8.0

        ranked_indices = np.argsort(-total_sparse)

        # Diversify across pages so 1 verbose page doesn't consume all top_k slots (max 2 chunks per page)
        pool_chunks: list[TextChunk] = []
        per_page_count: dict[int, int] = {}
        pool_limit = max(top_k * 2, 12)
        for idx_arr in ranked_indices:
            c_idx = int(idx_arr)
            if total_sparse[c_idx] < -1e5:
                continue
            cand = chunks[c_idx]
            cnt = per_page_count.get(cand.page_no, 0)
            if cnt >= 2:
                continue
            per_page_count[cand.page_no] = cnt + 1
            pool_chunks.append(cand)
            if len(pool_chunks) >= pool_limit:
                break

        rerank_query = f"{profile.field.name}：{profile.adapted_intent}" if profile.adapted_intent else profile.field.name
        selected = await _rerank_chunks(rerank_query, pool_chunks, model_cfg, top_n=top_k)
        results[profile.field.field_id] = selected

    return results


async def suggest_fields_for_document(
    doc: CachedDocument,
    model_cfg: ModelConfig,
) -> SuggestFieldsResponse:
    """
    Zero-Shot Document Type Detection & Recommended Extraction Schema Generator:
    Reads ONLY the lightweight document skeleton (opening pages + section map) and suggests
    6~8 tailored high-value fields for ANY uploaded PDF!
    """
    ensure_document_indexed(doc, ocr_service_url=model_cfg.ocr_service_url)
    is_bidding = _detect_is_unsigned_bidding_doc(doc)

    if model_cfg.engine_mode == "openai" and model_cfg.llm_base_url.strip():
        url = model_cfg.llm_base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if model_cfg.llm_api_key:
            headers["Authorization"] = f"Bearer {model_cfg.llm_api_key.strip()}"

        prompt = (
            "你是资深文档智能分析专家。请根据以下 PDF 的前序页摘要和章节目录，识别该文档的精确业务类型，"
            "并为业务审核人员推荐 6~8 个最核心、最具提取与原文高亮核对价值的关键要素字段。严格输出 JSON：\n"
            "{\n"
            '  "doc_type": "具体文档类型（如：高标准农田建设工程公开招标文件）",\n'
            '  "summary": "一句话概括文档核心标的与阶段",\n'
            '  "fields": [\n'
            '    {"name": "简洁字段名", "hint": "针对本文档的精准提取提示（20字以内）"}\n'
            "  ]\n"
            "}\n\n"
            f"文件名：{doc.filename}（共 {doc.stats.total_pages} 页）\n"
            f"前序页内容：\n{doc.profile.opening_preview[:2000]}\n\n"
            f"章节结构：\n" + "\n".join(doc.profile.section_outline[:35])
        )
        payload: dict = {
            "model": model_cfg.llm_model,
            "temperature": 0.1,
            "max_tokens": 1000,
            "messages": [
                {"role": "system", "content": "只输出合法 JSON 对象，不要使用 markdown 代码块。"},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        if model_cfg.disable_thinking:
            if "dashscope" in url.lower():
                payload["enable_thinking"] = False
            else:
                payload["chat_template_kwargs"] = {"enable_thinking": False}

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(28.0, connect=12.0), follow_redirects=True) as client:
                resp = await client.post(url, json=payload, headers=headers)
                if resp.status_code >= 400:
                    payload.pop("response_format", None)
                    payload.pop("enable_thinking", None)
                    payload.pop("chat_template_kwargs", None)
                    resp = await client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                raw = resp.json()["choices"][0]["message"]["content"]
                raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
                m = re.search(r"\{.*\}", raw, re.S)
                data = json.loads(m.group(0) if m else raw)
                raw_fields = data.get("fields") or []
                if raw_fields:
                    doc_type = str(data.get("doc_type") or "智能识别文档").strip()
                    doc.stats.detected_doc_type = doc_type
                    suggested = [
                        FieldInput(
                            field_id=f"f_auto_{idx + 1}",
                            name=str(item.get("name", "")).strip(),
                            hint=str(item.get("hint", "")).strip(),
                            color=PALETTE[idx % len(PALETTE)],
                        )
                        for idx, item in enumerate(raw_fields[:8])
                        if str(item.get("name", "")).strip()
                    ]
                    return SuggestFieldsResponse(
                        doc_type=doc_type,
                        summary=str(data.get("summary") or "").strip(),
                        suggested_fields=suggested,
                    )
        except Exception as exc:
            logger.warning("LLM suggest-fields fallback to heuristic template: %s", exc)

    # Offline fallback based on detected document skeleton
    from app.services.store import DEFAULT_TEMPLATES

    tpl = DEFAULT_TEMPLATES[2] if is_bidding else DEFAULT_TEMPLATES[0]
    dtype = "招投标/采购文件（未签约阶段）" if is_bidding else "商业合同/通用业务文档"
    doc.stats.detected_doc_type = dtype
    return SuggestFieldsResponse(
        doc_type=dtype,
        summary=f"基于文档前序页与目录结构自动匹配「{tpl.name}」字段组",
        suggested_fields=[FieldInput(**f.model_dump()) for f in tpl.fields],
    )
