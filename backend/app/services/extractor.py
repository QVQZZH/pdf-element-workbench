from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import defaultdict
from typing import AsyncGenerator

import httpx

from app.schemas import (
    EvidenceItem,
    FieldExtractionResult,
    FieldInput,
    ModelConfig,
)
from app.services.grounder import ground_evidence_bboxes
from app.services.parser import (
    BLANK_TEMPLATE_PATTERNS,
    compact_cjk_text,
    ensure_document_indexed,
    ensure_page_lines_loaded,
    reconstruct_spatial_table,
    refine_complex_scanned_page,
)
from app.services.retriever import (
    FieldQueryProfile,
    plan_fields_for_document,
    retrieve_candidates_for_fields,
)
from app.services.store import CachedDocument, TextChunk
from app.utils.chinese_amount import parse_arabic_amount, verify_amount_consistency

logger = logging.getLogger(__name__)


def _is_unfilled_placeholder_value(val: str) -> bool:
    """Reject hallucinated or blank-template values like '人民币（大写）元(¥)', '____', '姓名', '服务期限：'."""
    s = val.strip()
    if not s or s.endswith(("：", ":")) or s in (
        "/", "—", "-", "无", "姓名", "名称", "地址", "电话", "联系人", "项目负责人", "法定代表人",
        "详见专用合同条款", "详见前附表", "详见投标人须知前附表",
    ):
        return True
    if any(pat.search(s) for pat in BLANK_TEMPLATE_PATTERNS):
        if not re.search(r"\d{2,}", s):
            return True
    return False


def _render_chunk_with_line_anchors(doc: CachedDocument, ch: TextChunk) -> str:
    """
    Map a coarse retrieval TextChunk onto the loaded fine-grained `[Pxx-Lyy]` lines of its page(s),
    so the LLM always sees exact line anchors without us ever loading `rawdict` on non-candidate pages!
    """
    pages_to_render = [ch.page_no]
    if ch.secondary_page_no and ch.secondary_page_no != ch.page_no:
        pages_to_render.append(ch.secondary_page_no)

    ensure_page_lines_loaded(doc, pages_to_render)

    if ch.secondary_page_no:
        # Cross-page bridge chunk: last 6 lines of page N + first 8 lines of page N+1
        p1 = doc.pages[ch.page_no - 1]
        p2 = doc.pages[ch.secondary_page_no - 1]
        lns = [*p1.lines[-6:], *p2.lines[:8]]
        return "\n".join(f"[{ln.line_id}] {ln.text}" for ln in lns)

    page = doc.pages[ch.page_no - 1]
    if page.is_complex_table and page.lines:
        return reconstruct_spatial_table(page)

    if len(page.lines) <= 32:
        return "\n".join(f"[{ln.line_id}] {ln.text}" for ln in page.lines)

    # For very dense pages (> 32 lines), slice the lines overlapping ch.compact_text (+3 neighbor padding)
    chunk_norm = re.sub(r"\s+", "", ch.compact_text)
    matched_indices: list[int] = []
    for idx, ln in enumerate(page.lines):
        ln_norm = re.sub(r"\s+", "", compact_cjk_text(ln.text))
        if len(ln_norm) >= 4 and ln_norm[:16] in chunk_norm:
            matched_indices.append(idx)

    if matched_indices:
        lo = max(0, min(matched_indices) - 2)
        hi = min(len(page.lines), max(matched_indices) + 4)
        sub = page.lines[lo:hi]
    else:
        sub = page.lines[:32]
    return "\n".join(f"[{ln.line_id}] {ln.text}" for ln in sub)


def _build_group_prompt(
    doc: CachedDocument,
    group_profiles: list[FieldQueryProfile],
    candidates_by_field: dict[str, list[TextChunk]],
    refined_pages_md: dict[int, str],
    is_second_pass: bool = False,
) -> tuple[str, str]:
    # Deduplicate candidate chunks across fields in this group, sorted by physical page order
    chunk_map: dict[str, TextChunk] = {}
    for prof in group_profiles:
        for ch in candidates_by_field.get(prof.field.field_id, []):
            chunk_map[ch.chunk_id] = ch

    # Also ensure top 2 non-template Golden Summary pages (e.g. Cover / Bidding Announcement / Front Summary)
    # are included if the group has entity/amount/project fields and page count is reasonable
    if any(p.category in ("amount", "entity", "location", "date") for p in group_profiles):
        existing_pages = {c.page_no for c in chunk_map.values()}
        added_golden = 0
        for gp in doc.profile.golden_pages[:5]:
            if gp not in existing_pages and added_golden < 2:
                for ch in doc.chunks:
                    if ch.page_no == gp and not ch.secondary_page_no and not ch.is_blank_template:
                        chunk_map[ch.chunk_id] = ch
                        added_golden += 1
                        break

    ordered_chunks = sorted(chunk_map.values(), key=lambda c: (c.page_no, 1 if c.secondary_page_no else 0, c.chunk_id))
    context_blocks: list[str] = []
    seen_pages_rendered: set[int] = set()
    seen_refined: set[int] = set()

    for ch in ordered_chunks:
        # If whole page has <= 32 lines and was already emitted in full, skip redundant sub-chunk
        p_obj = doc.pages[ch.page_no - 1]
        if not ch.secondary_page_no and p_obj.lines_loaded and len(p_obj.lines) <= 32:
            if ch.page_no in seen_pages_rendered:
                continue
            seen_pages_rendered.add(ch.page_no)

        p_label = f"第 {ch.page_no} 页" if not ch.secondary_page_no else f"第 {ch.page_no}-{ch.secondary_page_no} 页跨页衔接"
        sec_label = f"（章节：{ch.section_title}）" if ch.section_title else ""
        header = f"--- {p_label}{sec_label} ---"
        block_body = _render_chunk_with_line_anchors(doc, ch)
        if ch.page_no in refined_pages_md and ch.page_no not in seen_refined:
            seen_refined.add(ch.page_no)
            block_body += f"\n[复杂扫描表格增强参考 - 第{ch.page_no}页]\n{refined_pages_md[ch.page_no][:1800]}"
        context_blocks.append(f"{header}\n{block_body}")

    fields_spec = [
        {
            "field_id": p.field.field_id,
            "field_name": p.field.name,
            "user_hint": p.field.hint,
            "document_adapted_guide": p.adapted_intent,
            "exclude_hints": p.exclude_hints,
        }
        for p in group_profiles
    ]

    doc_type_note = doc.stats.detected_doc_type or "商业合同/招投标业务文档"
    pass_note = "（第二轮扩大范围深度复核）" if is_second_pass else ""

    system_prompt = (
        f"你是资深零样本（Zero-Shot）文档要素提取与证据核验专家{pass_note}。\n"
        f"当前文档识别类型：【{doc_type_note}】（共 {doc.stats.total_pages} 页）。\n"
        "请严格依据下方带行号 `[P页码-L行号]` 的原文片段提取指定字段，并遵守以下铁律：\n"
        "1. 【严禁提取空白模板/格式样本】：凡是空白合同/保函/投标函样本中的未填占位符（如“人民币（大写）元(¥)”、“____”、“（发包人名称）”、“年月日”），绝不可作为提取结果！\n"
        "2. 【严禁停留在空泛跳转句】：像“具体期限由当事人在专用合同条款中约定”、“详见投标人须知前附表”属于指引句而非实质答案；若当前片段只有指引句而无具体数值/条款，请将 status 设为 \"need_more_context\"，并在 follow_up_query 中写出应追索的目标章节与关键词（如 \"专用合同条款 保修期\" 或 \"投标人须知前附表 最高投标限价\"）。\n"
        "3. 【零样本跨文种语义自适应】：请仔细阅读每个字段的 `document_adapted_guide`！\n"
        "   - 例如在未签约的《招标文件》中提取“合同总金额”，应提取项目实际的【合同估算价】或【最高投标限价/控制价/预算金额】，并在 value 末尾用括号注明性质，如 `248,679,250.24元（合同估算价 / 最高投标限价）`；若同时存在多个不同性质金额（如估算价、最高限价、投标保证金），将最核心的项目总规模金额作为 primary，其余放入 alternatives 并说明区分理由。\n"
        "   - 若某要素在当前文档阶段确实尚未产生（例如未开标的《招标文件》尚无中标“乙方/承包人”），必须诚实设 status 为 \"not_found\"，并在 not_found_reason 中写明业务原因（如“本文为公开招标文件，尚未开标签约故无乙方；招标代理机构为XXX”）。\n"
        "4. 【完整精准的原文锚定】：\n"
        "   - `line_ids` 必须填入证据所在行的全部精确行号（如跨越多行则填 `[\"P09-L12\", \"P09-L13\", \"P09-L14\"]`）；\n"
        "   - `exact_quote` 必须是原文行中连续出现的真实文字片段（不含 `[Pxx-Lyy]` 标签，用于 PDF 原页精准高亮）。\n"
        "5. 只输出合法 JSON 对象，不要输出任何额外说明或 Markdown 代码块。"
    )

    user_prompt = (
        f"待提取字段列表：\n{json.dumps(fields_spec, ensure_ascii=False, indent=2)}\n\n"
        "请严格按如下 JSON 结构输出：\n"
        "{\n"
        '  "results": [\n'
        "    {\n"
        '      "field_id": "字段ID",\n'
        '      "status": "found | not_found | need_more_context",\n'
        '      "not_found_reason": "当未检出时说明具体原因（如尚未签约无乙方）",\n'
        '      "follow_up_query": "仅当 status=need_more_context 时填写需进一步检索的章节与关键词",\n'
        '      "primary": {\n'
        '        "value": "准确完整的提取结果",\n'
        '        "page_no": 6,\n'
        '        "line_ids": ["P06-L03"],\n'
        '        "exact_quote": "原文中对应的精确连续文字",\n'
        '        "reason": "简短提取依据与消歧说明",\n'
        '        "confidence": 0.96\n'
        "      },\n"
        '      "alternatives": [\n'
        "        {\n"
        '          "value": "其他相关候选值（如保证金/另一处限价/代理机构等）",\n'
        '          "page_no": 14,\n'
        '          "line_ids": ["P14-L02"],\n'
        '          "exact_quote": "备选原文精确文字",\n'
        '          "reason": "与主结果的区分说明",\n'
        '          "confidence": 0.82\n'
        "        }\n"
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}\n\n"
        "===== 原文候选片段 =====\n"
        + "\n\n".join(context_blocks)
    )
    return system_prompt, user_prompt


async def _call_openai_compat(
    system_prompt: str,
    user_prompt: str,
    model_cfg: ModelConfig,
) -> dict:
    url = model_cfg.llm_base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if model_cfg.llm_api_key:
        headers["Authorization"] = f"Bearer {model_cfg.llm_api_key.strip()}"

    payload: dict = {
        "model": model_cfg.llm_model,
        "temperature": model_cfg.temperature,
        "max_tokens": model_cfg.max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    if model_cfg.disable_thinking:
        if "dashscope" in url.lower():
            payload["enable_thinking"] = False
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=20.0), follow_redirects=True) as client:
        resp = await client.post(url, json=payload, headers=headers)
        if resp.status_code >= 400:
            payload.pop("response_format", None)
            payload.pop("enable_thinking", None)
            payload.pop("chat_template_kwargs", None)
            resp = await client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
        m = re.search(r"\{.*\}", content, re.S)
        return json.loads(m.group(0) if m else content)


def _postprocess_evidence(
    doc: CachedDocument,
    raw_ev: dict | None,
    category: str,
    ocr_service_url: str = "",
) -> EvidenceItem | None:
    if not raw_ev or not str(raw_ev.get("value", "")).strip():
        return None
    val = str(raw_ev.get("value", "")).strip()
    if _is_unfilled_placeholder_value(val):
        return None

    quote = str(raw_ev.get("exact_quote", "")).strip() or val
    line_ids = [str(x).strip() for x in (raw_ev.get("line_ids") or []) if str(x).strip()]
    pno_raw = raw_ev.get("page_no")
    page_no = (
        int(pno_raw)
        if isinstance(pno_raw, (int, float)) or (isinstance(pno_raw, str) and pno_raw.isdigit())
        else None
    )

    resolved_page, bboxes = ground_evidence_bboxes(
        doc,
        page_no,
        line_ids,
        quote,
        fallback_value=val,
        ocr_service_url=ocr_service_url,
    )

    v_status = "unverified"
    v_note = ""
    norm_val: str | None = None
    if category == "amount":
        v_status, v_note = verify_amount_consistency(val, quote)
        parsed_num = parse_arabic_amount(f"{val} {quote}")
        if parsed_num is not None:
            norm_val = f"{parsed_num:.2f}"
    elif bboxes:
        v_status = "verified"
        v_note = "已精确锚定原文坐标"

    return EvidenceItem(
        value=val,
        normalized_value=norm_val,
        page_no=resolved_page,
        line_ids=line_ids,
        exact_quote=quote,
        bboxes=bboxes,
        reason=str(raw_ev.get("reason", "")).strip(),
        confidence=float(raw_ev.get("confidence", 0.85)),
        verification_status=v_status,  # type: ignore[arg-type]
        verification_note=v_note,
    )


def _local_demo_extract_field(
    doc: CachedDocument,
    profile: FieldQueryProfile,
    chunks: list[TextChunk],
    ocr_service_url: str = "",
) -> FieldExtractionResult:
    """
    Upgraded Zero-LLM Rule/Structural Fallback Extractor:
    - Uses on-demand candidate line loading (`ensure_page_lines_loaded`)
    - Ignores blank template pages (`is_blank_template`) & generic boilerplatepointers
    - Recognizes plain large decimals (`248679250.24元`, `48 万元整`) and table-merged key-value rows
    """
    t0 = time.perf_counter()
    cand_pages = sorted(
        {
            p
            for ch in chunks
            if not ch.is_blank_template
            for p in ([ch.page_no, ch.secondary_page_no] if ch.secondary_page_no else [ch.page_no])
            if p is not None
        }
    )
    ensure_page_lines_loaded(doc, cand_pages, ocr_service_url=ocr_service_url)

    is_bidding = any(k in (doc.stats.detected_doc_type or "") for k in ("招标", "招投标", "采购文件", "磋商"))
    if is_bidding and "乙方" in profile.field.name and "代理" not in profile.field.name:
        return FieldExtractionResult(
            field_id=profile.field.field_id,
            field_name=profile.field.name,
            hint=profile.field.hint,
            color=profile.field.color,
            status="not_found",
            not_found_reason="当前文档为招标文件（未开标签约阶段），暂无中标乙方/承包人（建议配置大模型或添加“招标代理机构”字段）",
            candidate_pages=cand_pages,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )

    amount_re = re.compile(
        r"((?:人民币)?(?:（大写）|大写[:：]?)?\s*[零〇壹贰叁肆伍陆柒捌玖拾佰仟万亿]{2,}[元圆][零〇壹贰叁肆伍陆柒捌玖角分整正]*\s*(?:[（(]小写[:：]?\s*[¥￥]?\s*[\d,]+(?:\.\d{1,4})?\s*元?[）)])?|(?:人民币|RMB|¥|￥)\s*[\d,]+(?:\.\d{1,4})?\s*(?:万元|亿元|元)?|\d{2,}[\d,]*(?:\.\d{1,4})?\s*(?:万元|亿元|元))"
    )
    org_re = re.compile(
        r"([\u4e00-\u9fa5A-Za-z0-9（）()]{2,26}(?:有限公司|有限责任公司|股份有限公司|研究院|中心|局|委员会|集团|事务所))"
    )
    person_after_label_re = re.compile(
        r"(?:联系人|负责人|项目经理|法定代表人|授权代表)\s*[:：|]\s*([\u4e00-\u9fa5]{2,5}(?:[、，,][\u4e00-\u9fa5]{2,5}){0,3})"
    )

    scored_matches: list[tuple[float, int, list[str], str, str, str]] = []
    seen_lines: set[str] = set()
    clean_aliases = [compact_cjk_text(a).strip() for a in profile.aliases if len(a.strip()) >= 2]
    clean_fname = compact_cjk_text(profile.field.name).strip()

    for pno in cand_pages:
        p_obj = doc.pages[pno - 1]
        if p_obj.is_blank_template:
            continue
        for l_idx, ln in enumerate(p_obj.lines):
            if ln.line_id in seen_lines:
                continue
            nxt_ln = p_obj.lines[l_idx + 1] if l_idx + 1 < len(p_obj.lines) else None
            is_cont = (
                nxt_ln is not None
                and not re.match(
                    r"^\s*(?:第[一二三四五六七八九十\d]+[章节条]|[\d]+\.[\d]+|（[\d一二三四五]）|甲方|乙方|招标人|招标代理|开户|联系|通信|法定)",
                    compact_cjk_text(nxt_ln.text),
                )
            )
            if is_cont and nxt_ln:
                sep = " " if (ln.text[-1:].isascii() and ln.text[-1:].isalpha() and nxt_ln.text[:1].isascii() and nxt_ln.text[:1].isalpha()) else ""
                raw_pair = f"{ln.text}{sep}{nxt_ln.text}"
            else:
                raw_pair = ln.text
            txt = compact_cjk_text(raw_pair)
            if _is_unfilled_placeholder_value(txt) or "由合同当事人在专用合同条款中约定" in txt:
                continue

            used_lids = [ln.line_id, nxt_ln.line_id] if is_cont and nxt_ln else [ln.line_id]

            score = 0.0
            matched_alias = ""
            if clean_fname and clean_fname in txt:
                score += 13.0
                matched_alias = profile.field.name
            for al in clean_aliases:
                if al in txt:
                    score += 5.5
                    if not matched_alias:
                        matched_alias = al

            excluded_hit = ""
            for ex in profile.exclude_hints:
                c_ex = compact_cjk_text(ex)
                if c_ex and c_ex in txt and clean_fname not in txt:
                    score -= 7.0
                    excluded_hit = ex

            if profile.category == "amount":
                m = amount_re.search(txt)
                if not m or score <= 0:
                    continue
                quote = m.group(1).strip()
                val = quote
                if "大写" in txt and "小写" in txt:
                    m_full = re.search(r"((?:人民币)?[（(]?大写[）)]?[:：]?[^。；;]{4,72})", txt)
                    if m_full:
                        val = m_full.group(1).strip()
                        quote = val
                elif is_bidding and matched_alias in ("合同估算价", "最高投标限价", "招标控制价", "预算金额"):
                    val = f"{quote}（{matched_alias}）"
                if is_cont and nxt_ln and quote in compact_cjk_text(ln.text):
                    used_lids = [ln.line_id]
                else:
                    seen_lines.update(used_lids)
                reason = (
                    f"命中「{matched_alias}」关联金额"
                    if not excluded_hit
                    else f"涉及「{excluded_hit}」，列为备选参考"
                )
                scored_matches.append((score + 4.0, pno, used_lids, val, quote, reason))

            elif profile.category == "entity":
                if score <= 0:
                    continue
                # Prefer org right after target alias (e.g. "招标人：纳雍县农业农村局")
                val_org = ""
                for al in [clean_fname, *clean_aliases]:
                    if not al:
                        continue
                    m_role = re.search(
                        re.escape(al) + r"(?:名称|[（(][^）)]+[）)])?\s*(?:为|[|]\s*名称[:：]|[:：|])\s*([\u4e00-\u9fa5A-Za-z0-9（）()]{3,28}?(?:有限公司|有限责任公司|股份有限公司|研究院|中心|局|委员会|集团|事务所))",
                        txt,
                    )
                    if m_role:
                        val_org = m_role.group(1).strip()
                        break
                if not val_org:
                    m_any = org_re.search(txt)
                    if m_any:
                        val_org = m_any.group(1).strip()
                if val_org:
                    if is_cont and nxt_ln and val_org in compact_cjk_text(ln.text):
                        used_lids = [ln.line_id]
                    scored_matches.append((score + 5.0, pno, used_lids, val_org, val_org, f"位于「{matched_alias}」标识行"))

            elif profile.category == "person":
                m_p = person_after_label_re.search(txt)
                if m_p and score > 0:
                    pname = m_p.group(1).strip()
                    if not _is_unfilled_placeholder_value(pname) and not any(
                        bad in pname for bad in ("姓名", "签字", "盖章", "电话", "地址", "名称")
                    ):
                        scored_matches.append((score + 6.0, pno, used_lids, pname, m_p.group(0).strip(), f"命中「{matched_alias or '联系人'}」"))

            else:
                if score >= 5.5:
                    # Extract value after colon or table pipe if present
                    m_kv = re.search(
                        r"(?:" + "|".join(re.escape(a) for a in [clean_fname, *clean_aliases[:6]] if a) + r")\s*(?:[:：|]|为)\s*([^\n。；;|]{3,110})",
                        txt,
                    )
                    if m_kv:
                        val = m_kv.group(1).strip()
                    else:
                        m_colon = re.search(r"[:：]\s*([^\n。；;]{3,90})", txt)
                        val = m_colon.group(1).strip() if m_colon else txt.strip()[:90]
                    if not _is_unfilled_placeholder_value(val):
                        bonus = 2.5
                        if profile.category == "term" and re.search(
                            r"(?:\d+\s*(?:日历天|工作日|天|个月)|(?<!20\d)\d\s*年|终身|%)", val
                        ):
                            bonus += 8.0
                        elif profile.category == "date" and re.search(
                            r"20\d{2}\s*年\s*\d{1,2}\s*月", val
                        ):
                            bonus += 8.0
                        seen_lines.update(used_lids)
                        scored_matches.append((score + bonus, pno, used_lids, val, val[:50], f"匹配要素「{matched_alias}」"))

    scored_matches.sort(key=lambda item: (-item[0], item[1]))
    deduped: list[tuple[float, int, list[str], str, str, str]] = []
    seen_vals: set[str] = set()
    for item in scored_matches:
        key = re.sub(r"[\s（()）]", "", item[3])[:24]
        if key in seen_vals:
            continue
        seen_vals.add(key)
        deduped.append(item)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    if not deduped:
        return FieldExtractionResult(
            field_id=profile.field.field_id,
            field_name=profile.field.name,
            hint=profile.field.hint,
            color=profile.field.color,
            status="not_found",
            not_found_reason="本地规则试跑未匹配到确定值（建议右上角配置大模型开启 0 样本语义提取）",
            candidate_pages=cand_pages,
            elapsed_ms=elapsed_ms,
        )

    def _to_ev(item: tuple[float, int, list[str], str, str, str], rank: int) -> EvidenceItem:
        sc, pno, lids, val, quote, reason = item
        res_pno, bboxes = ground_evidence_bboxes(
            doc, pno, lids, quote, fallback_value=val, ocr_service_url=ocr_service_url
        )
        v_status = "verified" if bboxes else "unverified"
        v_note = "已定位原文坐标（本地试跑模式）" if bboxes else ""
        norm_val = None
        if profile.category == "amount":
            v_status, v_note = verify_amount_consistency(val, quote)
            num = parse_arabic_amount(val)
            if num is not None:
                norm_val = f"{num:.2f}"
        conf = min(0.95, max(0.55, 0.72 + sc * 0.012 - rank * 0.08))
        return EvidenceItem(
            value=val,
            normalized_value=norm_val,
            page_no=res_pno,
            line_ids=lids,
            exact_quote=quote,
            bboxes=bboxes,
            reason=reason,
            confidence=round(conf, 2),
            verification_status=v_status,  # type: ignore[arg-type]
            verification_note=v_note,
        )

    primary = _to_ev(deduped[0], 0)
    alternatives = [_to_ev(it, i + 1) for i, it in enumerate(deduped[1:4])]
    return FieldExtractionResult(
        field_id=profile.field.field_id,
        field_name=profile.field.name,
        hint=profile.field.hint,
        color=profile.field.color,
        status="found",
        primary=primary,
        alternatives=alternatives,
        candidate_pages=cand_pages,
        elapsed_ms=elapsed_ms,
    )


async def run_extraction_stream(
    doc: CachedDocument,
    fields: list[FieldInput],
    model_cfg: ModelConfig,
    top_k_chunks: int = 6,
    incremental: bool = False,
) -> AsyncGenerator[dict, None]:
    """
    V2 On-Demand Zero-Shot Extraction Pipeline with SSE streaming:
      Stage 0: On-demand coarse indexing (ONLY on first extract — zero wasted upload compute!)
      Stage 1: Document-Grounded Zero-Shot Query Planning (adapts fields to actual doc type & TOC)
      Stage 2: 4-Channel Hybrid Retrieval (Blank-template immune + dual word/bigram BM25)
      Stage 3: Candidate-only fine-grained line/char-box loading & optional complex scanned table refiner
      Stage 4: Grouped LLM Disambiguation + Automatic Round-2 Self-Correction Pass for missing/pointer fields
    """
    t_total = time.perf_counter()

    # Stage 0: Lazy On-Demand Coarse Indexing (runs once per document!)
    if not doc.is_indexed:
        yield {
            "event": "progress",
            "data": {
                "stage": "indexing",
                "percent": 8,
                "message": f"正在按需扫描文档全局骨架（共 {doc.stats.total_pages} 页，跳过无关页重解析）...",
            },
        }
        await asyncio.to_thread(
            ensure_document_indexed,
            doc,
            model_cfg.ocr_service_url,
        )

    # Handle incremental mode: reuse unchanged already-found fields
    fields_to_run: list[FieldInput] = []
    for f in fields:
        existing = doc.extractions.get(f.field_id)
        if (
            incremental
            and existing
            and existing.field_name == f.name
            and existing.hint == f.hint
            and existing.status == "found"
        ):
            existing.color = f.color
            yield {"event": "field_result", "data": existing.model_dump()}
        else:
            fields_to_run.append(f)

    if not fields_to_run:
        yield {"event": "doc_stats", "data": {"stats": doc.stats.model_dump(), "toc": [t.model_dump() for t in doc.toc]}}
        yield {"event": "done", "data": {"total_elapsed_ms": int((time.perf_counter() - t_total) * 1000)}}
        return

    # Stage 1: Zero-Shot Document-Grounded Query Planning
    yield {
        "event": "progress",
        "data": {
            "stage": "planning",
            "percent": 20,
            "message": f"正在结合文档目录与首页进行 0 样本字段语义规划（{len(fields_to_run)} 个字段）...",
        },
    }
    profiles = await plan_fields_for_document(doc, fields_to_run, model_cfg)
    # Push updated doc_stats (including detected_doc_type & page triage counts!) to frontend
    yield {
        "event": "doc_stats",
        "data": {"stats": doc.stats.model_dump(), "toc": [t.model_dump() for t in doc.toc]},
    }

    # Stage 2: 4-Channel Hybrid Retrieval (Blank-Template Immune)
    yield {
        "event": "progress",
        "data": {
            "stage": "retrieving",
            "percent": 38,
            "message": f"正在「{doc.stats.detected_doc_type or '全文档'}」中执行多粒度混合检索并过滤空白模板页...",
        },
    }
    candidates_by_field = await retrieve_candidates_for_fields(
        doc, profiles, model_cfg, top_k=top_k_chunks
    )

    # Stage 3: Load fine-grained line_ids & char_boxes ONLY on shortlisted candidate pages!
    candidate_page_nums = sorted(
        {
            p
            for ch_list in candidates_by_field.values()
            for ch in ch_list
            for p in ([ch.page_no, ch.secondary_page_no] if ch.secondary_page_no else [ch.page_no])
            if p is not None
        }
        | set(doc.profile.golden_pages[:4])
    )
    yield {
        "event": "progress",
        "data": {
            "stage": "loading_lines",
            "percent": 50,
            "message": f"已从 {doc.stats.total_pages} 页中锁定 {len(candidate_page_nums)} 页高价值候选页，正在按需提取字词坐标...",
        },
    }
    await asyncio.to_thread(
        ensure_page_lines_loaded,
        doc,
        candidate_page_nums,
        model_cfg.ocr_service_url,
    )

    complex_candidate_pages = [
        doc.pages[pno - 1]
        for pno in candidate_page_nums
        if 1 <= pno <= len(doc.pages) and doc.pages[pno - 1].is_complex_table
    ]
    refined_pages_md: dict[int, str] = {}
    if complex_candidate_pages:
        yield {
            "event": "progress",
            "data": {
                "stage": "refining_tables",
                "percent": 58,
                "message": f"正在按需精析 {len(complex_candidate_pages)} 页复杂扫描表格...",
            },
        }
        refined_outputs = await asyncio.gather(
            *(refine_complex_scanned_page(doc, page, model_cfg) for page in complex_candidate_pages),
            return_exceptions=True,
        )
        for page, md in zip(complex_candidate_pages, refined_outputs):
            if isinstance(md, str) and md:
                refined_pages_md[page.page_no] = md

    # Stage 4A: Local Demo Mode
    if model_cfg.engine_mode == "local_demo":
        yield {
            "event": "progress",
            "data": {
                "stage": "extracting",
                "percent": 80,
                "message": "正在使用本地规则试跑模式提取要素并锚定坐标...",
            },
        }
        for prof in profiles:
            res = _local_demo_extract_field(
                doc,
                prof,
                candidates_by_field.get(prof.field.field_id, []),
                ocr_service_url=model_cfg.ocr_service_url,
            )
            res.refined_complex_pages = [
                p.page_no for p in complex_candidate_pages if p.page_no in res.candidate_pages
            ]
            doc.extractions[res.field_id] = res
            yield {"event": "field_result", "data": res.model_dump()}

        yield {
            "event": "done",
            "data": {
                "total_elapsed_ms": int((time.perf_counter() - t_total) * 1000),
                "refined_complex_pages": [p.page_no for p in complex_candidate_pages],
            },
        }
        return

    # Stage 4B: OpenAI-Compatible Zero-Shot Grouped LLM Extraction + Round 2 Self-Correction
    grouped: dict[str, list[FieldQueryProfile]] = defaultdict(list)
    for prof in profiles:
        grouped[prof.category].append(prof)

    batches: list[list[FieldQueryProfile]] = []
    for cat_profiles in grouped.values():
        for i in range(0, len(cat_profiles), 4):
            batches.append(cat_profiles[i : i + 4])

    yield {
        "event": "progress",
        "data": {
            "stage": "extracting",
            "percent": 68,
            "message": f"正在并发调用 {model_cfg.llm_model} 执行零样本语义抽取与多候选消歧（共 {len(batches)} 组）...",
        },
    }

    retry_queue: list[tuple[FieldQueryProfile, str]] = []
    pending_not_found: dict[str, FieldExtractionResult] = {}

    async def _run_llm_batch(
        batch: list[FieldQueryProfile],
        cands_map: dict[str, list[TextChunk]],
        is_second_pass: bool = False,
    ) -> list[tuple[FieldQueryProfile, FieldExtractionResult, str]]:
        bt0 = time.perf_counter()
        sys_p, usr_p = _build_group_prompt(
            doc, batch, cands_map, refined_pages_md, is_second_pass=is_second_pass
        )
        out_tuples: list[tuple[FieldQueryProfile, FieldExtractionResult, str]] = []
        try:
            parsed = await _call_openai_compat(sys_p, usr_p, model_cfg)
            by_id = {
                str(item.get("field_id")): item
                for item in (parsed.get("results") or [])
                if isinstance(item, dict)
            }
            elapsed = int((time.perf_counter() - bt0) * 1000)

            for prof in batch:
                cand_pages = sorted({c.page_no for c in cands_map.get(prof.field.field_id, [])})
                refined_hit = [p.page_no for p in complex_candidate_pages if p.page_no in cand_pages]
                item = by_id.get(prof.field.field_id) or {}
                raw_status = str(item.get("status", "not_found"))
                follow_up = str(item.get("follow_up_query") or "").strip()
                nf_reason = str(item.get("not_found_reason") or "").strip()

                primary = (
                    _postprocess_evidence(
                        doc,
                        item.get("primary"),
                        prof.category,
                        ocr_service_url=model_cfg.ocr_service_url,
                    )
                    if raw_status == "found"
                    else None
                )
                alts = [
                    ev
                    for raw_alt in (item.get("alternatives") or [])[:4]
                    if (
                        ev := _postprocess_evidence(
                            doc,
                            raw_alt,
                            prof.category,
                            ocr_service_url=model_cfg.ocr_service_url,
                        )
                    )
                    is not None
                ]
                # If primary was filtered as a blank placeholder but a valid alternative exists, promote it
                if primary is None and alts:
                    primary = alts.pop(0)

                res = FieldExtractionResult(
                    field_id=prof.field.field_id,
                    field_name=prof.field.name,
                    hint=prof.field.hint,
                    color=prof.field.color,
                    status="found" if primary else "not_found",
                    not_found_reason="" if primary else nf_reason,
                    primary=primary,
                    alternatives=alts,
                    candidate_pages=cand_pages,
                    refined_complex_pages=refined_hit,
                    elapsed_ms=elapsed,
                )
                need_retry = (
                    not is_second_pass
                    and primary is None
                    and (raw_status == "need_more_context" or not nf_reason or "未开标" not in nf_reason)
                )
                out_tuples.append((prof, res, follow_up if need_retry else ("__RETRY__" if need_retry else "")))
        except Exception as exc:
            logger.exception("LLM batch extraction failed: %s", exc)
            elapsed = int((time.perf_counter() - bt0) * 1000)
            for prof in batch:
                cand_pages = sorted({c.page_no for c in cands_map.get(prof.field.field_id, [])})
                out_tuples.append(
                    (
                        prof,
                        FieldExtractionResult(
                            field_id=prof.field.field_id,
                            field_name=prof.field.name,
                            hint=prof.field.hint,
                            color=prof.field.color,
                            status="error",
                            candidate_pages=cand_pages,
                            elapsed_ms=elapsed,
                            error_message=f"模型调用失败：{exc}",
                        ),
                        "",
                    )
                )
        return out_tuples

    tasks = [asyncio.create_task(_run_llm_batch(b, candidates_by_field, False)) for b in batches]
    completed = 0
    for coro in asyncio.as_completed(tasks):
        batch_out = await coro
        completed += 1
        for prof, res, retry_hint in batch_out:
            if res.status == "found" or res.status == "error" or not retry_hint:
                doc.extractions[res.field_id] = res
                yield {"event": "field_result", "data": res.model_dump()}
            else:
                retry_queue.append((prof, retry_hint))
                pending_not_found[res.field_id] = res

        yield {
            "event": "progress",
            "data": {
                "stage": "extracting",
                "percent": min(88, 68 + int(20 * completed / max(len(batches), 1))),
                "message": f"已完成第一轮 {completed}/{len(batches)} 组抽取与证据核验...",
            },
        }

    # Stage 4C: Automatic Round-2 Self-Correction Pass for unresolved / cross-reference pointer fields!
    if retry_queue:
        yield {
            "event": "progress",
            "data": {
                "stage": "second_pass",
                "percent": 92,
                "message": f"正在对 {len(retry_queue)} 个深层/跨章引用字段执行第二轮扩大范围追索...",
            },
        }
        excluded_map: dict[str, set[str]] = {}
        retry_profiles: list[FieldQueryProfile] = []
        for prof, follow_up in retry_queue:
            excluded_map[prof.field.field_id] = {
                ch.chunk_id for ch in candidates_by_field.get(prof.field.field_id, [])
            }
            extra_terms = (
                [t.strip() for t in re.split(r"[\s,，、/]+", follow_up) if len(t.strip()) >= 2 and t != "__RETRY__"]
                if follow_up
                else []
            )
            expanded_prof = FieldQueryProfile(
                field=prof.field,
                adapted_intent=prof.adapted_intent,
                aliases=list(dict.fromkeys([*extra_terms, *prof.aliases])),
                exclude_hints=prof.exclude_hints,
                section_hints=prof.section_hints,
                target_pages=list(dict.fromkeys([*doc.profile.golden_pages[:6], *prof.target_pages])),
                category=prof.category,
            )
            retry_profiles.append(expanded_prof)

        round2_cands = await retrieve_candidates_for_fields(
            doc,
            retry_profiles,
            model_cfg,
            top_k=top_k_chunks + 2,
            exclude_chunk_ids_by_field=excluded_map,
        )
        r2_pages = sorted(
            {
                p
                for ch_list in round2_cands.values()
                for ch in ch_list
                for p in ([ch.page_no, ch.secondary_page_no] if ch.secondary_page_no else [ch.page_no])
                if p is not None
            }
        )
        await asyncio.to_thread(ensure_page_lines_loaded, doc, r2_pages, model_cfg.ocr_service_url)

        r2_batches = [retry_profiles[i : i + 4] for i in range(0, len(retry_profiles), 4)]
        for r2_b in r2_batches:
            r2_out = await _run_llm_batch(r2_b, round2_cands, is_second_pass=True)
            for prof, res2, _ in r2_out:
                if res2.status == "found":
                    doc.extractions[res2.field_id] = res2
                    yield {"event": "field_result", "data": res2.model_dump()}
                else:
                    fallback_res = pending_not_found.get(res2.field_id, res2)
                    if res2.not_found_reason:
                        fallback_res.not_found_reason = res2.not_found_reason
                    fallback_res.candidate_pages = sorted(
                        set(fallback_res.candidate_pages) | set(res2.candidate_pages)
                    )
                    doc.extractions[fallback_res.field_id] = fallback_res
                    yield {"event": "field_result", "data": fallback_res.model_dump()}

    yield {
        "event": "doc_stats",
        "data": {"stats": doc.stats.model_dump(), "toc": [t.model_dump() for t in doc.toc]},
    }
    yield {
        "event": "done",
        "data": {
            "total_elapsed_ms": int((time.perf_counter() - t_total) * 1000),
            "refined_complex_pages": [p.page_no for p in complex_candidate_pages],
        },
    }
