from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import defaultdict
from typing import AsyncGenerator

from app.schemas import EvidenceItem, FieldExtractionResult, FieldInput, ModelConfig
from app.services.grounder import ground_evidence_bboxes
from app.services.parser import (
    BLANK_TEMPLATE_PATTERNS,
    compact_cjk_text,
    ensure_document_indexed,
    ensure_page_lines_loaded,
    reconstruct_spatial_table,
    refine_complex_scanned_page,
)
from app.services.retriever import FieldQueryProfile, llm_json_chat, plan_fields_for_document, retrieve_candidates_for_fields
from app.services.store import CachedDocument, TextChunk
from app.utils.chinese_amount import parse_arabic_amount, verify_amount_consistency

logger = logging.getLogger(__name__)
_PLACEHOLDER_EXACT = {
    "/", "—", "-", "无", "姓名", "名称", "地址", "电话", "联系人", "项目负责人", "法定代表人",
    "合同名称合同项目所在地", "详见专用合同条款", "详见前附表", "详见投标人须知前附表",
}
_DURATION_TERM_RE = re.compile(r"(?:\d+\s*(?:日历天|日历日|工作日|天|个月)|(?<!\d)\d{1,2}\s*年|终身|%)")
_NEW_ITEM_START_RE = re.compile(r"^\s*(?:第[一二三四五六七八九十\d]+[章节条部分]|[一二三四五六七八九十]+、|\d+[\.、](?!\d*元)|（[\d一二三四五]）|甲方|乙方|发包|承包|招标人|招标代理|开户|联系|通信|法定)")


def is_duration_term(text: str) -> bool:
    return bool(_DURATION_TERM_RE.search(text))


def _is_unfilled_placeholder_value(val: str) -> bool:
    s = val.strip()
    return not s or s.endswith(("：", ":")) or s in _PLACEHOLDER_EXACT or (any(p.search(s) for p in BLANK_TEMPLATE_PATTERNS) and not re.search(r"\d{2,}", s))


def join_wrapped_lines(lines_text: list[str]) -> str:
    if not lines_text:
        return ""
    out = lines_text[0]
    for nxt in lines_text[1:]:
        if nxt:
            sep = " " if (out[-1:].isascii() and out[-1:].isalpha() and nxt[:1].isascii() and nxt[:1].isalpha()) else ""
            out = f"{out}{sep}{nxt}"
    return out


def _render_chunk_with_line_anchors(doc: CachedDocument, ch: TextChunk) -> str:
    pages = [ch.page_no, *([ch.secondary_page_no] if ch.secondary_page_no and ch.secondary_page_no != ch.page_no else [])]
    ensure_page_lines_loaded(doc, pages)
    if ch.secondary_page_no:
        lns = [*doc.pages[ch.page_no - 1].lines[-6:], *doc.pages[ch.secondary_page_no - 1].lines[:8]]
        return "\n".join(f"[{ln.line_id}] {ln.text}" for ln in lns)
    page = doc.pages[ch.page_no - 1]
    if page.is_complex_table and page.lines:
        return reconstruct_spatial_table(page)
    if len(page.lines) <= 32:
        return "\n".join(f"[{ln.line_id}] {ln.text}" for ln in page.lines)
    cnorm = re.sub(r"\s+", "", ch.compact_text)
    idxs = [i for i, ln in enumerate(page.lines) if len(ln_n := re.sub(r"\s+", "", compact_cjk_text(ln.text))) >= 4 and ln_n[:16] in cnorm]
    sub = page.lines[max(0, min(idxs) - 2) : min(len(page.lines), max(idxs) + 4)] if idxs else page.lines[:32]
    return "\n".join(f"[{ln.line_id}] {ln.text}" for ln in sub)


def _build_evidence(doc: CachedDocument, value: str, page_no: int | None, line_ids: list[str], quote: str, reason: str, confidence: float, category: str, ocr_url: str = "") -> EvidenceItem | None:
    val = value.strip()
    if _is_unfilled_placeholder_value(val):
        return None
    q = quote.strip() or val
    res_pno, bboxes = ground_evidence_bboxes(doc, page_no, line_ids, q, fallback_value=val, ocr_service_url=ocr_url)
    v_st, v_nt, norm_val = ("verified", "已精确锚定原文坐标", None) if bboxes else ("unverified", "", None)
    if category == "amount":
        v_st, v_nt = verify_amount_consistency(val, q)
        if (pnum := parse_arabic_amount(f"{val} {q}")) is not None:
            norm_val = f"{pnum:.2f}"
    return EvidenceItem(value=val, normalized_value=norm_val, page_no=res_pno, line_ids=line_ids, exact_quote=q, bboxes=bboxes, reason=reason, confidence=round(confidence, 2), verification_status=v_st, verification_note=v_nt)  # type: ignore[arg-type]


def _local_demo_extract_field(doc: CachedDocument, profile: FieldQueryProfile, chunks: list[TextChunk], ocr_url: str = "") -> FieldExtractionResult:
    t0 = time.perf_counter()
    cand_pages = list(dict.fromkeys(p for ch in chunks[:5] if not ch.is_blank_template for p in ([ch.page_no, ch.secondary_page_no] if ch.secondary_page_no else [ch.page_no]) if p is not None))[:5]
    ensure_page_lines_loaded(doc, cand_pages, ocr_service_url=ocr_url)

    is_bidding = any(k in (doc.stats.detected_doc_type or "") for k in ("招标", "招投标", "采购文件", "磋商"))
    if is_bidding and "乙方" in profile.field.name and "代理" not in profile.field.name:
        return FieldExtractionResult(field_id=profile.field.field_id, field_name=profile.field.name, hint=profile.field.hint, color=profile.field.color, status="not_found", not_found_reason="当前文档为招标文件（未开标签约阶段），暂无中标乙方/承包人", candidate_pages=cand_pages, elapsed_ms=int((time.perf_counter() - t0) * 1000))

    amount_re = re.compile(r"((?:人民币)?(?:[（(]大写[）)]|大写[:：]?)?\s*[零〇壹贰叁肆伍陆柒捌玖拾佰仟任值万亿]{2,}[元圆][零〇壹贰叁肆伍陆柒捌玖角分整正]*\s*(?:[（(](?:小写[:：]?)?\s*[¥￥]?\s*[\d,]+(?:\.\d{1,4})?\s*元?[^）)]*[）)])?|(?:人民币|RMB|¥|￥)\s*[\d,]+(?:\.\d{1,4})?\s*(?:万元|亿元|元)?|\d{2,}[\d,]*(?:\.\d{1,4})?\s*(?:万元|亿元|元))")
    org_re = re.compile(r"(?<![\u4e00-\u9fff])([\u4e00-\u9fffA-Za-z0-9（）()]{3,28}?(?:有限公司|有限责任公司|股份有限公司|研究院|建设管理中心|服务中心|管理中心|中心|农村局|管理局|住建局|交通局|水务局|委员会|集团|事务所))")
    person_re = re.compile(r"(?:联系人|负责人|项目经理|法定代表人|授权代表)\s*[:：|]\s*([\u4e00-\u9fff]{2,5})")

    scored: list[tuple[float, int, list[str], str, str, str]] = []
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
            win = [ln]
            for step in (1, 2):
                if l_idx + step < len(p_obj.lines) and not _NEW_ITEM_START_RE.match(compact_cjk_text(p_obj.lines[l_idx + step].text)):
                    win.append(p_obj.lines[l_idx + step])
                else:
                    break
            txt = compact_cjk_text(join_wrapped_lines([x.text for x in win[:2]]))
            txt3 = compact_cjk_text(join_wrapped_lines([x.text for x in win]))
            if _is_unfilled_placeholder_value(txt) or "由合同当事人在专用合同条款中约定" in txt:
                continue
            used_lids = [x.line_id for x in win[:2]]

            if profile.category == "title":
                if mt := (re.search(r"(?:项目名称|工程名称|合同名称)\s*[:：|]\s*([^\n|。；;]{4,70})", txt3) or re.search(r"本招标项目([\u4e00-\u9fff0-9A-Za-z#（）()\-]{5,55}?)(?:已由|招标)", txt3)):
                    v = mt.group(1).strip()
                    scored.append((25.0 - pno * 0.3, pno, used_lids, v, v[:40], "命中核心项目/合同名称"))
                elif pno <= 2 and l_idx <= 2 and 6 <= len(compact_cjk_text(ln.text)) <= 34 and any(k in ln.text for k in ("项目", "工程", "合同")) and not any(b in ln.text for b in ("编号", "以下简称", "第一部分")):
                    v = compact_cjk_text(join_wrapped_lines([x.text for x in win[:2] if not any(b in x.text for b in ("编号", "扫描", "发包", "承包"))]))[:56]
                    scored.append((18.0 - l_idx, pno, [ln.line_id], v, compact_cjk_text(ln.text), "封面标题识别"))
                continue

            score, m_alias = (15.0, profile.field.name) if (clean_fname and clean_fname in txt3) else (0.0, "")
            for al in clean_aliases:
                if al in txt3:
                    score += 5.5
                    m_alias = m_alias or al
            excl_hit = ""
            for ex in profile.exclude_hints:
                if (cex := compact_cjk_text(ex)) and cex in txt and clean_fname not in txt:
                    score, excl_hit = score - 7.0, ex

            if profile.category == "amount":
                if "保证金" in profile.field.name and not any(k in txt3 for k in ("保证金", "质保金", "担保", "押金")):
                    continue
                if score > 0 and (m := amount_re.search(txt3)):
                    val = quote = m.group(1).strip()
                    if "大写" in txt3 and any(s in txt3 for s in ("¥", "￥", "小写")):
                        mf = re.search(r"(人民币\s*[¥￥][\d,]+(?:\.\d+)?元[^。；;\n]{0,35}[（(]大写[:：]?[零〇壹贰叁肆伍陆柒捌玖拾佰仟任值万亿角分元圆整正]+[）)])", txt3) or re.search(
                            r"((?:人民币)?[（(]?大写[）)]?[:：_\s]*[零〇壹贰叁肆伍陆柒捌玖拾佰仟任值万亿角分元圆整正]+(?:[（(][^）)]*[¥￥][\d,]+(?:\.\d+)?[^）)]*[）)])?)", txt3
                        )
                        if mf:
                            val = quote = mf.group(1).strip("_ ")
                    elif is_bidding and m_alias in ("合同估算价", "最高投标限价", "招标控制价", "预算金额"):
                        val = f"{quote}（{m_alias}）"
                    lids = [ln.line_id] if quote in compact_cjk_text(ln.text) else [x.line_id for x in win]
                    seen_lines.update(lids)
                    scored.append((score + 4.0, pno, lids, val, quote, f"命中「{m_alias}」关联金额" if not excl_hit else f"涉及「{excl_hit}」备选"))
            elif profile.category == "entity":
                if score > 0:
                    want_b = any(k in profile.field.name for k in ("乙方", "承包", "供应", "代理"))
                    r_terms = (["招标代理机构", "招标代理人", "采购代理机构"] if (is_bidding and "代理" in profile.field.name) else []) + (["承包人", "承包单位", "乙方", "供应商"] if want_b else ["发包人", "发包单位", "甲方", "招标人", "采购人"]) + [a for a in [clean_fname, *clean_aliases] if a]
                    val_org = ""
                    search_t = txt3 if want_b else re.sub(r"按?受_?[\u4e00-\u9fff]+公司", "", txt3)
                    for al in dict.fromkeys(r_terms):
                        pat = (
                            r"(?:" + re.escape(al) + r"(?:[（(][^）)]{1,14}[）)]|名称)?\s*(?:为|[|]\s*名称[:：]|[:：|])\s*_?" + (r"|按?受_?" if want_b else "") + r")([\u4e00-\u9fffA-Za-z0-9（）()]{3,30}?(?:有限公司|有限责任公司|股份有限公司|研究院|建设管理中心|服务中心|管理中心|中心|农村局|管理局|住建局|交通局|水务局|委员会|集团|事务所))"
                        )
                        if mr := re.search(pat, search_t):
                            val_org = mr.group(1).strip("_ ")
                            if is_bidding and "代理" in al:
                                m_alias = al
                            break
                    if not val_org and not want_b and "发包人名称" in txt3:
                        if mb := re.search(r"(?:协议书)?([\u4e00-\u9fff]{4,22}?(?:中心|局|有限公司|委员会|集团))[（(]发包人名称", txt3):
                            val_org = re.sub(r"^.*?协议书", "", mb.group(1))
                    if val_org:
                        lids = [ln.line_id] if val_org in compact_cjk_text(ln.text) else [x.line_id for x in win]
                        scored.append((score + (8.0 if "代理" in m_alias and is_bidding else 5.0), pno, lids, val_org, val_org, f"位于「{m_alias}」标识处"))
            elif profile.category == "person":
                if score > 0 and (mp := person_re.search(txt3)):
                    if not _is_unfilled_placeholder_value(mp.group(1)) and not any(b in mp.group(1) for b in ("姓名", "签字", "盖章", "电话")):
                        scored.append((score + 6.0, pno, used_lids, mp.group(1).strip(), mp.group(0).strip(), f"命中「{m_alias or '联系人'}」"))
            elif score >= 5.5:
                pats = "|".join(re.escape(a) for a in [clean_fname, *clean_aliases[:10]] if a)
                mkv = re.search(rf"(?:{pats})\s*(?:[:：|]|为)\s*([^\n。；;|]{{3,110}})", txt3)
                mc = re.search(r"[:：]\s*([^\n。；;]{3,90})", txt)
                if profile.category == "location" and not mkv:
                    continue
                val = (mkv.group(1) if mkv else (mc.group(1) if mc else txt[:90])).strip("_ ")
                if not _is_unfilled_placeholder_value(val):
                    bns = 2.5 + (8.0 if (profile.category == "term" and is_duration_term(val)) or (profile.category == "date" and re.search(r"20\d{2}\s*年\s*\d{1,2}\s*月", val)) else 0.0)
                    seen_lines.update(used_lids)
                    scored.append((score + bns, pno, used_lids, val, val[:48], f"匹配要素「{m_alias}」"))

    scored.sort(key=lambda x: (-x[0], x[1]))
    deduped, seen_v = [], set()
    for it in scored:
        if (k := re.sub(r"[\s（()）]", "", it[3])[:24]) not in seen_v:
            seen_v.add(k)
            deduped.append(it)

    elapsed = int((time.perf_counter() - t0) * 1000)
    evs = [ev for r, it in enumerate(deduped[:4]) if (ev := _build_evidence(doc, it[3], it[1], it[2], it[4], it[5], min(0.95, max(0.55, 0.74 + it[0] * 0.01 - r * 0.08)), profile.category, ocr_url)) is not None]
    if not evs:
        return FieldExtractionResult(field_id=profile.field.field_id, field_name=profile.field.name, hint=profile.field.hint, color=profile.field.color, status="not_found", not_found_reason="未在候选页检出确定值（可配置大模型开启深度 0 样本语义抽取）", candidate_pages=cand_pages, elapsed_ms=elapsed)
    return FieldExtractionResult(field_id=profile.field.field_id, field_name=profile.field.name, hint=profile.field.hint, color=profile.field.color, status="found", primary=evs[0], alternatives=evs[1:], candidate_pages=cand_pages, elapsed_ms=elapsed)


def _build_group_prompt(doc: CachedDocument, batch: list[FieldQueryProfile], cands_map: dict[str, list[TextChunk]], refined_md: dict[int, str], second_pass: bool = False) -> tuple[str, str]:
    cmap: dict[str, TextChunk] = {ch.chunk_id: ch for p in batch for ch in cands_map.get(p.field.field_id, [])}
    if any(p.category in ("title", "amount", "entity", "location", "date") for p in batch):
        have_p, added = {c.page_no for c in cmap.values()}, 0
        for gp in doc.profile.golden_pages[:5]:
            if gp not in have_p and added < 2:
                for ch in doc.chunks:
                    if ch.page_no == gp and not ch.secondary_page_no and not ch.is_blank_template:
                        cmap[ch.chunk_id], added = ch, added + 1
                        break
    blocks, seen_full, seen_ref = [], set(), set()
    for ch in sorted(cmap.values(), key=lambda c: (c.page_no, 1 if c.secondary_page_no else 0, c.chunk_id)):
        po = doc.pages[ch.page_no - 1]
        if not ch.secondary_page_no and po.lines_loaded and len(po.lines) <= 32:
            if ch.page_no in seen_full:
                continue
            seen_full.add(ch.page_no)
        plab = f"第 {ch.page_no} 页" if not ch.secondary_page_no else f"第 {ch.page_no}-{ch.secondary_page_no} 页跨页衔接"
        body = _render_chunk_with_line_anchors(doc, ch)
        if ch.page_no in refined_md and ch.page_no not in seen_ref:
            seen_ref.add(ch.page_no)
            body += f"\n[复杂扫描表格增强 - 第{ch.page_no}页]\n{refined_md[ch.page_no][:1800]}"
        blocks.append(f"--- {plab}{f'（{ch.section_title}）' if ch.section_title else ''} ---\n{body}")

    fspec = [{"field_id": p.field.field_id, "field_name": p.field.name, "user_hint": p.field.hint, "guide": p.adapted_intent, "exclude_hints": p.exclude_hints} for p in batch]
    sys_p = (
        f"你是零样本文档要素提取与证据锚定专家{'（第二轮复核）' if second_pass else ''}。文档类型：【{doc.stats.detected_doc_type or '业务文档'}】（共 {doc.stats.total_pages} 页）。\n"
        "铁律：1.严禁提取空白合同/保函模板占位符；2.若当前仅有跳转句而无实质值，设 status=\"need_more_context\" 并填 follow_up_query；"
        "3.遵循 guide（未签约招标文件提总金额须提取合同估算价/最高投标限价并注明性质，多金额放入 alternatives；未开标无乙方设 not_found 并写 not_found_reason）；"
        "4.line_ids 填精确行号列表，exact_quote 填不含行号标签的原文连续片段。只输出合法 JSON。"
    )
    usr_p = f"待提取字段：\n{json.dumps(fspec, ensure_ascii=False)}\n\n" + '输出格式：{"results":[{"field_id":"ID","status":"found|not_found|need_more_context","not_found_reason":"","follow_up_query":"","primary":{"value":"","page_no":1,"line_ids":["P01-L01"],"exact_quote":"","reason":"","confidence":0.95},"alternatives":[]}]}\n\n===== 原文片段 =====\n' + "\n\n".join(blocks)
    return sys_p, usr_p


async def run_extraction_stream(doc: CachedDocument, fields: list[FieldInput], model_cfg: ModelConfig, top_k_chunks: int = 6, incremental: bool = False) -> AsyncGenerator[dict, None]:
    t_total = time.perf_counter()
    if not doc.is_indexed:
        yield {"event": "progress", "data": {"stage": "indexing", "percent": 8, "message": f"正在按需扫描文档全局骨架（共 {doc.stats.total_pages} 页）..."}}
        await asyncio.to_thread(ensure_document_indexed, doc, model_cfg.ocr_service_url)

    to_run: list[FieldInput] = []
    for f in fields:
        ex = doc.extractions.get(f.field_id)
        if incremental and ex and ex.field_name == f.name and ex.hint == f.hint and ex.status == "found":
            ex.color = f.color
            yield {"event": "field_result", "data": ex.model_dump()}
        else:
            to_run.append(f)
    if not to_run:
        yield {"event": "doc_stats", "data": {"stats": doc.stats.model_dump(), "toc": [t.model_dump() for t in doc.toc]}}
        yield {"event": "done", "data": {"total_elapsed_ms": int((time.perf_counter() - t_total) * 1000)}}
        return

    yield {"event": "progress", "data": {"stage": "planning", "percent": 20, "message": f"正在执行 0 样本字段语义规划（{len(to_run)} 个字段）..."}}
    profiles = await plan_fields_for_document(doc, to_run, model_cfg)
    yield {"event": "doc_stats", "data": {"stats": doc.stats.model_dump(), "toc": [t.model_dump() for t in doc.toc]}}

    yield {"event": "progress", "data": {"stage": "retrieving", "percent": 38, "message": "正在执行高速向量化 N-Gram 混合检索并过滤空白模板..."}}
    cands_by_field = await retrieve_candidates_for_fields(doc, profiles, model_cfg, top_k=top_k_chunks)

    if model_cfg.engine_mode == "local_demo":
        yield {"event": "progress", "data": {"stage": "extracting", "percent": 75, "message": "正在按需提取候选页并锚定原文坐标..."}}
        batch_pages = sorted({
            p for cl in cands_by_field.values() for ch in cl[:5] if not ch.is_blank_template
            for p in ([ch.page_no, ch.secondary_page_no] if ch.secondary_page_no else [ch.page_no]) if p is not None
        })
        await asyncio.to_thread(ensure_page_lines_loaded, doc, batch_pages, model_cfg.ocr_service_url)
        for prof in profiles:
            res = _local_demo_extract_field(doc, prof, cands_by_field.get(prof.field.field_id, []), model_cfg.ocr_service_url)
            doc.extractions[res.field_id] = res
            yield {"event": "field_result", "data": res.model_dump()}
        yield {"event": "doc_stats", "data": {"stats": doc.stats.model_dump(), "toc": [t.model_dump() for t in doc.toc]}}
        yield {"event": "done", "data": {"total_elapsed_ms": int((time.perf_counter() - t_total) * 1000), "refined_complex_pages": []}}
        return

    cand_pages = sorted({p for cl in cands_by_field.values() for ch in cl for p in ([ch.page_no, ch.secondary_page_no] if ch.secondary_page_no else [ch.page_no]) if p is not None} | set(doc.profile.golden_pages[:3]))
    yield {"event": "progress", "data": {"stage": "loading_lines", "percent": 52, "message": f"已锁定 {len(cand_pages)}/{doc.stats.total_pages} 页高价值候选页，按需提取行锚点..."}}
    await asyncio.to_thread(ensure_page_lines_loaded, doc, cand_pages, model_cfg.ocr_service_url)

    complex_pages = [doc.pages[p - 1] for p in cand_pages if 1 <= p <= len(doc.pages) and doc.pages[p - 1].is_complex_table]
    refined_md = {pg.page_no: md for pg, md in zip(complex_pages, await asyncio.gather(*(refine_complex_scanned_page(doc, pg, model_cfg) for pg in complex_pages), return_exceptions=True)) if isinstance(md, str) and md} if complex_pages else {}

    grouped: dict[str, list[FieldQueryProfile]] = defaultdict(list)
    for p in profiles:
        grouped[p.category].append(p)
    batches = [cp[i : i + 4] for cp in grouped.values() for i in range(0, len(cp), 4)]
    yield {"event": "progress", "data": {"stage": "extracting", "percent": 68, "message": f"正在并发调用 {model_cfg.llm_model} 执行零样本抽取（{len(batches)} 组）..."}}

    def _parse_ev(raw_ev: dict | None, cat: str) -> EvidenceItem | None:
        if not raw_ev or not str(raw_ev.get("value", "")).strip():
            return None
        pr = raw_ev.get("page_no")
        pno = int(pr) if isinstance(pr, (int, float)) or (isinstance(pr, str) and pr.isdigit()) else None
        return _build_evidence(doc, str(raw_ev["value"]), pno, [str(x).strip() for x in (raw_ev.get("line_ids") or []) if str(x).strip()], str(raw_ev.get("exact_quote", "")), str(raw_ev.get("reason", "")).strip(), float(raw_ev.get("confidence", 0.85)), cat, model_cfg.ocr_service_url)

    async def _run_batch(batch: list[FieldQueryProfile], cmap: dict[str, list[TextChunk]], second: bool = False):
        bt0 = time.perf_counter()
        sp, up = _build_group_prompt(doc, batch, cmap, refined_md, second_pass=second)
        out = []
        try:
            parsed = await llm_json_chat(sp, up, model_cfg, timeout_s=110.0)
            by_id = {str(it.get("field_id")): it for it in (parsed.get("results") or []) if isinstance(it, dict)}
            el = int((time.perf_counter() - bt0) * 1000)
            for prof in batch:
                cpages = sorted({c.page_no for c in cmap.get(prof.field.field_id, [])})
                it = by_id.get(prof.field.field_id) or {}
                rst, fup, nfr = str(it.get("status", "not_found")), str(it.get("follow_up_query") or "").strip(), str(it.get("not_found_reason") or "").strip()
                prim = _parse_ev(it.get("primary"), prof.category) if rst == "found" else None
                alts = [ev for ra in (it.get("alternatives") or [])[:4] if (ev := _parse_ev(ra, prof.category)) is not None]
                if prim is None and alts:
                    prim = alts.pop(0)
                res = FieldExtractionResult(field_id=prof.field.field_id, field_name=prof.field.name, hint=prof.field.hint, color=prof.field.color, status="found" if prim else "not_found", not_found_reason="" if prim else nfr, primary=prim, alternatives=alts, candidate_pages=cpages, refined_complex_pages=[pg.page_no for pg in complex_pages if pg.page_no in cpages], elapsed_ms=el)
                retry = not second and prim is None and (rst == "need_more_context" or not nfr or "未开标" not in nfr)
                out.append((prof, res, (fup or "__RETRY__") if retry else ""))
        except Exception as exc:
            el = int((time.perf_counter() - bt0) * 1000)
            for prof in batch:
                out.append((prof, FieldExtractionResult(field_id=prof.field.field_id, field_name=prof.field.name, hint=prof.field.hint, color=prof.field.color, status="error", candidate_pages=sorted({c.page_no for c in cmap.get(prof.field.field_id, [])}), elapsed_ms=el, error_message=f"模型调用失败：{exc}"), ""))
        return out

    retry_q: list[tuple[FieldQueryProfile, str]] = []
    pending_nf: dict[str, FieldExtractionResult] = {}
    done_cnt = 0
    for coro in asyncio.as_completed([asyncio.create_task(_run_batch(b, cands_by_field, False)) for b in batches]):
        for prof, res, rhint in await coro:
            if res.status in ("found", "error") or not rhint:
                doc.extractions[res.field_id] = res
                yield {"event": "field_result", "data": res.model_dump()}
            else:
                retry_q.append((prof, rhint))
                pending_nf[res.field_id] = res
        done_cnt += 1
        yield {"event": "progress", "data": {"stage": "extracting", "percent": min(88, 68 + int(20 * done_cnt / max(len(batches), 1))), "message": f"已完成 {done_cnt}/{len(batches)} 组抽取核验..."}}

    if retry_q:
        yield {"event": "progress", "data": {"stage": "second_pass", "percent": 92, "message": f"正在对 {len(retry_q)} 个跨章引用字段执行第二轮追索..."}}
        excl_map = {p.field.field_id: {c.chunk_id for c in cands_by_field.get(p.field.field_id, [])} for p, _ in retry_q}
        r2_profs = [FieldQueryProfile(p.field, p.adapted_intent, list(dict.fromkeys([*(t.strip() for t in re.split(r"[\s,，、/]+", fu) if len(t.strip()) >= 2 and t != "__RETRY__"), *p.aliases])), p.exclude_hints, p.section_hints, list(dict.fromkeys([*doc.profile.golden_pages[:6], *p.target_pages])), p.category) for p, fu in retry_q]
        r2_cands = await retrieve_candidates_for_fields(doc, r2_profs, model_cfg, top_k=top_k_chunks + 2, exclude_chunk_ids_by_field=excl_map)
        await asyncio.to_thread(ensure_page_lines_loaded, doc, sorted({p for cl in r2_cands.values() for ch in cl for p in ([ch.page_no, ch.secondary_page_no] if ch.secondary_page_no else [ch.page_no]) if p is not None}), model_cfg.ocr_service_url)
        for r2_b in [r2_profs[i : i + 4] for i in range(0, len(r2_profs), 4)]:
            for _, res2, _ in await _run_batch(r2_b, r2_cands, True):
                fb = res2 if res2.status == "found" else pending_nf.get(res2.field_id, res2)
                if res2.status != "found":
                    fb.not_found_reason = res2.not_found_reason or fb.not_found_reason
                    fb.candidate_pages = sorted(set(fb.candidate_pages) | set(res2.candidate_pages))
                doc.extractions[fb.field_id] = fb
                yield {"event": "field_result", "data": fb.model_dump()}

    yield {"event": "doc_stats", "data": {"stats": doc.stats.model_dump(), "toc": [t.model_dump() for t in doc.toc]}}
    yield {"event": "done", "data": {"total_elapsed_ms": int((time.perf_counter() - t_total) * 1000), "refined_complex_pages": [p.page_no for p in complex_pages]}}
