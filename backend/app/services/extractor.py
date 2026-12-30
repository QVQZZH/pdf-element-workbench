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
from app.services.parser import refine_complex_scanned_page
from app.services.retriever import (
    FieldQueryProfile,
    expand_fields_with_llm,
    retrieve_candidates_for_fields,
)
from app.services.store import CachedDocument, TextChunk
from app.utils.chinese_amount import parse_arabic_amount, verify_amount_consistency

logger = logging.getLogger(__name__)


def _build_group_prompt(
    group_profiles: list[FieldQueryProfile],
    candidates_by_field: dict[str, list[TextChunk]],
    refined_pages_md: dict[int, str],
) -> tuple[str, str]:
    """
    Build a high-precision disambiguation prompt for a group of related fields.
    Packing related fields (e.g., all amount fields) together forces cross-comparison and prevents mis-assignment.
    """
    # Deduplicate candidate chunks across fields in this group while preserving page order
    chunk_map: dict[str, TextChunk] = {}
    for prof in group_profiles:
        for ch in candidates_by_field.get(prof.field.field_id, []):
            chunk_map[ch.chunk_id] = ch

    ordered_chunks = sorted(chunk_map.values(), key=lambda c: (c.page_no, c.chunk_id))
    context_blocks: list[str] = []
    seen_refined: set[int] = set()
    for ch in ordered_chunks:
        header = f"--- 第 {ch.page_no} 页" + (f"（章节：{ch.section_title}）" if ch.section_title else "") + " ---"
        block_body = ch.annotated_text
        if ch.page_no in refined_pages_md and ch.page_no not in seen_refined:
            seen_refined.add(ch.page_no)
            block_body += f"\n[复杂表格结构增强参考 - 第{ch.page_no}页]\n{refined_pages_md[ch.page_no][:1800]}"
        context_blocks.append(f"{header}\n{block_body}")

    fields_spec = [
        {
            "field_id": p.field.field_id,
            "field_name": p.field.name,
            "hint": p.field.hint,
            "exclude_hints": p.exclude_hints,
        }
        for p in group_profiles
    ]

    system_prompt = (
        "你是资深商业合同与招投标文档审查专家。请严格依据提供的带行号原文片段（格式 [P页码-L行号]），"
        "准确提取指定字段，并完成多金额/多主体冲突消歧。\n"
        "规则：\n"
        "1. 严禁编造原文中不存在的信息；若片段中确实无该要素，status 设为 \"not_found\"。\n"
        "2. 若文档中存在多个同类值（例如同时有预算金额、最高投标限价、投标保证金、分项单价、合同总金额），"
        "必须结合上下文语义与 exclude_hints 选出最准确的一条作为 primary，其余重要的相关候选项放入 alternatives，并在 reason 中简述区分依据。\n"
        "3. exact_quote 必须是原文中逐字连续出现的关键短语（用于原文精准高亮定位，长度尽量控制在 6~40 字，不要包含 [Pxx-Lyy] 前缀）。\n"
        "4. line_ids 必须填入 exact_quote 所在行的精确编号（如 [\"P31-L09\"]），page_no 为对应整数页码。\n"
        "5. 只输出合法 JSON，不要输出任何额外说明或 Markdown 代码块。"
    )

    user_prompt = (
        "请提取以下字段：\n"
        f"{json.dumps(fields_spec, ensure_ascii=False, indent=2)}\n\n"
        "严格按如下 JSON 结构输出：\n"
        "{\n"
        '  "results": [\n'
        "    {\n"
        '      "field_id": "字段ID",\n'
        '      "status": "found | not_found",\n'
        '      "primary": {\n'
        '        "value": "规范完整的提取结果值",\n'
        '        "page_no": 31,\n'
        '        "line_ids": ["P31-L09"],\n'
        '        "exact_quote": "原文中精确连续片段",\n'
        '        "reason": "一句简短判断理由",\n'
        '        "confidence": 0.95\n'
        "      },\n"
        '      "alternatives": [\n'
        "        {\n"
        '          "value": "备选值",\n'
        '          "page_no": 4,\n'
        '          "line_ids": ["P04-L15"],\n'
        '          "exact_quote": "备选原文精确片段",\n'
        '          "reason": "为什么列为备选（如：此处为最高限价而非签约总价）",\n'
        '          "confidence": 0.72\n'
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
        headers["Authorization"] = f"Bearer {model_cfg.llm_api_key}"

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
            # Fallback without response_format / thinking flags for wider OpenAI-compat servers
            payload.pop("response_format", None)
            payload.pop("enable_thinking", None)
            payload.pop("chat_template_kwargs", None)
            resp = await client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        # Strip <think>...</think> tags if any reasoning model emitted them
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
        m = re.search(r"\{.*\}", content, re.S)
        return json.loads(m.group(0) if m else content)


def _postprocess_evidence(
    doc: CachedDocument,
    raw_ev: dict | None,
    category: str,
) -> EvidenceItem | None:
    if not raw_ev or not str(raw_ev.get("value", "")).strip():
        return None
    val = str(raw_ev.get("value", "")).strip()
    quote = str(raw_ev.get("exact_quote", "")).strip() or val
    line_ids = [str(x).strip() for x in (raw_ev.get("line_ids") or []) if str(x).strip()]
    pno_raw = raw_ev.get("page_no")
    page_no = int(pno_raw) if isinstance(pno_raw, (int, float)) or (isinstance(pno_raw, str) and pno_raw.isdigit()) else None

    resolved_page, bboxes = ground_evidence_bboxes(doc, page_no, line_ids, quote, fallback_value=val)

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
) -> FieldExtractionResult:
    """
    Zero-LLM local demo extractor so users can immediately experience the full upload ->
    multi-candidate disambiguation -> right-pane highlight -> summary PDF export workflow
    before connecting their live Qwen/vLLM endpoint.
    """
    t0 = time.perf_counter()
    # Collect unique lines across retrieved chunks
    seen_lines: set[str] = set()
    scored_matches: list[tuple[float, int, str, str, str, str]] = []
    # tuple: (score, page_no, line_id, value, exact_quote, reason)

    amount_re = re.compile(
        r"((?:人民币)?(?:（大写）|大写[:：]?)?\s*[零〇壹贰叁肆伍陆柒捌玖拾佰仟万亿]+元[零〇壹贰叁肆伍陆柒捌玖角分整正]*\s*(?:（小写[:：]?\s*[¥￥]?\s*[\d,]+(?:\.\d{1,2})?\s*元?）)?|(?:人民币|RMB|¥|￥)\s*[\d,]+(?:\.\d{1,2})?\s*(?:万元|元)?|[\d,]+(?:\.\d{1,2})?\s*(?:万元|元))"
    )
    kv_re = re.compile(r"[:：]\s*([^\n。；;]{2,60})")
    company_re = re.compile(
        r"([\u4e00-\u9fa5A-Za-z0-9（）()]{2,26}(?:有限公司|有限责任公司|股份有限公司|研究院|中心|局|集团|事务所))"
    )

    page_lines_by_id = {
        ln.line_id: (p_idx, l_idx, ln)
        for p_idx, p in enumerate(doc.pages)
        for l_idx, ln in enumerate(p.lines)
    }

    for ch in chunks:
        for lid in ch.line_ids:
            if lid in seen_lines or lid not in page_lines_by_id:
                continue
            seen_lines.add(lid)
            p_idx, l_idx, ln = page_lines_by_id[lid]
            page_lines = doc.pages[p_idx].lines
            nxt_ln = page_lines[l_idx + 1] if l_idx + 1 < len(page_lines) else None
            # Combine with next line (if continuation) to catch wrapped amounts/addresses
            is_continuation = (
                nxt_ln is not None
                and not re.match(r"^\s*(?:第[一二三四五六七八九十\d]+[章节条]|[\d]+\.[\d]+|（[\d一二三四五]）|甲方|乙方|开户|联系|通信|法定)", nxt_ln.text)
            )
            txt = f"{ln.text}{nxt_ln.text}" if is_continuation and nxt_ln else ln.text
            used_lids = [lid, nxt_ln.line_id] if is_continuation and nxt_ln else [lid]
            if is_continuation and nxt_ln:
                seen_lines.add(nxt_ln.line_id)

            # Score relevance of this specific line against field name, aliases, and exclusions
            score = 0.0
            matched_alias = ""
            if profile.field.name in txt:
                score += 12.0
                matched_alias = profile.field.name
            for al in profile.aliases:
                if al and al in txt:
                    score += 5.0
                    if not matched_alias:
                        matched_alias = al

            # Penalize explicit exclusions (e.g. distinguish 预算金额/保证金 from 合同总金额)
            excluded_hit = ""
            for ex in profile.exclude_hints:
                if ex and ex in txt and profile.field.name not in txt:
                    score -= 6.5
                    excluded_hit = ex

            if profile.category == "amount":
                m = amount_re.search(txt)
                if not m:
                    continue
                quote = m.group(1).strip()
                # Also grab full uppercase+lowercase if both appear
                val = quote
                if "大写" in txt and "小写" in txt:
                    m_full = re.search(r"((?:人民币)?[（(]?大写[）)]?[:：]?[^。；;]{4,70})", txt)
                    if m_full:
                        val = m_full.group(1).strip()
                        quote = val
                score += 4.0
                if "合计" in txt or "总金额" in txt or "总价" in txt:
                    score += 2.5 if "合同" in profile.field.name or "总" in profile.field.name else 0.0
                reason = (
                    f"命中「{matched_alias}」关联金额"
                    if not excluded_hit
                    else f"该处涉及「{excluded_hit}」，作为备选供人工区分"
                )
                scored_matches.append((score, ln.page_no, used_lids, val, quote, reason))
            elif profile.category == "entity":
                m = company_re.search(txt)
                if m and score > 0:
                    comp = m.group(1).strip()
                    reason = f"位于「{matched_alias}」标识行"
                    scored_matches.append((score + 5.0, ln.page_no, used_lids, comp, comp, reason))
            else:
                if score >= 5.0:
                    m_kv = kv_re.search(txt)
                    val = m_kv.group(1).strip() if m_kv else txt.strip()
                    reason = f"匹配关键词「{matched_alias}」"
                    scored_matches.append((score + 2.0, ln.page_no, used_lids, val, val[:45], reason))

    # Deduplicate by normalized value and sort highest score first
    scored_matches.sort(key=lambda item: (-item[0], item[1]))
    deduped: list[tuple[float, int, str, str, str, str]] = []
    seen_vals: set[str] = set()
    for item in scored_matches:
        key = re.sub(r"\s+", "", item[3])
        if key in seen_vals:
            continue
        seen_vals.add(key)
        deduped.append(item)

    candidate_pages = sorted({c.page_no for c in chunks})
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    if not deduped:
        return FieldExtractionResult(
            field_id=profile.field.field_id,
            field_name=profile.field.name,
            hint=profile.field.hint,
            color=profile.field.color,
            status="not_found",
            candidate_pages=candidate_pages,
            elapsed_ms=elapsed_ms,
        )

    def _to_ev(item: tuple[float, int, list[str], str, str, str], rank: int) -> EvidenceItem:
        sc, pno, lids, val, quote, reason = item
        res_pno, bboxes = ground_evidence_bboxes(doc, pno, lids, quote, fallback_value=val)
        v_status = "verified" if bboxes else "unverified"
        v_note = "演示模式已定位原文坐标" if bboxes else ""
        norm_val = None
        if profile.category == "amount":
            v_status, v_note = verify_amount_consistency(val, quote)
            num = parse_arabic_amount(val)
            if num is not None:
                norm_val = f"{num:.2f}"
        conf = min(0.96, max(0.55, 0.72 + sc * 0.015 - rank * 0.08))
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
        candidate_pages=candidate_pages,
        elapsed_ms=elapsed_ms,
    )


async def run_extraction_stream(
    doc: CachedDocument,
    fields: list[FieldInput],
    model_cfg: ModelConfig,
    top_k_chunks: int = 5,
    incremental: bool = False,
) -> AsyncGenerator[dict, None]:
    """
    Execute the complete Plan A extraction pipeline with live SSE stage events:
      1) Field semantic expansion
      2) No-vector-DB hybrid retrieval + optional Reranker
      3) On-demand complex scanned table refinement (ONLY for flagged candidate pages)
      4) Grouped parallel LLM disambiguation + deterministic verification + word-level bbox grounding
    """
    t_total = time.perf_counter()

    # Handle incremental mode: reuse already extracted unchanged fields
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
            yield {
                "event": "field_result",
                "data": existing.model_dump(),
            }
        else:
            fields_to_run.append(f)

    if not fields_to_run:
        yield {
            "event": "done",
            "data": {"total_elapsed_ms": int((time.perf_counter() - t_total) * 1000)},
        }
        return

    # Stage 1: Semantic query expansion
    yield {
        "event": "progress",
        "data": {
            "stage": "expanding",
            "percent": 15,
            "message": f"正在解析 {len(fields_to_run)} 个动态字段的语义画像与易混淆排除项...",
        },
    }
    profiles = await expand_fields_with_llm(fields_to_run, model_cfg)

    # Stage 2: Hybrid retrieval + optional in-memory dense embedding & Reranker
    yield {
        "event": "progress",
        "data": {
            "stage": "retrieving",
            "percent": 38,
            "message": f"正在全文档 {doc.stats.total_pages} 页中执行结构+BM25+语义混合预选...",
        },
    }
    candidates_by_field = await retrieve_candidates_for_fields(
        doc, profiles, model_cfg, top_k=top_k_chunks
    )

    # Stage 3: On-demand complex scanned table refiner (ONLY flagged candidate pages!)
    candidate_page_nums = {
        ch.page_no
        for ch_list in candidates_by_field.values()
        for ch in ch_list
    }
    complex_candidate_pages = [
        doc.pages[pno - 1]
        for pno in sorted(candidate_page_nums)
        if 1 <= pno <= len(doc.pages) and doc.pages[pno - 1].is_complex_table
    ]

    refined_pages_md: dict[int, str] = {}
    if complex_candidate_pages:
        yield {
            "event": "progress",
            "data": {
                "stage": "refining_tables",
                "percent": 55,
                "message": f"检测到 {len(complex_candidate_pages)} 页复杂扫描表格（P{', P'.join(str(p.page_no) for p in complex_candidate_pages)}），正在按需局部精析...",
            },
        }
        refine_tasks = [
            refine_complex_scanned_page(doc, page, model_cfg)
            for page in complex_candidate_pages
        ]
        refined_outputs = await asyncio.gather(*refine_tasks, return_exceptions=True)
        for page, md in zip(complex_candidate_pages, refined_outputs):
            if isinstance(md, str) and md:
                refined_pages_md[page.page_no] = md

    # Stage 4: Extraction & disambiguation
    if model_cfg.engine_mode == "local_demo":
        yield {
            "event": "progress",
            "data": {
                "stage": "extracting",
                "percent": 78,
                "message": "正在使用本地快速试跑模式提取要素并定位原文坐标...",
            },
        }
        for prof in profiles:
            res = _local_demo_extract_field(
                doc, prof, candidates_by_field.get(prof.field.field_id, [])
            )
            res.refined_complex_pages = [
                p.page_no for p in complex_candidate_pages if p.page_no in res.candidate_pages
            ]
            doc.extractions[res.field_id] = res
            yield {"event": "field_result", "data": res.model_dump()}
    else:
        # Group fields by semantic category so competing items (like multiple amounts) are disambiguated together
        grouped: dict[str, list[FieldQueryProfile]] = defaultdict(list)
        for prof in profiles:
            grouped[prof.category].append(prof)

        # Keep each group <= 4 fields to preserve crisp attention & short output latency
        batches: list[list[FieldQueryProfile]] = []
        for cat_profiles in grouped.values():
            for i in range(0, len(cat_profiles), 4):
                batches.append(cat_profiles[i : i + 4])

        yield {
            "event": "progress",
            "data": {
                "stage": "extracting",
                "percent": 70,
                "message": f"正在并发调用 {model_cfg.llm_model}（{len(batches)} 组联合消歧抽取）...",
            },
        }

        async def _run_batch(batch: list[FieldQueryProfile]) -> list[FieldExtractionResult]:
            bt0 = time.perf_counter()
            sys_p, usr_p = _build_group_prompt(batch, candidates_by_field, refined_pages_md)
            batch_results: list[FieldExtractionResult] = []
            try:
                parsed = await _call_openai_compat(sys_p, usr_p, model_cfg)
                by_id = {
                    str(item.get("field_id")): item
                    for item in (parsed.get("results") or [])
                    if isinstance(item, dict)
                }
                elapsed = int((time.perf_counter() - bt0) * 1000)

                for prof in batch:
                    cand_pages = sorted({c.page_no for c in candidates_by_field.get(prof.field.field_id, [])})
                    refined_hit = [p.page_no for p in complex_candidate_pages if p.page_no in cand_pages]
                    item = by_id.get(prof.field.field_id)
                    if not item or item.get("status") != "found":
                        batch_results.append(
                            FieldExtractionResult(
                                field_id=prof.field.field_id,
                                field_name=prof.field.name,
                                hint=prof.field.hint,
                                color=prof.field.color,
                                status="not_found",
                                candidate_pages=cand_pages,
                                refined_complex_pages=refined_hit,
                                elapsed_ms=elapsed,
                            )
                        )
                        continue

                    primary = _postprocess_evidence(doc, item.get("primary"), prof.category)
                    alts = [
                        ev
                        for raw_alt in (item.get("alternatives") or [])[:4]
                        if (ev := _postprocess_evidence(doc, raw_alt, prof.category)) is not None
                    ]
                    batch_results.append(
                        FieldExtractionResult(
                            field_id=prof.field.field_id,
                            field_name=prof.field.name,
                            hint=prof.field.hint,
                            color=prof.field.color,
                            status="found" if primary else "not_found",
                            primary=primary,
                            alternatives=alts,
                            candidate_pages=cand_pages,
                            refined_complex_pages=refined_hit,
                            elapsed_ms=elapsed,
                        )
                    )
            except Exception as exc:
                logger.exception("LLM batch extraction failed: %s", exc)
                elapsed = int((time.perf_counter() - bt0) * 1000)
                for prof in batch:
                    cand_pages = sorted({c.page_no for c in candidates_by_field.get(prof.field.field_id, [])})
                    batch_results.append(
                        FieldExtractionResult(
                            field_id=prof.field.field_id,
                            field_name=prof.field.name,
                            hint=prof.field.hint,
                            color=prof.field.color,
                            status="error",
                            candidate_pages=cand_pages,
                            elapsed_ms=elapsed,
                            error_message=f"模型调用失败：{exc}",
                        )
                    )
            return batch_results

        tasks = [asyncio.create_task(_run_batch(b)) for b in batches]
        completed = 0
        for coro in asyncio.as_completed(tasks):
            batch_res = await coro
            completed += 1
            for res in batch_res:
                doc.extractions[res.field_id] = res
                yield {"event": "field_result", "data": res.model_dump()}
            yield {
                "event": "progress",
                "data": {
                    "stage": "extracting",
                    "percent": min(96, 70 + int(26 * completed / max(len(batches), 1))),
                    "message": f"已完成 {completed}/{len(batches)} 组要素消歧与原文坐标锚定...",
                },
            }

    yield {
        "event": "done",
        "data": {
            "total_elapsed_ms": int((time.perf_counter() - t_total) * 1000),
            "refined_complex_pages": [p.page_no for p in complex_candidate_pages],
        },
    }
