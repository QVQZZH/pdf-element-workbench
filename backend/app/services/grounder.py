from __future__ import annotations

import re

import fitz
from rapidfuzz import fuzz

from app.schemas import BBox, ParsedPage, TextLine
from app.services.parser import ensure_page_lines_loaded
from app.services.store import CachedDocument

_NORM_STRIP_RE = re.compile(r"[\s\u3000\xa0\t\r\n|]+")


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Strip whitespace/table-pipes and normalize punctuation while tracking original char indices."""
    norm_chars: list[str] = []
    idx_map: list[int] = []
    trans = {"：": ":", "（": "(", "）": ")", "，": ",", "￥": "¥", "．": ".", "；": ";"}
    for i, ch in enumerate(text):
        if _NORM_STRIP_RE.match(ch):
            continue
        norm_chars.append(trans.get(ch, ch).lower())
        idx_map.append(i)
    return "".join(norm_chars), idx_map


def _merge_collinear_boxes(boxes: list[BBox]) -> list[BBox]:
    """Merge boxes sitting on the same horizontal baseline so justified CJK text isn't split into fragments."""
    if len(boxes) <= 1:
        return boxes

    sorted_b = sorted(boxes, key=lambda b: (round((b[1] + b[3]) / 2.0 / 5.0) * 5.0, b[0]))
    merged: list[BBox] = [sorted_b[0]]

    for cur in sorted_b[1:]:
        prev = merged[-1]
        prev_yc = (prev[1] + prev[3]) / 2.0
        cur_yc = (cur[1] + cur[3]) / 2.0
        # Same visual row and reasonable horizontal proximity (< 36pt gap)
        if abs(cur_yc - prev_yc) <= 6.0 and (cur[0] - prev[2]) <= 36.0:
            merged[-1] = (
                round(min(prev[0], cur[0]), 2),
                round(min(prev[1], cur[1]), 2),
                round(max(prev[2], cur[2]), 2),
                round(max(prev[3], cur[3]), 2),
            )
        else:
            merged.append(cur)
    return merged


def _merge_char_boxes_by_line(char_entries: list[tuple[str, BBox]]) -> list[BBox]:
    by_line: dict[str, list[BBox]] = {}
    order: list[str] = []
    for line_id, box in char_entries:
        if line_id not in by_line:
            by_line[line_id] = []
            order.append(line_id)
        by_line[line_id].append(box)

    rects: list[BBox] = []
    for lid in order:
        boxes = by_line[lid]
        rects.append(
            (
                round(min(b[0] for b in boxes) - 1.5, 2),
                round(min(b[1] for b in boxes) - 1.0, 2),
                round(max(b[2] for b in boxes) + 1.5, 2),
                round(max(b[3] for b in boxes) + 1.0, 2),
            )
        )
    return _merge_collinear_boxes(rects)


def _fuzzy_find_span(haystack: str, needle: str) -> tuple[int, int] | None:
    if not haystack or not needle:
        return None
    pos = haystack.find(needle)
    if pos != -1:
        return pos, pos + len(needle)

    nlen = len(needle)
    if nlen < 2 or len(haystack) < 2:
        return None

    # For very long multi-line quotes (> 60 chars), anchor by matching prefix + suffix!
    if nlen > 55:
        head = needle[:20]
        tail = needle[-16:]
        h_pos = haystack.find(head)
        if h_pos != -1:
            t_pos = haystack.find(tail, h_pos + len(head) // 2)
            if t_pos != -1 and (t_pos + len(tail) - h_pos) <= int(nlen * 1.4):
                return h_pos, t_pos + len(tail)

    best_score = 0.0
    best_span: tuple[int, int] | None = None
    min_w = max(2, int(nlen * 0.82))
    max_w = min(len(haystack), int(nlen * 1.22) + 2)

    # Bound sliding search cost on huge pages
    if (max_w - min_w + 1) * len(haystack) > 45_000:
        step = max(1, (max_w - min_w) // 4)
        widths = list(range(min_w, max_w + 1, step))
    else:
        widths = list(range(min_w, max_w + 1))

    for w in widths:
        for start in range(0, len(haystack) - w + 1):
            sub = haystack[start : start + w]
            score = fuzz.ratio(needle, sub)
            if score > best_score:
                best_score = score
                best_span = (start, start + w)
                if score >= 96.0:
                    return best_span
    return best_span if best_score >= 76.0 else None


def _strip_annotation_suffix(val: str) -> str:
    """Strip LLM-added explanatory brackets like '248,679,250.24元（合同估算价）' when searching raw PDF text."""
    s = re.sub(r"[（(][^）)]*(?:估算价|最高投标限价|最高限价|预算|控制价|招标代理|注[:：])[^）)]*[）)]$", "", val.strip())
    return s.strip()


def ground_evidence_bboxes(
    doc: CachedDocument,
    page_no: int | None,
    line_ids: list[str],
    exact_quote: str,
    fallback_value: str = "",
    ocr_service_url: str = "",
) -> tuple[int | None, list[BBox]]:
    """
    On-demand sub-line / multi-line PDF bounding box grounder:
    - Lazily loads `lines` & `char_boxes` ONLY for `page_no` if not yet loaded.
    - Merges collinear fragments on justified CJK text.
    - Highlights complete multi-line spans (e.g. 4-line addresses or clauses).
    """
    if page_no is None and line_ids:
        m = re.match(r"P(\d+)-L\d+", line_ids[0])
        if m:
            page_no = int(m.group(1))

    if page_no is None or page_no < 1 or page_no > len(doc.pages):
        return page_no, []

    ensure_page_lines_loaded(doc, [page_no], ocr_service_url=ocr_service_url)

    parsed_page: ParsedPage = doc.pages[page_no - 1]
    line_map: dict[str, tuple[int, TextLine]] = {
        ln.line_id: (idx, ln) for idx, ln in enumerate(parsed_page.lines)
    }

    target_lines: list[TextLine] = []
    if line_ids:
        indices: list[int] = [line_map[lid][0] for lid in line_ids if lid in line_map]
        if indices:
            # Include continuous span from min cited line to max cited line + 1 continuation line
            lo = max(0, min(indices))
            hi = min(len(parsed_page.lines) - 1, max(indices) + 1)
            if hi - lo <= 10:
                target_lines = parsed_page.lines[lo : hi + 1]
            else:
                seen: set[str] = set()
                for idx in indices:
                    for k in (idx, min(idx + 1, len(parsed_page.lines) - 1)):
                        ln = parsed_page.lines[k]
                        if ln.line_id not in seen:
                            target_lines.append(ln)
                            seen.add(ln.line_id)

    if not target_lines:
        target_lines = list(parsed_page.lines)

    clean_val = _strip_annotation_suffix(fallback_value)
    # Prefer longer complete quote/value first so multi-line addresses aren't clipped to line 1!
    candidates_raw = [q.strip() for q in (exact_quote, clean_val, fallback_value) if q and q.strip()]
    # If clean_val is substantially longer than exact_quote and appears to be a multi-line span, try clean_val first
    if clean_val and exact_quote and len(clean_val) > len(exact_quote) + 8 and len(line_ids) >= 2:
        quotes_to_try = [clean_val, exact_quote.strip()]
    else:
        quotes_to_try = list(dict.fromkeys(candidates_raw))

    # Strategy 1: Normalized character-box alignment across target_lines (handles multi-line wraps & spaced CJK "招 标 人"!)
    combined_chars: list[str] = []
    combined_entries: list[tuple[str, BBox]] = []
    for ln in target_lines:
        if ln.char_boxes and len(ln.char_boxes) == len(ln.text):
            for ch, cb in zip(ln.text, ln.char_boxes):
                combined_chars.append(ch)
                combined_entries.append((ln.line_id, cb))
        else:
            for ch in ln.text:
                combined_chars.append(ch)
                combined_entries.append((ln.line_id, ln.bbox))

    raw_joined = "".join(combined_chars)
    norm_haystack, idx_map = _normalize_with_map(raw_joined)

    for q in quotes_to_try:
        norm_needle, _ = _normalize_with_map(q)
        span = _fuzzy_find_span(norm_haystack, norm_needle)
        if span:
            s_idx, e_idx = span
            matched_entries = [
                combined_entries[idx_map[k]]
                for k in range(s_idx, min(e_idx, len(idx_map)))
            ]
            if matched_entries:
                return page_no, _merge_char_boxes_by_line(matched_entries)

    # Strategy 2: Clipped PyMuPDF native search_for on digital pages
    if parsed_page.source == "digital" and target_lines and quotes_to_try:
        try:
            pdf = fitz.open(doc.pdf_path)
            try:
                f_page = pdf[page_no - 1]
                clip = fitz.Rect(
                    min(ln.bbox[0] for ln in target_lines) - 8,
                    min(ln.bbox[1] for ln in target_lines) - 6,
                    max(ln.bbox[2] for ln in target_lines) + 8,
                    max(ln.bbox[3] for ln in target_lines) + 6,
                )
                for q in quotes_to_try:
                    hits = f_page.search_for(q, clip=clip)
                    if hits:
                        raw_boxes: list[BBox] = [
                            (round(r.x0 - 1.5, 2), round(r.y0 - 1.0, 2), round(r.x1 + 1.5, 2), round(r.y1 + 1.0, 2))
                            for r in hits[:8]
                        ]
                        return page_no, _merge_collinear_boxes(raw_boxes)
            finally:
                pdf.close()
        except Exception:
            pass

    # Strategy 3: Fallback to cited line_ids bboxes
    if line_ids:
        direct_boxes = [line_map[lid][1].bbox for lid in line_ids if lid in line_map]
        if direct_boxes:
            return page_no, _merge_collinear_boxes(direct_boxes)

    return page_no, []
