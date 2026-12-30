from __future__ import annotations

import re

import fitz
from rapidfuzz import fuzz

from app.schemas import BBox, ParsedPage, TextLine
from app.services.store import CachedDocument

_NORM_STRIP_RE = re.compile(r"[\s\u3000\t\r\n]+")


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Strip whitespace and normalize full-width punctuation while tracking original char indices."""
    norm_chars: list[str] = []
    idx_map: list[int] = []
    trans = {"：": ":", "（": "(", "）": ")", "，": ",", "￥": "¥", "．": "."}
    for i, ch in enumerate(text):
        if _NORM_STRIP_RE.match(ch):
            continue
        norm_chars.append(trans.get(ch, ch).lower())
        idx_map.append(i)
    return "".join(norm_chars), idx_map


def _merge_char_boxes_by_line(
    char_entries: list[tuple[str, BBox]],
) -> list[BBox]:
    """Group matched character boxes by line_id so multi-line quotes produce clean separate rects."""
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
    return rects


def _fuzzy_find_span(haystack: str, needle: str) -> tuple[int, int] | None:
    if not haystack or not needle:
        return None
    pos = haystack.find(needle)
    if pos != -1:
        return pos, pos + len(needle)

    # Partial ratio sliding match for minor OCR noise (e.g. comma vs period, 1 char diff)
    nlen = len(needle)
    if nlen < 2 or len(haystack) < 2:
        return None
    best_score = 0.0
    best_span: tuple[int, int] | None = None
    min_w = max(2, int(nlen * 0.8))
    max_w = min(len(haystack), int(nlen * 1.25) + 2)

    for w in range(min_w, max_w + 1):
        for start in range(0, len(haystack) - w + 1):
            sub = haystack[start : start + w]
            score = fuzz.ratio(needle, sub)
            if score > best_score:
                best_score = score
                best_span = (start, start + w)
                if score >= 96.0:
                    return best_span
    return best_span if best_score >= 76.0 else None


def ground_evidence_bboxes(
    doc: CachedDocument,
    page_no: int | None,
    line_ids: list[str],
    exact_quote: str,
    fallback_value: str = "",
) -> tuple[int | None, list[BBox]]:
    """
    Map LLM-returned (page_no, line_ids, exact_quote) back to precise word/substring PDF bboxes.
    Supports both digital pages (via PyMuPDF search_for + char_boxes) and scanned OCR pages.
    """
    # Infer page_no from line_ids if missing
    if page_no is None and line_ids:
        m = re.match(r"P(\d+)-L\d+", line_ids[0])
        if m:
            page_no = int(m.group(1))

    if page_no is None or page_no < 1 or page_no > len(doc.pages):
        return page_no, []

    parsed_page: ParsedPage = doc.pages[page_no - 1]
    line_map: dict[str, tuple[int, TextLine]] = {
        ln.line_id: (idx, ln) for idx, ln in enumerate(parsed_page.lines)
    }

    target_lines: list[TextLine] = []
    if line_ids:
        seen: set[str] = set()
        for lid in line_ids:
            if lid in line_map:
                idx, ln = line_map[lid]
                if lid not in seen:
                    target_lines.append(ln)
                    seen.add(lid)
                # Include next adjacent line to handle quotes wrapping across line breaks
                if idx + 1 < len(parsed_page.lines):
                    nxt = parsed_page.lines[idx + 1]
                    if nxt.line_id not in seen:
                        target_lines.append(nxt)
                        seen.add(nxt.line_id)

    # If line_ids missed, search across all lines on this page
    if not target_lines:
        target_lines = list(parsed_page.lines)

    quotes_to_try = [q.strip() for q in (exact_quote, fallback_value) if q and q.strip()]

    # Strategy 1: On digital pages, PyMuPDF search_for clipped to the exact target lines is sub-pixel accurate
    if parsed_page.source == "digital" and target_lines and quotes_to_try:
        try:
            pdf = fitz.open(doc.pdf_path)
            try:
                f_page = pdf[page_no - 1]
                clip = fitz.Rect(
                    min(ln.bbox[0] for ln in target_lines) - 6,
                    min(ln.bbox[1] for ln in target_lines) - 4,
                    max(ln.bbox[2] for ln in target_lines) + 6,
                    max(ln.bbox[3] for ln in target_lines) + 4,
                )
                for q in quotes_to_try:
                    hits = f_page.search_for(q, clip=clip)
                    if hits:
                        return page_no, [
                            (round(r.x0 - 1.5, 2), round(r.y0 - 1.0, 2), round(r.x1 + 1.5, 2), round(r.y1 + 1.0, 2))
                            for r in hits[:4]
                        ]
            finally:
                pdf.close()
        except Exception:
            pass

    # Strategy 2: Normalized fuzzy substring alignment over character boxes (works for OCR & cross-line quotes!)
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

    # Strategy 3: Fallback to the exact cited line_ids bboxes (never empty if line_ids valid)
    if line_ids:
        direct_boxes = [line_map[lid][1].bbox for lid in line_ids if lid in line_map]
        if direct_boxes:
            return page_no, direct_boxes

    return page_no, []
