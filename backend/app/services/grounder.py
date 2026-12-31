from __future__ import annotations

import re

import fitz
from rapidfuzz import fuzz

from app.schemas import BBox, ParsedPage, TextLine
from app.services.parser import ensure_page_lines_loaded
from app.services.store import CachedDocument

_NORM_STRIP_RE = re.compile(r"[\s\u3000\xa0\t\r\n|]+")
_PUNCT_TRANS = {"：": ":", "（": "(", "）": ")", "，": ",", "￥": "¥", "．": ".", "；": ";"}


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """
    Strip whitespace/pipes and fold punctuation/case while maintaining exact 1-to-1 index map:
    Formally guarantees len(norm) == len(idx_map) and monotonic 0 <= idx_map[k] < len(text),
    even on expanding Unicode casefolds like 'İ'.lower() -> 'i\\u0307'.
    """
    norm_chars: list[str] = []
    idx_map: list[int] = []
    for i, ch in enumerate(text):
        if _NORM_STRIP_RE.match(ch):
            continue
        folded = _PUNCT_TRANS.get(ch, ch).lower()
        for sub_ch in folded:
            if not _NORM_STRIP_RE.match(sub_ch):
                norm_chars.append(sub_ch)
                idx_map.append(i)
    return "".join(norm_chars), idx_map


def _clamp_box(box: BBox, max_w: float, max_h: float) -> BBox | None:
    x0 = round(max(0.0, min(max_w, box[0])), 2)
    y0 = round(max(0.0, min(max_h, box[1])), 2)
    x1 = round(max(0.0, min(max_w, box[2])), 2)
    y1 = round(max(0.0, min(max_h, box[3])), 2)
    return (x0, y0, x1, y1) if (x1 - x0 >= 0.5 and y1 - y0 >= 0.5) else None


def _merge_collinear_boxes(boxes: list[BBox], max_w: float = 1e5, max_h: float = 1e5) -> list[BBox]:
    valid = [cb for b in boxes if (cb := _clamp_box(b, max_w, max_h)) is not None]
    if len(valid) <= 1:
        return valid
    sorted_b = sorted(valid, key=lambda b: (round((b[1] + b[3]) / 10.0) * 5.0, b[0]))
    merged: list[BBox] = [sorted_b[0]]
    for cur in sorted_b[1:]:
        prev = merged[-1]
        if abs((cur[1] + cur[3]) - (prev[1] + prev[3])) <= 12.0 and (cur[0] - prev[2]) <= 36.0:
            merged[-1] = (min(prev[0], cur[0]), min(prev[1], cur[1]), max(prev[2], cur[2]), max(prev[3], cur[3]))
        else:
            merged.append(cur)
    return merged


def _fuzzy_find_span(haystack: str, needle: str) -> tuple[int, int] | None:
    if not haystack or not needle:
        return None
    pos = haystack.find(needle)
    if pos != -1:
        return pos, pos + len(needle)
    nlen = len(needle)
    if nlen < 2 or len(haystack) < 2:
        return None
    if nlen > 50:
        head, tail = needle[:18], needle[-14:]
        hp = haystack.find(head)
        if hp != -1:
            tp = haystack.find(tail, hp + len(head) // 2)
            if tp != -1 and (tp + len(tail) - hp) <= int(nlen * 1.45):
                return hp, tp + len(tail)

    min_w, max_w = max(2, int(nlen * 0.84)), min(len(haystack), int(nlen * 1.2) + 2)
    step = max(1, (max_w - min_w) // 3) if (max_w - min_w + 1) * len(haystack) > 35_000 else 1
    best_sc, best_sp = 0.0, None
    for w in range(min_w, max_w + 1, step):
        for s in range(0, len(haystack) - w + 1):
            sc = fuzz.ratio(needle, haystack[s : s + w], score_cutoff=max(76.0, best_sc))
            if sc > best_sc:
                best_sc, best_sp = sc, (s, s + w)
                if sc >= 96.0:
                    return best_sp
    return best_sp


def _strip_annotation_suffix(val: str) -> str:
    return re.sub(
        r"[（(][^）)]*(?:估算价|最高投标限价|最高限价|预算|控制价|招标代理|角色|注[:：])[^）)]*[）)]$",
        "",
        val.strip(),
    ).strip()


def ground_evidence_bboxes(
    doc: CachedDocument,
    page_no: int | None,
    line_ids: list[str],
    exact_quote: str,
    fallback_value: str = "",
    ocr_service_url: str = "",
) -> tuple[int | None, list[BBox]]:
    if page_no is None and line_ids:
        m = re.match(r"P(\d+)-L\d+", line_ids[0])
        if m:
            page_no = int(m.group(1))
    if page_no is None or page_no < 1 or page_no > len(doc.pages):
        return page_no, []

    ensure_page_lines_loaded(doc, [page_no], ocr_service_url=ocr_service_url)
    p: ParsedPage = doc.pages[page_no - 1]
    pw, ph = p.width, p.height
    lmap: dict[str, tuple[int, TextLine]] = {ln.line_id: (i, ln) for i, ln in enumerate(p.lines)}

    target_lines: list[TextLine] = []
    if line_ids:
        idxs = [lmap[lid][0] for lid in line_ids if lid in lmap]
        if idxs:
            lo, hi = max(0, min(idxs)), min(len(p.lines) - 1, max(idxs) + 1)
            target_lines = p.lines[lo : hi + 1] if (hi - lo <= 10) else [p.lines[i] for i in sorted(set(idxs))]
    if not target_lines:
        target_lines = list(p.lines)

    clean_val = _strip_annotation_suffix(fallback_value)
    raw_cands = [q.strip() for q in (exact_quote, clean_val, fallback_value) if q and q.strip()]
    quotes = [clean_val, exact_quote.strip()] if (clean_val and exact_quote and len(clean_val) > len(exact_quote) + 8 and len(line_ids) >= 2) else list(dict.fromkeys(raw_cands))

    # Strategy 1 (Zero Disk I/O, ~0.04ms): Normalized multi-line char-box alignment in RAM
    chars: list[str] = []
    entries: list[tuple[str, BBox]] = []
    for ln in target_lines:
        cbs = ln.char_boxes if (ln.char_boxes and len(ln.char_boxes) == len(ln.text)) else [ln.bbox] * len(ln.text)
        for ch, cb in zip(ln.text, cbs):
            chars.append(ch)
            entries.append((ln.line_id, cb))

    norm_hay, idx_map = _normalize_with_map("".join(chars))
    for q in quotes:
        norm_ndl, _ = _normalize_with_map(q)
        span = _fuzzy_find_span(norm_hay, norm_ndl)
        if span:
            by_line: dict[str, list[BBox]] = {}
            for k in range(span[0], min(span[1], len(idx_map))):
                lid, cb = entries[idx_map[k]]
                by_line.setdefault(lid, []).append(cb)
            if by_line:
                rects = [
                    (min(b[0] for b in bs) - 1.5, min(b[1] for b in bs) - 1.0, max(b[2] for b in bs) + 1.5, max(b[3] for b in bs) + 1.0)
                    for bs in by_line.values()
                ]
                return page_no, _merge_collinear_boxes(rects, pw, ph)

    # Strategy 2 (Fallback): Clipped PyMuPDF native search_for on digital pages
    if p.source == "digital" and target_lines and quotes:
        try:
            pdf = fitz.open(doc.pdf_path)
            try:
                fp = pdf[page_no - 1]
                clip = fitz.Rect(
                    max(0.0, min(l.bbox[0] for l in target_lines) - 8),
                    max(0.0, min(l.bbox[1] for l in target_lines) - 6),
                    min(pw, max(l.bbox[2] for l in target_lines) + 8),
                    min(ph, max(l.bbox[3] for l in target_lines) + 6),
                )
                for q in quotes:
                    if len(q) <= 64 and (hits := fp.search_for(q, clip=clip)):
                        return page_no, _merge_collinear_boxes([(r.x0 - 1.5, r.y0 - 1.0, r.x1 + 1.5, r.y1 + 1.0) for r in hits[:8]], pw, ph)
            finally:
                pdf.close()
        except Exception:
            pass

    if line_ids:
        direct = [lmap[lid][1].bbox for lid in line_ids if lid in lmap]
        if direct:
            return page_no, _merge_collinear_boxes(direct, pw, ph)
    return page_no, []
