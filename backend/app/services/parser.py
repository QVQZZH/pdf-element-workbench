from __future__ import annotations

import base64
import io
import logging
import re
import time
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import httpx
import numpy as np
from PIL import Image

from app.schemas import BBox, DocumentStats, ModelConfig, ParsedPage, TextLine, TocEntry
from app.services.store import CachedDocument, DocumentProfile, TextChunk

logger = logging.getLogger(__name__)

_LOCAL_OCR_ENGINE: Any = None

TOC_LINE_RE = re.compile(
    r"^\s*((?:第[一二三四五六七八九十百千\d]+[卷章节条款部分篇]|附件[一二三四五六七八九十\d]*|[一二三四五六七八九十]+、|[\d]+(?:\.[\d]+)*)\s*[^\n\.·…]{2,45}?)\s*[\.·…\-_\s]{2,}(\d{1,4})\s*$"
)
SECTION_HEADING_RE = re.compile(
    r"^\s*(?:第[一二三四五六七八九十百千\d]+[卷章节条款部分篇]|附件[一二三四五六七八九十\d]+[：:\s]|投标人须知前附表|专用合同条款|通用合同条款|合同协议书|招标公告|采购公告|中标通知书|[一二三四五六七八九十]+、[^\n]{2,26}|[\d]+\.[\d]+(?:\.[\d]+)?\s*[\u4e00-\u9fa5]{2,24})[^\n]{0,30}$"
)

# Collapse artificial spaces/newlines inserted inside CJK words like "招\n标\n人：" or "电  话："
CJK_SPACE_COLLAPSE_RE = re.compile(r"(?<=[\u4e00-\u9fa5])\s+(?=[\u4e00-\u9fa5：:])")

# Signals of unfilled blank contract/bid form templates ("人民币（大写）元(¥)", "____", bare "年 月 日")
BLANK_TEMPLATE_PATTERNS = [
    re.compile(r"人民币\s*[（(]大写[）)]\s*[元圆]\s*[（(]?[¥￥]\s*[）)]?"),
    re.compile(r"_{3,}"),
    re.compile(r"[（(]\s*(?:盖单位公章|盖单位章|签字|签字或盖章|发包人名称|承包人名称|投标人名称|某成员单位名称|联合体名称)\s*[）)]"),
    re.compile(r"(?:^|\s)年\s*月\s*日(?:\s|$)"),
    re.compile(r"(?:格\s*式|格\s*怯|投标文件格式)"),
]

# Signals of generic unpopulated boilerplate definitions
GENERIC_BOILERPLATE_PATTERNS = [
    re.compile(r"通用合同条款"),
    re.compile(r"词语定义与解释"),
    re.compile(r"由合同当事人在专用合同条款中约定"),
]

# Signals of concrete instantiated values (real numbers, dates, phone numbers, filled checkboxes)
CONCRETE_DATA_RE = re.compile(
    r"(?:\d{2,}(?:,\d{3})*(?:\.\d+)?\s*(?:万元|亿元|元|日历天|天|个月|年|%)|20\d{2}\s*年\s*\d{1,2}\s*月|☑|0\d{2,3}-\d{7,8}|1[3-9]\d{9}|[零〇壹贰叁肆伍陆柒捌玖拾佰仟]{2,}[万亿]?元)"
)


def compact_cjk_text(text: str) -> str:
    """Normalize compatibility ideographs and collapse artificial intra-CJK whitespace."""
    norm = unicodedata.normalize("NFC", text).replace("\xa0", " ").replace("\u3000", " ")
    # Collapse single-char vertical stacks like "招\n标\n人：" -> "招标人："
    prev = None
    cur = norm
    for _ in range(3):
        if cur == prev:
            break
        prev = cur
        cur = CJK_SPACE_COLLAPSE_RE.sub("", cur)
    return cur


def _get_local_ocr() -> Any:
    global _LOCAL_OCR_ENGINE
    if _LOCAL_OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _LOCAL_OCR_ENGINE = RapidOCR()
            logger.info("Initialized local RapidOCR (ONNXRuntime) engine.")
        except Exception as exc:
            logger.warning("RapidOCR unavailable: %s", exc)
            _LOCAL_OCR_ENGINE = False
    return _LOCAL_OCR_ENGINE if _LOCAL_OCR_ENGINE is not False else None


def _is_garbled(text: str) -> bool:
    if not text:
        return False
    total = len(text)
    garbled = sum(1 for ch in text if ch == "\ufffd" or (0xE000 <= ord(ch) <= 0xF8FF))
    return (garbled / max(total, 1)) > 0.20


def _page_large_image_ratio(page: fitz.Page) -> float:
    page_area = max(page.rect.width * page.rect.height, 1.0)
    covered = 0.0
    try:
        for info in page.get_image_info(xrefs=False):
            bbox = info.get("bbox")
            if not bbox:
                continue
            rect = fitz.Rect(bbox) & page.rect
            if rect.is_empty:
                continue
            # Ignore tiny decorative logos/icons (< 3% of page area)
            area = rect.width * rect.height
            if area / page_area < 0.03:
                continue
            covered += area
    except Exception:
        return 0.0
    return min(covered / page_area, 1.0)


def _normalize_pdf_char(ch: str) -> str:
    if ch in ("\xa0", "\u3000"):
        return " "
    if ch in ("\u2010", "\u2011", "\u2012", "\u2013"):
        return "-"
    norm = unicodedata.normalize("NFC", ch)
    return norm if len(norm) == 1 else ch


def _extract_digital_lines(page: fitz.Page, page_no: int) -> list[TextLine]:
    """
    On-demand fine-grained line & character bbox extractor (ONLY called for shortlisted candidate pages!).
    Merges horizontally adjacent spans/blocks on the same visual row so multi-column tables
    (e.g. `1.1.2 | 招标人 | 名称：纳雍县农业农村局`) read naturally left-to-right on a single line.
    """
    raw = page.get_text("rawdict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
    fragments: list[tuple[float, float, str, BBox, list[BBox]]] = []

    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            chars: list[str] = []
            char_boxes: list[BBox] = []
            for span in line.get("spans", []):
                for ch_obj in span.get("chars", []):
                    c = ch_obj.get("c", "")
                    cb = ch_obj.get("bbox")
                    if not c or not cb:
                        continue
                    chars.append(_normalize_pdf_char(c))
                    char_boxes.append((float(cb[0]), float(cb[1]), float(cb[2]), float(cb[3])))
            raw_joined = "".join(chars)
            text = raw_joined.strip()
            if not text:
                continue
            left_trim = len(raw_joined) - len(raw_joined.lstrip())
            right_trim = len(raw_joined.rstrip())
            trimmed_boxes = char_boxes[left_trim:right_trim]
            if not trimmed_boxes:
                continue
            line_bbox: BBox = (
                min(b[0] for b in trimmed_boxes),
                min(b[1] for b in trimmed_boxes),
                max(b[2] for b in trimmed_boxes),
                max(b[3] for b in trimmed_boxes),
            )
            yc = (line_bbox[1] + line_bbox[3]) / 2.0
            fragments.append((yc, line_bbox[0], text, line_bbox, trimmed_boxes))

    if not fragments:
        return []

    # Group fragments on the same visual horizontal row (within 5pt vertical center tolerance)
    fragments.sort(key=lambda item: (item[0], item[1]))
    rows: list[list[tuple[float, float, str, BBox, list[BBox]]]] = []
    for frag in fragments:
        placed = False
        for row in rows:
            avg_yc = sum(f[0] for f in row) / len(row)
            if abs(frag[0] - avg_yc) <= 5.0:
                row.append(frag)
                placed = True
                break
        if not placed:
            rows.append([frag])

    lines: list[TextLine] = []
    for idx, row in enumerate(rows, start=1):
        row.sort(key=lambda f: f[1])
        if len(row) == 1:
            _, _, text, bbox, cboxes = row[0]
        else:
            # Join cells on the same visual table row with a space separator + synthetic space box
            merged_chars: list[str] = []
            merged_boxes: list[BBox] = []
            for r_i, (_, _, t_part, b_part, cb_part) in enumerate(row):
                if r_i > 0:
                    prev_b = row[r_i - 1][3]
                    gap = b_part[0] - prev_b[2]
                    sep = " | " if gap > 22.0 else (" " if gap > 5.0 else "")
                    for s_ch in sep:
                        merged_chars.append(s_ch)
                        merged_boxes.append((prev_b[2], min(prev_b[1], b_part[1]), b_part[0], max(prev_b[3], b_part[3])))
                merged_chars.append(t_part)
                merged_boxes.extend(cb_part)
            text = "".join(merged_chars)
            bbox = (
                min(f[3][0] for f in row),
                min(f[3][1] for f in row),
                max(f[3][2] for f in row),
                max(f[3][3] for f in row),
            )
            cboxes = merged_boxes

        lines.append(
            TextLine(
                line_id=f"P{page_no:02d}-L{idx:02d}",
                page_no=page_no,
                text=text,
                bbox=bbox,
                char_boxes=cboxes,
                confidence=1.0,
            )
        )
    return lines


def _estimate_char_boxes(text: str, line_bbox: BBox) -> list[BBox]:
    if not text:
        return []
    x0, y0, x1, y1 = line_bbox
    weights = [1.0 if ord(ch) > 127 else 0.55 for ch in text]
    total_w = sum(weights) or 1.0
    span_w = max(x1 - x0, 1.0)
    boxes: list[BBox] = []
    cursor = x0
    for w in weights:
        cw = span_w * (w / total_w)
        boxes.append((round(cursor, 2), round(y0, 2), round(cursor + cw, 2), round(y1, 2)))
        cursor += cw
    return boxes


def _ocr_single_page_local(img_bytes: bytes, page_no: int, dpi: int) -> tuple[list[TextLine], float]:
    ocr = _get_local_ocr()
    if ocr is None:
        return [], 0.0

    scale = 72.0 / float(dpi)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img_np = np.array(pil_img)

    try:
        result, _ = ocr(img_np)
    except Exception as exc:
        logger.warning("Local RapidOCR failed on page %d: %s", page_no, exc)
        return [], 0.0

    if not result:
        return [], 1.0

    raw_items: list[tuple[float, float, str, BBox, float]] = []
    for item in result:
        if len(item) < 3:
            continue
        poly, text, score = item[0], str(item[1]).strip(), float(item[2])
        if not text:
            continue
        xs = [float(pt[0]) * scale for pt in poly]
        ys = [float(pt[1]) * scale for pt in poly]
        bbox: BBox = (round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2))
        raw_items.append((round(bbox[1] / 6.0) * 6.0, bbox[0], text, bbox, score))

    raw_items.sort(key=lambda r: (r[0], r[1]))
    lines: list[TextLine] = []
    scores: list[float] = []
    for idx, (_, _, text, bbox, score) in enumerate(raw_items, start=1):
        scores.append(score)
        lines.append(
            TextLine(
                line_id=f"P{page_no:02d}-L{idx:02d}",
                page_no=page_no,
                text=text,
                bbox=bbox,
                char_boxes=_estimate_char_boxes(text, bbox),
                confidence=round(score, 4),
            )
        )
    avg_conf = sum(scores) / len(scores) if scores else 1.0
    return lines, round(avg_conf, 4)


def _ocr_single_page_remote(
    img_bytes: bytes,
    page_no: int,
    dpi: int,
    ocr_service_url: str,
) -> tuple[list[TextLine], float]:
    scale = 72.0 / float(dpi)
    endpoint = ocr_service_url.rstrip("/")
    if not endpoint.endswith("/ocr"):
        endpoint = f"{endpoint}/ocr"

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                endpoint,
                files={"file": (f"page_{page_no}.png", img_bytes, "image/png")},
            )
            resp.raise_for_status()
            payload = resp.json()
    except Exception as exc:
        logger.warning("Remote OCR failed on page %d (%s), falling back to local RapidOCR.", page_no, exc)
        return _ocr_single_page_local(img_bytes, page_no, dpi)

    raw_lines = payload.get("lines", [])
    raw_items: list[tuple[float, float, str, BBox, float]] = []
    for entry in raw_lines:
        text = str(entry.get("text", "")).strip()
        if not text:
            continue
        score = float(entry.get("score", 0.95))
        if "poly" in entry and entry["poly"]:
            xs = [float(pt[0]) * scale for pt in entry["poly"]]
            ys = [float(pt[1]) * scale for pt in entry["poly"]]
            bbox: BBox = (round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2))
        elif "bbox" in entry and len(entry["bbox"]) == 4:
            b = entry["bbox"]
            bbox = (round(b[0] * scale, 2), round(b[1] * scale, 2), round(b[2] * scale, 2), round(b[3] * scale, 2))
        else:
            continue
        raw_items.append((round(bbox[1] / 6.0) * 6.0, bbox[0], text, bbox, score))

    raw_items.sort(key=lambda r: (r[0], r[1]))
    lines: list[TextLine] = []
    scores: list[float] = []
    for idx, (_, _, text, bbox, score) in enumerate(raw_items, start=1):
        scores.append(score)
        lines.append(
            TextLine(
                line_id=f"P{page_no:02d}-L{idx:02d}",
                page_no=page_no,
                text=text,
                bbox=bbox,
                char_boxes=_estimate_char_boxes(text, bbox),
                confidence=round(score, 4),
            )
        )
    avg_conf = sum(scores) / len(scores) if scores else 1.0
    return lines, round(avg_conf, 4)


def _detect_complex_table_page(lines: list[TextLine], avg_conf: float) -> bool:
    if not lines:
        return False
    if avg_conf < 0.85:
        return True
    rows: list[list[TextLine]] = []
    for ln in sorted(lines, key=lambda l: (l.bbox[1] + l.bbox[3]) / 2.0):
        yc = (ln.bbox[1] + ln.bbox[3]) / 2.0
        placed = False
        for row in rows:
            ryc = (row[0].bbox[1] + row[0].bbox[3]) / 2.0
            if abs(yc - ryc) <= 8.0:
                row.append(ln)
                placed = True
                break
        if not placed:
            rows.append([ln])
    multi_col_rows = sum(1 for row in rows if len(row) >= 3)
    return multi_col_rows >= 4


def reconstruct_spatial_table(page: ParsedPage) -> str:
    if not page.lines:
        return ""
    rows: list[list[TextLine]] = []
    for ln in sorted(page.lines, key=lambda l: (l.bbox[1] + l.bbox[3]) / 2.0):
        yc = (ln.bbox[1] + ln.bbox[3]) / 2.0
        placed = False
        for row in rows:
            ryc = (row[0].bbox[1] + row[0].bbox[3]) / 2.0
            if abs(yc - ryc) <= 7.5:
                row.append(ln)
                placed = True
                break
        if not placed:
            rows.append([ln])

    out_lines: list[str] = []
    for row in rows:
        row.sort(key=lambda l: l.bbox[0])
        if len(row) >= 2:
            cells = " | ".join(f"[{ln.line_id}] {ln.text}" for ln in row)
            out_lines.append(f"| {cells} |")
        else:
            ln = row[0]
            out_lines.append(f"[{ln.line_id}] {ln.text}")
    return "\n".join(out_lines)


def _score_page_semantics(compact: str, page_no: int, total_pages: int) -> tuple[bool, bool, float]:
    """
    Zero-shot structural page analyzer:
    Returns (is_blank_template, is_summary_page, data_density).
    """
    if not compact.strip():
        return False, False, 0.0

    blank_hits = sum(len(pat.findall(compact)) for pat in BLANK_TEMPLATE_PATTERNS)
    generic_hits = sum(len(pat.findall(compact)) for pat in GENERIC_BOILERPLATE_PATTERNS)
    concrete_hits = len(CONCRETE_DATA_RE.findall(compact))
    colon_hits = compact.count("：") + compact.count(":")

    # A page is an unfilled blank template if it has strong blank form markers and almost no concrete filled values
    is_blank = (blank_hits >= 2 and concrete_hits <= 2) or (
        "投标文件格式" in compact and concrete_hits <= 3
    )
    if generic_hits >= 1 and concrete_hits == 0:
        is_blank = True

    # A page is a high-value summary page (cover, announcement, key-terms front table, agreement header, signature page)
    early_cutoff = max(6, min(22, int(total_pages * 0.15)))
    is_summary = False
    if not is_blank:
        if page_no <= 3 or page_no >= max(1, total_pages - 1):
            is_summary = True
        elif page_no <= early_cutoff and (colon_hits >= 5 or concrete_hits >= 3 or "前附表" in compact or "公告" in compact or "协议书" in compact):
            is_summary = True

    density = round(min(6.0, concrete_hits * 0.8 + min(colon_hits, 8) * 0.25 - blank_hits * 1.5 - generic_hits * 1.2), 2)
    return is_blank, is_summary, density


def register_uploaded_pdf_lazy(
    doc_id: str,
    filename: str,
    pdf_path: Path,
) -> CachedDocument:
    """
    Phase 0 (Instant Upload, < 20ms, ZERO parsing/OCR compute wasted!):
    Reads ONLY page count, page dimensions, and embedded PDF bookmarks.
    Does NOT run text extraction, char-box parsing, or OCR during upload.
    """
    t0 = time.perf_counter()
    pdf = fitz.open(pdf_path)
    total_pages = len(pdf)
    pages: list[ParsedPage] = []
    for idx in range(total_pages):
        r = pdf[idx].rect
        pages.append(
            ParsedPage(
                page_no=idx + 1,
                width=float(r.width),
                height=float(r.height),
                source="unparsed",
            )
        )

    toc: list[TocEntry] = []
    try:
        for level, title, pno in pdf.get_toc():
            if title and 1 <= pno <= total_pages:
                toc.append(TocEntry(title=title.strip(), page_no=pno, level=level))
    except Exception:
        pass
    pdf.close()

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    stats = DocumentStats(
        total_pages=total_pages,
        parse_mode="lazy_unparsed",
        upload_elapsed_ms=elapsed_ms,
    )
    return CachedDocument(
        doc_id=doc_id,
        filename=filename,
        pdf_path=pdf_path,
        stats=stats,
        toc=toc,
        pages=pages,
        is_indexed=False,
    )


def ensure_page_lines_loaded(
    doc: CachedDocument,
    page_numbers: list[int],
    ocr_service_url: str = "",
    ocr_dpi: int = 170,
) -> None:
    """
    Tier 2 On-Demand Fine-Grained Line & Char-Box Loader:
    Extracts exact line_ids (`[Pxx-Lyy]`) and character bounding boxes ONLY for the requested
    candidate pages (typically 6~18 pages out of 250!), avoiding 93%+ of `rawdict` & OCR work!
    """
    to_extract_digital: list[int] = []
    to_extract_ocr: list[int] = []

    for pno in sorted(set(page_numbers)):
        if pno < 1 or pno > len(doc.pages):
            continue
        p = doc.pages[pno - 1]
        if p.lines_loaded:
            continue
        if p.needs_ocr:
            to_extract_ocr.append(pno)
        else:
            to_extract_digital.append(pno)

    if not to_extract_digital and not to_extract_ocr:
        return

    pdf = fitz.open(doc.pdf_path)
    try:
        for pno in to_extract_digital:
            p = doc.pages[pno - 1]
            p.lines = _extract_digital_lines(pdf[pno - 1], pno)
            p.source = "digital"
            p.lines_loaded = True
            if not p.raw_text:
                p.raw_text = "\n".join(ln.text for ln in p.lines)
                p.compact_text = compact_cjk_text(p.raw_text)

        if to_extract_ocr:
            ocr_jobs: list[tuple[int, bytes]] = []
            for pno in to_extract_ocr:
                pix = pdf[pno - 1].get_pixmap(dpi=ocr_dpi)
                ocr_jobs.append((pno, pix.tobytes("png")))

            def _run_ocr(job: tuple[int, bytes]) -> tuple[int, list[TextLine], float]:
                pno_j, img_b = job
                if ocr_service_url.strip():
                    lns, conf = _ocr_single_page_remote(img_b, pno_j, ocr_dpi, ocr_service_url)
                else:
                    lns, conf = _ocr_single_page_local(img_b, pno_j, ocr_dpi)
                return pno_j, lns, conf

            with ThreadPoolExecutor(max_workers=min(4, len(ocr_jobs))) as pool:
                for pno_done, lines_done, avg_conf in pool.map(_run_ocr, ocr_jobs):
                    p = doc.pages[pno_done - 1]
                    p.lines = lines_done
                    p.avg_confidence = avg_conf
                    p.source = "ocr"
                    p.is_complex_table = _detect_complex_table_page(lines_done, avg_conf)
                    p.lines_loaded = True
                    p.raw_text = "\n".join(ln.text for ln in lines_done)
                    p.compact_text = compact_cjk_text(p.raw_text)
                    is_blk, is_sum, dens = _score_page_semantics(p.compact_text, pno_done, doc.stats.total_pages)
                    p.is_blank_template = is_blk
                    p.is_summary_page = is_sum
                    p.data_density = dens

            doc.stats.ocr_processed_pages = sum(1 for p in doc.pages if p.source == "ocr" and p.lines_loaded)
            doc.stats.complex_table_pages = sum(1 for p in doc.pages if p.is_complex_table)
    finally:
        pdf.close()


def format_annotated_page_window(doc: CachedDocument, page_no: int, line_ids: list[str] | None = None) -> str:
    """Render a candidate page (or subset of lines) with [Pxx-Lyy] anchors for LLM grounding."""
    p = doc.pages[page_no - 1]
    if p.is_complex_table and p.lines:
        return reconstruct_spatial_table(p)
    target_lines = p.lines
    if line_ids:
        wanted = set(line_ids)
        filtered = [ln for ln in p.lines if ln.line_id in wanted]
        if filtered:
            target_lines = filtered
    return "\n".join(f"[{ln.line_id}] {ln.text}" for ln in target_lines)


def _extract_printed_toc_and_sections(pages: list[ParsedPage]) -> tuple[list[TocEntry], list[str]]:
    toc_entries: list[TocEntry] = []
    section_outline: list[str] = []
    total_pages = len(pages)

    # 1. Check first 6 pages for printed Table of Contents lines ("第一章 招标公告 ..... 5")
    for p in pages[: min(6, total_pages)]:
        for raw_ln in p.compact_text.splitlines():
            ln_s = raw_ln.strip()
            if not ln_s:
                continue
            m = TOC_LINE_RE.match(ln_s)
            if m:
                title = m.group(1).strip()
                target_p = int(m.group(2))
                # Note: printed TOC page numbers sometimes have cover offset (e.g. printed page 5 is PDF page 5 or 6)
                if 1 <= target_p <= total_pages:
                    toc_entries.append(TocEntry(title=title, page_no=target_p, level=1))

    # 2. Scan actual headings across all pages to build an accurate physical-page Section Map!
    seen_headings: set[str] = set()
    for p in pages:
        for raw_ln in p.compact_text.splitlines()[:12]:
            ln_s = raw_ln.strip()
            if 3 <= len(ln_s) <= 46 and SECTION_HEADING_RE.match(ln_s):
                # Deduplicate repeated running headers
                norm_h = re.sub(r"\s+", "", ln_s)
                if norm_h not in seen_headings:
                    seen_headings.add(norm_h)
                    section_outline.append(f"P{p.page_no}: {ln_s}")
                    if len(section_outline) >= 60:
                        break
        if len(section_outline) >= 60:
            break

    return toc_entries, section_outline


def _build_coarse_chunks(pages: list[ParsedPage], max_chars: int = 750) -> list[TextChunk]:
    """
    Build coarse retrieval chunks from fast page text WITH cross-page boundary stitching
    so multi-row tables (like 投标人须知前附表) split across page breaks are never orphaned!
    """
    chunks: list[TextChunk] = []
    current_section = ""

    for idx, page in enumerate(pages):
        txt = page.raw_text.strip()
        if not txt:
            continue
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if not lines:
            continue

        # Update active section heading
        for ln in lines[:8]:
            c_ln = compact_cjk_text(ln)
            if 3 <= len(c_ln) <= 46 and SECTION_HEADING_RE.match(c_ln):
                current_section = c_ln

        # Split long dense pages into ~750-char overlapping paragraphs; keep normal pages whole
        if len(txt) <= max_chars:
            seg_texts = [txt]
        else:
            seg_texts = []
            buf: list[str] = []
            buf_len = 0
            for ln in lines:
                if buf_len + len(ln) > max_chars and buf:
                    seg_texts.append("\n".join(buf))
                    # Overlap last 3 lines to preserve table row key-value context
                    buf = buf[-3:]
                    buf_len = sum(len(x) for x in buf)
                buf.append(ln)
                buf_len += len(ln)
            if buf:
                seg_texts.append("\n".join(buf))

        for s_i, seg in enumerate(seg_texts, start=1):
            c_seg = compact_cjk_text(seg)
            is_blk, is_sum, dens = _score_page_semantics(c_seg, page.page_no, len(pages))
            chunks.append(
                TextChunk(
                    chunk_id=f"P{page.page_no:03d}-C{s_i:02d}",
                    page_no=page.page_no,
                    secondary_page_no=None,
                    text=seg,
                    compact_text=c_seg,
                    section_title=current_section,
                    is_blank_template=is_blk or page.is_blank_template,
                    is_summary_zone=is_sum or page.is_summary_page,
                    data_density=dens,
                )
            )

        # Cross-page boundary stitch chunk (tail 5 lines of Page N + head 7 lines of Page N+1)
        if idx + 1 < len(pages) and pages[idx + 1].raw_text.strip():
            nxt_page = pages[idx + 1]
            if not page.is_blank_template and not nxt_page.is_blank_template:
                nxt_lines = [ln.strip() for ln in nxt_page.raw_text.splitlines() if ln.strip()]
                if lines and nxt_lines:
                    bridge_txt = "\n".join(lines[-5:] + nxt_lines[:7])
                    c_bridge = compact_cjk_text(bridge_txt)
                    _, is_sum_b, dens_b = _score_page_semantics(c_bridge, page.page_no, len(pages))
                    chunks.append(
                        TextChunk(
                            chunk_id=f"P{page.page_no:03d}-BRIDGE-{nxt_page.page_no:03d}",
                            page_no=page.page_no,
                            secondary_page_no=nxt_page.page_no,
                            text=bridge_txt,
                            compact_text=c_bridge,
                            section_title=current_section,
                            is_blank_template=False,
                            is_summary_zone=is_sum_b or page.is_summary_page or nxt_page.is_summary_page,
                            data_density=dens_b,
                        )
                    )
    return chunks


def ensure_document_indexed(
    doc: CachedDocument,
    ocr_service_url: str = "",
    progress_cb: Callable[[str], None] | None = None,
) -> CachedDocument:
    """
    Tier 1 Coarse Document Indexing (Runs ONCE on first Extract or Field Discovery, NEVER on upload!):
    - Digital pages: ultra-fast C++ `page.get_text("text")` (< 40ms for 250 pages! No `rawdict` overhead).
    - Scanned pages: accurately distinguishes real raster-image scanned pages from sparse digital divider pages.
      - In hybrid PDFs (mostly digital), OCRs only high-priority scanned pages (head/tail/attachments <= 12 pages) upfront and defers others on demand.
      - In pure/mostly scanned PDFs, runs batched OCR across scanned pages so full-document search works reliably.
    """
    if doc.is_indexed:
        return doc

    t0 = time.perf_counter()
    pdf = fitz.open(doc.pdf_path)
    total_pages = len(pdf)
    digital_count = 0
    ocr_needed_pages: list[int] = []

    try:
        for idx in range(total_pages):
            page = pdf[idx]
            pno = idx + 1
            p_model = doc.pages[idx]
            raw_txt = unicodedata.normalize("NFC", page.get_text("text")).strip()
            img_ratio = _page_large_image_ratio(page)

            # Accurate scanned-page check: MUST actually have a substantial raster image or garbled font encoding!
            # Sparse digital divider pages ("第一卷", "第四章 合同条款及格式") have img_ratio == 0 and are NOT scanned!
            needs_ocr = (
                _is_garbled(raw_txt)
                or (len(raw_txt) < 25 and img_ratio >= 0.18)
                or (img_ratio >= 0.55 and len(raw_txt) < 110)
            )

            if not needs_ocr:
                p_model.source = "digital"
                p_model.needs_ocr = False
                p_model.raw_text = raw_txt
                p_model.compact_text = compact_cjk_text(raw_txt)
                is_blk, is_sum, dens = _score_page_semantics(p_model.compact_text, pno, total_pages)
                p_model.is_blank_template = is_blk
                p_model.is_summary_page = is_sum
                p_model.data_density = dens
                digital_count += 1
            else:
                p_model.source = "ocr"
                p_model.needs_ocr = True
                ocr_needed_pages.append(pno)
    finally:
        pdf.close()

    # Zero-waste OCR policy:
    # - Predominantly digital/hybrid PDFs (digital_count >= 40% of pages): do NOT run upfront OCR during indexing!
    #   Scanned attachment pages are OCR'd strictly on demand when selected by TOC/candidate retrieval.
    # - Predominantly scanned PDFs (digital_count < 40% of pages): batch OCR scanned pages now so full-text retrieval works.
    if ocr_needed_pages and digital_count < total_pages * 0.4:
        pages_to_ocr_now = ocr_needed_pages if len(ocr_needed_pages) <= 40 else sorted(
            {p for p in ocr_needed_pages if p <= 20 or p >= max(1, total_pages - 5)}
        )
        if pages_to_ocr_now:
            if progress_cb:
                progress_cb(f"检测到扫描版文档（{len(ocr_needed_pages)} 页扫描图像），正在按需并发识别 {len(pages_to_ocr_now)} 页...")
            ensure_page_lines_loaded(doc, pages_to_ocr_now, ocr_service_url=ocr_service_url)

    printed_toc, section_outline = _extract_printed_toc_and_sections(doc.pages)
    if not doc.toc and printed_toc:
        doc.toc = printed_toc

    # Build DocumentProfile (Zero-Shot Global Document Skeleton)
    opening_snippets: list[str] = []
    for p in doc.pages[: min(8, total_pages)]:
        if p.compact_text and len(opening_snippets) < 4:
            opening_snippets.append(f"[第{p.page_no}页]\n{p.compact_text[:550]}")

    golden_pages = [p.page_no for p in doc.pages if p.is_summary_page and not p.is_blank_template][:14]
    template_pages = {p.page_no for p in doc.pages if p.is_blank_template}

    doc.profile = DocumentProfile(
        opening_preview="\n\n".join(opening_snippets),
        section_outline=section_outline,
        golden_pages=golden_pages,
        template_pages=template_pages,
    )

    doc.chunks = _build_coarse_chunks(doc.pages)
    doc.is_indexed = True

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    doc.stats.parse_mode = "indexed"
    doc.stats.digital_pages = digital_count
    doc.stats.ocr_pages = len(ocr_needed_pages)
    doc.stats.ocr_processed_pages = sum(1 for p in doc.pages if p.source == "ocr" and p.lines_loaded)
    doc.stats.complex_table_pages = sum(1 for p in doc.pages if p.is_complex_table)
    doc.stats.parse_elapsed_ms = elapsed_ms
    return doc


# Backwards-compatible helper for direct full parse in unit tests
def parse_pdf_document(
    doc_id: str,
    filename: str,
    pdf_path: Path,
    ocr_service_url: str = "",
    ocr_dpi: int = 170,
) -> CachedDocument:
    doc = register_uploaded_pdf_lazy(doc_id, filename, pdf_path)
    ensure_document_indexed(doc, ocr_service_url=ocr_service_url)
    return doc


async def refine_complex_scanned_page(
    doc: CachedDocument,
    page: ParsedPage,
    model_cfg: ModelConfig,
) -> str | None:
    if page.refined_markdown:
        return page.refined_markdown

    ensure_page_lines_loaded(doc, [page.page_no], ocr_service_url=model_cfg.ocr_service_url)
    mode = model_cfg.complex_table_mode

    if mode in ("auto", "vl") and model_cfg.vl_base_url.strip():
        try:
            pdf = fitz.open(doc.pdf_path)
            try:
                pix = pdf[page.page_no - 1].get_pixmap(dpi=200)
                b64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")
            finally:
                pdf.close()

            url = model_cfg.vl_base_url.rstrip("/")
            if not url.endswith("/chat/completions"):
                url = f"{url}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if model_cfg.vl_api_key:
                headers["Authorization"] = f"Bearer {model_cfg.vl_api_key}"

            payload = {
                "model": model_cfg.vl_model,
                "temperature": 0.0,
                "max_tokens": 2048,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "请将本页文档内容（尤其是报价表、明细表、印章附近文字）高保真转为清晰的中文 Markdown 表格和文本，严禁遗漏或修改任何数字与金额。",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"},
                            },
                        ],
                    }
                ],
            }
            async with httpx.AsyncClient(timeout=45.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                if content and content.strip():
                    page.refined_markdown = content.strip()
                    return page.refined_markdown
        except Exception as exc:
            logger.warning("VL complex table refiner failed on P%d: %s", page.page_no, exc)

    if mode in ("auto", "mineru") and model_cfg.mineru_url.strip():
        try:
            src_pdf = fitz.open(doc.pdf_path)
            mini_pdf = fitz.open()
            try:
                mini_pdf.insert_pdf(src_pdf, from_page=page.page_no - 1, to_page=page.page_no - 1)
                mini_bytes = mini_pdf.tobytes()
            finally:
                mini_pdf.close()
                src_pdf.close()

            endpoint = model_cfg.mineru_url.rstrip("/")
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    endpoint,
                    files={"file": (f"page_{page.page_no}.pdf", mini_bytes, "application/pdf")},
                    data={"tier": "basic"},
                )
                resp.raise_for_status()
                data = resp.json()
                md = data.get("markdown") or data.get("md_content") or data.get("content") or ""
                if md and str(md).strip():
                    page.refined_markdown = str(md).strip()
                    return page.refined_markdown
        except Exception as exc:
            logger.warning("MinerU single-page fallback failed on P%d: %s", page.page_no, exc)

    spatial = reconstruct_spatial_table(page)
    page.refined_markdown = spatial
    return spatial
