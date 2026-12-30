from __future__ import annotations

import base64
import io
import logging
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import httpx
import numpy as np
from PIL import Image

from app.schemas import BBox, DocumentStats, ModelConfig, ParsedPage, TextLine, TocEntry
from app.services.store import CachedDocument, TextChunk

logger = logging.getLogger(__name__)

# Lazy singleton for local RapidOCR (ONNXRuntime PP-OCR)
_LOCAL_OCR_ENGINE: Any = None

TOC_LINE_RE = re.compile(
    r"^\s*((?:第[一二三四五六七八九十百千\d]+[章节条款部分篇]|附件[一二三四五六七八九十\d]*|[\d]+(?:\.[\d]+)*)\s*[^\n\.·…]{2,40}?)\s*[\.·…\-_\s]{2,}(\d{1,4})\s*$"
)
SECTION_HEADING_RE = re.compile(
    r"^\s*(?:第[一二三四五六七八九十百千\d]+[章节条款部分篇]|附件[一二三四五六七八九十\d]*|[\d]+(?:\.[\d]+){0,2}[\s、\.])[^\n]{2,45}$"
)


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
        return True
    total = len(text)
    garbled = sum(
        1
        for ch in text
        if ch == "\ufffd" or (0xE000 <= ord(ch) <= 0xF8FF)
    )
    return (garbled / max(total, 1)) > 0.15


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
            covered += rect.width * rect.height
    except Exception:
        return 0.0
    return min(covered / page_area, 1.0)


def _normalize_pdf_char(ch: str) -> str:
    """Normalize CJK Compatibility Ideographs (e.g. 金->金, 理->理) and NBSP 1-to-1."""
    if ch == "\xa0" or ch == "\u3000":
        return " "
    if ch in ("\u2010", "\u2011", "\u2012", "\u2013"):
        return "-"
    norm = unicodedata.normalize("NFC", ch)
    return norm if len(norm) == 1 else ch


def _extract_digital_lines(page: fitz.Page, page_no: int) -> list[TextLine]:
    """Extract reading-order lines with character-level bboxes from native PDF text layer."""
    raw = page.get_text("rawdict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
    extracted: list[tuple[float, float, str, BBox, list[BBox]]] = []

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
            text = "".join(chars).strip()
            if not text:
                continue
            # Trim leading/trailing whitespace char_boxes to stay aligned with stripped text
            raw_joined = "".join(chars)
            left_trim = len(raw_joined) - len(raw_joined.lstrip())
            right_trim = len(raw_joined.rstrip())
            trimmed_boxes = char_boxes[left_trim:right_trim]
            lb = line.get("bbox")
            if lb:
                line_bbox: BBox = (float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3]))
            elif trimmed_boxes:
                line_bbox = (
                    min(b[0] for b in trimmed_boxes),
                    min(b[1] for b in trimmed_boxes),
                    max(b[2] for b in trimmed_boxes),
                    max(b[3] for b in trimmed_boxes),
                )
            else:
                continue
            extracted.append((round(line_bbox[1] / 4.0) * 4.0, line_bbox[0], text, line_bbox, trimmed_boxes))

    # Sort top-to-bottom, left-to-right
    extracted.sort(key=lambda item: (item[0], item[1]))

    lines: list[TextLine] = []
    for idx, (_, _, text, bbox, cboxes) in enumerate(extracted, start=1):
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
    """Proportional width char box estimator for OCR lines when word boxes are unavailable."""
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


def _ocr_single_page_local(
    img_bytes: bytes,
    page_no: int,
    dpi: int,
) -> tuple[list[TextLine], float]:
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
    """
    Call an external GPU PP-OCRv6/v5 HTTP service.
    Expected response JSON: {"lines": [{"text": "...", "poly": [[x,y],...], "score": 0.98}]}
    """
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
        logger.warning("Remote OCR service failed on page %d (%s), falling back to local RapidOCR.", page_no, exc)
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
    """
    Heuristic to flag scanned pages that likely contain multi-column tables
    (e.g. pricing schedules, bidding summary tables) or degraded scan quality.
    """
    if not lines:
        return False
    if avg_conf < 0.85:
        return True
    # Group lines by Y center to measure how many rows have >= 3 horizontally separated cells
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
    """
    Zero-dependency 2D spatial row/column aligner.
    Groups OCR/PDF lines sharing the same horizontal baseline into pipe-separated rows
    while preserving exact [Pxx-Lyy] anchors so LLMs read pricing tables accurately.
    """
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
            # Represent multi-column row cleanly with each cell's line_id preserved
            cells = " | ".join(f"[{ln.line_id}] {ln.text}" for ln in row)
            out_lines.append(f"| {cells} |")
        else:
            ln = row[0]
            out_lines.append(f"[{ln.line_id}] {ln.text}")
    return "\n".join(out_lines)


async def refine_complex_scanned_page(
    doc: CachedDocument,
    page: ParsedPage,
    model_cfg: ModelConfig,
) -> str | None:
    """
    On-demand Complex Scanned Table Refiner (ONLY runs on candidate pages flagged as complex tables).
    Priority when mode == 'auto':
      1) PaddleOCR-VL / Qwen-VL OpenAI-compatible Vision API (if vl_base_url configured)
      2) Existing MinerU single-page HTTP API (if mineru_url configured — slices ONLY 1 page!)
      3) Built-in 2D spatial table reconstructor (always available, 0ms extra latency)
    """
    if page.refined_markdown:
        return page.refined_markdown

    mode = model_cfg.complex_table_mode

    # 1. Try OpenAI-compatible Vision / PaddleOCR-VL endpoint on single rendered page PNG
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

    # 2. Try existing MinerU HTTP endpoint with a sliced 1-page mini-PDF (never sends full PDF!)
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

    # 3. Built-in 2D spatial table reconstructor (guaranteed fallback)
    spatial = reconstruct_spatial_table(page)
    page.refined_markdown = spatial
    return spatial


def _extract_toc(pdf: fitz.Document, pages: list[ParsedPage]) -> list[TocEntry]:
    entries: list[TocEntry] = []
    # First read embedded PDF outline/bookmarks
    try:
        for level, title, page_no in pdf.get_toc():
            if title and 1 <= page_no <= len(pages):
                entries.append(TocEntry(title=title.strip(), page_no=page_no, level=level))
    except Exception:
        pass

    if entries:
        return entries

    # Fallback: parse printed TOC on first 5 pages
    for page in pages[:5]:
        page_text = "\n".join(ln.text for ln in page.lines)
        if "目" in page_text and "录" in page_text or len(entries) > 0:
            for ln in page.lines:
                m = TOC_LINE_RE.match(ln.text)
                if m:
                    title = m.group(1).strip()
                    target_page = int(m.group(2))
                    if 1 <= target_page <= len(pages):
                        entries.append(TocEntry(title=title, page_no=target_page, level=1))
    return entries


def _build_chunks(pages: list[ParsedPage], window_lines: int = 16, overlap: int = 4) -> list[TextChunk]:
    """Create sliding overlapping text chunks with [Pxx-Lyy] line anchors and active section title."""
    chunks: list[TextChunk] = []
    current_section = ""

    for page in pages:
        if not page.lines:
            continue
        # Detect headings to carry semantic section context into chunks
        page_sections: list[str] = []
        for ln in page.lines:
            if len(ln.text) <= 45 and SECTION_HEADING_RE.match(ln.text):
                current_section = ln.text.strip()
            page_sections.append(current_section)

        n = len(page.lines)
        if n <= window_lines:
            annotated = (
                reconstruct_spatial_table(page)
                if page.is_complex_table
                else "\n".join(f"[{ln.line_id}] {ln.text}" for ln in page.lines)
            )
            chunks.append(
                TextChunk(
                    chunk_id=f"P{page.page_no:02d}-C01",
                    page_no=page.page_no,
                    line_ids=[ln.line_id for ln in page.lines],
                    text="\n".join(ln.text for ln in page.lines),
                    annotated_text=annotated,
                    section_title=page_sections[0] if page_sections else "",
                )
            )
        else:
            step = max(window_lines - overlap, 4)
            c_idx = 1
            for start in range(0, n, step):
                sub = page.lines[start : start + window_lines]
                if not sub:
                    break
                sec = page_sections[start] if start < len(page_sections) else ""
                chunks.append(
                    TextChunk(
                        chunk_id=f"P{page.page_no:02d}-C{c_idx:02d}",
                        page_no=page.page_no,
                        line_ids=[ln.line_id for ln in sub],
                        text="\n".join(ln.text for ln in sub),
                        annotated_text="\n".join(f"[{ln.line_id}] {ln.text}" for ln in sub),
                        section_title=sec,
                    )
                )
                c_idx += 1
                if start + window_lines >= n:
                    break
    return chunks


def parse_pdf_document(
    doc_id: str,
    filename: str,
    pdf_path: Path,
    ocr_service_url: str = "",
    ocr_dpi: int = 180,
) -> CachedDocument:
    """
    Step 1: Fast page-level triage & dual-track PDF parser.
    - Digital pages: PyMuPDF native rawdict (< 2ms/page, exact char bboxes)
    - Scanned/hybrid pages: Parallel GPU HTTP OCR or local RapidOCR
    """
    t0 = time.perf_counter()
    pdf = fitz.open(pdf_path)
    total_pages = len(pdf)

    pages: list[ParsedPage | None] = [None] * total_pages
    ocr_jobs: list[tuple[int, bytes, float, float]] = []
    digital_count = 0

    for idx in range(total_pages):
        page = pdf[idx]
        page_no = idx + 1
        w, h = float(page.rect.width), float(page.rect.height)
        raw_text = page.get_text("text").strip()
        img_ratio = _page_large_image_ratio(page)

        needs_ocr = (len(raw_text) < 30) or _is_garbled(raw_text) or (img_ratio >= 0.55 and len(raw_text) < 120)
        if not needs_ocr:
            lines = _extract_digital_lines(page, page_no)
            if lines:
                pages[idx] = ParsedPage(
                    page_no=page_no,
                    width=w,
                    height=h,
                    source="digital",
                    avg_confidence=1.0,
                    is_complex_table=False,
                    lines=lines,
                )
                digital_count += 1
                continue

        # Queue scanned / hybrid page for batched OCR
        pix = page.get_pixmap(dpi=ocr_dpi)
        ocr_jobs.append((idx, pix.tobytes("png"), w, h))

    # Execute OCR jobs concurrently
    if ocr_jobs:
        max_workers = min(4, len(ocr_jobs))

        def _run_job(job: tuple[int, bytes, float, float]) -> tuple[int, ParsedPage]:
            idx_j, img_bytes, w_j, h_j = job
            pno = idx_j + 1
            if ocr_service_url.strip():
                lines_j, avg_conf = _ocr_single_page_remote(img_bytes, pno, ocr_dpi, ocr_service_url)
            else:
                lines_j, avg_conf = _ocr_single_page_local(img_bytes, pno, ocr_dpi)
            is_complex = _detect_complex_table_page(lines_j, avg_conf)
            return idx_j, ParsedPage(
                page_no=pno,
                width=w_j,
                height=h_j,
                source="ocr",
                avg_confidence=avg_conf,
                is_complex_table=is_complex,
                lines=lines_j,
            )

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for idx_done, parsed_page in pool.map(_run_job, ocr_jobs):
                pages[idx_done] = parsed_page

    final_pages: list[ParsedPage] = [p for p in pages if p is not None]
    toc = _extract_toc(pdf, final_pages)
    pdf.close()

    chunks = _build_chunks(final_pages)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    stats = DocumentStats(
        total_pages=total_pages,
        digital_pages=digital_count,
        ocr_pages=len(ocr_jobs),
        complex_table_pages=sum(1 for p in final_pages if p.is_complex_table),
        parse_elapsed_ms=elapsed_ms,
    )

    return CachedDocument(
        doc_id=doc_id,
        filename=filename,
        pdf_path=pdf_path,
        stats=stats,
        toc=toc,
        pages=final_pages,
        chunks=chunks,
    )
