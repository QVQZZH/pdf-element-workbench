from __future__ import annotations

import base64
import logging
import re
import threading
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import fitz
import httpx
import numpy as np

from app.schemas import BBox, DocumentStats, ModelConfig, ParsedPage, TextLine, TocEntry
from app.services.store import CachedDocument, DocumentProfile, TextChunk

logger = logging.getLogger(__name__)
_OCR_ENGINE: Any = None
_OCR_LOCK = threading.Lock()

_COMPAT_CJK_RE = re.compile(r"[\u2e80-\u2fd5\uf900-\ufaff]+")
CJK_SPACE_COLLAPSE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff：:])")
TOC_LINE_RE = re.compile(
    r"^\s*((?:第[一二三四五六七八九十百千\d]+[卷章节条款部分篇]|附件[一二三四五六七八九十\d]*|[一二三四五六七八九十]+、|\d+(?:\.\d+)*)\s*[^\n\.·…|]{2,45}?)\s*(?:[\.·…\-_|]+|\s{2,})[\.·…\-_|\s]*(\d{1,4})\s*$"
)
SECTION_HEADING_RE = re.compile(
    r"^\s*(?:第[一二三四五六七八九十百千\d]+[卷章节条款部分篇]|附件[一二三四五六七八九十\d]+[：:\s]|投标人须知前附表|专用合同条款|通用合同条款|合同协议书|第一部分\s*合同协议书|第三部分\s*专用合同条款|招标公告|采购公告|中标通知书|[一二三四五六七八九十]+、[^\n]{2,26}|\d+\.\d+(?:\.\d+)?\s*[\u4e00-\u9fff]{2,24})[^\n]{0,30}$"
)
BLANK_TEMPLATE_PATTERNS = [
    re.compile(r"人民币\s*[（(]大写[）)]\s*[元圆]\s*[（(]?[¥￥]\s*[）)]?(?!\s*\d)"),
    re.compile(r"_{4,}"),
    re.compile(r"[（(]\s*(?:盖单位公章|盖单位章|发包人名称|承包人名称|投标人名称|某成员单位名称|联合体名称)\s*[）)]"),
    re.compile(r"(?:^|\s)年\s*月\s*日(?:\s|$)"),
    re.compile(r"投标文件格式"),
]
GENERIC_BOILERPLATE_PATTERNS = [re.compile(p) for p in (r"通用合同条款", r"词语定义与解释", r"由合同当事人在专用合同条款中约定")]
CONCRETE_DATA_RE = re.compile(
    r"(?:[¥￥]\s*\d[\d,]*(?:\.\d+)?|\d{2,}(?:,\d{3})*(?:\.\d+)?\s*(?:万元|亿元|元|日历天|天|个月|%)|20\d{2}\s*年\s*\d{1,2}\s*月|☑|0\d{2,3}-\d{7,8}|1[3-9]\d{9}|[零〇壹贰叁肆伍陆柒捌玖拾佰仟任值]{3,}[万亿]?[元圆])"
)


def _fold_cjk_unicode(text: str) -> str:
    folded = _COMPAT_CJK_RE.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), text)
    return unicodedata.normalize("NFC", folded).replace("\xa0", " ").replace("\u3000", " ")


def compact_cjk_text(text: str) -> str:
    return CJK_SPACE_COLLAPSE_RE.sub("", _fold_cjk_unicode(text)) if text else ""


def _is_garbled(text: str) -> bool:
    return bool(text) and (sum(1 for c in text if c == "\ufffd" or (0xE000 <= ord(c) <= 0xF8FF)) / len(text)) > 0.20


_WATERMARK_RE = re.compile(r"(?:CS)?扫描全能王(?:创建)?|CamScanner|3亿人都在用的扫描App", re.I)


def _needs_ocr_check(raw_txt: str, img_ratio: float) -> bool:
    clean = _WATERMARK_RE.sub("", raw_txt).strip()
    return _is_garbled(clean) or (len(clean) < 25 and img_ratio >= 0.18)


def _page_large_image_ratio(page: fitz.Page) -> float:
    area_p = max(page.rect.width * page.rect.height, 1.0)
    covered = 0.0
    try:
        for info in page.get_image_info(xrefs=False):
            if bb := info.get("bbox"):
                r = fitz.Rect(bb) & page.rect
                if not r.is_empty and (r.width * r.height) / area_p >= 0.03:
                    covered += r.width * r.height
    except Exception:
        return 0.0
    return min(covered / area_p, 1.0)


def _estimate_char_boxes(text: str, bbox: BBox) -> list[BBox]:
    if not text:
        return []
    x0, y0, x1, y1 = bbox
    ws = [1.0 if ord(c) > 127 else 0.55 for c in text]
    tot, span_w, cur, out = sum(ws) or 1.0, max(x1 - x0, 1.0), x0, []
    for w in ws:
        cw = span_w * (w / tot)
        out.append((round(cur, 2), round(y0, 2), round(cur + cw, 2), round(y1, 2)))
        cur += cw
    return out


def _cluster_rows(frags: list[tuple[float, float, str, BBox, float]], page_no: int, y_tol: float = 5.5) -> list[TextLine]:
    if not frags:
        return []
    frags.sort(key=lambda f: (f[0], f[1]))
    rows: list[list[tuple[float, float, str, BBox, float]]] = []
    for frag in frags:
        for row in rows:
            if abs(frag[0] - sum(x[0] for x in row) / len(row)) <= y_tol:
                row.append(frag)
                break
        else:
            rows.append([frag])

    lines: list[TextLine] = []
    for idx, row in enumerate(rows, start=1):
        row.sort(key=lambda f: f[1])
        parts, cboxes = [], []
        for r_i, (_, _, txt, bb, _) in enumerate(row):
            if r_i > 0:
                pb = row[r_i - 1][3]
                sep = " | " if (bb[0] - pb[2]) > 22.0 else (" " if (bb[0] - pb[2]) > 5.0 else "")
                if sep:
                    parts.append(sep)
                    cboxes.extend([(pb[2], min(pb[1], bb[1]), max(pb[2] + 0.5, bb[0]), max(pb[3], bb[3]))] * len(sep))
            parts.append(txt)
            cboxes.extend(_estimate_char_boxes(txt, bb))
        bbox: BBox = (round(min(f[3][0] for f in row), 2), round(min(f[3][1] for f in row), 2), round(max(f[3][2] for f in row), 2), round(max(f[3][3] for f in row), 2))
        conf = round(sum(f[4] for f in row) / len(row), 4)
        lines.append(TextLine(line_id=f"P{page_no:02d}-L{idx:02d}", page_no=page_no, text="".join(parts), bbox=bbox, char_boxes=cboxes, confidence=conf))
    return lines


def _extract_digital_lines(page: fitz.Page, page_no: int) -> list[TextLine]:
    frags: list[tuple[float, float, str, BBox, float]] = []
    for blk in page.get_text("dict").get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            spans = [(t, b) for s in ln.get("spans", []) if (t := _fold_cjk_unicode(s.get("text", "")).strip()) and (b := s.get("bbox"))]
            if spans:
                bb: BBox = (float(min(b[0] for _, b in spans)), float(min(b[1] for _, b in spans)), float(max(b[2] for _, b in spans)), float(max(b[3] for _, b in spans)))
                frags.append(((bb[1] + bb[3]) / 2.0, bb[0], "".join(t for t, _ in spans), bb, 1.0))
    return _cluster_rows(frags, page_no, y_tol=5.0)


def _get_local_ocr() -> Any:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_ENGINE = RapidOCR(use_cls=False, det_limit_type="max", det_limit_side_len=640, rec_batch_num=3)
        except Exception as exc:
            logger.warning("RapidOCR unavailable: %s", exc)
            _OCR_ENGINE = False
    return _OCR_ENGINE if _OCR_ENGINE is not False else None


def _ocr_pixmap_fast(page: fitz.Page, page_no: int, ocr_service_url: str = "", dpi: int = 96) -> tuple[list[TextLine], float]:
    scale = 72.0 / float(dpi)
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
    frags: list[tuple[float, float, str, BBox, float]] = []
    if ocr_service_url.strip():
        ep = ocr_service_url.rstrip("/")
        ep = ep if ep.endswith("/ocr") else f"{ep}/ocr"
        try:
            with httpx.Client(timeout=25.0) as client:
                r = client.post(ep, files={"file": (f"p_{page_no}.png", pix.tobytes("png"), "image/png")})
                r.raise_for_status()
                for e in r.json().get("lines", []):
                    if not (t := str(e.get("text", "")).strip()):
                        continue
                    if e.get("poly"):
                        xs, ys = [float(p[0]) * scale for p in e["poly"]], [float(p[1]) * scale for p in e["poly"]]
                        bb: BBox = (min(xs), min(ys), max(xs), max(ys))
                    elif len(e.get("bbox", [])) == 4:
                        b = e["bbox"]
                        bb = (b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale)
                    else:
                        continue
                    frags.append(((bb[1] + bb[3]) / 2.0, bb[0], t, bb, float(e.get("score", 0.95))))
                lns = _cluster_rows(frags, page_no, y_tol=6.5)
                return lns, round(sum(l.confidence for l in lns) / len(lns), 4) if lns else 1.0
        except Exception as exc:
            logger.warning("Remote OCR fallback on P%d: %s", page_no, exc)

    ocr = _get_local_ocr()
    if ocr is None:
        return [], 0.0
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    with _OCR_LOCK:
        result, _ = ocr(arr, use_cls=False)
    for item in result or []:
        if len(item) >= 3 and (txt := str(item[1]).strip()):
            xs, ys = [float(pt[0]) * scale for pt in item[0]], [float(pt[1]) * scale for pt in item[0]]
            bb = (min(xs), min(ys), max(xs), max(ys))
            frags.append(((bb[1] + bb[3]) / 2.0, bb[0], txt, bb, float(item[2])))
    lns = _cluster_rows(frags, page_no, y_tol=6.5)
    return lns, round(sum(l.confidence for l in lns) / len(lns), 4) if lns else 1.0


def _score_page_semantics(compact: str, page_no: int, total_pages: int) -> tuple[bool, bool, float]:
    if not compact.strip():
        return False, False, 0.0
    bh = sum(len(p.findall(compact)) for p in BLANK_TEMPLATE_PATTERNS)
    gh = sum(len(p.findall(compact)) for p in GENERIC_BOILERPLATE_PATTERNS)
    ch = len(CONCRETE_DATA_RE.findall(compact))
    col = compact.count("：") + compact.count(":")
    is_blank = (bh >= 2 and ch <= 1) or ("投标文件格式" in compact and ch <= 2) or (gh >= 1 and ch == 0)
    cutoff = max(6, min(22, int(total_pages * 0.15)))
    is_sum = not is_blank and (page_no <= 3 or page_no >= max(1, total_pages - 1) or (page_no <= cutoff and (col >= 5 or ch >= 3 or any(k in compact for k in ("前附表", "公告", "协议书")))))
    return is_blank, is_sum, round(min(6.0, ch * 0.85 + min(col, 8) * 0.25 - bh * 1.4 - gh * 1.2), 2)


def reconstruct_spatial_table(page: ParsedPage) -> str:
    return "\n".join(f"| [{ln.line_id}] {ln.text} |" if " | " in ln.text else f"[{ln.line_id}] {ln.text}" for ln in page.lines)


def register_uploaded_pdf_lazy(doc_id: str, filename: str, pdf_path: Path) -> CachedDocument:
    t0 = time.perf_counter()
    pdf = fitz.open(pdf_path)
    n = len(pdf)
    pages = [ParsedPage(page_no=i + 1, width=float(r.width), height=float(r.height), source="unparsed") for i in range(n) for r in (pdf.page_cropbox(i),)]
    toc = [TocEntry(title=t.strip(), page_no=p, level=lvl) for lvl, t, p in (pdf.get_toc() or []) if t and 1 <= p <= n]
    pdf.close()
    return CachedDocument(doc_id=doc_id, filename=filename, pdf_path=pdf_path, stats=DocumentStats(total_pages=n, parse_mode="lazy_unparsed", upload_elapsed_ms=int((time.perf_counter() - t0) * 1000)), toc=toc, pages=pages, is_indexed=False)


def ensure_page_lines_loaded(doc: CachedDocument, page_numbers: list[int], ocr_service_url: str = "", ocr_dpi: int = 96) -> bool:
    targets = [p for p in sorted(set(page_numbers)) if 1 <= p <= len(doc.pages) and not doc.pages[p - 1].lines_loaded]
    if not targets:
        return False
    new_ocr = False
    pdf = fitz.open(doc.pdf_path)
    try:
        for pno in targets:
            p = doc.pages[pno - 1]
            if p.needs_ocr:
                p.lines, p.avg_confidence = _ocr_pixmap_fast(pdf[pno - 1], pno, ocr_service_url, ocr_dpi)
                p.source, p.lines_loaded, new_ocr = "ocr", True, True
                p.is_complex_table = p.avg_confidence < 0.85 or sum(1 for l in p.lines if l.text.count(" | ") >= 2) >= 4
                p.raw_text = "\n".join(l.text for l in p.lines)
                p.compact_text = compact_cjk_text(p.raw_text)
                p.is_blank_template, p.is_summary_page, p.data_density = _score_page_semantics(p.compact_text, pno, doc.stats.total_pages)
            else:
                p.lines, p.source, p.lines_loaded = _extract_digital_lines(pdf[pno - 1], pno), "digital", True
                if not p.raw_text:
                    p.raw_text = "\n".join(l.text for l in p.lines)
                    p.compact_text = compact_cjk_text(p.raw_text)
        doc.stats.ocr_processed_pages = sum(1 for p in doc.pages if p.source == "ocr" and p.lines_loaded)
        doc.stats.complex_table_pages = sum(1 for p in doc.pages if p.is_complex_table)
    finally:
        pdf.close()
    return new_ocr


def _extract_toc_and_sections(pages: list[ParsedPage]) -> tuple[list[TocEntry], list[str], int]:
    n = len(pages)
    raw_toc: list[tuple[str, int]] = []
    last_toc_phys = 0
    for p in pages[: min(14, n)]:
        if not p.compact_text:
            continue
        hits = 0
        for ln in p.compact_text.splitlines():
            if m := TOC_LINE_RE.match(ln.strip()):
                tc, pp = re.sub(r"\s*\|\s*$", "", m.group(1)).strip(" .·…-|"), int(m.group(2))
                if len(tc) >= 2 and 1 <= pp <= n:
                    raw_toc.append((tc, pp))
                    hits += 1
        if hits >= 3 or (hits >= 1 and "目录" in p.compact_text[:40]):
            last_toc_phys = max(last_toc_phys, p.page_no)
        elif last_toc_phys > 0:
            break

    offset = 0
    if raw_toc:
        early = [(re.sub(r"[\s\d\.、·…|]+", "", seg), pp) for t, pp in raw_toc[:16] if pp <= 15 for seg in (t, re.split(r"[一二三四五六七八九十]+[、.]", t)[-1])]
        for p in pages[last_toc_phys : min(last_toc_phys + 35, n)]:
            if p.compact_text:
                hnorm = re.sub(r"[\s\d\.、·…|]+", "", p.compact_text)
                hit = next((p.page_no - pp for kt, pp in early if len(kt) >= 3 and kt in hnorm and p.page_no >= pp), None)
                if hit is not None:
                    offset = hit
                    break

    toc_entries = [TocEntry(title=t, page_no=min(n, max(1, pp + offset)), level=1) for t, pp in raw_toc]
    seen: set[str] = set()
    outline: list[str] = []
    for p in pages[last_toc_phys:]:
        if not p.compact_text:
            continue
        for ln in p.compact_text.splitlines()[:10]:
            ls = ln.strip()
            if 3 <= len(ls) <= 46 and SECTION_HEADING_RE.match(ls) and not TOC_LINE_RE.match(ls):
                if (nh := re.sub(r"\s+", "", ls)) not in seen:
                    seen.add(nh)
                    outline.append(f"P{p.page_no}: {ls}")
                    break
        if len(outline) >= 60:
            break
    for e in toc_entries:
        if len(outline) < 75 and (nh := re.sub(r"\s+", "", e.title)) not in seen and any(k in e.title for k in ("第", "部分", "章", "专用", "协议", "保修", "缺陷", "价格", "违约", "附件")):
            seen.add(nh)
            outline.append(f"P{e.page_no}: {e.title}")
    return toc_entries, outline, offset


def build_coarse_chunks(pages: list[ParsedPage], max_chars: int = 780) -> list[TextChunk]:
    chunks, cur_sec, n = [], "", len(pages)
    for idx, page in enumerate(pages):
        if not (txt := page.compact_text.strip()):
            continue
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        toc_line_cnt = sum(1 for ln in lines if TOC_LINE_RE.match(ln))
        is_toc_page = toc_line_cnt >= 4 or (page.page_no <= 14 and (toc_line_cnt >= 2 or ("目录" in txt[:30] and toc_line_cnt >= 1)))
        for ln in lines[:8]:
            if 3 <= len(ln) <= 46 and SECTION_HEADING_RE.match(ln) and not TOC_LINE_RE.match(ln):
                cur_sec = ln
        if len(txt) <= max_chars:
            segs = [txt]
        else:
            segs, buf, blen = [], [], 0
            for ln in lines:
                if blen + len(ln) > max_chars and buf:
                    segs.append("\n".join(buf))
                    buf = buf[-3:]
                    blen = sum(len(x) for x in buf)
                buf.append(ln)
                blen += len(ln)
            if buf:
                segs.append("\n".join(buf))
        for s_i, seg in enumerate(segs, start=1):
            ib, isum, dens = _score_page_semantics(seg, page.page_no, n)
            chunks.append(TextChunk(f"P{page.page_no:03d}-C{s_i:02d}", page.page_no, None, seg, seg, cur_sec, ib or page.is_blank_template or is_toc_page, (isum or page.is_summary_page) and not is_toc_page, dens))
        if idx + 1 < n and pages[idx + 1].compact_text.strip() and not page.is_blank_template and not pages[idx + 1].is_blank_template:
            nxt = pages[idx + 1]
            if nlines := [ln.strip() for ln in nxt.compact_text.splitlines() if ln.strip()]:
                br = "\n".join(lines[-5:] + nlines[:7])
                _, isb, db = _score_page_semantics(br, page.page_no, n)
                chunks.append(TextChunk(f"P{page.page_no:03d}-BRIDGE-{nxt.page_no:03d}", page.page_no, nxt.page_no, br, br, cur_sec, False, isb or page.is_summary_page or nxt.is_summary_page, db))
    return chunks


def refresh_document_chunks(doc: CachedDocument) -> None:
    doc.chunks = build_coarse_chunks(doc.pages)
    doc.bm25_index = None


def ensure_document_indexed(doc: CachedDocument, ocr_service_url: str = "", progress_cb: Callable[[str], None] | None = None) -> CachedDocument:
    if doc.is_indexed:
        return doc
    t0 = time.perf_counter()
    pdf = fitz.open(doc.pdf_path)
    n, digital_count, ocr_needed = len(pdf), 0, []
    try:
        for idx in range(n):
            page, pm = pdf[idx], doc.pages[idx]
            raw_txt = page.get_text("text").strip()
            needs = False if (len(raw_txt) >= 110 and not _is_garbled(raw_txt)) else _needs_ocr_check(raw_txt, _page_large_image_ratio(page))
            if not needs:
                pm.source, pm.needs_ocr, pm.raw_text = "digital", False, raw_txt
                pm.compact_text = compact_cjk_text(raw_txt)
                pm.is_blank_template, pm.is_summary_page, pm.data_density = _score_page_semantics(pm.compact_text, idx + 1, n)
                digital_count += 1
            else:
                pm.source, pm.needs_ocr = "ocr", True
                ocr_needed.append(idx + 1)
    finally:
        pdf.close()

    if ocr_needed and digital_count < n * 0.4:
        if len(ocr_needed) <= 10:
            ensure_page_lines_loaded(doc, ocr_needed, ocr_service_url)
        else:
            body_cnt, seen_toc = 0, False
            for pno in ocr_needed[: min(16, len(ocr_needed))]:
                if progress_cb:
                    progress_cb(f"正在渐进扫描前序骨架页 P{pno}/{n}...")
                ensure_page_lines_loaded(doc, [pno], ocr_service_url)
                ct = doc.pages[pno - 1].compact_text
                if "目录" in ct[:40] or sum(1 for ln in ct.splitlines() if TOC_LINE_RE.match(ln.strip())) >= 2:
                    seen_toc, body_cnt = True, 0
                elif seen_toc and len(ct) >= 60:
                    body_cnt += 1
                    if body_cnt >= 3:
                        break
                elif not seen_toc and pno >= 6 and body_cnt >= 2:
                    break
                elif pno >= 2 and len(ct) >= 120 and "说明" not in ct[:20]:
                    body_cnt += 1
            ensure_page_lines_loaded(doc, [ocr_needed[-1]], ocr_service_url)

    ptoc, outline, offset = _extract_toc_and_sections(doc.pages)
    if not doc.toc and ptoc:
        doc.toc = ptoc
    opening = [f"[第{p.page_no}页]\n{p.compact_text[:550]}" for p in doc.pages[: min(15, n)] if p.compact_text and not TOC_LINE_RE.match((p.compact_text.splitlines() or [""])[0].strip())][:4]
    doc.profile = DocumentProfile(opening_preview="\n\n".join(opening), section_outline=outline, golden_pages=[p.page_no for p in doc.pages if p.is_summary_page and not p.is_blank_template][:14], template_pages={p.page_no for p in doc.pages if p.is_blank_template}, toc_page_offset=offset)
    refresh_document_chunks(doc)
    doc.is_indexed = True
    doc.stats.parse_mode, doc.stats.digital_pages, doc.stats.ocr_pages = "indexed", digital_count, len(ocr_needed)
    doc.stats.ocr_processed_pages = sum(1 for p in doc.pages if p.source == "ocr" and p.lines_loaded)
    doc.stats.complex_table_pages = sum(1 for p in doc.pages if p.is_complex_table)
    doc.stats.parse_elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return doc


async def refine_complex_scanned_page(doc: CachedDocument, page: ParsedPage, model_cfg: ModelConfig) -> str | None:
    if page.refined_markdown:
        return page.refined_markdown
    ensure_page_lines_loaded(doc, [page.page_no], model_cfg.ocr_service_url)
    mode = model_cfg.complex_table_mode
    if mode in ("auto", "vl") and model_cfg.vl_base_url.strip():
        try:
            pdf = fitz.open(doc.pdf_path)
            try:
                b64 = base64.b64encode(pdf[page.page_no - 1].get_pixmap(dpi=160).tobytes("png")).decode("utf-8")
            finally:
                pdf.close()
            url = model_cfg.vl_base_url.rstrip("/")
            url = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
            headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {model_cfg.vl_api_key}"} if model_cfg.vl_api_key else {})}
            payload = {"model": model_cfg.vl_model, "temperature": 0.0, "max_tokens": 2048, "messages": [{"role": "user", "content": [{"type": "text", "text": "请将本页表格与印章附近文字高保真转为中文 Markdown，严禁修改任何数字与金额。"}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]}
            async with httpx.AsyncClient(timeout=45.0) as client:
                r = await client.post(url, json=payload, headers=headers)
                r.raise_for_status()
                if md := r.json()["choices"][0]["message"]["content"].strip():
                    page.refined_markdown = md
                    return md
        except Exception as exc:
            logger.warning("VL refiner fallback on P%d: %s", page.page_no, exc)

    if mode in ("auto", "mineru") and model_cfg.mineru_url.strip():
        try:
            src, mini = fitz.open(doc.pdf_path), fitz.open()
            try:
                mini.insert_pdf(src, from_page=page.page_no - 1, to_page=page.page_no - 1)
                mbytes = mini.tobytes()
            finally:
                mini.close()
                src.close()
            async with httpx.AsyncClient(timeout=60.0) as client:
                r = await client.post(model_cfg.mineru_url.rstrip("/"), files={"file": (f"p_{page.page_no}.pdf", mbytes, "application/pdf")}, data={"tier": "basic"})
                r.raise_for_status()
                d = r.json()
                if md := str(d.get("markdown") or d.get("md_content") or d.get("content") or "").strip():
                    page.refined_markdown = md
                    return md
        except Exception as exc:
            logger.warning("MinerU fallback on P%d: %s", page.page_no, exc)

    page.refined_markdown = reconstruct_spatial_table(page)
    return page.refined_markdown
