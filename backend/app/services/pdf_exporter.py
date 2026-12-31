from __future__ import annotations

import datetime
import math

import fitz

from app.config import find_cjk_font
from app.schemas import ExportPdfRequest, FieldExtractionResult
from app.services.store import CachedDocument


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0.96, 0.62, 0.04)
    try:
        return (
            int(h[0:2], 16) / 255.0,
            int(h[2:4], 16) / 255.0,
            int(h[4:6], 16) / 255.0,
        )
    except ValueError:
        return (0.96, 0.62, 0.04)


def _darken(rgb: tuple[float, float, float], factor: float = 0.65) -> tuple[float, float, float]:
    return (rgb[0] * factor, rgb[1] * factor, rgb[2] * factor)


def _wrap_text_cjk(text: str, max_units: float) -> list[str]:
    """Wrap mixed Chinese/ASCII text by approximate visual character width."""
    if not text:
        return ["-"]
    lines: list[str] = []
    cur: list[str] = []
    units = 0.0
    for ch in text.replace("\r", "").replace("\n", " "):
        w = 1.0 if ord(ch) > 127 else 0.54
        if units + w > max_units and cur:
            lines.append("".join(cur))
            cur = [ch]
            units = w
        else:
            cur.append(ch)
            units += w
    if cur:
        lines.append("".join(cur))
    return lines


def export_annotated_pdf(
    doc: CachedDocument,
    req: ExportPdfRequest,
) -> bytes:
    """
    Generate the final deliverable PDF:
      1. Bake semi-transparent field-colored highlight boxes + floating [FieldName] tags + popup notes onto original pages.
      2. Prepend 1+ vector Chinese Summary Cover Page(s) listing every extracted element (e.g., "合同总金额：1,280,000.00元  P31").
      3. Wire clickable PDF internal LINK_GOTO links on each "Pxx" badge straight to the highlighted target position.
      4. Configure PDF Page Labels so cover pages are labeled "S1" and original page 1 stays "1" (zero page-number confusion!).
    """
    fields = req.fields if req.fields is not None else list(doc.extractions.values())
    font_path = find_cjk_font()

    out_pdf = fitz.open(doc.pdf_path)
    original_page_count = len(out_pdf)

    # Track target vertical Y coordinate per field for smooth LINK_GOTO landing
    field_target_y: dict[str, float] = {}

    # 1. Bake highlights & labels on original pages BEFORE prepending cover page
    if req.include_highlights:
        for f_res in fields:
            if f_res.status != "found" or not f_res.primary:
                continue
            ev = f_res.primary
            if not ev.page_no or ev.page_no < 1 or ev.page_no > original_page_count:
                continue
            page = out_pdf[ev.page_no - 1]
            rgb = _hex_to_rgb01(f_res.color)
            border_rgb = _darken(rgb, 0.72)

            if font_path:
                try:
                    page.insert_font(fontname="cjk", fontfile=font_path)
                except Exception:
                    pass

            if ev.bboxes:
                field_target_y[f_res.field_id] = ev.bboxes[0][1]

            for b_idx, bbox in enumerate(ev.bboxes):
                rect = fitz.Rect(bbox) & page.rect
                if rect.is_empty:
                    continue

                # Semi-transparent highlight rectangle + crisp border (visible on BOTH digital and scanned pages!)
                shape = page.new_shape()
                shape.draw_rect(rect)
                shape.finish(
                    color=border_rgb,
                    fill=rgb,
                    fill_opacity=0.26,
                    stroke_opacity=0.88,
                    width=1.0,
                )
                shape.commit(overlay=True)

                # Floating pill tag [字段名] on the first bbox of this field
                if req.include_labels and b_idx == 0:
                    label_text = f"{f_res.field_name}"
                    est_w = sum(8.2 if ord(c) > 127 else 4.8 for c in label_text) + 12.0
                    tag_h = 13.5
                    tag_y0 = max(4.0, rect.y0 - tag_h - 1.5)
                    tag_x0 = min(max(4.0, rect.x0), max(4.0, page.rect.width - est_w - 4.0))
                    tag_rect = fitz.Rect(tag_x0, tag_y0, tag_x0 + est_w, tag_y0 + tag_h)

                    tshape = page.new_shape()
                    tshape.draw_rect(tag_rect)
                    tshape.finish(color=border_rgb, fill=border_rgb, fill_opacity=0.92, width=0.5)
                    tshape.commit(overlay=True)

                    try:
                        page.insert_text(
                            fitz.Point(tag_rect.x0 + 5.0, tag_rect.y1 - 3.3),
                            label_text,
                            fontsize=7.5,
                            fontname="cjk" if font_path else "china-s",
                            color=(1.0, 1.0, 1.0),
                            overlay=True,
                        )
                    except Exception:
                        pass

                    # Add standard PDF popup annotation with full extracted value & reasoning
                    try:
                        annot = page.add_text_annot(
                            fitz.Point(min(page.rect.width - 14, rect.x1 + 2), rect.y0),
                            f"【{f_res.field_name}】\n提取值：{ev.value}\n{ev.reason}\n{ev.verification_note}".strip(),
                            icon="Note",
                        )
                        annot.set_colors(stroke=border_rgb)
                        annot.set_opacity(0.65)
                        annot.update()
                    except Exception:
                        pass

    # 2. Build vector Summary Cover Page(s) and prepend before page 0
    cover_page_count = 0
    pending_links: list[tuple[int, fitz.Rect, int, float]] = []
    # (cover_page_idx, badge_rect, orig_1based_page_no, target_y)

    if req.include_cover_page:
        cover_pdf = fitz.open()
        page_w, page_h = 595.28, 841.89  # Standard A4
        margin_x = 42.0
        content_w = page_w - 2 * margin_x
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

        def _new_cover_page(is_first: bool) -> tuple[fitz.Page, float]:
            p = cover_pdf.new_page(width=page_w, height=page_h)
            if font_path:
                p.insert_font(fontname="cjk", fontfile=font_path)
            fname = "cjk" if font_path else "china-s"

            # Subtle warm paper header band
            sh = p.new_shape()
            sh.draw_rect(fitz.Rect(0, 0, page_w, 86 if is_first else 48))
            sh.finish(fill=(0.11, 0.16, 0.24), color=(0.11, 0.16, 0.24))
            sh.commit()

            if is_first:
                p.insert_text(
                    fitz.Point(margin_x, 36),
                    req.title or "关键要素提取摘要",
                    fontsize=18,
                    fontname=fname,
                    color=(1.0, 1.0, 1.0),
                )
                meta_line = (
                    f"源文档：{doc.filename}  |  原文共 {original_page_count} 页"
                    f"（数字 {doc.stats.digital_pages} / 扫描 {doc.stats.ocr_pages}）  |  生成时间：{now_str}"
                )
                p.insert_text(
                    fitz.Point(margin_x, 60),
                    meta_line[:88],
                    fontsize=8.5,
                    fontname=fname,
                    color=(0.82, 0.87, 0.94),
                )
                p.insert_text(
                    fitz.Point(margin_x, 75),
                    "提示：点击右侧蓝色页码（如 P31）可直接跳转至原文对应高亮证据位置。",
                    fontsize=8.0,
                    fontname=fname,
                    color=(0.98, 0.82, 0.42),
                )
                y_cursor = 104.0
            else:
                p.insert_text(
                    fitz.Point(margin_x, 30),
                    f"{req.title}（续） — {doc.filename}",
                    fontsize=11,
                    fontname=fname,
                    color=(1.0, 1.0, 1.0),
                )
                y_cursor = 66.0

            # Table header bar
            th = p.new_shape()
            th.draw_rect(fitz.Rect(margin_x, y_cursor, margin_x + content_w, y_cursor + 24))
            th.finish(fill=(0.94, 0.96, 0.98), color=(0.84, 0.87, 0.91), width=0.6)
            th.commit()

            p.insert_text(fitz.Point(margin_x + 12, y_cursor + 15.5), "提取要素", fontsize=9, fontname=fname, color=(0.22, 0.28, 0.36))
            p.insert_text(fitz.Point(margin_x + 132, y_cursor + 15.5), "提取结果与核验依据", fontsize=9, fontname=fname, color=(0.22, 0.28, 0.36))
            p.insert_text(fitz.Point(margin_x + content_w - 64, y_cursor + 15.5), "定位页码", fontsize=9, fontname=fname, color=(0.22, 0.28, 0.36))

            return p, y_cursor + 28.0

        cur_page, y = _new_cover_page(is_first=True)
        fname = "cjk" if font_path else "china-s"
        found_count = sum(1 for f in fields if f.status == "found" and f.primary)

        for idx, f_res in enumerate(fields):
            ev = f_res.primary if f_res.status == "found" else None
            val_text = ev.value if ev else "（原文未检出）"
            val_lines = _wrap_text_cjk(val_text, max_units=29.0)
            note_parts = []
            if ev and ev.verification_note:
                note_parts.append(ev.verification_note)
            if ev and ev.reason:
                note_parts.append(ev.reason)
            if not ev and f_res.not_found_reason:
                note_parts.append(f_res.not_found_reason)
            if f_res.alternatives:
                alt_pages = "、".join(f"P{a.page_no}" for a in f_res.alternatives if a.page_no)
                if alt_pages:
                    note_parts.append(f"另有 {len(f_res.alternatives)} 处相关候选见 {alt_pages}")
            note_str = " · ".join(note_parts)
            note_lines = _wrap_text_cjk(note_str, max_units=36.0)[:2] if note_str else []

            row_h = max(36.0, 14.0 + len(val_lines) * 14.5 + len(note_lines) * 11.5 + 8.0)

            if y + row_h > page_h - 46.0:
                cur_page, y = _new_cover_page(is_first=False)

            # Row background (alternating subtle stripe)
            row_rect = fitz.Rect(margin_x, y, margin_x + content_w, y + row_h)
            rshape = cur_page.new_shape()
            rshape.draw_rect(row_rect)
            bg = (1.0, 1.0, 1.0) if idx % 2 == 0 else (0.985, 0.99, 0.995)
            rshape.finish(fill=bg, color=(0.88, 0.90, 0.93), width=0.5)
            rshape.commit()

            # Colored dot + field name
            rgb = _hex_to_rgb01(f_res.color)
            dshape = cur_page.new_shape()
            dshape.draw_circle(fitz.Point(margin_x + 12, y + 16), 3.6)
            dshape.finish(fill=rgb, color=rgb)
            dshape.commit()

            name_lines = _wrap_text_cjk(f_res.field_name, max_units=9.5)[:2]
            for ni, nl in enumerate(name_lines):
                cur_page.insert_text(
                    fitz.Point(margin_x + 22, y + 19 + ni * 13.5),
                    nl,
                    fontsize=9.5,
                    fontname=fname,
                    color=(0.12, 0.16, 0.22),
                )

            # Extracted value
            val_color = (0.08, 0.11, 0.16) if ev else (0.55, 0.58, 0.64)
            vy = y + 19.0
            for vl in val_lines:
                cur_page.insert_text(
                    fitz.Point(margin_x + 132, vy),
                    vl,
                    fontsize=10.0,
                    fontname=fname,
                    color=val_color,
                )
                vy += 14.5

            # Verification / reason sub-note
            for nl in note_lines:
                sub_color = (0.76, 0.35, 0.05) if (ev and ev.verification_status == "warning") else (0.42, 0.47, 0.54)
                cur_page.insert_text(
                    fitz.Point(margin_x + 132, vy + 1.0),
                    nl,
                    fontsize=7.8,
                    fontname=fname,
                    color=sub_color,
                )
                vy += 11.5

            # Clickable Page Badge "P31"
            if ev and ev.page_no:
                badge_text = f"P{ev.page_no}"
                badge_rect = fitz.Rect(
                    margin_x + content_w - 64,
                    y + 9.0,
                    margin_x + content_w - 14,
                    y + 28.0,
                )
                bshape = cur_page.new_shape()
                bshape.draw_rect(badge_rect)
                bshape.finish(fill=(0.91, 0.95, 1.0), color=(0.15, 0.39, 0.92), width=0.8)
                bshape.commit()

                cur_page.insert_text(
                    fitz.Point(badge_rect.x0 + 13, badge_rect.y1 - 5.5),
                    badge_text,
                    fontsize=9.5,
                    fontname=fname,
                    color=(0.11, 0.31, 0.85),
                )
                pending_links.append(
                    (
                        len(cover_pdf) - 1,
                        badge_rect,
                        ev.page_no,
                        field_target_y.get(f_res.field_id, 60.0),
                    )
                )
            else:
                cur_page.insert_text(
                    fitz.Point(margin_x + content_w - 50, y + 20.0),
                    "-",
                    fontsize=9.5,
                    fontname=fname,
                    color=(0.6, 0.63, 0.68),
                )

            y += row_h + 2.0

        # Footer summary line on last cover page
        cur_page.insert_text(
            fitz.Point(margin_x, page_h - 24),
            f"共配置 {len(fields)} 项要素，已定位 {found_count} 项 · 由 PDF 智能要素工作台（方案 A）自动生成",
            fontsize=8.0,
            fontname=fname,
            color=(0.48, 0.52, 0.58),
        )

        cover_page_count = len(cover_pdf)

        # Merge cover pages in front of original document
        merged = fitz.open()
        merged.insert_pdf(cover_pdf)
        merged.insert_pdf(out_pdf)
        cover_pdf.close()
        out_pdf.close()
        out_pdf = merged

        # Wire LINK_GOTO links now that all target pages exist in `out_pdf`
        for cov_idx, badge_rect, orig_pno, ty in pending_links:
            target_physical_idx = cover_page_count + (orig_pno - 1)
            if 0 <= target_physical_idx < len(out_pdf):
                out_pdf[cov_idx].insert_link(
                    {
                        "kind": fitz.LINK_GOTO,
                        "from": badge_rect,
                        "page": target_physical_idx,
                        "to": fitz.Point(0, max(0.0, ty - 45.0)),
                    }
                )

        # Set PDF Page Labels: Cover pages = S1, S2...; Original page 1 restarts at 1!
        try:
            out_pdf.set_page_labels(
                [
                    {"startpage": 0, "prefix": "S", "style": "D", "firstpagenum": 1},
                    {"startpage": cover_page_count, "prefix": "", "style": "D", "firstpagenum": 1},
                ]
            )
        except Exception:
            pass

    try:
        out_pdf.subset_fonts()
    except Exception:
        pass
    pdf_bytes = out_pdf.tobytes(garbage=4, deflate=True)
    out_pdf.close()
    return pdf_bytes
