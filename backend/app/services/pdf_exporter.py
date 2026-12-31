from __future__ import annotations
import datetime
import fitz
from app.schemas import ExportPdfRequest
from app.services.store import CachedDocument


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    if len(h) == 6:
        try:
            return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
        except ValueError:
            pass
    return (0.96, 0.62, 0.04)


def _wrap_text_cjk(text: str, max_units: float) -> list[str]:
    if not text:
        return ["-"]
    lines, cur, units = [], [], 0.0
    for ch in text.replace("\r", "").replace("\n", " "):
        w = 1.0 if ord(ch) > 127 else 0.54
        if units + w > max_units and cur:
            lines.append("".join(cur)); cur, units = [ch], w
        else:
            cur.append(ch); units += w
    if cur:
        lines.append("".join(cur))
    return lines


def export_annotated_pdf(doc: CachedDocument, req: ExportPdfRequest) -> bytes:
    fields = req.fields if req.fields is not None else list(doc.extractions.values())
    out_pdf = fitz.open(doc.pdf_path)
    orig_count, fname = len(out_pdf), "china-ss"

    field_target_y = {f.field_id: float(f.primary.bboxes[0][1]) for f in fields if f.status == "found" and f.primary and f.primary.bboxes}

    if req.include_highlights:
        touched: set[int] = set()
        for f_res in fields:
            ev = f_res.primary if f_res.status == "found" else None
            if not ev or not ev.page_no or not (1 <= ev.page_no <= orig_count):
                continue
            page = out_pdf[ev.page_no - 1]
            touched.add(ev.page_no - 1)
            rgb = _hex_to_rgb01(f_res.color)
            brgb = (rgb[0] * 0.72, rgb[1] * 0.72, rgb[2] * 0.72)

            for b_idx, bbox in enumerate(ev.bboxes):
                rect = fitz.Rect(bbox) & page.rect
                if rect.is_empty or rect.width < 0.5 or rect.height < 0.5:
                    continue
                sh = page.new_shape(); sh.draw_rect(rect)
                sh.finish(color=brgb, fill=rgb, fill_opacity=0.26, stroke_opacity=0.88, width=1.0); sh.commit(overlay=True)

                if req.include_labels and b_idx == 0 and page.rect.width >= 24.0 and page.rect.height >= 24.0:
                    est_w = sum(8.2 if ord(c) > 127 else 4.8 for c in f_res.field_name) + 12.0
                    tag_w, tag_h = min(est_w, max(14.0, page.rect.width - 8.0)), min(13.5, max(10.0, page.rect.height - 8.0))
                    ty0 = min(max(4.0, rect.y0 - tag_h - 1.5), page.rect.height - tag_h - 4.0)
                    tx0 = min(max(4.0, rect.x0), max(4.0, page.rect.width - tag_w - 4.0))
                    trect = fitz.Rect(tx0, ty0, tx0 + tag_w, ty0 + tag_h)
                    tsh = page.new_shape(); tsh.draw_rect(trect)
                    tsh.finish(color=brgb, fill=brgb, fill_opacity=0.92, width=0.5); tsh.commit(overlay=True)
                    page.insert_text(fitz.Point(trect.x0 + 5.0, trect.y1 - 3.3), f_res.field_name[:18], fontsize=7.5, fontname=fname, color=(1, 1, 1), overlay=True)
                    try:
                        ann = page.add_text_annot(fitz.Point(min(max(4.0, page.rect.width - 14), rect.x1 + 2), rect.y0), f"【{f_res.field_name}】\n提取值：{ev.value}\n{ev.reason}\n{ev.verification_note}".strip(), icon="Note")
                        ann.set_colors(stroke=brgb); ann.set_opacity(0.65); ann.update()
                    except Exception:
                        pass
        for pidx in touched:
            out_pdf[pidx].clean_contents()

    if req.include_cover_page:
        cover_pdf = fitz.open()
        pw, ph, mx = 595.28, 841.89, 42.0
        cw, now_s = pw - 2 * mx, datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        pending_links: list[tuple[int, fitz.Rect, int, float]] = []

        def _new_cov(first: bool) -> tuple[fitz.Page, float]:
            p = cover_pdf.new_page(width=pw, height=ph)
            sh = p.new_shape(); sh.draw_rect(fitz.Rect(0, 0, pw, 86 if first else 48))
            sh.finish(fill=(0.11, 0.16, 0.24), color=(0.11, 0.16, 0.24)); sh.commit()
            if first:
                p.insert_text(fitz.Point(mx, 36), req.title or "关键要素提取摘要", fontsize=18, fontname=fname, color=(1, 1, 1))
                meta = f"源文档：{doc.filename}  |  原文共 {orig_count} 页（数字 {doc.stats.digital_pages} / 扫描 {doc.stats.ocr_pages}）  |  生成：{now_s}"
                p.insert_text(fitz.Point(mx, 60), meta[:88], fontsize=8.5, fontname=fname, color=(0.82, 0.87, 0.94))
                p.insert_text(fitz.Point(mx, 75), "提示：点击右侧蓝色页码（如 P31）可直接跳转至原文对应高亮证据位置。", fontsize=8.0, fontname=fname, color=(0.98, 0.82, 0.42))
                yc = 104.0
            else:
                p.insert_text(fitz.Point(mx, 30), f"{req.title}（续） — {doc.filename}", fontsize=11, fontname=fname, color=(1, 1, 1))
                yc = 66.0
            th = p.new_shape(); th.draw_rect(fitz.Rect(mx, yc, mx + cw, yc + 24))
            th.finish(fill=(0.94, 0.96, 0.98), color=(0.84, 0.87, 0.91), width=0.6); th.commit()
            p.insert_text(fitz.Point(mx + 12, yc + 15.5), "提取要素", fontsize=9, fontname=fname, color=(0.22, 0.28, 0.36))
            p.insert_text(fitz.Point(mx + 132, yc + 15.5), "提取结果与核验依据", fontsize=9, fontname=fname, color=(0.22, 0.28, 0.36))
            p.insert_text(fitz.Point(mx + cw - 64, yc + 15.5), "定位页码", fontsize=9, fontname=fname, color=(0.22, 0.28, 0.36))
            return p, yc + 28.0

        cur_p, y = _new_cov(True)
        found_cnt = 0
        for idx, f_res in enumerate(fields):
            ev = f_res.primary if (f_res.status == "found" and f_res.primary) else None
            valid_pno = bool(ev and ev.page_no and 1 <= ev.page_no <= orig_count)
            if ev:
                found_cnt += 1
            v_lines = _wrap_text_cjk(ev.value if ev else "（原文未检出）", 29.0)
            notes = [x for x in [ev.verification_note if ev else "", ev.reason if ev else f_res.not_found_reason] if x]
            if alt_ps := "、".join(f"P{a.page_no}" for a in f_res.alternatives if a.page_no and 1 <= a.page_no <= orig_count):
                notes.append(f"另有候选见 {alt_ps}")
            n_lines = _wrap_text_cjk(" · ".join(notes), 36.0)[:2] if notes else []

            row_h = max(36.0, 22.0 + len(v_lines) * 14.5 + len(n_lines) * 11.5)
            if y + row_h > ph - 46.0:
                cur_p, y = _new_cov(False)

            rsh = cur_p.new_shape(); rsh.draw_rect(fitz.Rect(mx, y, mx + cw, y + row_h))
            rsh.finish(fill=(1, 1, 1) if idx % 2 == 0 else (0.985, 0.99, 0.995), color=(0.88, 0.90, 0.93), width=0.5); rsh.commit()
            rgb = _hex_to_rgb01(f_res.color)
            dsh = cur_p.new_shape(); dsh.draw_circle(fitz.Point(mx + 12, y + 16), 3.6); dsh.finish(fill=rgb, color=rgb); dsh.commit()

            for ni, nl in enumerate(_wrap_text_cjk(f_res.field_name, 9.5)[:2]):
                cur_p.insert_text(fitz.Point(mx + 22, y + 19 + ni * 13.5), nl, fontsize=9.5, fontname=fname, color=(0.12, 0.16, 0.22))
            vy = y + 19.0
            for vl in v_lines:
                cur_p.insert_text(fitz.Point(mx + 132, vy), vl, fontsize=10.0, fontname=fname, color=(0.08, 0.11, 0.16) if ev else (0.55, 0.58, 0.64)); vy += 14.5
            for nl in n_lines:
                sc = (0.76, 0.35, 0.05) if (ev and ev.verification_status == "warning") else (0.42, 0.47, 0.54)
                cur_p.insert_text(fitz.Point(mx + 132, vy + 1.0), nl, fontsize=7.8, fontname=fname, color=sc); vy += 11.5

            if valid_pno and ev and ev.page_no:
                brect = fitz.Rect(mx + cw - 64, y + 9.0, mx + cw - 14, y + 28.0)
                bsh = cur_p.new_shape(); bsh.draw_rect(brect); bsh.finish(fill=(0.91, 0.95, 1.0), color=(0.15, 0.39, 0.92), width=0.8); bsh.commit()
                cur_p.insert_text(fitz.Point(brect.x0 + 11, brect.y1 - 5.5), f"P{ev.page_no}", fontsize=9.5, fontname=fname, color=(0.11, 0.31, 0.85))
                pending_links.append((len(cover_pdf) - 1, brect, ev.page_no, field_target_y.get(f_res.field_id, 60.0)))
            else:
                cur_p.insert_text(fitz.Point(mx + cw - 50, y + 20.0), "-", fontsize=9.5, fontname=fname, color=(0.6, 0.63, 0.68))
            y += row_h + 2.0

        cur_p.insert_text(fitz.Point(mx, ph - 24), f"共配置 {len(fields)} 项要素，已定位 {found_cnt} 项 · PDF 智能要素工作台自动生成", fontsize=8.0, fontname=fname, color=(0.48, 0.52, 0.58))
        for cp in cover_pdf:
            cp.clean_contents()
        cov_cnt = len(cover_pdf)
        out_pdf.insert_pdf(cover_pdf, start_at=0)
        cover_pdf.close()

        for c_idx, brect, orig_pno, ty in pending_links:
            target_idx = cov_cnt + (orig_pno - 1)
            if cov_cnt <= target_idx < len(out_pdf):
                out_pdf[c_idx].insert_link({"kind": fitz.LINK_GOTO, "from": brect, "page": target_idx, "to": fitz.Point(0, max(0.0, ty - 45.0))})
        try:
            out_pdf.set_page_labels([{"startpage": 0, "prefix": "S", "style": "D", "firstpagenum": 1}, {"startpage": cov_cnt, "prefix": "", "style": "D", "firstpagenum": 1}])
        except Exception:
            pass

    pdf_bytes = out_pdf.tobytes(garbage=2, deflate=True, deflate_images=False, deflate_fonts=False)
    out_pdf.close()
    return pdf_bytes
