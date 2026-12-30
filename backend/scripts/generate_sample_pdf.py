from __future__ import annotations

import io
from pathlib import Path

import fitz

from app.config import find_cjk_font


def _draw_page_lines(
    doc: fitz.Document,
    title: str,
    paragraphs: list[str],
    page_num_footer: int,
    font_path: str | None,
) -> fitz.Page:
    page = doc.new_page(width=595.28, height=841.89)
    fname = "cjk" if font_path else "china-s"
    if font_path:
        page.insert_font(fontname="cjk", fontfile=font_path)

    page.insert_text(fitz.Point(52, 64), title, fontsize=15, fontname=fname, color=(0.1, 0.14, 0.22))
    sh = page.new_shape()
    sh.draw_line(fitz.Point(52, 74), fitz.Point(543, 74))
    sh.finish(color=(0.78, 0.82, 0.88), width=0.8)
    sh.commit()

    y = 104.0
    for para in paragraphs:
        if para == "":
            y += 12.0
            continue
        # Simple CJK line wrapping
        max_w = 42.0
        cur: list[str] = []
        w = 0.0
        for ch in para:
            cw = 1.0 if ord(ch) > 127 else 0.54
            if w + cw > max_w and cur:
                page.insert_text(fitz.Point(52, y), "".join(cur), fontsize=10.5, fontname=fname, color=(0.15, 0.18, 0.22))
                y += 18.0
                cur = [ch]
                w = cw
            else:
                cur.append(ch)
                w += cw
        if cur:
            page.insert_text(fitz.Point(52, y), "".join(cur), fontsize=10.5, fontname=fname, color=(0.15, 0.18, 0.22))
            y += 20.0

    page.insert_text(
        fitz.Point(280, 812),
        f"- {page_num_footer} -",
        fontsize=9,
        fontname=fname,
        color=(0.5, 0.54, 0.6),
    )
    return page


def _build_scanned_quotation_image_page(doc: fitz.Document, font_path: str | None) -> None:
    """Create a realistic scanned-image quotation table page (no native text layer) to exercise OCR + complex table detection."""
    tmp = fitz.open()
    p = tmp.new_page(width=595.28, height=841.89)
    fname = "cjk" if font_path else "china-s"
    if font_path:
        p.insert_font(fontname="cjk", fontfile=font_path)

    p.insert_text(fitz.Point(52, 62), "附件一：分项报价汇总表（扫描盖章件）", fontsize=14, fontname=fname, color=(0.12, 0.12, 0.14))

    headers = ["序号", "分项名称", "数量", "单价（元）", "小计（元）"]
    rows = [
        ["1", "智慧园区综合管控平台软件", "1 套", "520,000.00", "520,000.00"],
        ["2", "物联网边缘采集网关及传感器", "40 台", "8,500.00", "340,000.00"],
        ["3", "数据中心机柜与网络核心设备", "2 批", "140,000.00", "280,000.00"],
        ["4", "系统集成调试与驻场实施服务", "1 项", "140,000.00", "140,000.00"],
        ["合计", "含税报价总计（人民币）", "-", "-", "1,280,000.00"],
    ]
    col_x = [52, 95, 290, 355, 445, 543]
    y = 100.0
    row_h = 30.0

    def _draw_row(cells: list[str], y0: float, is_header: bool = False) -> None:
        sh = p.new_shape()
        sh.draw_rect(fitz.Rect(col_x[0], y0, col_x[-1], y0 + row_h))
        sh.finish(fill=(0.94, 0.95, 0.97) if is_header else (1, 1, 1), color=(0.35, 0.38, 0.42), width=0.8)
        for cx in col_x[1:-1]:
            sh.draw_line(fitz.Point(cx, y0), fitz.Point(cx, y0 + row_h))
            sh.finish(color=(0.35, 0.38, 0.42), width=0.8)
        sh.commit()
        for idx, text in enumerate(cells):
            p.insert_text(fitz.Point(col_x[idx] + 6, y0 + 19), text, fontsize=9.5, fontname=fname, color=(0.1, 0.1, 0.12))

    _draw_row(headers, y, is_header=True)
    y += row_h
    for r in rows:
        _draw_row(r, y)
        y += row_h

    p.insert_text(
        fitz.Point(52, y + 28),
        "备注：本报价单含 13% 增值税专用发票，报价有效期 90 天。",
        fontsize=9.5,
        fontname=fname,
        color=(0.2, 0.2, 0.24),
    )

    # Simulated light red circular seal on bottom right
    seal = p.new_shape()
    seal.draw_circle(fitz.Point(455, y + 58), 34)
    seal.finish(color=(0.82, 0.18, 0.18), width=2.2, stroke_opacity=0.65)
    seal.commit()
    p.insert_text(fitz.Point(432, y + 61), "报价专用章", fontsize=9, fontname=fname, color=(0.82, 0.18, 0.18))

    # Rasterize to PNG and insert as pure scanned image page!
    pix = p.get_pixmap(dpi=160)
    img_bytes = pix.tobytes("png")
    tmp.close()

    scan_page = doc.new_page(width=595.28, height=841.89)
    scan_page.insert_image(scan_page.rect, stream=io.BytesIO(img_bytes).getvalue())


def generate_sample_contract_pdf(output_path: Path) -> Path:
    """
    Generate a 10-page Chinese commercial contract + tender summary PDF containing:
    - Multiple competing amounts (budget, max bid limit, tender deposit, performance bond, unit prices, final contract amount on P7)
    - Printed Table of Contents on P2
    - A pure scanned-image quotation table page on P8 (exercises dual-track OCR & complex table detection)
    - Scattered entities, delivery address, warranty, and signature page on P10
    """
    font_path = find_cjk_font()
    doc = fitz.open()

    # P1: Cover
    _draw_page_lines(
        doc,
        "智慧园区信息化系统采购与实施合同",
        [
            "",
            "合同编号：HT-2026-SH-0892",
            "项目名称：华东科创智慧园区二期综合管控平台采购与实施项目",
            "",
            "甲方（采购人）：上海星云智慧园区运营管理有限公司",
            "乙方（供应商）：杭州深蓝数字科技有限公司",
            "",
            "签订日期：2026 年 11 月 18 日",
            "签订地点：上海市浦东新区张江科学城",
        ],
        1,
        font_path,
    )

    # P2: Table of Contents
    _draw_page_lines(
        doc,
        "目  录",
        [
            "第一章 项目概况与招标控制信息 ...................................... 3",
            "第二章 技术规范与系统架构要求 ...................................... 4",
            "第三章 合同价款及支付方式 .......................................... 7",
            "附件一 分项报价汇总表（扫描件） .................................... 8",
            "第四章 交付地点、质保期与违约责任 .................................. 9",
            "第五章 签署及联系方式 ............................................. 10",
        ],
        2,
        font_path,
    )

    # P3: Bidding / Budget distractors (multi-amount test!)
    _draw_page_lines(
        doc,
        "第一章 项目概况与招标控制信息",
        [
            "1.1 本项目经公开招标确定中标单位，招标编号为 ZB-2026-0419。",
            "1.2 项目预算金额：人民币 1,450,000.00 元（财政专项资金）。",
            "1.3 本项目最高投标限价：人民币 1,350,000.00 元，超过最高投标限价的投标文件作无效标处理。",
            "1.4 投标保证金：人民币 25,000.00 元（贰万伍仟元整），投标人须于开标前汇入指定账户。",
            "1.5 采购代理机构：中诚华信国际招标咨询有限公司。",
            "1.6 开标地点：上海市静安区恒丰路 688 号华信大厦 12 层开标三室。",
            "1.7 供应商注册资本要求：投标企业实缴注册资本不得低于 10,000,000.00 元。",
        ],
        3,
        font_path,
    )

    # P4 - P6: General technical clauses (noise pages to verify pre-selection skips irrelevant pages!)
    for pno, subtitle in [
        (4, "第二章 技术规范与系统架构要求（一）"),
        (5, "第二章 技术规范与系统架构要求（二）"),
        (6, "第二章 技术规范与系统架构要求（三）"),
    ]:
        _draw_page_lines(
            doc,
            subtitle,
            [
                f"2.{pno - 3}.1 系统应支持高可用微服务集群部署，核心接口平均响应时间不超过 200 毫秒，全年可用率不低于 99.95%。",
                f"2.{pno - 3}.2 平台应满足等保三级安全规范要求，所有传输链路采用国密 SM2/SM4 加密协议，审计日志保留不少于 180 天。",
                f"2.{pno - 3}.3 硬件巡检备件参考单价为 3,200.00 元/件，超出保修范围的耗材按届时市场价另行结算。",
                f"2.{pno - 3}.4 乙方应按照甲方提供的接口规范完成与园区门禁、梯控、能耗监测及安防监控子系统的数据对接。",
                f"2.{pno - 3}.5 试运行期间出现一般性软件缺陷，乙方须在 4 小时内响应并在 24 小时内提供修复补丁。",
            ],
            pno,
            font_path,
        )

    # P7: Actual Contract Price & Payment Terms (True target page!)
    _draw_page_lines(
        doc,
        "第三章 合同价款及支付方式",
        [
            "3.1 经双方协商一致，本合同含税总金额为人民币（大写）：壹佰贰拾捌万元整（小写：¥1,280,000.00元）。",
            "3.2 上述合同总金额已包含软件许可费、硬件设备采购费、运输保险、安装调试、人员培训及税费（13% 增值税）。",
            "3.3 履约保证金：乙方应于合同生效后 5 个工作日内向甲方缴纳合同总价的 5%，即人民币 64,000.00 元作为履约保证金。",
            "3.4 付款节点：",
            "  （1）预付款：合同签订并收到合规发票后 10 个工作日内支付合同总金额的 30%，即 384,000.00 元；",
            "  （2）到货验收款：硬件全部到货且初验合格后支付 40%，即 512,000.00 元；",
            "  （3）终验款：系统终验合格后支付 25%，即 320,000.00 元；",
            "  （4）质保尾款：免费质保期满无未解决质量问题后支付剩余 5%，即 64,000.00 元。",
        ],
        7,
        font_path,
    )

    # P8: Scanned image quotation table page (pure image, zero native text)
    _build_scanned_quotation_image_page(doc, font_path)

    # P9: Delivery Address, Warranty & Liquidated Damages
    _draw_page_lines(
        doc,
        "第四章 交付地点、质保期与违约责任",
        [
            "4.1 交付/履约地址：上海市浦东新区张江高科技园区科苑路 888 号星云科创中心 B 座 5 层数据机房。",
            "4.2 交付期限：自本合同签订之日起 90 个日历日内完成全部软硬件部署、联调并具备初验条件。",
            "4.3 质保期：自系统最终验收合格之日起提供 36 个月免费质保及 7×24 小时原厂技术支持服务。",
            "4.4 违约责任：乙方每逾期交付一日，应按合同总金额的千分之三（0.3%）向甲方支付违约金，累计违约金上限不超过合同总金额的 10%。",
        ],
        9,
        font_path,
    )

    # P10: Signature & Contact Info
    _draw_page_lines(
        doc,
        "第五章 签署及联系方式",
        [
            "甲方（盖章）：上海星云智慧园区运营管理有限公司",
            "法定代表人或授权代表：陈志远",
            "甲方项目负责人：林晓雯",
            "联系电话：021-50881234",
            "通信地址：上海市浦东新区张江路 665 号星云大厦 18 层",
            "",
            "乙方（盖章）：杭州深蓝数字科技有限公司",
            "法定代表人或授权代表：周明轩",
            "乙方项目经理：赵嘉诚",
            "联系电话：0571-88996655",
            "开户银行：中国工商银行杭州高新支行",
            "通信地址：浙江省杭州市滨江区网商路 599 号深蓝科技园 3 号楼",
        ],
        10,
        font_path,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.subset_fonts()
    except Exception:
        pass
    doc.save(output_path, garbage=4, deflate=True)
    doc.close()
    return output_path


if __name__ == "__main__":
    out = Path("/tmp/sample_contract.pdf")
    generate_sample_contract_pdf(out)
    print(f"Generated sample PDF at {out}")
