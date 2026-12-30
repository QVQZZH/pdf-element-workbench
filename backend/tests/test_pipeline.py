from __future__ import annotations

import asyncio
from pathlib import Path

import fitz

from app.schemas import ExportPdfRequest, FieldInput, ModelConfig
from app.services.extractor import run_extraction_stream
from app.services.parser import parse_pdf_document
from app.services.pdf_exporter import export_annotated_pdf
from app.utils.chinese_amount import parse_arabic_amount, parse_chinese_upper_amount, verify_amount_consistency
from scripts.generate_sample_pdf import generate_sample_contract_pdf


def test_chinese_amount_verification() -> None:
    assert parse_chinese_upper_amount("壹佰贰拾捌万元整") == 1280000
    assert parse_arabic_amount("小写：¥1,280,000.00元") == 1280000

    status, note = verify_amount_consistency("人民币（大写）：壹佰贰拾捌万元整（小写：¥1,280,000.00元）")
    assert status == "verified"
    assert "一致" in note

    status_bad, note_bad = verify_amount_consistency("壹佰贰拾捌万元整（小写：¥1,290,000.00元）")
    assert status_bad == "warning"
    assert "差异" in note_bad


def test_end_to_end_parse_extract_and_export(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample_contract.pdf"
    generate_sample_contract_pdf(pdf_path)

    # Step 1: Dual-track parse (should detect 9 digital pages + 1 scanned OCR page on P8)
    doc = parse_pdf_document("doc_test", "sample_contract.pdf", pdf_path)
    assert doc.stats.total_pages == 10
    assert doc.stats.digital_pages == 9
    assert doc.stats.ocr_pages == 1
    assert doc.pages[7].source == "ocr"
    assert len(doc.toc) >= 4

    # Step 2 & 3: Local demo extraction with competing amount fields
    fields = [
        FieldInput(
            field_id="f_total",
            name="合同总金额",
            hint="含税签约总金额，排除预算金额、最高限价和保证金",
            color="#F59E0B",
        ),
        FieldInput(
            field_id="f_party_a",
            name="甲方公司名称",
            hint="采购人公司名称",
            color="#2563EB",
        ),
        FieldInput(
            field_id="f_addr",
            name="交付/履约地址",
            hint="项目交付地址",
            color="#7C3AED",
        ),
    ]

    async def _collect():
        out = {}
        async for evt in run_extraction_stream(
            doc=doc,
            fields=fields,
            model_cfg=ModelConfig(engine_mode="local_demo"),
        ):
            if evt["event"] == "field_result":
                out[evt["data"]["field_id"]] = evt["data"]
        return out

    results = asyncio.run(_collect())
    assert results["f_total"]["status"] == "found"
    assert results["f_total"]["primary"]["page_no"] == 7
    assert "1,280,000.00" in results["f_total"]["primary"]["value"]
    assert len(results["f_total"]["primary"]["bboxes"]) >= 1
    assert len(results["f_total"]["alternatives"]) >= 1  # Multi-amount alternatives detected!

    assert results["f_party_a"]["status"] == "found"
    assert "上海星云智慧园区运营管理有限公司" in results["f_party_a"]["primary"]["value"]

    assert results["f_addr"]["status"] == "found"
    assert results["f_addr"]["primary"]["page_no"] == 9

    # Step 4: Export annotated PDF with prepended summary cover page + clickable links + highlights
    exported_bytes = export_annotated_pdf(
        doc,
        ExportPdfRequest(title="测试要素摘要", include_cover_page=True, include_highlights=True),
    )
    out_pdf = fitz.open(stream=exported_bytes, filetype="pdf")
    try:
        assert len(out_pdf) == 11  # 1 cover page + 10 original pages
        import unicodedata

        cover_text = unicodedata.normalize("NFC", out_pdf[0].get_text("text"))
        assert "合同总金额" in cover_text
        assert "P7" in cover_text
        links = out_pdf[0].get_links()
        assert len(links) >= 3  # Clickable LINK_GOTO badges wired!
        assert any(lk.get("page") == 7 for lk in links)  # Cover(0) + P7(idx 6) -> physical idx 7
    finally:
        out_pdf.close()
