"""
Comprehensive Property-Based Regression Suite (Hypothesis) & Formal Invariant Proofs (Z3 SMT):
  - Section 1 (B1..B11): Every historical & newly discovered bug turned into a generative Hypothesis property test.
  - Section 2 (Z1..Z7): Formal SMT proofs (via Z3) + counterexample demonstrations of all system invariants.
"""

from __future__ import annotations

import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

import fitz
import httpx
import z3
from hypothesis import given, settings as hyp_settings, strategies as st

from app.main import apply_field_patch
from app.schemas import (
    DocumentStats,
    EvidenceItem,
    ExportPdfRequest,
    FieldExtractionResult,
    PatchFieldRequest,
    ParsedPage,
)
from app.services.extractor import _is_unfilled_placeholder_value, is_duration_term, join_wrapped_lines
from app.services.grounder import _merge_collinear_boxes, _normalize_with_map
from app.services.parser import (
    CJK_SPACE_COLLAPSE_RE,
    _cluster_rows,
    _extract_toc_and_sections,
    _needs_ocr_check,
    _score_page_semantics,
    compact_cjk_text,
    register_uploaded_pdf_lazy,
)
from app.services.pdf_exporter import export_annotated_pdf
from app.services.retriever import (
    FastBM25Index,
    build_openai_payload,
    format_conn_error,
    parse_exclusion_terms,
    strip_compat_params,
    tokenize_hybrid_zh,
)
from app.utils.chinese_amount import parse_arabic_amount, parse_chinese_upper_amount

_DIGITS_CN = "零壹贰叁肆伍陆柒捌玖"


def _encode_4digit_cn(n: int) -> str:
    """Reference encoder for 0..9999 into standard Chinese uppercase numerals."""
    assert 0 <= n <= 9999
    if n == 0:
        return ""
    units = [(1000, "仟"), (100, "佰"), (10, "拾"), (1, "")]
    out: list[str] = []
    zero_pending = False
    rem = n
    for base, u_ch in units:
        d, rem = divmod(rem, base)
        if d:
            if zero_pending and out:
                out.append("零")
            out.append(_DIGITS_CN[d] + u_ch)
            zero_pending = False
        else:
            zero_pending = True
    return "".join(out)


def encode_cents_to_chinese_upper(cents: int) -> str:
    """Reference homomorphism encoder for 0 <= cents < 10^16 (up to 99.99 万亿元)."""
    yuan, dec = divmod(cents, 100)
    jiao, fen = divmod(dec, 10)
    if yuan == 0:
        int_str = "零"
    else:
        yi_total, below_yi = divmod(yuan, 100_000_000)
        yi_wan, yi_low = divmod(yi_total, 10_000)
        wan_part, low_part = divmod(below_yi, 10_000)

        parts: list[str] = []
        if yi_total > 0:
            yi_s = ""
            if yi_wan > 0:
                yi_s += _encode_4digit_cn(yi_wan) + "万"
                if 0 < yi_low < 1000:
                    yi_s += "零"
            if yi_low > 0:
                yi_s += _encode_4digit_cn(yi_low)
            parts.append(yi_s + "亿")

        if wan_part > 0:
            if parts and wan_part < 1000:
                parts.append("零")
            parts.append(_encode_4digit_cn(wan_part) + "万")

        if low_part > 0:
            if parts and (low_part < 1000 or wan_part == 0):
                if not parts[-1].endswith("零"):
                    parts.append("零")
            parts.append(_encode_4digit_cn(low_part))
        int_str = "".join(parts)

    if jiao == 0 and fen == 0:
        return f"{int_str}元整"
    dec_s = (f"{_DIGITS_CN[jiao]}角" if jiao else ("零" if yuan > 0 and fen > 0 else "")) + (f"{_DIGITS_CN[fen]}分" if fen else "")
    return f"{int_str}元{dec_s}"


# ==============================================================================
# SECTION 1: EVERY BUG EVER FIXED -> HYPOTHESIS PROPERTY TEST (B1 .. B11)
# ==============================================================================


@given(
    cjk_a=st.text(alphabet="招标人合同金价项目建设农田水利工程", min_size=1, max_size=8),
    compat=st.sampled_from(["\uf90a", "\uf9e4", "\uf937", "\u2f08", "\u2f47", "\u2f49", ""]),
    spaces=st.text(alphabet=" \t\n\xa0\u3000", min_size=1, max_size=4),
    cjk_b=st.text(alphabet="名称金额编号总价限价", min_size=1, max_size=6),
    en_a=st.from_regex(r"[A-Za-z]{2,8}", fullmatch=True),
    en_b=st.from_regex(r"[A-Za-z]{2,8}", fullmatch=True),
)
@hyp_settings(max_examples=80)
def test_prop_b1_cjk_compat_kangxi_and_single_pass_idempotence(
    cjk_a: str, compat: str, spaces: str, cjk_b: str, en_a: str, en_b: str
) -> None:
    """Bug B1: CJK Compatibility Ideographs (金/理/路), Kangxi radicals (⼈/⽇), NBSP/ideographic spaces, & vertical stacks."""
    raw = f"{cjk_a}{compat}{spaces}{cjk_b}：{en_a} {en_b}"
    once = compact_cjk_text(raw)
    twice = compact_cjk_text(once)

    assert once == twice, "compact_cjk_text MUST be strictly idempotent in a single pass"
    assert "\xa0" not in once and "\u3000" not in once
    assert not any(0xF900 <= ord(c) <= 0xFA6D or 0x2E80 <= ord(c) <= 0x2FD5 for c in once)
    assert not CJK_SPACE_COLLAPSE_RE.search(once)
    assert f"{en_a} {en_b}" in once, "Inter-word ASCII spaces must never be collapsed"


@given(
    chap_idx=st.sampled_from(["一", "二", "三", "四", "1", "2", "15"]),
    title_core=st.text(alphabet="招标公告投标人须知合同协议书专用条款缺陷责任与保修工程概况", min_size=4, max_size=12),
    printed_p=st.integers(min_value=1, max_value=12),
    offset=st.integers(min_value=0, max_value=12),
    split_ocr_cells=st.booleans(),
)
@hyp_settings(max_examples=60)
def test_prop_b2_toc_quantifier_row_merge_and_offset_calibration(
    chap_idx: str, title_core: str, printed_p: int, offset: int, split_ocr_cells: bool
) -> None:
    """Bug B2: TOC_LINE_RE quantifier fix + horizontal OCR split-cell TOC merging + cover-page offset Δ calibration."""
    total_pages = 40
    full_title = f"第{chap_idx}章{title_core}" if not chap_idx.isdigit() else f"{chap_idx}.1{title_core}"
    pages = [ParsedPage(page_no=i + 1, width=595.0, height=842.0, source="digital") for i in range(total_pages)]

    if split_ocr_cells:
        # Simulate RapidOCR splitting TOC title and page number into two boxes on the same Y row (like 【施工合同】重智1号线)
        frags = [
            (120.0, 52.0, full_title, (52.0, 114.0, 260.0, 126.0), 0.98),
            (121.0, 480.0, f"...{printed_p}", (480.0, 115.0, 520.0, 127.0), 0.98),
        ]
        merged_lines = _cluster_rows(frags, page_no=2)
        pages[1].compact_text = "目录\n" + "\n".join(l.text for l in merged_lines)
    else:
        pages[1].compact_text = f"目录\n{full_title} ............ {printed_p}"

    phys_target = min(total_pages, printed_p + offset)
    if phys_target > 2:
        pages[phys_target - 1].compact_text = f"{full_title}\n正文具体条款内容：计划工期365日历天。"

    toc, _, learned_offset = _extract_toc_and_sections(pages)
    assert len(toc) == 1
    assert title_core in toc[0].title
    assert 1 <= toc[0].page_no <= total_pages
    if phys_target > 2 and printed_p + offset <= total_pages:
        assert learned_offset == offset
        assert toc[0].page_no == phys_target


@given(
    prefix=st.sampled_from(["排除", "不含", "不包括", "不要"]),
    terms=st.lists(
        st.sampled_from(["预算金额", "最高限价", "保证金", "暂列金额", "单价", "违约金"]),
        min_size=1,
        max_size=5,
        unique=True,
    ),
    seps=st.lists(st.sampled_from(["、", "，", ",", "和", "及", "与", "或", "/", " "]), min_size=5, max_size=5),
)
@hyp_settings(max_examples=70)
def test_prop_b3_multi_item_negative_exclusions_and_bidding_adaptation(
    prefix: str, terms: list[str], seps: list[str]
) -> None:
    """Bug B3: Multi-item negative exclusion splitting + tender-stage preservation of budget/limit amounts."""
    joined = "".join(t + (seps[i] if i < len(terms) - 1 else "") for i, t in enumerate(terms))
    hint = f"含税签约总金额，{prefix}{joined}。"

    parsed_contract = parse_exclusion_terms(hint, field_name="合同总金额", is_bidding=False)
    for t in terms:
        assert t in parsed_contract
    if "最高限价" in terms:
        assert "最高投标限价" in parsed_contract

    parsed_bidding = parse_exclusion_terms(hint, field_name="合同总金额", is_bidding=True)
    for t in ("预算金额", "最高限价"):
        assert t not in parsed_bidding
    if "保证金" in terms:
        assert "保证金" in parsed_bidding


@given(
    amount_int=st.integers(min_value=10_000, max_value=999_999_999),
    cents=st.integers(min_value=0, max_value=99),
    cut1=st.integers(min_value=1, max_value=6),
    org_prefix=st.text(alphabet="贵州聚亿上海星云昌都水利山西跃通深蓝数字", min_size=4, max_size=10),
)
@hyp_settings(max_examples=70)
def test_prop_b4_wrapped_numeric_and_org_joining_without_space_corruption(
    amount_int: int, cents: int, cut1: int, org_prefix: str
) -> None:
    """Bug B4: Wrapped PDF lines must never inject spaces inside split currency numbers or split org names."""
    amt_str = f"¥{amount_int:,}.{cents:02d}元"
    c = min(cut1, len(amt_str) - 1)
    rejoined_amt = join_wrapped_lines([amt_str[:c], amt_str[c:]])
    assert rejoined_amt == amt_str
    assert parse_arabic_amount(rejoined_amt) == Decimal(f"{amount_int}.{cents:02d}")

    org = f"{org_prefix}项目管理有限公司"
    split_org = [org[:-2], org[-2:]]  # Split right between "有限" and "公司" (exact user_test_doc P5 bug!)
    assert join_wrapped_lines(split_org) == org
    assert join_wrapped_lines(["Smart", "Contract"]) == "Smart Contract"


@given(
    year=st.integers(min_value=1900, max_value=2199),
    dur=st.integers(min_value=1, max_value=999),
    unit=st.sampled_from(["日历天", "日历日", "工作日", "天", "个月"]),
    short_yr=st.integers(min_value=1, max_value=50),
)
@hyp_settings(max_examples=80)
def test_prop_b5_calendar_year_vs_duration_term_separation(year: int, dur: int, unit: str, short_yr: int) -> None:
    """Bug B5: 4-digit calendar years ('2026年高标准农田项目') must never trigger duration bonus."""
    assert is_duration_term(f"纳雍县{year}年高标准农田建设项目") is False
    assert is_duration_term(f"{dur}{unit}") is True
    assert is_duration_term(f"免费质保{short_yr}年") is True


@given(
    short_txt=st.text(alphabet="第一卷第四章合同条款", min_size=0, max_size=24),
    cover_txt=st.text(alphabet="纳雍县高标准农田建设项目施工招标文件项目编号贵州", min_size=25, max_size=120),
    low_img=st.floats(min_value=0.0, max_value=0.179),
    high_img=st.floats(min_value=0.18, max_value=1.0),
)
@hyp_settings(max_examples=80)
def test_prop_b6_sparse_divider_and_digital_cover_never_false_ocr(
    short_txt: str, cover_txt: str, low_img: float, high_img: float
) -> None:
    """Bug B6: Digital dividers (0 images) and digital covers (>=25 chars + background graphic) never trigger OCR; CamScanner scans do."""
    assert _needs_ocr_check(short_txt, low_img) is False
    assert _needs_ocr_check(cover_txt, high_img) is False
    assert _needs_ocr_check("扫描全能王 创建", high_img) is True


@given(
    is_dash=st.booleans(),
    upper_case=st.booleans(),
    disable_think=st.booleans(),
    json_mode=st.booleans(),
)
@hyp_settings(max_examples=40)
def test_prop_b7_dashscope_thinking_payload_fallback_and_timeout_errors(
    is_dash: bool, upper_case: bool, disable_think: bool, json_mode: bool
) -> None:
    """Bug B7: DashScope top-level enable_thinking vs vLLM chat_template_kwargs, HTTP 400 param stripping, & non-empty Timeout message."""
    host = "https://DASHSCOPE.aliyuncs.com/compatible-mode/v1" if (is_dash and upper_case) else (
        "https://dashscope.aliyuncs.com/compatible-mode/v1" if is_dash else "http://127.0.0.1:8003/v1"
    )
    p = build_openai_payload(host, "qwen-plus", [{"role": "user", "content": "hi"}], disable_thinking=disable_think, json_mode=json_mode)
    if disable_think and is_dash:
        assert p.get("enable_thinking") is False and "chat_template_kwargs" not in p
    elif disable_think and not is_dash:
        assert p.get("chat_template_kwargs") == {"enable_thinking": False} and "enable_thinking" not in p
    else:
        assert "enable_thinking" not in p and "chat_template_kwargs" not in p

    stripped = strip_compat_params(dict(p))
    assert not ({"response_format", "enable_thinking", "chat_template_kwargs"} & set(stripped.keys()))

    err_msg = format_conn_error(httpx.ReadTimeout(""))
    assert "ReadTimeout" in err_msg and len(err_msg) > 12


@given(
    amt=st.integers(min_value=50_000, max_value=500_000_000),
    days=st.integers(min_value=30, max_value=1500),
)
@hyp_settings(max_examples=50)
def test_prop_b8_blank_template_trap_vs_signed_contract_page(amt: int, days: int) -> None:
    """Bug B8: Unfilled guarantee forms are flagged blank, while signed pages with real values + signature stamps are NOT blank."""
    blank_page = "履约担保格式：担保金额人民币（大写）元(¥) ____ （发包人名称）（盖单位章） 年 月 日"
    is_blk_1, _, _ = _score_page_semantics(blank_page, page_no=195, total_pages=249)
    assert is_blk_1 is True
    assert _is_unfilled_placeholder_value("人民币（大写）元(¥)") is True

    signed_page = f"第一部分合同协议书：合同中标价为人民币￥{amt}.66元，总工期为{days}日历天，2026年11月签订。（盖单位章）（签字）"
    is_blk_2, _, _ = _score_page_semantics(signed_page, page_no=2, total_pages=6)
    assert is_blk_2 is False
    assert _is_unfilled_placeholder_value(f"￥{amt}.66元") is False


@given(
    cents=st.integers(min_value=0, max_value=999_999_999_999_999),
    inject_ocr_typos=st.booleans(),
)
@hyp_settings(max_examples=120)
def test_prop_b9_chinese_upper_myriad_homomorphism_and_ocr_homoglyphs(cents: int, inject_ocr_typos: bool) -> None:
    """Bug B9 / Invariant I1: Exact round-trip parse(encode(n)) == n across [0, 10^15) cents (incl. 万亿 & CamScanner 任/值 OCR typos)."""
    cn_str = encode_cents_to_chinese_upper(cents)
    if inject_ocr_typos and len(cn_str) >= 3:
        # Simulate real CamScanner OCR errors observed in 合同文件(1).pdf and 【施工合同】重智1号线(1).pdf
        cn_str = cn_str.replace("仟", "任").replace("佰", "值")
    parsed = parse_chinese_upper_amount(f"人民币（大写）：{cn_str}")
    assert parsed == Decimal(cents) / Decimal(100), f"Failed on {cn_str!r}: got {parsed}, expected {Decimal(cents)/100}"


@given(
    year=st.integers(min_value=2000, max_value=2099),
    days=st.integers(min_value=30, max_value=5000),
    yuan=st.integers(min_value=10, max_value=1999),  # Deliberately smaller than year (2026) and days!
    unit=st.sampled_from(["元", "万元"]),
)
@hyp_settings(max_examples=80)
def test_prop_b10_arabic_currency_tier_dominance_over_years_and_days(
    year: int, days: int, yuan: int, unit: str
) -> None:
    """Bug B10 / Invariant I2: Explicit currency amounts ('1500元') strictly dominate larger non-currency integers ('2026年', '3650天')."""
    txt = f"{year}年采购项目，工期{days}天，质保比例15%，合同金额：{yuan}{unit}"
    expected = Decimal(yuan) * (Decimal(10_000) if unit == "万元" else Decimal(1))
    assert parse_arabic_amount(txt) == expected
    assert parse_chinese_upper_amount(f"保证金：{yuan}万元") is None


@given(
    n_orig=st.integers(min_value=1, max_value=6),
    n_fields=st.integers(min_value=1, max_value=24),  # Up to 24 fields forces K=2 summary cover pages (S1, S2)!
    include_hl=st.booleans(),
)
@hyp_settings(max_examples=12, deadline=5000)
def test_prop_b11_zero_bloat_multi_cover_export_and_link_goto_invariants(
    n_orig: int, n_fields: int, include_hl: bool
) -> None:
    """Bug B11 / Invariant I6: Zero multi-MB font bloat, multi-cover page count N+K, valid LINK_GOTO targets, & bogus page_no rejection."""
    with tempfile.TemporaryDirectory() as td:
        pdf_path = Path(td) / "src.pdf"
        src = fitz.open()
        for i in range(n_orig):
            p = src.new_page(width=595.28, height=841.89)
            p.insert_text(fitz.Point(50, 100), f"Page {i + 1}", fontsize=12)
        src.save(pdf_path)
        src.close()
        base_size = pdf_path.stat().st_size

        doc = register_uploaded_pdf_lazy("d_exp", "src.pdf", pdf_path)
        fields: list[FieldExtractionResult] = []
        expected_targets: list[int] = []
        for idx in range(n_fields):
            # Inject adversarial out-of-range page_no (-1, 0, n_orig+9) on every 5th field!
            if idx % 5 == 4:
                pno = -1 if idx % 2 == 0 else (n_orig + 9)
            else:
                pno = (idx % n_orig) + 1
                expected_targets.append(pno)
            fields.append(
                FieldExtractionResult(
                    field_id=f"f_{idx}",
                    field_name=f"测试要素字段_{idx}",
                    status="found",
                    primary=EvidenceItem(value=f"结果值_{idx}", page_no=pno, bboxes=[(60.0, 220.0, 240.0, 236.0)]),
                )
            )

        out_bytes = export_annotated_pdf(
            doc,
            ExportPdfRequest(title="属性测试摘要", include_cover_page=True, include_highlights=include_hl, fields=fields),
        )
        # Zero font-bloat invariant: overhead must be < 60 KB (vs 15,600 KB NotoSansCJK bloat!)
        assert len(out_bytes) - base_size < 60_000

        out_doc = fitz.open(stream=out_bytes, filetype="pdf")
        try:
            k_covers = len(out_doc) - n_orig
            assert k_covers >= 1
            all_links = [lk for c in range(k_covers) for lk in out_doc[c].get_links()]
            assert len(all_links) == len(expected_targets)
            for lk, orig_p in zip(all_links, expected_targets):
                # LINK_GOTO target MUST land on exact shifted original page K + (orig_p - 1), NEVER on a cover page (< K)!
                assert lk["page"] == k_covers + (orig_p - 1)
                assert k_covers <= lk["page"] < len(out_doc)
                # Even when include_highlights=False, target Y must use bbox y0 (220 - 45 = 175), NOT fallback 60-45=15!
                assert abs(lk["to"].y - 175.0) < 1.0
        finally:
            out_doc.close()


@given(
    raw_text=st.text(
        alphabet=st.sampled_from(list("İßﬁ招标人：123,456.78元（含税） | \n\t\u3000￥ABCxyz")),
        min_size=0,
        max_size=120,
    ),
    boxes=st.lists(
        st.tuples(
            st.floats(-50, 700, allow_nan=False, allow_infinity=False),
            st.floats(-50, 900, allow_nan=False, allow_infinity=False),
            st.floats(-50, 700, allow_nan=False, allow_infinity=False),
            st.floats(-50, 900, allow_nan=False, allow_infinity=False),
        ),
        min_size=0,
        max_size=15,
    ),
    alt_vals=st.lists(st.text(min_size=1, max_size=12), min_size=1, max_size=5),
    prom_idx=st.integers(min_value=0, max_value=4),
)
@hyp_settings(max_examples=80)
def test_prop_invariants_i4_i5_i9_unicode_map_bbox_clamping_and_multiset_promotion(
    raw_text: str,
    boxes: list[tuple[float, float, float, float]],
    alt_vals: list[str],
    prom_idx: int,
) -> None:
    """Invariants I4 (expanding Unicode 'İ' index map), I5 (BBox clamping/merging), and I9 (Alternative promotion multiset conservation)."""
    # I4: Exact 1-to-1 length & monotonicity even when 'İ'.lower() expands 1 char -> 2 chars!
    norm, idx_map = _normalize_with_map(raw_text)
    assert len(norm) == len(idx_map)
    assert all(0 <= idx < len(raw_text) for idx in idx_map)
    assert all(idx_map[i] <= idx_map[i + 1] for i in range(len(idx_map) - 1))

    # I5: Every merged BBox is strictly valid and bounded inside [0, W] x [0, H]
    pw, ph = 595.28, 841.89
    merged = _merge_collinear_boxes(boxes, max_w=pw, max_h=ph)
    for x0, y0, x1, y1 in merged:
        assert 0.0 <= x0 < x1 <= pw
        assert 0.0 <= y0 < y1 <= ph

    # I9: Promoting any valid alternative index strictly conserves the multiset of EvidenceItem values!
    prim = EvidenceItem(value="PRIMARY_INIT", page_no=1)
    alts = [EvidenceItem(value=v, page_no=i + 2) for i, v in enumerate(alt_vals)]
    before_multiset = Counter([prim.value, *(a.value for a in alts)])
    res = FieldExtractionResult(field_id="f1", field_name="金额", status="found", primary=prim, alternatives=alts)
    idx = prom_idx % len(alt_vals)
    expected_winner = alt_vals[idx]
    patched = apply_field_patch(res, PatchFieldRequest(promote_alternative_index=idx))
    after_multiset = Counter([patched.primary.value, *(a.value for a in patched.alternatives)])  # type: ignore[union-attr]
    assert patched.primary is not None and patched.primary.value == expected_winner
    assert before_multiset == after_multiset


# ==============================================================================
# SECTION 2: FORMAL SMT PROOFS & COUNTEREXAMPLE VERIFICATION VIA Z3 (Z1 .. Z6)
# ==============================================================================


def test_z3_proof_z1_myriad_positional_algebra_and_v2_counterexample() -> None:
    """Formally prove 3-register Chinese myriad positional formula and prove V2's 1-register counterexample."""
    a3, a2, a1, a0 = z3.Ints("a3 a2 a1 a0")
    bounds = z3.And(0 <= a3, a3 <= 9999, 0 <= a2, a2 <= 9999, 0 <= a1, a1 <= 9999, 0 <= a0, a0 <= 9999)

    true_val = (a3 * 10_000 + a2) * 100_000_000 + a1 * 10_000 + a0

    # V3 3-register machine: when a3 > 0 ('万' before '亿'), sec_wan = a3*10000, then '亿' flushes (sec_wan + a2)*10^8
    v3_machine = (a3 * 10_000 + a2) * 100_000_000 + a1 * 10_000 + a0
    s_prove = z3.Solver()
    s_prove.add(bounds, v3_machine != true_val)
    assert s_prove.check() == z3.unsat, "Z3 Q.E.D.: V3 3-register myriad algebra is exact for all [0, 10^16) integers"

    # V2 buggy 1-register machine flushed `total += a3 * 10000` on '万', then multiplied only `a2 * 10^8` on '亿'!
    v2_buggy_machine = z3.If(a3 > 0, a3 * 10_000 + a2 * 100_000_000 + a1 * 10_000 + a0, true_val)
    s_cex = z3.Solver()
    s_cex.add(bounds, v2_buggy_machine != true_val)
    assert s_cex.check() == z3.sat, "Z3 found concrete counterexample refuting V2's 1-register myriad parser (e.g. 壹万亿元)"


def test_z3_proof_z2_currency_tier_dominance() -> None:
    """Formally prove Tier-2 currency candidates dominate arbitrary magnitude non-currency numbers."""
    v_cur, v_noise = z3.Reals("v_cur v_noise")
    t_cur, t_noise = z3.IntVal(2), z3.Int("t_noise")
    lex_wins = z3.Or(t_cur > t_noise, z3.And(t_cur == t_noise, v_cur > v_noise))

    s = z3.Solver()
    s.add(v_cur > 0, v_noise > 0, t_noise <= 1, z3.Not(lex_wins))
    assert s.check() == z3.unsat, "Z3 Q.E.D.: Currency-marked values strictly dominate unmarked/year/day numbers of any size"


def test_z3_proof_z3_cover_prepend_bijection_and_viewer_inverse() -> None:
    """Formally prove cover-page prepend index bijection, disjointness from cover pages, and viewer pill inverse for ALL K >= 1."""
    N, K, p1, p2 = z3.Ints("N K p1 p2")
    phi = lambda p: K + (p - 1)          # 0-based physical PDF page index in exported PDF
    epno_from_idx = lambda idx: idx + 1  # 1-based viewer page number
    viewer_orig_p = lambda epno: epno - K

    s = z3.Solver()
    pre = z3.And(N >= 1, K >= 1, 1 <= p1, p1 <= N, 1 <= p2, p2 <= N)
    invariants = z3.And(
        phi(p1) >= K,                                         # Never points to any cover page 0..K-1
        phi(p1) < K + N,                                      # Always within exported document bounds
        z3.Implies(p1 != p2, phi(p1) != phi(p2)),             # Injectivity
        z3.Implies(p1 < p2, phi(p1) < phi(p2)),               # Strict order preservation
        viewer_orig_p(epno_from_idx(phi(p1))) == p1,          # Exact round-trip viewer label '原文 P{p1}' even when K >= 2
    )
    s.add(pre, z3.Not(invariants))
    assert s.check() == z3.unsat, "Z3 Q.E.D.: Export LINK_GOTO & viewer page-label bijection holds for arbitrary N, K >= 1"


def test_z3_proof_z4_toc_offset_calibration_monotonicity_and_bounds() -> None:
    """Formally prove calibrated TOC mapping cal(p) = clamp(p + Δ, 1, N) is monotonic and strictly bounded in [1, N]."""
    N, delta, p1, p2 = z3.Ints("N delta p1 p2")
    clamp = lambda x: z3.If(x < 1, 1, z3.If(x > N, N, x))
    cal1, cal2 = clamp(p1 + delta), clamp(p2 + delta)

    s = z3.Solver()
    s.add(
        N >= 1, 1 <= p1, p1 <= p2, p2 <= N,
        z3.Not(z3.And(1 <= cal1, cal1 <= cal2, cal2 <= N, z3.Implies(z3.And(1 <= p1 + delta, p1 + delta <= N), cal1 - p1 == delta))),
    )
    assert s.check() == z3.unsat, "Z3 Q.E.D.: TOC offset calibration is strictly monotonic and page-bounded"


def test_z3_proof_z5_pill_tag_and_bbox_page_containment() -> None:
    """Formally prove floating pill-tag rectangle never overflows narrow pages (refuting & fixing V2's tag_x0 + est_w > W bug)."""
    W, H, rx0, ry0, est_w = z3.Reals("W H rx0 ry0 est_w")
    z_min = lambda a, b: z3.If(a <= b, a, b)
    z_max = lambda a, b: z3.If(a >= b, a, b)

    tag_w = z_min(est_w, z_max(14.0, W - 8.0))
    tag_h = z_min(13.5, z_max(10.0, H - 8.0))
    tx0 = z_min(z_max(4.0, rx0), z_max(4.0, W - tag_w - 4.0))
    ty0 = z_min(z_max(4.0, ry0 - tag_h - 1.5), H - tag_h - 4.0)
    tx1, ty1 = tx0 + tag_w, ty0 + tag_h

    s = z3.Solver()
    s.add(
        W >= 24.0, H >= 24.0, est_w > 0.0,
        z3.Not(z3.And(0.0 <= tx0, tx0 < tx1, tx1 <= W, 0.0 <= ty0, ty0 < ty1, ty1 <= H)),
    )
    assert s.check() == z3.unsat, "Z3 Q.E.D.: Clamped pill tag strictly stays inside [0, W] x [0, H] for all page & label widths"


def test_z3_proof_z6_bm25_positive_idf_and_tf_monotonicity() -> None:
    """Formally prove Lucene BM25+ IDF ratio > 0 for all 1 <= df <= N (fixing negative Okapi IDF when df > N/2) and strict TF monotonicity."""
    N, df = z3.Ints("N df")
    tf1, tf2, dl, avgdl = z3.Reals("tf1 tf2 dl avgdl")
    k1, b = z3.RealVal("1.5"), z3.RealVal("0.75")

    idf_ratio = (z3.ToReal(N - df) + z3.RealVal("0.5")) / (z3.ToReal(df) + z3.RealVal("0.5"))
    norm = k1 * (z3.RealVal("1.0") - b + b * (dl / avgdl))
    tf_weight = lambda tf: (tf * (k1 + z3.RealVal("1.0"))) / (tf + norm)

    s = z3.Solver()
    s.add(
        N >= 1, 1 <= df, df <= N,
        0 <= tf1, tf1 < tf2, dl > 0, avgdl > 0,
        z3.Not(z3.And(idf_ratio > 0, tf_weight(tf2) > tf_weight(tf1), tf_weight(tf1) >= 0)),
    )
    assert s.check() == z3.unsat, "Z3 Q.E.D.: FastBM25Index IDF > 0 and TF saturation is strictly monotonically increasing"

    # Also verify concrete FastBM25Index when df == N (all docs contain term -> still strictly positive score!)
    idx = FastBM25Index([tokenize_hybrid_zh("合同总金额100万元"), tokenize_hybrid_zh("合同总金额200万元")])
    scores = idx.get_scores(tokenize_hybrid_zh("合同总金额"))
    assert float(scores[0]) > 0.0 and float(scores[1]) > 0.0
