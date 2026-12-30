from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation


CN_NUM = {
    "零": 0, "〇": 0, "壹": 1, "一": 1, "贰": 2, "貳": 2, "二": 2, "两": 2,
    "叁": 3, "參": 3, "三": 3, "肆": 4, "四": 4, "伍": 5, "五": 5,
    "陆": 6, "陸": 6, "六": 6, "柒": 7, "七": 7, "捌": 8, "八": 8,
    "玖": 9, "九": 9,
}
CN_UNIT = {
    "拾": 10, "十": 10, "佰": 100, "百": 100, "仟": 1000, "千": 1000,
    "万": 10_000, "萬": 10_000, "亿": 100_000_000, "億": 100_000_000,
}

CN_AMOUNT_RE = re.compile(
    r"([零〇壹贰貳叁參肆伍陆陸柒捌玖拾佰仟万萬亿億]+[元圆](?:[零〇壹贰貳叁參肆伍陆陸柒捌玖角分整正]*))"
)
ARABIC_AMOUNT_RE = re.compile(
    r"(?:(?:人民币|RMB|CNY|¥|￥)\s*)?(\d{1,3}(?:,\d{3})+(?:\.\d{1,4})?|\d+(?:\.\d{1,4})?)\s*(万元|万|元|亿元|亿)?"
)


def parse_chinese_upper_amount(text: str) -> Decimal | None:
    """Convert Chinese uppercase currency (e.g. '壹佰贰拾捌万元整') to Decimal yuan."""
    m = CN_AMOUNT_RE.search(text)
    if not m:
        return None
    raw = m.group(1).replace("圆", "元").replace("整", "").replace("正", "")
    if "元" not in raw:
        return None

    int_part, dec_part = raw.split("元", 1)
    total = Decimal(0)
    section = 0
    num = 0
    for ch in int_part:
        if ch in CN_NUM:
            num = CN_NUM[ch]
        elif ch in CN_UNIT:
            unit = CN_UNIT[ch]
            if unit in (10_000, 100_000_000):
                section = (section + num) * unit
                total += Decimal(section)
                section = 0
                num = 0
            else:
                if num == 0 and unit == 10:
                    num = 1
                section += num * unit
                num = 0
    total += Decimal(section + num)

    jiao_m = re.search(r"([零〇壹贰貳叁參肆伍陆陸柒捌玖])角", dec_part)
    fen_m = re.search(r"([零〇壹贰貳叁參肆伍陆陸柒捌玖])分", dec_part)
    if jiao_m:
        total += Decimal(CN_NUM[jiao_m.group(1)]) * Decimal("0.1")
    if fen_m:
        total += Decimal(CN_NUM[fen_m.group(1)]) * Decimal("0.01")
    return total


def parse_arabic_amount(text: str) -> Decimal | None:
    """Extract primary Arabic currency value normalized to yuan."""
    best: Decimal | None = None
    for m in ARABIC_AMOUNT_RE.finditer(text):
        num_str = m.group(1).replace(",", "")
        unit = m.group(2) or ""
        try:
            val = Decimal(num_str)
        except InvalidOperation:
            continue
        if unit in ("万元", "万"):
            val *= Decimal(10_000)
        elif unit in ("亿元", "亿"):
            val *= Decimal(100_000_000)
        # Prefer values with explicit currency markers or decimals/commas
        has_marker = bool(unit) or "," in m.group(1) or "." in m.group(1) or any(
            sym in m.group(0) for sym in ("¥", "￥", "RMB", "人民币")
        )
        if has_marker and (best is None or val > best):
            best = val
        elif best is None:
            best = val
    return best


def verify_amount_consistency(value_text: str, quote_text: str = "") -> tuple[str, str]:
    """
    Verify consistency between Chinese uppercase and Arabic lowercase currency amounts.
    Returns (status, note): status in {"verified", "warning", "unverified"}.
    """
    combined = f"{value_text} {quote_text}"
    cn_val = parse_chinese_upper_amount(combined)
    ar_val = parse_arabic_amount(combined)

    if cn_val is not None and ar_val is not None:
        diff = abs(cn_val - ar_val)
        if diff <= Decimal("0.01"):
            return "verified", f"大小写金额一致（¥{ar_val:,.2f}）"
        return (
            "warning",
            f"大小写金额存在差异：大写=¥{cn_val:,.2f}，小写=¥{ar_val:,.2f}，请人工核对",
        )
    if ar_val is not None:
        return "verified", f"已解析金额数值（¥{ar_val:,.2f}）"
    if cn_val is not None:
        return "verified", f"已解析大写金额（¥{cn_val:,.2f}）"
    return "unverified", ""
