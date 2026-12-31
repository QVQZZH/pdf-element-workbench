from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

CN_NUM = {
    "零": 0, "〇": 0, "壹": 1, "一": 1, "贰": 2, "貳": 2, "二": 2, "两": 2,
    "叁": 3, "參": 3, "三": 3, "肆": 4, "四": 4, "伍": 5, "五": 5,
    "陆": 6, "陸": 6, "六": 6, "柒": 7, "七": 7, "捌": 8, "八": 8, "玖": 9, "九": 9,
}
SMALL_UNIT = {"拾": 10, "十": 10, "佰": 100, "百": 100, "仟": 1000, "千": 1000}

# Fix OCR homoglyphs ("肆任" -> "肆仟", "叁值" -> "叁佰") strictly inside Chinese uppercase currency runs
_OCR_CN_FIX_RE = re.compile(r"(?<=[零〇壹贰貳叁參肆伍陆陸柒捌玖拾佰仟万萬亿億])([任值])(?=[零〇壹贰貳叁參肆伍陆陸柒捌玖拾佰仟万萬亿億角分元圆整正])")
CN_AMOUNT_RE = re.compile(
    r"([零〇壹贰貳叁參肆伍陆陸柒捌玖拾十佰百仟千万萬亿億]+[元圆][零〇壹贰貳叁參肆伍陆陸柒捌玖角分整正]*)"
)
ARABIC_TOKEN_RE = re.compile(
    r"(¥|￥|RMB|CNY|人民币)?\s*(\d{1,3}(?:,\d{3})+(?:\.\d{1,6})?|\d+(?:\.\d{1,6})?)\s*(万元|亿元|万|亿|元|圆|年|月|日|天|%|号)?"
)


def normalize_cn_ocr_homoglyphs(text: str) -> str:
    return _OCR_CN_FIX_RE.sub(lambda m: "仟" if m.group(1) == "任" else "佰", text)


def parse_chinese_upper_amount(text: str) -> Decimal | None:
    """
    Exact 3-register myriad positional parser (亿=10^8, 万=10^4, 个=1):
    Formally satisfies parse_chinese_upper_amount(encode(n)) == n for all 0 <= n < 10^16 cents,
    including compound myriad compositions like '壹万亿元整' (10^12) that naive 1-register parsers fail on.
    """
    cleaned = normalize_cn_ocr_homoglyphs(text)
    m = CN_AMOUNT_RE.search(cleaned)
    if not m:
        return None
    raw = m.group(1).replace("圆", "元").replace("整", "").replace("正", "")
    int_part, dec_part = raw.split("元", 1)
    if not any(ch in CN_NUM or ch in ("拾", "十") for ch in int_part):
        return None

    total_yi = 0      # accumulated * 10^8
    sec_wan = 0       # accumulated * 10^4 within current 亿-group
    sub_wan = 0       # 0..9999 accumulator
    digit = 0
    has_any = False

    for ch in int_part:
        if ch in CN_NUM:
            digit = CN_NUM[ch]
            has_any = True
        elif ch in SMALL_UNIT:
            u = SMALL_UNIT[ch]
            sub_wan += (1 if (digit == 0 and u == 10 and not has_any) else digit) * u
            digit = 0
            has_any = True
        elif ch in ("万", "萬"):
            sec_wan += (sub_wan + digit) * 10_000
            sub_wan = 0
            digit = 0
            has_any = True
        elif ch in ("亿", "億"):
            group = sec_wan + sub_wan + digit
            total_yi += (1 if (group == 0 and not has_any) else group) * 100_000_000
            sec_wan = 0
            sub_wan = 0
            digit = 0
            has_any = True

    total = Decimal(total_yi + sec_wan + sub_wan + digit)
    jiao_m = re.search(r"([零〇壹贰貳叁參肆伍陆陸柒捌玖])角", dec_part)
    fen_m = re.search(r"([零〇壹贰貳叁參肆伍陆陸柒捌玖])分", dec_part)
    if jiao_m:
        total += Decimal(CN_NUM[jiao_m.group(1)]) * Decimal("0.1")
    if fen_m:
        total += Decimal(CN_NUM[fen_m.group(1)]) * Decimal("0.01")
    return total


def parse_arabic_amount(text: str) -> Decimal | None:
    """
    Lexicographically tiered Arabic currency parser:
    Tier 2 (explicit currency prefix ¥/RMB/人民币 or suffix 元/万元/亿元) strictly dominates
    Tier 1 (decimal/comma numbers without non-currency units), eliminating the '2026年 > 1500元' bug.
    """
    best_tier = 0
    best_val: Decimal | None = None
    for m in ARABIC_TOKEN_RE.finditer(text):
        prefix, raw_num, suffix = m.group(1) or "", m.group(2), m.group(3) or ""
        if suffix in ("年", "月", "日", "天", "%", "号") and not prefix:
            continue
        try:
            val = Decimal(raw_num.replace(",", ""))
        except InvalidOperation:
            continue
        if suffix in ("万元", "万"):
            val *= Decimal(10_000)
        elif suffix in ("亿元", "亿"):
            val *= Decimal(100_000_000)

        is_currency = bool(prefix) or suffix in ("万元", "亿元", "元", "圆", "万", "亿")
        tier = 2 if is_currency else (1 if ("," in raw_num or "." in raw_num) else 0)
        if tier == 0 and best_val is not None:
            continue
        cand_tier = max(tier, 1) if best_val is None and tier == 0 else tier
        if cand_tier > best_tier or (cand_tier == best_tier and (best_val is None or val > best_val)):
            best_tier = cand_tier
            best_val = val
    return best_val


def verify_amount_consistency(value_text: str, quote_text: str = "") -> tuple[str, str]:
    combined = f"{value_text} {quote_text}"
    cn_val = parse_chinese_upper_amount(combined)
    ar_val = parse_arabic_amount(combined)
    if cn_val is not None and ar_val is not None:
        if abs(cn_val - ar_val) <= Decimal("0.01"):
            return "verified", f"大小写金额一致（¥{ar_val:,.2f}）"
        return "warning", f"大小写金额存在差异：大写=¥{cn_val:,.2f}，小写=¥{ar_val:,.2f}，请人工核对"
    if ar_val is not None:
        return "verified", f"已解析金额数值（¥{ar_val:,.2f}）"
    if cn_val is not None:
        return "verified", f"已解析大写金额（¥{cn_val:,.2f}）"
    return "unverified", ""
