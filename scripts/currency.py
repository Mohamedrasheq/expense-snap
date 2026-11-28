"""Fill and fix the `std_curr` (3-letter currency code) in ReceiptBench labels.

Rules, in order:
1. Clean the code (trim spaces).
2. Known bad codes -> the right code (e.g. RMU -> MYR: the labeller added a "U" to "RM").
   Code USD, but the receipt prints one other unambiguous currency only (£, EGP) -> that one.
3. Empty code + an unambiguous printed symbol or code -> that currency (€ -> EUR).
4. Empty code + an ambiguous symbol ($, P) -> use the country in `place` / `seller_address`.
5. Still unsure -> leave it empty. Never guess.
"""

import re

# Valid ISO 4217 codes seen in the data (plus common ones).
VALID = set("""
USD INR EGP CAD GBP EUR MYR AUD IDR SGD PHP AED BDT SAR VND QAR NGN ETB PLN CNY HKD THB
PKR CHF COP KES IQD NZD ZAR RUB KRW DKK OMR AZN MMK BRL KHR NOK MAD SEK MXN KWD JMD JOD
HUF JPY UZS DOP MUR HRK LKR TTD SDG CZK LAK ZWL BSD XCD BGN LBP XPF NAD PEN XAF NPR TRY
DZD AFN CLP RON BWP TWD BHD ILS ARS
""".split())

# Bad codes found in the labels -> correct code.
BAD_CODE = {
    "RMU": "MYR", "RM": "MYR", "MYS": "MYR", "MRY": "MYR",
    "LEU": "EGP", "EGY": "EGP",
    "RSU": "INR", "IND": "INR",
    "QRU": "QAR", "UKU": "GBP", "KSH": "KES",
    "JKT": "IDR", "RP": "IDR",
    "CAN": "CAD", "AUS": "AUD", "BTD": "BDT",
}

# Printed symbol or code -> currency, only where it means one currency.
SYMBOL = {
    "€": "EUR", "EUR": "EUR", "£": "GBP", "GBP": "GBP",
    "₹": "INR", "INR": "INR", "RS": "INR", "RS.": "INR",
    "EGP": "EGP", "LE": "EGP", "L.E": "EGP", "L.E.": "EGP",
    "RP": "IDR", "IDR": "IDR", "RM": "MYR", "MYR": "MYR",
    "S$": "SGD", "SGD": "SGD", "HK$": "HKD", "HKD": "HKD",
    "A$": "AUD", "AUD": "AUD", "C$": "CAD", "CAD": "CAD", "US$": "USD", "USD": "USD",
    "PHP": "PHP", "₱": "PHP", "AED": "AED", "SAR": "SAR", "QAR": "QAR", "QR": "QAR",
    "৳": "BDT", "BDT": "BDT", "฿": "THB", "THB": "THB", "₦": "NGN", "NGN": "NGN",
}
AMBIGUOUS = {"$", "P"}  # $: USD/CAD/AUD/SGD/...; P: PHP or BWP

# Country names as written in `place` -> currency.
COUNTRY = {
    "us": "USD", "usa": "USD", "united states": "USD", "united states of america": "USD",
    "canada": "CAD", "ca": "CAD", "can": "CAD",
    "australia": "AUD", "au": "AUD", "aus": "AUD",
    "singapore": "SGD", "sg": "SGD",
    "new zealand": "NZD", "nz": "NZD",
    "hong kong": "HKD", "china-hong kong": "HKD",
    "india": "INR", "in": "INR", "ind": "INR",
    "united kingdom": "GBP", "uk": "GBP", "gb": "GBP",
    "malaysia": "MYR", "my": "MYR", "mys": "MYR",
    "egypt": "EGP", "eg": "EGP", "egy": "EGP",
    "philippines": "PHP", "ph": "PHP",
    "indonesia": "IDR", "id": "IDR",
    "jamaica": "JMD", "bahamas": "BSD", "trinidad and tobago": "TTD",
}


def country_currency(label):
    """Currency from the country part of `place` or `seller_address` (e.g. 'US-Dallas')."""
    texts = [label.get("place") or ""] + list(label.get("seller_address") or [])
    for text in texts:
        text = str(text).strip().lower()
        if not text:
            continue
        if text in COUNTRY:
            return COUNTRY[text]
        head = text.split("-")[0].strip()
        if head in COUNTRY:
            return COUNTRY[head]
    return None


def fix_currency(label):
    """Return (code, reason). reason is None when nothing changed."""
    code = str(label.get("std_curr") or "")
    clean = code.strip()

    if clean != code:
        code_reason = "trimmed"
    else:
        code_reason = None

    printed = [str(s).strip() for s in (label.get("orig_curr") or []) if str(s).strip()]
    found = {SYMBOL[s.upper()] for s in printed if s.upper() in SYMBOL}

    if clean in BAD_CODE:
        return BAD_CODE[clean], f"bad_code:{clean}"
    # Labelled USD, but the receipt prints one other currency only (e.g. "£", "EGP"):
    # the USD is a labelling slip. Checked on images, 2026-11-25.
    if clean == "USD" and len(found) == 1 and "USD" not in found:
        return next(iter(found)), "usd_but_printed_other"
    if clean:
        return clean, code_reason

    if len(found) == 1:
        return found.pop(), "from_symbol"

    if any(s in AMBIGUOUS for s in printed):
        from_country = country_currency(label)
        if from_country:
            return from_country, "from_symbol_and_country"

    return "", None


def is_valid(code):
    return bool(re.fullmatch(r"[A-Z]{3}", code)) and code in VALID
