"""The 4 core fields used from v2 on: type, seller_name, date, total.

Built from a ReceiptBench label (or a 19-field v1 answer):
    type         type
    seller_name  seller_name (a list in ReceiptBench; parts joined with a space)
    date         std_invoice_time, else std_start_time (one date only)
    total        std_total ("0.00" counts as empty)

Everything else on the receipt is ignored. No currency: the app works in one currency, set once
by the user (decided 2026-11-25).
"""

CORE_FIELDS = ["type", "seller_name", "date", "total"]


def _text(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(str(v).strip() for v in value if v is not None and str(v).strip())
    return str(value).strip()


def _total(value):
    text = _text(value)
    try:
        return "" if float(text.replace(",", "")) == 0 else text
    except ValueError:
        return text


def to_core(label):
    """ReceiptBench label or v1 answer (dict) -> dict with the 4 core fields (all strings)."""
    if not isinstance(label, dict):
        return None
    if "date" in label and "std_invoice_time" not in label:   # already core (v2 answer)
        return {f: _text(label.get(f)) for f in CORE_FIELDS}
    return {
        "type": _text(label.get("type")),
        "seller_name": _text(label.get("seller_name")),
        "date": _text(label.get("std_invoice_time")) or _text(label.get("std_start_time")),
        "total": _total(label.get("std_total")),
    }
