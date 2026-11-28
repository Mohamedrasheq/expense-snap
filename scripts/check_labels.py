"""Check ReceiptBench labels and write one clean JSONL file with quality flags.

Reads:  data/raw/receiptbench_json/*.json
Writes: data/processed/labels.jsonl   (one row per receipt: id, label, derived values, flags)
        reports/label_check.json      (summary counts)

Only the JSON labels are used here. Images are handled later.
"""

import argparse
import datetime as dt
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from currency import fix_currency, is_valid

FIELDS = [
    "type", "std_start_time", "orig_start_time", "std_end_time", "orig_end_time",
    "std_invoice_time", "orig_invoice_time", "place", "departure", "arrival",
    "std_curr", "orig_curr", "std_total", "orig_total", "seller_name",
    "seller_address", "invoice_number", "tax_number", "detail",
]
DATE_FIELDS = ["std_start_time", "std_end_time", "std_invoice_time"]
SUM_TOLERANCE = 0.011

# Seller = the brand printed at the top, not the legal company name (decided 2026-11-26).
# Only pairs where the brand is always printed on that company's receipts.
BRAND_OF_LEGAL_NAME = [
    (re.compile(r"TEMA RETAIL", re.I), "LC WAIKIKI"),
    (re.compile(r"Agoda Company", re.I), "agoda"),
    (re.compile(r"Trinusa Travelindo", re.I), "traveloka"),
    (re.compile(r"ANI Technologies", re.I), "Ola"),
    (re.compile(r"Roppen Transportation", re.I), "rapido"),
    (re.compile(r"PT Grab Teknologi", re.I), "Grab"),
    (re.compile(r"MAKE ?MY ?TRIP \(INDIA\)", re.I), "MakeMyTrip"),
    (re.compile(r"Indsystems IT", re.I), "inDrive"),
    (re.compile(r"Trip\.com Travel Singapore", re.I), "Trip.com"),
    (re.compile(r"Orient International Trading", re.I), "Max"),
]


def to_number(value):
    """Turn '1,234.50' or '$12' into a float. Returns None if it isn't a number."""
    if value is None:
        return None
    text = re.sub(r"[^\d.\-]", "", str(value).replace(",", ""))
    if text in ("", "-", ".", "-."):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def orig_total_number(value):
    """Like to_number, but reads a European decimal comma ('65,46' -> 65.46)."""
    text = str(value or "").strip()
    if re.fullmatch(r"[^\d]*\d{1,3}(\.\d{3})*,\d{1,2}[^\d]*", text):
        text = text.replace(".", "").replace(",", ".")
    return to_number(text)


def check_date(value, today):
    """'' -> 'empty', valid past date -> 'ok', 'MM-DD' / 'YYYY-MM' -> 'partial'
    (year or day not printed on the receipt), else 'bad_format' / 'future'."""
    if not value:
        return "empty"
    value = value.strip()
    if re.fullmatch(r"\d{2}-\d{2}", value) or re.fullmatch(r"\d{4}-\d{2}", value):
        return "partial"
    try:
        day = dt.date.fromisoformat(value.strip())
    except ValueError:
        return "bad_format"
    return "future" if day > today else "ok"


# Countries that write dates month first. Elsewhere 06/12/14 means 6 December.
MONTH_FIRST_CURRENCIES = {"USD", "CAD", "PHP"}
DATE_PAIRS = [("std_start_time", "orig_start_time"), ("std_end_time", "orig_end_time"),
              ("std_invoice_time", "orig_invoice_time")]


DAY_MONTH_ONLY = re.compile(
    r"^\s*(\d{1,2}\s*(JAN|FEB|MAR|APR|MAY|JUNE?|JULY?|AUG|SEPT?|OCT|NOV|DEC)[A-Z]*"
    r"|(JAN|FEB|MAR|APR|MAY|JUNE?|JULY?|AUG|SEPT?|OCT|NOV|DEC)[A-Z]*\s*\.?\s*\d{1,2})\s*$", re.I)


def fix_guessed_year(std, orig):
    """Printed date has day and month only ('17DEC', 'Apr 24') but the label added 2025, the year
    the labels were made: the year was guessed. Keep 'MM-DD' (rule: not printed = not filled).
    Other years are kept: the year is usually printed elsewhere on the ticket. Checked on images,
    2026-11-25 (boarding passes, bus passes, app screenshots)."""
    std = str(std or "")
    numeric_no_year = re.fullmatch(r"\s*\d{1,2}[/.\-]\d{1,2}\s*", str(orig or ""))
    if re.fullmatch(r"2025-\d{2}-\d{2}", std) and (DAY_MONTH_ONLY.match(str(orig or "")) or numeric_no_year):
        return std[5:]
    return None


def writes_month_first(label):
    """True if another printed date on the same receipt can only be month first (e.g. 10/14/22)."""
    for field in ("orig_start_time", "orig_end_time", "orig_invoice_time"):
        for m in re.finditer(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2}|\d{4})\b", str(label.get(field) or "")):
            if int(m.group(2)) > 12:
                return True
    return False


def fix_swapped_date(std, orig, currency):
    """Return the corrected std date, or None. Fixes labels that read a printed day-first date
    month first: printed '12-10-24' on an Indian receipt labelled 2024-12-10 -> 2024-10-12.
    Only when both numbers are 12 or under (so either reading is possible), the currency is from
    a day-first country, and the label took the month-first reading. Checked on images, 2026-11-25."""
    if not currency or currency in MONTH_FIRST_CURRENCIES:
        return None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(std or "")):
        return None
    m = re.search(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2}|\d{4})\b", str(orig or ""))
    if not m:
        return None
    first, second = int(m.group(1)), int(m.group(2))
    if first > 12 or second > 12 or first == second:
        return None
    year, month, day = std.split("-")
    if int(month) == first and int(day) == second:   # label read it month first
        return f"{year}-{second:02d}-{first:02d}"
    return None


def load_manual_fixes(path):
    """data/review/fixes.jsonl: corrections made by looking at the image, one per line:
    {"id": ..., "field": "seller_name", "from": <label value now>, "to": <correct value>, "why": ...}
    Rule: a value that is not on the receipt is empty; never guess."""
    fixes = {}
    if path and Path(path).exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                fix = json.loads(line)
                fixes.setdefault(fix["id"], []).append(fix)
    return fixes


def apply_manual_fixes(receipt_id, label, manual):
    """Applied last, after the rule fixes. 'from' must still match, so a stale fix fails loudly."""
    done = []
    for fix in manual.get(receipt_id, []):
        field = fix["field"]
        assert field in FIELDS, f"{receipt_id}: unknown field {field}"
        assert label.get(field) == fix["from"], \
            f"{receipt_id}.{field}: label is {label.get(field)!r}, fix expects {fix['from']!r}"
        label[field] = fix["to"]
        done.append({"field": field, "from": fix["from"], "to": fix["to"], "why": "manual:" + fix["why"]})
    return done


def brand_seller(seller):
    """If any part of the seller is a known legal company name, return [brand]; else None."""
    parts = seller if isinstance(seller, list) else [seller or ""]
    text = " ".join(str(x) for x in parts)
    for pattern, brand in BRAND_OF_LEGAL_NAME:
        if pattern.search(text):
            return None if parts == [brand] else [brand]
    return None


def load_excluded(path):
    """data/review/exclude.txt: receipts removed from every split (fakes, empty images,
    duplicates, not a receipt). One id per line, '#' starts a comment."""
    if not path or not Path(path).exists():
        return set()
    return {line.split("#")[0].strip() for line in open(path, encoding="utf-8")} - {""}


def check_receipt(receipt_id, label, today, manual=None):
    flags = []
    fixes = []

    # Hash the original label, so duplicate detection (and the split) don't change
    # when we fix fields.
    canonical = json.dumps(label, ensure_ascii=False, sort_keys=True)
    label = dict(label)

    for field in ("std_invoice_time", "std_start_time", "std_end_time", "std_total"):
        value = label.get(field)
        if isinstance(value, str) and value != value.strip():
            fixes.append({"field": field, "from": value, "to": value.strip(), "why": "stray_space"})
            label[field] = value.strip()

    old_currency = label.get("std_curr", "")
    new_currency, reason = fix_currency(label)
    if reason:
        label["std_curr"] = new_currency
        fixes.append({"field": "std_curr", "from": old_currency, "to": new_currency, "why": reason})

    for std_field, orig_field in DATE_PAIRS:
        no_year = fix_guessed_year(label.get(std_field), label.get(orig_field))
        if no_year:
            fixes.append({"field": std_field, "from": label[std_field], "to": no_year,
                          "why": "year_not_printed"})
            label[std_field] = no_year

    for std_field, orig_field in ([] if writes_month_first(label) else DATE_PAIRS):
        swapped = fix_swapped_date(label.get(std_field), label.get(orig_field), label.get("std_curr"))
        if swapped:
            fixes.append({"field": std_field, "from": label[std_field], "to": swapped,
                          "why": "day_month_swapped"})
            label[std_field] = swapped

    # Some labels leave std_total empty although orig_total has the amount. Wherever both are
    # filled they are the same number, so copy it across.
    old_total = label.get("std_total", "")
    if not to_number(old_total):
        copied = orig_total_number(label.get("orig_total"))
        if copied:
            label["std_total"] = f"{copied:.2f}"
            fixes.append({"field": "std_total", "from": old_total, "to": label["std_total"],
                          "why": "copied_from_orig_total"})

    fixes += apply_manual_fixes(receipt_id, label, manual or {})

    brand = brand_seller(label.get("seller_name"))
    if brand:
        fixes.append({"field": "seller_name", "from": label.get("seller_name"), "to": brand,
                      "why": "brand_not_legal_name"})
        label["seller_name"] = brand

    missing = [f for f in FIELDS if f not in label]
    extra = [k for k in label if k not in FIELDS]
    if missing:
        flags.append("missing_fields")
    if extra:
        flags.append("extra_fields")

    # The 4_ files are the paper's 213 non-English receipts (count matches; confirmed by eye
    # on sample images, 2026-11-23).
    language = "non_english" if receipt_id.startswith("4_") else "english"

    # The paper treats a zero amount as empty, so "0.00" means "no total".
    raw_total = str(label.get("std_total", "")).strip()
    total = to_number(raw_total)
    if not raw_total or total == 0:
        flags.append("no_total")
        total = None
    elif total is None:
        flags.append("total_not_number")

    currency = str(label.get("std_curr", "")).strip()
    if not currency:
        # A printed symbol with no standard code is a label gap we could fill.
        flags.append("no_currency_but_symbol" if label.get("orig_curr") else "no_currency")
    elif not is_valid(currency):
        flags.append("currency_not_iso")

    partial_dates = []
    for field in DATE_FIELDS:
        status = check_date(label.get(field, ""), today)
        if status in ("bad_format", "future"):
            flags.append(f"{field}_{status}")
        elif status == "partial":
            partial_dates.append(field)

    items = label.get("detail") or []
    amounts = [to_number(item.get("amount")) for item in items]
    if any(a is None for a in amounts):
        flags.append("item_amount_not_number")
    tax_amount = round(sum(a for item, a in zip(items, amounts)
                           if a is not None and item.get("ifTax")), 2)

    if not items:
        sum_check = "no_items"
    elif total is None or any(a is None for a in amounts):
        sum_check = "cannot_check"
    elif abs(sum(amounts) - total) <= SUM_TOLERANCE:
        sum_check = "ok"
    else:
        sum_check = "mismatch"
        flags.append("sum_mismatch")

    label_chars = len(json.dumps(label, ensure_ascii=False))

    return {
        "id": receipt_id,
        "language": language,
        "type": label.get("type", ""),
        "label": label,
        "fixes": fixes,
        "derived": {
            "tax_amount": tax_amount if any(i.get("ifTax") for i in items) else None,
            "items_sum": round(sum(a for a in amounts if a is not None), 2) if items else None,
        },
        "sum_check": sum_check,
        "partial_dates": partial_dates,
        "n_items": len(items),
        "label_chars": label_chars,
        "label_hash": hashlib.sha256(canonical.encode()).hexdigest()[:16],
        "flags": flags,
    }


SLASH_DATE = re.compile(r"\s*(\d{1,2})\s*([/\-.])\s*(\d{1,2})\s*\2\s*(\d{2,4})")


def shop_date_order_conflicts(rows):
    """Dates like 04/09/2025 can be read both ways. A shop's till prints one order, so its other
    receipts decide: if some show a day over 12 first (or second) and none the other way, every
    unclear date of that shop must follow the same order. Returns the labels that don't.
    Grouped by shop name and separator; needs 2+ clear receipts. A receipt whose own other dates
    (arrival, departure) show the order is settled by those instead (chains span countries). Excluded receipts are skipped.
    Pass only receipts in a split to check what is trained and tested on."""
    groups = defaultdict(list)
    own_order = set()
    for row in rows:
        if row.get("excluded"):
            continue
        label = row["label"]
        seller = label.get("seller_name")
        seller = " ".join(map(str, seller)) if isinstance(seller, list) else str(seller or "")
        seller = re.sub(r"[^a-z0-9]", "", seller.lower())
        fields = [("orig_invoice_time", "std_invoice_time")]
        if not label.get("orig_invoice_time"):          # the trip date only stands in for a missing invoice date
            fields.append(("orig_start_time", "std_start_time"))
        for other in ("orig_start_time", "orig_end_time", "orig_invoice_time"):
            m2 = SLASH_DATE.match(str(label.get(other) or ""))
            if m2 and (int(m2[1]) > 12 or int(m2[3]) > 12):
                own_order.add(row["id"])
        for orig_field, std_field in fields:
            orig, std = str(label.get(orig_field) or ""), str(label.get(std_field) or "")
            m = SLASH_DATE.match(orig)
            if m and seller and re.fullmatch(r"\d{4}-\d{2}-\d{2}", std):
                groups[(seller, m[2])].append((row["id"], int(m[1]), int(m[3]), std, std_field))
                break
    conflicts = []
    for (seller, sep), items in groups.items():
        day_first = sum(a > 12 for _, a, b, _, _ in items)
        month_first = sum(b > 12 for _, a, b, _, _ in items)
        if (day_first and month_first) or max(day_first, month_first) < 2:
            continue
        for rid, a, b, std, field in items:
            if rid in own_order:
                continue
            if a <= 12 and b <= 12 and a != b and int(std[5:7]) != (b if day_first else a):
                conflicts.append({"id": rid, "field": field, "label": std, "seller": seller,
                                  "order": "day_first" if day_first else "month_first"})
    return conflicts


def percentile(sorted_values, p):
    return sorted_values[min(len(sorted_values) - 1, int(len(sorted_values) * p))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="data/raw/receiptbench_json")
    parser.add_argument("--out", default="data/processed/labels.jsonl")
    parser.add_argument("--report", default="reports/label_check.json")
    parser.add_argument("--fixes", default="data/review/fixes.jsonl", help="corrections checked on the image")
    parser.add_argument("--exclude", default="data/review/exclude.txt",
                        help="receipts removed from every split")
    parser.add_argument("--today", default=dt.date.today().isoformat(),
                        help="dates after this are flagged as future")
    args = parser.parse_args()

    today = dt.date.fromisoformat(args.today)
    manual = load_manual_fixes(args.fixes)
    rows, unreadable = [], []
    for path in sorted(Path(args.src).glob("*.json")):
        try:
            label = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            unreadable.append(path.name)
            continue
        rows.append(check_receipt(path.stem, label, today, manual))
    excluded = load_excluded(args.exclude)
    unknown = excluded - {r["id"] for r in rows}
    assert not unknown, f"exclude.txt has ids that don't exist: {sorted(unknown)[:5]}"
    for row in rows:
        row["excluded"] = row["id"] in excluded

    # Exact duplicate labels: mark all but the first, so the split can keep them together.
    first_by_hash = {}
    for row in rows:
        first = first_by_hash.setdefault(row["label_hash"], row["id"])
        row["duplicate_of"] = None if first == row["id"] else first
        if row["duplicate_of"]:
            row["flags"].append("duplicate_label")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    english = [r for r in rows if r["language"] == "english"]
    chars = sorted(r["label_chars"] for r in english)
    items = sorted(r["n_items"] for r in english)
    report = {
        "source": args.src,
        "today": args.today,
        "files_read": len(rows),
        "unreadable": unreadable,
        "language": dict(Counter(r["language"] for r in rows)),
        "english_only": {
            "count": len(english),
            "type": dict(Counter(r["type"] for r in english).most_common()),
            "sum_check": dict(Counter(r["sum_check"] for r in english)),
            "flags": dict(Counter(f for r in english for f in r["flags"]).most_common()),
            "with_tax_line": sum(r["derived"]["tax_amount"] is not None for r in english),
            "with_partial_date": sum(bool(r["partial_dates"]) for r in english),
            "currency_fixes": dict(Counter(f["why"].split(":")[0] for r in english
                                           for f in r["fixes"] if f["field"] == "std_curr").most_common()),
            "total_copied_from_orig": sum(f["field"] == "std_total" for r in english for f in r["fixes"]),
            "dates_day_month_swapped": sum(f["why"] == "day_month_swapped" for r in english for f in r["fixes"]),
            "dates_year_not_printed": sum(f["why"] == "year_not_printed" for r in english for f in r["fixes"]),
            "manual_fixes": dict(Counter(f["why"] for r in english for f in r["fixes"]
                                         if f["why"].startswith("manual:")).most_common()),
            "currency_top": dict(Counter(r["label"].get("std_curr", "") for r in english).most_common(15)),
            "items_per_receipt": {"median": percentile(items, 0.5), "p90": percentile(items, 0.9),
                                  "p99": percentile(items, 0.99), "max": items[-1]},
            "label_chars": {"median": percentile(chars, 0.5), "p90": percentile(chars, 0.9),
                            "p99": percentile(chars, 0.99), "max": chars[-1]},
            "brand_fixes": sum(f["why"] == "brand_not_legal_name" for r in english for f in r["fixes"]),
            "excluded": sum(r["excluded"] for r in english),
            "clean": sum(not r["flags"] for r in english),
        },
        "shop_date_order_conflicts": shop_date_order_conflicts(english),
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
