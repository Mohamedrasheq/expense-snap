"""Add hand-checked fixes to data/review/fixes.jsonl.

    python3 scripts/add_fix.py ID date 2012-10-04 "why"
    python3 scripts/add_fix.py ID total 12.00 "why"        ("" = empty)
    python3 scripts/add_fix.py ID seller "Name" "why"      ("" = empty)
    python3 scripts/add_fix.py ID type hotel "why"
    python3 scripts/add_fix.py ID exclude - "why"

`date` changes the field the core label reads: std_invoice_time if filled, else std_start_time.
The current value is read from labels.jsonl, so "from" is always right.
"""
import json, sys
from pathlib import Path
root = Path(__file__).parent.parent
rid, kind, value, why = sys.argv[1:5]
label = next(json.loads(l)["label"] for l in open(root / "data/processed/labels.jsonl") if json.loads(l)["id"] == rid)
if kind == "exclude":
    with open(root / "data/review/exclude.txt", "a") as f:
        f.write(f"{rid}  # {why}\n")
    sys.exit()
field = {"total": "std_total", "seller": "seller_name", "type": "type"}.get(kind)
if kind == "date":
    field = "std_invoice_time" if label.get("std_invoice_time") else "std_start_time"
to = ([value] if value else []) if kind == "seller" else value
fix = {"id": rid, "field": field, "from": label.get(field) if label.get(field) is not None else "", "to": to, "why": why}
if fix["from"] == fix["to"]:
    print("no change", rid); sys.exit()
with open(root / "data/review/fixes.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(fix, ensure_ascii=False) + "\n")
print(fix)
