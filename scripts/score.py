"""Score model answers against the ReceiptBench labels (our scorer).

Usage:
    python scripts/score.py --pred preds.jsonl --split splits/test.txt --out reports/score_<model>.json

Predictions file: JSON Lines, one receipt per line, either
    {"id": "1_DiningTicket_344", "output": "<raw model text>"}      (JSON is pulled out of the text)
    {"id": "1_DiningTicket_344", "prediction": {...19 fields...}}   (already parsed)
A receipt with no prediction, or with text that holds no valid JSON, counts as all fields empty.

Loop guard: an answer cut off in the middle of `detail` (the model looped until the answer limit)
keeps the fields written before `detail`, gets no items, and is counted as "cut off".

How each field is marked (follows the ReceiptBench paper, section 3.4):
    exact    lowercase + trim, then equal       type, invoice_number, tax_number, std_*_time, std_curr
             (invoice_number also ignores spaces and "#")
    amount   same number (|a-b| < 1e-6),        std_total, orig_total
             zero counts as empty
    text     equal after normalising, or very   orig_*_time, place, departure, arrival,
             similar (similarity >= 0.85)        seller_name, seller_address
    list     items paired one-to-one for the     orig_curr (exact), detail (text similar
             best total match                    AND same amount)

Counting, per field and receipt:
    TP  label has a value, model gives a matching value
    TN  label empty, model empty
    FP  model gives a value where the label is empty
    FN  label has a value, model gives nothing
    wrong value (both non-empty, no match) counts as FP + FN
List fields count per item: matched items are TP, extra items FP, missing items FN.

Overall scores:
    micro F1  all TP / FP / FN added up across fields (list items count one each)
    macro F1  plain average of the 19 field F1s (every field weighs the same)

The paper uses an LLM judge for the "text" fields. We use a fixed similarity rule instead,
so scores are repeatable and need no GPU. An LLM judge can be added later as an option.
"""

import argparse
import difflib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

EXACT = ["type", "invoice_number", "tax_number", "std_start_time", "std_end_time",
         "std_invoice_time", "std_curr"]
AMOUNT = ["std_total", "orig_total"]
TEXT = ["orig_start_time", "orig_end_time", "orig_invoice_time", "place", "departure",
        "arrival", "seller_name", "seller_address"]
LIST = ["orig_curr", "detail"]
FIELDS = EXACT + AMOUNT + TEXT + LIST

# Fields that matter most for expenses, for the "all key fields right" receipt score.
EXPENSE_KEYS = ["seller_name", "std_invoice_time", "std_total", "std_curr"]

TEXT_SIMILARITY = 0.85


# ---------- reading model output ----------

def extract_json(text):
    """Pull the first JSON object out of raw model text (handles ```json fences and extra words)."""
    if not isinstance(text, str):
        return None
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
                    # A line item ({"content": ...}) is not an answer: keep looking.
                    if isinstance(obj, dict) and any(k in FIELDS for k in obj):
                        return obj
                    break
        start = text.find("{", start + 1)
    return None


def extract_answer(text):
    """extract_json plus the loop guard. Returns (answer or None, cut_off)."""
    obj = extract_json(text)
    if obj is not None or not isinstance(text, str):
        return obj, False
    text = re.sub(r"```(?:json)?", "", text)
    start, cut = text.find("{"), text.find('"detail"')
    if start == -1 or cut < start:
        return None, False
    try:
        obj = json.loads(text[start:cut].rstrip().rstrip(",") + "}")
    except json.JSONDecodeError:
        return None, False
    if not isinstance(obj, dict) or not any(k in FIELDS for k in obj):
        return None, False
    obj["detail"] = []
    return obj, True


# ---------- normalising values ----------

def norm_text(value):
    """Lowercase, unify unicode, drop punctuation, collapse spaces. Lists are joined."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = " ".join(str(v) for v in value if v is not None)
    text = unicodedata.normalize("NFKC", str(value)).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def norm_exact(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = " ".join(str(v) for v in value if v is not None)
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def to_number(value):
    """'1,234.50' / '$12' / 12.5 -> float. Empty, zero or not a number -> None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = re.sub(r"[^\d.\-]", "", str(value).replace(",", ""))
        try:
            number = float(text)
        except ValueError:
            return None
    return None if number == 0 else number


def similar(a, b):
    """Normalised strings are equal, or close enough (handles small OCR / spacing differences)."""
    if not a or not b:
        return False
    if a == b:
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= TEXT_SIMILARITY


# ---------- best one-to-one pairing (Hungarian method) ----------

def best_pairing(score):
    """score: rows x cols matrix of match scores (>= 0). Returns list of (row, col) pairs
    that maximise the total score. Plain-Python Hungarian algorithm, O(n^3)."""
    n_rows = len(score)
    n_cols = len(score[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return []
    n = max(n_rows, n_cols)
    big = max(max(r) for r in score) if score else 0
    # Turn "maximise score" into "minimise cost" on a square matrix (padding cost = big).
    cost = [[(big - score[i][j]) if i < n_rows and j < n_cols else big for j in range(n)]
            for i in range(n)]
    INF = float("inf")
    u, v = [0.0] * (n + 1), [0.0] * (n + 1)
    p, way = [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = []
    for j in range(1, n + 1):
        i = p[j]
        if i and i - 1 < n_rows and j - 1 < n_cols:
            pairs.append((i - 1, j - 1))
    return pairs


# ---------- marking one field ----------

def mark_scalar(field, gold, pred):
    """Returns counts dict for one scalar field on one receipt."""
    if field in AMOUNT:
        g, p = to_number(gold), to_number(pred)
        g_empty, p_empty = g is None, p is None
        match = not g_empty and not p_empty and abs(g - p) < 1e-6
    elif field in EXACT:
        g, p = norm_exact(gold), norm_exact(pred)
        if field == "invoice_number":   # "B 042776" = "B042776", "#621-2487023" = "621-2487023"
            g, p = re.sub(r"[\s#]", "", g), re.sub(r"[\s#]", "", p)
        g_empty, p_empty = not g, not p
        match = g == p
    else:  # TEXT
        g, p = norm_text(gold), norm_text(pred)
        g_empty, p_empty = not g, not p
        match = similar(g, p)

    if g_empty and p_empty:
        return {"tp": 0, "fp": 0, "fn": 0, "tn": 1}
    if g_empty:
        return {"tp": 0, "fp": 1, "fn": 0, "tn": 0}
    if p_empty:
        return {"tp": 0, "fp": 0, "fn": 1, "tn": 0}
    if match:
        return {"tp": 1, "fp": 0, "fn": 0, "tn": 0}
    return {"tp": 0, "fp": 1, "fn": 1, "tn": 0}


def as_list(value):
    if value is None or value == "":
        return []
    return value if isinstance(value, list) else [value]


def mark_list(field, gold, pred):
    gold, pred = as_list(gold), as_list(pred)
    if field == "orig_curr":
        g = [norm_exact(x) for x in gold if norm_exact(x)]
        p = [norm_exact(x) for x in pred if norm_exact(x)]
        score = [[1.0 if a == b else 0.0 for b in p] for a in g]
    else:  # detail: item matches if the text is similar AND the amount is the same
        def item(x):
            if isinstance(x, dict):
                return norm_text(x.get("content")), to_number(x.get("amount"))
            return norm_text(x), None
        g = [item(x) for x in gold]
        p = [item(x) for x in pred]
        g = [x for x in g if x[0] or x[1] is not None]
        p = [x for x in p if x[0] or x[1] is not None]

        def item_score(a, b):
            same_amount = (a[1] is None and b[1] is None) or (
                a[1] is not None and b[1] is not None and abs(a[1] - b[1]) < 1e-6)
            if not same_amount:
                return 0.0
            if a[0] == b[0]:
                return 1.0
            ratio = difflib.SequenceMatcher(None, a[0], b[0]).ratio() if a[0] and b[0] else 0.0
            return ratio if ratio >= TEXT_SIMILARITY else 0.0
        score = [[item_score(a, b) for b in p] for a in g]

    if not g and not p:
        return {"tp": 0, "fp": 0, "fn": 0, "tn": 1}
    tp = sum(1 for i, j in best_pairing(score) if score[i][j] > 0) if g and p else 0
    return {"tp": tp, "fp": len(p) - tp, "fn": len(g) - tp, "tn": 0}


def f1(c):
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    total = c["tp"] + c["fp"] + c["fn"] + c["tn"]
    accuracy = (c["tp"] + c["tn"]) / total if total else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f, 4),
            "accuracy": round(accuracy, 4), **c}


# ---------- scoring a whole set ----------

def score_receipt(gold_label, pred_obj):
    """Counts per field for one receipt. pred_obj may be None (no valid answer)."""
    pred_obj = pred_obj or {}
    out = {}
    for field in FIELDS:
        gold, pred = gold_label.get(field), pred_obj.get(field)
        out[field] = mark_list(field, gold, pred) if field in LIST else mark_scalar(field, gold, pred)
    return out


def score_all(gold, preds, ids):
    """gold: id -> label dict. preds: id -> raw record ({'output': str} or {'prediction': dict}).
    ids: receipts to score."""
    per_field = {f: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for f in FIELDS}
    by_type = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    valid_json = missing = key_fields_all_right = cut_off = 0
    per_receipt = {}

    for rid in ids:
        record = preds.get(rid)
        was_cut = False
        if record is None:
            missing += 1
            obj = None
        elif isinstance(record.get("prediction"), dict):
            obj = record["prediction"]
        else:
            obj, was_cut = extract_answer(record.get("output"))
            cut_off += was_cut
        valid_json += obj is not None and not was_cut   # a cut-off answer is not valid JSON

        counts = score_receipt(gold[rid], obj)
        per_receipt[rid] = counts
        for field, c in counts.items():
            for k in c:
                per_field[field][k] += c[k]
                by_type[gold[rid].get("type", "")][k] += c[k]
        if all(counts[f]["fp"] == 0 and counts[f]["fn"] == 0 for f in EXPENSE_KEYS):
            key_fields_all_right += 1

    micro = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for c in per_field.values():
        for k in micro:
            micro[k] += c[k]
    field_scores = {f: f1(c) for f, c in per_field.items()}
    n = len(ids)
    return {
        "receipts": n,
        "missing_predictions": missing,
        "valid_json_rate": round(valid_json / n, 4) if n else 0.0,
        "answers_cut_off": cut_off,
        "overall_micro": f1(micro),
        "overall_macro_f1": round(sum(s["f1"] for s in field_scores.values()) / len(FIELDS), 4),
        "key_fields_all_right_rate": round(key_fields_all_right / n, 4) if n else 0.0,
        "key_fields": EXPENSE_KEYS,
        "fields": field_scores,
        "by_type_micro_f1": {t: f1(c)["f1"] for t, c in sorted(by_type.items())},
    }, per_receipt


def load_gold(path):
    gold = {}
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        gold[row["id"]] = row["label"]
    return gold


def load_preds(path):
    preds = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            row = json.loads(line)
            preds[row["id"]] = row
    return preds


def print_report(report, title):
    m = report["overall_micro"]
    print(f"\n{title}")
    print(f"receipts {report['receipts']} · missing {report['missing_predictions']} · "
          f"valid JSON {report['valid_json_rate']:.1%} · cut off (loop guard) {report['answers_cut_off']}")
    print(f"OVERALL  micro F1 {m['f1']:.4f} (P {m['precision']:.4f} R {m['recall']:.4f}) · "
          f"macro F1 {report['overall_macro_f1']:.4f}")
    print(f"key fields all right ({', '.join(report['key_fields'])}): "
          f"{report['key_fields_all_right_rate']:.1%}")
    print(f"\n{'field':20} {'F1':>7} {'prec':>7} {'recall':>7} {'TP':>7} {'FP':>6} {'FN':>6}")
    for field, s in report["fields"].items():
        print(f"{field:20} {s['f1']:7.4f} {s['precision']:7.4f} {s['recall']:7.4f} "
              f"{s['tp']:7d} {s['fp']:6d} {s['fn']:6d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", required=True, help="predictions JSONL")
    parser.add_argument("--gold", default="data/processed/labels.jsonl")
    parser.add_argument("--split", default="splits/test.txt", help="ids to score")
    parser.add_argument("--out", help="save the full report as JSON")
    parser.add_argument("--title", default="Score")
    args = parser.parse_args()

    gold = load_gold(args.gold)
    ids = [i for i in open(args.split, encoding="utf-8").read().split() if i in gold]
    report, _ = score_all(gold, load_preds(args.pred), ids)
    print_report(report, args.title)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
