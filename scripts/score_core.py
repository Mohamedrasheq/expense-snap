"""Score model answers on the 4 core fields only (type, seller_name, date, total).

Usage:
    python scripts/score_core.py --pred preds.jsonl --split splits/test.txt --out reports/core_<model>.json

Works for 19-field answers (v1, baselines) and 4-field answers (v2): both are turned into the
4 core fields first (see core.py), and so are the labels. Other fields are ignored.

How each field is marked (same rules as score.py):
    exact    lowercase + trim, then equal              type, date
    amount   same number; zero counts as empty         total
    text     very similar after normalising (>= 0.85),  seller_name
             or one name is the other plus extra whole words
             ("Shell" = "Shell Jurong West Ave 5"): the store name is the main name
             printed at the top; branch / location words are not counted against it

Counting per field and receipt: TP (right value), TN (both empty), FP (value where the label is
empty), FN (label has a value, model gives nothing), wrong value = FP + FN.

Scores:
    micro F1           all TP / FP / FN added up over the 4 fields
    macro F1           average of the 4 field F1s
    accuracy per field share of receipts where the field is right (TP or TN)
    all right          share of receipts with every core field right
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score as S                      # noqa: E402  (reuse the tested helpers)
from core import CORE_FIELDS, to_core  # noqa: E402

EXACT, AMOUNT, TEXT = ["type", "date"], ["total"], ["seller_name"]


def same_name(a, b):
    """One normalised name is the other plus extra whole words (branch, location, legal suffix)."""
    if not a or not b:
        return False
    short, long = sorted((a, b), key=len)
    return f" {short} " in f" {long} "


def mark(field, gold, pred):
    if field in AMOUNT:
        g, p = S.to_number(gold), S.to_number(pred)
        g_empty, p_empty = g is None, p is None
        match = not g_empty and not p_empty and abs(g - p) < 1e-6
    elif field in EXACT:
        g, p = S.norm_exact(gold), S.norm_exact(pred)
        g_empty, p_empty = not g, not p
        match = g == p
    else:
        g, p = S.norm_text(gold), S.norm_text(pred)
        g_empty, p_empty = not g, not p
        match = S.similar(g, p) or same_name(g, p)
    if g_empty and p_empty:
        return {"tp": 0, "fp": 0, "fn": 0, "tn": 1}
    if g_empty:
        return {"tp": 0, "fp": 1, "fn": 0, "tn": 0}
    if p_empty:
        return {"tp": 0, "fp": 0, "fn": 1, "tn": 0}
    if match:
        return {"tp": 1, "fp": 0, "fn": 0, "tn": 0}
    return {"tp": 0, "fp": 1, "fn": 1, "tn": 0}


def read_answer(record):
    """Prediction record -> (core dict or None, cut_off)."""
    if record is None:
        return None, False
    if isinstance(record.get("prediction"), dict):
        return to_core(record["prediction"]), False
    obj, cut = S.extract_answer(record.get("output"))
    return to_core(obj), cut


def score_all(gold, preds, ids):
    """gold: id -> ReceiptBench label. preds: id -> record. ids: receipts to score."""
    zero = lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}  # noqa: E731
    per_field = {f: zero() for f in CORE_FIELDS}
    by_type = defaultdict(lambda: [0, 0])     # type -> [receipts, all 5 right]
    missing = valid = cut_off = all_right = 0
    per_receipt = {}
    for rid in ids:
        record = preds.get(rid)
        missing += record is None
        answer, cut = read_answer(record)
        cut_off += cut
        valid += answer is not None and not cut
        g = to_core(gold[rid])
        p = answer or {}
        counts = {f: mark(f, g[f], p.get(f)) for f in CORE_FIELDS}
        per_receipt[rid] = counts
        ok = all(c["fp"] == 0 and c["fn"] == 0 for c in counts.values())
        all_right += ok
        by_type[g["type"]][0] += 1
        by_type[g["type"]][1] += ok
        for f, c in counts.items():
            for k in c:
                per_field[f][k] += c[k]

    n = len(ids)
    micro = zero()
    for c in per_field.values():
        for k in micro:
            micro[k] += c[k]
    fields = {f: S.f1(c) for f, c in per_field.items()}
    return {
        "receipts": n,
        "missing_predictions": missing,
        "valid_json_rate": round(valid / n, 4) if n else 0.0,
        "answers_cut_off": cut_off,
        "overall_micro": S.f1(micro),
        "overall_macro_f1": round(sum(s["f1"] for s in fields.values()) / len(fields), 4),
        "all_core_right_rate": round(all_right / n, 4) if n else 0.0,
        "fields": fields,
        "by_type_all_right": {t: {"receipts": v[0], "all_right": round(v[1] / v[0], 4)}
                              for t, v in sorted(by_type.items())},
    }, per_receipt


def print_report(report, title):
    m = report["overall_micro"]
    print(f"\n{title}")
    print(f"receipts {report['receipts']} · missing {report['missing_predictions']} · "
          f"valid JSON {report['valid_json_rate']:.1%} · cut off {report['answers_cut_off']}")
    print(f"micro F1 {m['f1']:.4f} · macro F1 {report['overall_macro_f1']:.4f} · "
          f"all {len(CORE_FIELDS)} right {report['all_core_right_rate']:.1%}")
    print(f"\n{'field':12} {'F1':>7} {'accuracy':>9} {'TP':>6} {'FP':>5} {'FN':>5} {'TN':>5}")
    for f, s in report["fields"].items():
        print(f"{f:12} {s['f1']:7.4f} {s['accuracy']:9.4f} {s['tp']:6d} {s['fp']:5d} {s['fn']:5d} {s['tn']:5d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", required=True, help="predictions JSONL")
    parser.add_argument("--gold", default="data/processed/labels.jsonl")
    parser.add_argument("--split", default="splits/test.txt", help="ids to score")
    parser.add_argument("--out", help="save the full report as JSON")
    parser.add_argument("--title", default="Core-field score")
    args = parser.parse_args()

    gold = S.load_gold(args.gold)
    ids = [i for i in open(args.split, encoding="utf-8").read().split() if i in gold]
    report, _ = score_all(gold, S.load_preds(args.pred), ids)
    print_report(report, args.title)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
