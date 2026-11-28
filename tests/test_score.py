"""Tests for scripts/score.py. Run: python3 tests/test_score.py"""

import copy
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import score as S  # noqa: E402


def check(name, got, want):
    assert got == want, f"{name}: got {got}, want {want}"
    print(f"ok  {name}")


def test_scalar_rules():
    c = S.mark_scalar
    check("exact same", c("std_curr", "USD", "usd "), {"tp": 1, "fp": 0, "fn": 0, "tn": 0})
    check("exact wrong = FP+FN", c("std_curr", "USD", "CAD"), {"tp": 0, "fp": 1, "fn": 1, "tn": 0})
    check("missed", c("std_curr", "USD", ""), {"tp": 0, "fp": 0, "fn": 1, "tn": 0})
    check("made up", c("std_curr", "", "USD"), {"tp": 0, "fp": 1, "fn": 0, "tn": 0})
    check("both empty", c("std_curr", "", None), {"tp": 0, "fp": 0, "fn": 0, "tn": 1})
    check("amount 12.50 = 12.5", c("std_total", "12.50", 12.5)["tp"], 1)
    check("amount with symbol/comma", c("std_total", "1,234.50", "$1234.5")["tp"], 1)
    check("amount zero = empty", c("std_total", "0.00", "")["tn"], 1)
    check("amount wrong", c("std_total", "12.50", "12.05")["fp"], 1)
    check("text case/punct", c("seller_name", ["Blue Bottle Coffee"], "BLUE BOTTLE COFFEE.")["tp"], 1)
    check("text small OCR slip", c("seller_name", ["KOMALA'S@LITTLE INDIA"], "KOMALAS LITTLE INDIA")["tp"], 1)
    check("text different", c("seller_name", ["Starbucks"], "Blue Bottle")["fn"], 1)
    check("invoice ignores spaces", c("invoice_number", "B042776", "B 042776")["tp"], 1)
    check("invoice ignores #", c("invoice_number", "#621-2487023", "621-2487023")["tp"], 1)
    check("invoice other digits", c("invoice_number", "640700643", "640700024")["fp"], 1)


def test_lists():
    gold = [{"content": "Coffee", "amount": "1.91", "ifTax": False},
            {"content": "9.0% GST", "amount": "1.86", "ifTax": True},
            {"content": "Masala Dosai", "amount": "7.77", "ifTax": False}]
    pred = [{"content": "masala dosai", "amount": "7.77"},
            {"content": "Coffee", "amount": "1.91"},
            {"content": "Tea", "amount": "2.00"}]
    check("detail 2 right, 1 extra, 1 missed", S.mark_list("detail", gold, pred),
          {"tp": 2, "fp": 1, "fn": 1, "tn": 0})
    wrong_amount = [{"content": "Coffee", "amount": "1.19"}]
    check("detail wrong amount is no match", S.mark_list("detail", gold[:1], wrong_amount)["tp"], 0)
    check("orig_curr pairing", S.mark_list("orig_curr", ["$", "Singapore"], ["singapore"]),
          {"tp": 1, "fp": 0, "fn": 1, "tn": 0})
    check("both lists empty", S.mark_list("detail", [], None)["tn"], 1)


def test_pairing_is_optimal():
    # Greedy would take (0,0)=0.9 and leave row 1 with nothing; best total is (0,1)+(1,0).
    pairs = sorted(S.best_pairing([[0.9, 0.8], [0.85, 0.0]]))
    check("hungarian finds best total", pairs, [(0, 1), (1, 0)])


def test_extract_json():
    check("fenced json", S.extract_json('Sure!\n```json\n{"std_total": "5.00"}\n```'), {"std_total": "5.00"})
    check("braces inside strings", S.extract_json('{"seller_name": "A {B} C"} trailing'), {"seller_name": "A {B} C"})
    check("broken json", S.extract_json('{"std_total": "5.00"'), None)
    check("no json", S.extract_json("I can't read this"), None)
    cut = '{"type":"hotel","std_total":"99.00","detail":[{"content":"Room 1","amount":"0.00"},{"content":"Ro'
    check("cut answer: a line item is not the answer", S.extract_json(cut), None)
    check("loop guard keeps fields before detail", S.extract_answer(cut),
          ({"type": "hotel", "std_total": "99.00", "detail": []}, True))
    check("loop guard leaves full answers alone", S.extract_answer('{"std_total":"5.00"}'),
          ({"std_total": "5.00"}, False))
    check("loop guard: nothing to keep", S.extract_answer('{"type":"ho'), (None, False))


def test_on_real_test_set():
    gold = S.load_gold(ROOT / "data/processed/labels.jsonl")
    ids = [i for i in (ROOT / "splits/test.txt").read_text().split() if i in gold]

    perfect = {i: {"id": i, "prediction": gold[i]} for i in ids}
    report, _ = S.score_all(gold, perfect, ids)
    check("perfect answers: micro F1", report["overall_micro"]["f1"], 1.0)
    check("perfect answers: every field F1 1.0 or field never filled",
          all(s["f1"] == 1.0 or s["tp"] + s["fn"] == 0 for s in report["fields"].values()), True)

    as_text = {i: {"id": i, "output": "```json\n" + json.dumps(gold[i]) + "\n```"} for i in ids}
    report_text, _ = S.score_all(gold, as_text, ids)
    check("perfect answers as raw text: same score", report_text["overall_micro"]["f1"], 1.0)

    report_empty, _ = S.score_all(gold, {}, ids)
    check("no answers: micro F1", report_empty["overall_micro"]["f1"], 0.0)
    check("no answers: valid JSON rate", report_empty["valid_json_rate"], 0.0)

    # Break the currency on half the receipts: currency F1 must drop, other fields stay perfect.
    rng = random.Random(0)
    broken = {}
    for i in ids:
        label = copy.deepcopy(gold[i])
        if label.get("std_curr") and rng.random() < 0.5:
            label["std_curr"] = "XXX"
        broken[i] = {"id": i, "prediction": label}
    report_broken, _ = S.score_all(gold, broken, ids)
    curr = report_broken["fields"]["std_curr"]["f1"]
    others = [s["f1"] for f, s in report_broken["fields"].items() if f != "std_curr" and s["tp"] + s["fn"]]
    check("broken currency lowers only currency", 0.3 < curr < 0.7 and all(x == 1.0 for x in others), True)
    print(f"    (currency F1 with half broken: {curr})")


if __name__ == "__main__":
    test_scalar_rules()
    test_lists()
    test_pairing_is_optimal()
    test_extract_json()
    test_on_real_test_set()
    print("\nall tests passed")
