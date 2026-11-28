"""Tests for the 4 core fields (core.py, score_core.py) and the v2 label fixes.
Run: python3 tests/test_core.py"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import score_core as C  # noqa: E402
from check_labels import apply_manual_fixes, brand_seller, load_excluded, shop_date_order_conflicts, fix_guessed_year, fix_swapped_date, writes_month_first  # noqa: E402
from core import CORE_FIELDS, to_core  # noqa: E402
from currency import fix_currency  # noqa: E402

LABEL = {"type": "taxi", "seller_name": ["GM CABS"], "std_invoice_time": "",
         "std_start_time": "2025-07-27", "std_total": "30.00", "std_curr": "SAR",
         "orig_total": "30.00", "detail": [{"content": "fare", "amount": "30.00"}]}


def check(name, got, want):
    assert got == want, f"{name}: got {got}, want {want}"
    print(f"ok  {name}")


def test_to_core():
    check("from a label", to_core(LABEL),
          {"type": "taxi", "seller_name": "GM CABS", "date": "2025-07-27", "total": "30.00"})
    check("invoice date wins", to_core({**LABEL, "std_invoice_time": "2025-07-28"})["date"], "2025-07-28")
    check("two name parts joined", to_core({**LABEL, "seller_name": ["AnnAdyA Restaurant", "Bar"]})["seller_name"],
          "AnnAdyA Restaurant Bar")
    check("zero total is empty", to_core({**LABEL, "std_total": "0.00"})["total"], "")
    v2 = {"type": "taxi", "seller_name": "GM CABS", "date": "2025-07-27", "total": "30"}
    check("v2 answer kept", to_core(v2), {**v2})
    check("currency is not a core field", "currency" in to_core(LABEL), False)
    check("not a dict", to_core(None), None)
    check("field order", list(to_core(LABEL)), CORE_FIELDS)


def test_scoring():
    gold = {"a": LABEL}
    v1 = json.dumps({**LABEL, "std_invoice_time": "2025-07-27", "seller_name": ["GM CABS"]})
    report, _ = C.score_all(gold, {"a": {"id": "a", "output": v1}}, ["a"])
    # label date comes from the start time; the v1 answer's invoice date is the same day -> right
    check("v1 answer, all right", report["all_core_right_rate"], 1.0)
    v2 = '{"type":"taxi","seller_name":"GM CABS","date":"2025-07-27","total":"30.00"}'
    report, _ = C.score_all(gold, {"a": {"id": "a", "output": v2}}, ["a"])
    check("v2 answer, all right", (report["all_core_right_rate"], report["valid_json_rate"]), (1.0, 1.0))
    wrong = '{"type":"taxi","seller_name":"","date":"2025-07-26","total":"31"}'
    report, _ = C.score_all(gold, {"a": {"id": "a", "output": wrong}}, ["a"])
    f = report["fields"]
    check("wrong date = FP+FN", (f["date"]["fp"], f["date"]["fn"]), (1, 1))
    check("missing store name = FN", (f["seller_name"]["fp"], f["seller_name"]["fn"]), (0, 1))
    check("wrong total = FP+FN", (f["total"]["fp"], f["total"]["fn"]), (1, 1))
    check("not all right", report["all_core_right_rate"], 0.0)
    report, _ = C.score_all(gold, {}, ["a"])
    check("no answer counts as missing", (report["missing_predictions"], report["fields"]["type"]["fn"]), (1, 1))


def test_store_names():
    m = lambda g, p: C.mark("seller_name", g, p)["tp"]
    check("brand vs brand + branch", m("Shell Jurong West Ave 5", "Shell"), 1)
    check("extra words either side", m("GM CABS", "GM CABS AUSTRALIA"), 1)
    check("part of a word is not enough", m("Shellfish Bar", "Shell"), 0)
    check("different name", m("TOP CAB", "HACKNEY CARRIAGE"), 0)
    check("small spelling difference still ok", m("Ember Yard", "Ember Yrd"), 1)


def test_swapped_dates():
    check("India 12-10-24 read month first", fix_swapped_date("2024-12-10", "12-10-24", "INR"), "2024-10-12")
    check("already day first", fix_swapped_date("2024-10-12", "12-10-24", "INR"), None)
    check("US receipt left alone", fix_swapped_date("2024-12-10", "12-10-24", "USD"), None)
    check("Canada left alone", fix_swapped_date("2012-10-12", "10-12-12", "CAD"), None)
    check("unambiguous (13) left alone", fix_swapped_date("2024-01-13", "13/01/2024", "GBP"), None)
    check("no currency left alone", fix_swapped_date("2024-12-10", "12-10-24", ""), None)
    check("partial date left alone", fix_swapped_date("12-10", "12/10", "INR"), None)
    check("same day and month", fix_swapped_date("2024-05-05", "05/05/2024", "GBP"), None)
    check("receipt proves month first (10/14/22)",
          writes_month_first({"orig_start_time": "10/12/22", "orig_end_time": "10/14/22"}), True)
    check("no proof", writes_month_first({"orig_start_time": "10/12/22", "orig_end_time": ""}), False)


def test_guessed_year():
    check("17DEC labelled 2025", fix_guessed_year("2025-12-17", "17DEC"), "12-17")
    check("Apr 24 labelled 2025", fix_guessed_year("2025-04-24", "Apr 24"), "04-24")
    check("13 Aug labelled 2025", fix_guessed_year("2025-08-13", "13 Aug"), "08-13")
    check("year printed: kept", fix_guessed_year("2025-12-17", "17DEC25"), None)
    check("15/07 labelled 2025", fix_guessed_year("2025-07-15", "15/07"), "07-15")
    check("15/07/25 kept", fix_guessed_year("2025-07-15", "15/07/25"), None)
    check("other year: kept", fix_guessed_year("2023-11-29", "29NOV"), None)
    check("time, not a date: kept", fix_guessed_year("2025-12-17", "1:25PM"), None)


def test_usd_but_printed_other():
    check("USD but £ printed", fix_currency({"std_curr": "USD", "orig_curr": ["£"]}), ("GBP", "usd_but_printed_other"))
    check("USD and $ printed", fix_currency({"std_curr": "USD", "orig_curr": ["$"]}), ("USD", None))
    check("USD, nothing printed", fix_currency({"std_curr": "USD", "orig_curr": []}), ("USD", None))
    check("USD, two others printed", fix_currency({"std_curr": "USD", "orig_curr": ["£", "€"]}), ("USD", None))
    check("other codes untouched", fix_currency({"std_curr": "EUR", "orig_curr": ["£"]}), ("EUR", None))


def test_train_copy_matches():
    """train.py keeps its own copy of the core rules (it must run on its own on HF Jobs)."""
    src = (ROOT / "scripts/train.py").read_text(encoding="utf-8")
    block = src.split("# --- core fields:")[1].split("# --- end core fields ---")[0]
    block = block.split("\n", 1)[1]
    ns = {}
    exec(block, ns)
    check("same field list", ns["CORE_FIELDS"], CORE_FIELDS)
    rows = [json.loads(l)["label"] for l in open(ROOT / "data/processed/labels.jsonl", encoding="utf-8")]
    check("same result on every label", all(ns["to_core"](r) == to_core(r) for r in rows), True)


def test_manual_fixes():
    label = {"seller_name": [], "std_total": ""}
    manual = {"a": [{"id": "a", "field": "seller_name", "from": [], "to": ["GM CABS"], "why": "printed"}]}
    done = apply_manual_fixes("a", label, manual)
    check("fix applied", label["seller_name"], ["GM CABS"])
    check("fix recorded", done[0]["why"], "manual:printed")
    check("other receipts untouched", apply_manual_fixes("b", label, manual), [])
    try:
        apply_manual_fixes("a", {"seller_name": ["OTHER"]}, manual)
        stale = False
    except AssertionError:
        stale = True
    check("stale fix fails loudly", stale, True)


def test_on_real_labels():
    rows = [json.loads(l) for l in open(ROOT / "data/processed/labels.jsonl", encoding="utf-8")]
    cores = [to_core(r["label"]) for r in rows]
    check("every label converts", all(c is not None and list(c) == CORE_FIELDS for c in cores), True)
    by_id = {r["id"]: r["label"] for r in rows}
    check("Egypt duplicate now agrees",
          by_id["3_DiningPurchaseTicket_192"]["std_invoice_time"] == by_id["3_DiningPurchaseTicket_401"]["std_invoice_time"]
          == "2022-11-06", True)


def test_brand_and_exclude():
    check("legal name -> brand", brand_seller(["TEMA RETAIL EG S.A.E\nLC WAIKIKI"]), ["LC WAIKIKI"])
    check("Max legal name -> brand", brand_seller(["Orient International Trading LTD"]), ["Max"])
    check("legal name inside a list", brand_seller(["rapido，Roppen Transportation Services Private Limited"]),
          ["rapido"])
    check("brand already right", brand_seller(["traveloka"]), None)
    check("unknown name untouched", brand_seller(["UNIHAKKA INTERNATIONAL SDN BHD"]), None)
    check("empty seller", brand_seller([]), None)
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/processed/labels.jsonl", encoding="utf-8")}
    excluded = load_excluded(ROOT / "data/review/exclude.txt")
    check("comments ignored", all(" " not in i and not i.startswith("#") for i in excluded), True)
    check("exclude flag matches list", {i for i, r in rows.items() if r["excluded"]} == excluded, True)
    test_ids = set((ROOT / "splits/test.txt").read_text().split())
    train_ids = set((ROOT / "splits/train_core.txt").read_text().split())
    kept_test = {i for i in test_ids if not rows[i]["excluded"]}
    kept_train = {i for i in train_ids if not rows[i]["excluded"]}
    def core_key(i):
        c = to_core(rows[i]["label"])
        return (c["seller_name"].lower(), c["date"], c["total"]) if c["seller_name"] and c["date"] and c["total"] else None
    test_keys = {core_key(i) for i in kept_test} - {None}
    check("no kept train receipt matches a kept test receipt",
          sum(core_key(i) in test_keys for i in kept_train) == 0, True)


def test_shop_date_order():
    """A shop that prints 7/15/2021 is month-first, so its 4/7/2022 is 7 April, not 4 July."""
    def row(i, orig, std):
        return {"id": i, "excluded": False, "label": {"seller_name": ["LC WAIKIKI"],
                "orig_invoice_time": orig, "std_invoice_time": std}}
    rows = [row("a", "7/15/2021", "2021-07-15"), row("b", "10/22/2021", "2021-10-22"),
            row("c", "4/7/2022", "2022-07-04"), row("d", "4/10/2022", "2022-04-10")]
    check("unclear date read against the shop's order", [c["id"] for c in shop_date_order_conflicts(rows)], ["c"])
    abroad = row("e", "01/12/2022", "2022-12-01"); abroad["label"]["orig_start_time"] = "29/11/2022"
    check("a receipt's own arrival date settles its order",
          [c["id"] for c in shop_date_order_conflicts(rows + [abroad])], ["c"])
    rows = [json.loads(l) for l in open(ROOT / "data/processed/labels.jsonl", encoding="utf-8")]
    in_split = set()
    for name in ["train_core", "val", "test"]:
        in_split |= set((ROOT / f"splits/{name}.txt").read_text().split())
    rows = [r for r in rows if r["id"] in in_split]
    check("no shop date-order conflicts in the real labels", shop_date_order_conflicts(rows), [])


if __name__ == "__main__":
    test_to_core()
    test_scoring()
    test_store_names()
    test_swapped_dates()
    test_guessed_year()
    test_usd_but_printed_other()
    test_train_copy_matches()
    test_manual_fixes()
    test_on_real_labels()
    test_brand_and_exclude()
    test_shop_date_order()
    print("\nall tests passed")
