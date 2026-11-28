"""Make our fixed train / val / test split of the English ReceiptBench receipts.

Reads:  data/processed/labels.jsonl   (from check_labels.py)
Writes: splits/train.txt, splits/val.txt, splits/test.txt   (one receipt id per line)
        reports/split.json                                   (counts per split)

Rules:
- English receipts only.
- Stratified by `type`, so each split has the same mix of receipt types.
- Exact duplicate labels stay in the same split, so the test set can't leak into training.
- Flagged receipts are kept in every split. Test labels are reviewed separately later.
- Fixed seed: the same input always gives the same split.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def allocate(counts, target):
    """Share `target` slots across groups in proportion to their size (largest remainder)."""
    total = sum(counts.values())
    exact = {k: target * v / total for k, v in counts.items()}
    alloc = {k: int(x) for k, x in exact.items()}
    leftover = target - sum(alloc.values())
    for k in sorted(exact, key=lambda k: exact[k] - alloc[k], reverse=True)[:leftover]:
        alloc[k] += 1
    return alloc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="data/processed/labels.jsonl")
    parser.add_argument("--out-dir", default="splits")
    parser.add_argument("--report", default="reports/split.json")
    parser.add_argument("--test", type=int, default=2000)
    parser.add_argument("--val", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.labels, encoding="utf-8")]
    english = [r for r in rows if r["language"] == "english"]

    # Groups: a receipt plus any exact duplicates of it. A group moves as one unit.
    groups = defaultdict(list)
    for r in english:
        groups[r["duplicate_of"] or r["id"]].append(r)

    by_type = defaultdict(list)
    for key in sorted(groups):
        by_type[groups[key][0]["type"]].append(key)

    rng = random.Random(args.seed)
    type_sizes = {t: sum(len(groups[k]) for k in keys) for t, keys in by_type.items()}
    test_alloc = allocate(type_sizes, args.test)
    val_alloc = allocate(type_sizes, args.val)

    split_of = {}
    for t in sorted(by_type):
        keys = by_type[t][:]
        rng.shuffle(keys)
        filled = {"test": 0, "val": 0}
        for key in keys:
            size = len(groups[key])
            if filled["test"] + size <= test_alloc[t]:
                name = "test"
            elif filled["val"] + size <= val_alloc[t]:
                name = "val"
            else:
                name = "train"
            if name != "train":
                filled[name] += size
            for r in groups[key]:
                split_of[r["id"]] = name

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"seed": args.seed, "english_receipts": len(english), "splits": {}}
    for name in ("train", "val", "test"):
        ids = sorted(i for i, s in split_of.items() if s == name)
        (out_dir / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        members = [r for r in english if split_of[r["id"]] == name]
        report["splits"][name] = {
            "count": len(ids),
            "type": dict(Counter(r["type"] for r in members).most_common()),
            "clean": sum(not r["flags"] for r in members),
            "sum_check_ok": sum(r["sum_check"] == "ok" for r in members),
            "flagged": sum(bool(r["flags"]) for r in members),
        }

    # Safety checks: no overlap, nothing lost, duplicates never split apart.
    sets = {n: set((out_dir / f"{n}.txt").read_text().split()) for n in ("train", "val", "test")}
    assert not (sets["train"] & sets["test"]) and not (sets["train"] & sets["val"]) \
        and not (sets["val"] & sets["test"]), "splits overlap"
    assert sum(len(s) for s in sets.values()) == len(english), "receipts lost"
    for members in groups.values():
        assert len({split_of[r["id"]] for r in members}) == 1, "duplicate group split apart"
    report["checks"] = "no overlap · no receipts lost · duplicate groups kept together"

    # Training list without clear label errors. The split itself does not change;
    # val and test keep every receipt (test labels are reviewed by eye later).
    drop = {"sum_mismatch", "item_amount_not_number", "total_not_number", "currency_not_iso"}
    by_id = {r["id"]: r for r in english}
    dropped = Counter()
    keep = []
    for i in sorted(sets["train"]):
        bad = [f for f in by_id[i]["flags"] if f in drop or f.endswith(("_bad_format", "_future"))]
        if bad:
            dropped.update(bad)
        else:
            keep.append(i)
    (out_dir / "train_clean.txt").write_text("\n".join(keep) + "\n", encoding="utf-8")
    report["train_clean"] = {"count": len(keep), "dropped": len(sets["train"]) - len(keep),
                             "dropped_by_flag": dict(dropped.most_common())}

    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
