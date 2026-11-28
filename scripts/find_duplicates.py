"""Find duplicate receipts in ReceiptBench, so a test receipt never also sits in train or val.

Reads:  data/processed/labels.jsonl (from check_labels.py), splits/{train,val,test}.txt,
        the image zip's file index on the Hugging Face Hub (checksum + size per image; no image
        is downloaded)
Writes: reports/duplicates.json
        --write-exclude: appends the copies to drop to data/review/exclude.txt

Two kinds of duplicate:
- same_image: byte-identical image files (same CRC-32 and size).
- same_core:  same seller, date (with or without year) and total, all three filled.
              Usually two photos of one receipt.

Which copy is kept: the one in test, else val, else train (lowest id first). The others are
dropped when they are a same_image copy, or a same_core copy in a different split (a leak).
same_core pairs inside one split are only listed: they need a look at the images.
"""

import argparse
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from core import to_core  # noqa: E402

ZIP = ("datasets/T0rl/ReceiptBench@2e20fb6c4a482f1b61d68cf250be297c49f196b5/"
       "ReceiptBench_image_v1.zip")
SPLIT_RANK = {"test": 0, "val": 1, "train": 2}


def image_index():
    from huggingface_hub import HfFileSystem
    with HfFileSystem().open(ZIP, "rb", block_size=1 << 20) as f:
        infos = zipfile.ZipFile(f).infolist()
    out = {}
    for i in infos:
        name = Path(i.filename).name
        if i.filename.startswith("__MACOSX/") or name.startswith("._") or i.is_dir():
            continue
        out[Path(name).stem] = (i.CRC, i.file_size)
    return out


def norm(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="data/processed/labels.jsonl")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--report", default="reports/duplicates.json")
    ap.add_argument("--exclude", default="data/review/exclude.txt")
    ap.add_argument("--write-exclude", action="store_true")
    args = ap.parse_args()

    split_of = {}
    for name in SPLIT_RANK:
        for i in (Path(args.splits) / f"{name}.txt").read_text().split():
            split_of[i] = name
    rows = {}
    for line in open(args.labels, encoding="utf-8"):
        r = json.loads(line)
        if r["id"] in split_of and not r.get("excluded"):
            rows[r["id"]] = r

    def keep_order(ids):
        return sorted(ids, key=lambda i: (SPLIT_RANK[split_of[i]], i))

    images = image_index()
    by_image = defaultdict(list)
    for i in rows:
        crc_size = images.get(i)
        if crc_size and crc_size[1] > 0:
            by_image[crc_size].append(i)
    same_image = [keep_order(g) for g in by_image.values() if len(g) > 1]

    by_core = defaultdict(list)
    for i, r in rows.items():
        c = to_core(r["label"])
        key = (norm(c["seller_name"]), c["date"], norm(c["total"]))
        if all(key) and re.fullmatch(r"(\d{4}-)?\d{2}-\d{2}", c["date"]):
            by_core[key].append(i)
    same_core = [keep_order(g) for g in by_core.values() if len(g) > 1]

    drop, review = {}, []
    for g in same_image:
        for i in g[1:]:
            drop[i] = f"same image as {g[0]}"
    for g in same_core:
        keep = g[0]
        for i in g[1:]:
            if i in drop:
                continue
            if split_of[i] != split_of[keep]:
                drop[i] = f"same seller/date/total as {keep} ({split_of[keep]})"
            else:
                review.append([keep, i])

    report = {
        "same_image_groups": same_image,
        "same_core_groups": same_core,
        "drop": drop,
        "drop_by_split": {s: sum(split_of[i] == s for i in drop) for s in SPLIT_RANK},
        "same_split_pairs_to_check": review,
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: (len(v) if isinstance(v, (list, dict)) and k != "drop_by_split" else v)
                      for k, v in report.items()}, indent=1))

    if args.write_exclude and drop:
        with open(args.exclude, "a", encoding="utf-8") as f:
            f.write("# Duplicates found by scripts/find_duplicates.py\n")
            for i in sorted(drop):
                f.write(f"{i}  # {drop[i]}\n")
        print(f"added {len(drop)} ids to {args.exclude}")


if __name__ == "__main__":
    main()
