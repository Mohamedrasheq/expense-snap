"""Compare Gemini's answers (data/review/gemini_<split>/answers_NN.raw.txt) with our labels.

Reads every answers_*.raw.txt (pasted text, line breaks anywhere), writes the clean
answers_NN.jsonl next to it, and prints / saves the disagreements per field.
"""
import json
import re
import sys
from pathlib import Path

root = Path(__file__).parent.parent
sys.path.insert(0, str(root / "scripts"))
from core import to_core  # noqa: E402

split = sys.argv[1] if len(sys.argv) > 1 else "val"
folder = root / f"data/review/gemini_{split}"
labels = {}
for line in open(root / "data/processed/labels.jsonl", encoding="utf-8"):
    r = json.loads(line)
    labels[r["id"]] = to_core(r["label"])


def parse(text):
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r'("id": "[^"]*"), ("[a-z]+"),', r'\1, "type": \2,', text)  # Gemini sometimes drops the "type" key
    return [json.loads(m) for m in re.findall(r"\{[^{}]*\}", text)]


def norm(field, v):
    v = str(v or "").strip()
    if field == "total":
        t = re.sub(r"[^0-9.,]", "", v)
        if re.fullmatch(r"\d{1,3}(\.\d{3})+", t):   # dots as thousands: 285.500 (IDR) = 285500
            t = t.replace(".", "")
        elif re.search(r",\d{2}$", t):            # decimal comma: 121,50 or 1.234,50
            t = t.replace(".", "").replace(",", ".")
        t = t.replace(",", "")
        try:
            return "" if float(t) == 0 else f"{float(t):.2f}"
        except ValueError:
            return v
    if field == "seller_name":
        return re.sub(r"[^a-z0-9]", "", v.lower())
    return v.lower()


rows = []
for raw in sorted(folder.glob("answers_*.raw.txt")):
    answers = list({a["id"]: a for a in parse(raw.read_text(encoding="utf-8"))}.values())  # re-uploads: last answer wins
    batch = raw.name.split(".")[0].split("_")[1]            # "07", or a range like "12-24"
    if batch.replace("-", "").isdigit():
        first, last = (batch.split("-") + [batch])[:2]
        folders = [folder / f"batch_{n:02d}" for n in range(int(first), int(last) + 1)]
    else:
        folders = [folder / f"batch_{batch}"]                 # e.g. batch_missed (re-sent images)
    expected = {p.stem for d in folders for p in d.glob("*.jpg")}
    got = {a["id"] for a in answers}
    if got != expected:
        print(f"batch {batch}: missing {sorted(expected - got)} extra {sorted(got - expected)}")
    with open(folder / f"answers_{batch}.jsonl", "w", encoding="utf-8") as f:
        for a in answers:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    for a in answers:
        lab = labels.get(a["id"])
        if lab is None:
            continue
        for field in ["type", "seller_name", "date", "total"]:
            g, l = norm(field, a.get(field)), norm(field, lab[field])
            if field == "seller_name" and g and l and (g in l or l in g):
                continue
            if g != l:
                rows.append({"batch": batch, "id": a["id"], "field": field, "label": lab[field],
                             "gemini": a.get(field, ""), "gemini_unsure": field in a.get("unsure", "")})
n = sum(1 for _ in folder.glob("answers_*.jsonl"))
(folder / "disagreements.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                            encoding="utf-8")
print(f"{n} batches compared, {len(rows)} disagreements, {len({r['id'] for r in rows})} receipts")
for r in rows:
    print(f"  {r['id']:24} {r['field']:12} label={r['label']!r:30} gemini={r['gemini']!r}"
          + ("  (gemini unsure)" if r["gemini_unsure"] else ""))
