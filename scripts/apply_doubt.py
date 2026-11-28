"""Read Gemini's answers to the doubt questions (data/review/gemini_train/doubt/answers_*.raw.txt).

Each answer picks A or B (or writes a value) and quotes what it read ("printed").
An answer is only used when the quoted text supports it, because Gemini sometimes
picks the wrong letter. Writes doubt/decisions.jsonl: one row per question with
the decision (keep / fix / exclude / unclear) and why.
"""
import json, re, sys, glob, difflib
from pathlib import Path
root = Path(__file__).parent.parent
D = root / "data/review/gemini_train/doubt"
keys = json.load(open(D / "answer_key.json"))
MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}

def parse_answers():
    ans = {}
    for f in sorted(D.glob("answers_*.raw.txt")):
        t = re.sub(r"\s*\n\s*", " ", f.read_text(encoding="utf-8"))
        for m in re.findall(r"\{[^{}]*\}", t):
            try: a = json.loads(m)
            except ValueError: continue
            if "q" in a:
                a["printed"] = str(a.get("printed", a.get("print", "")) or "")
                ans[a["q"]] = a          # last answer wins
    return ans

def date_parts(s):
    """Numbers in a printed date: (set of day/month numbers, has_year)."""
    s = s.lower()
    nums = [int(x) for x in re.findall(r"\d+", s)]
    mon = next((MONTHS[m] for m in MONTHS if m in s), None)
    has_year = bool(re.search(r"(19|20)\d\d", s)) or (mon is not None and len(nums) >= 2) or len(nums) >= 3
    small = {n for n in nums if n <= 31}
    if mon: small.add(mon)
    return small, has_year

def date_ok(value, printed):
    if not re.fullmatch(r"(\d{4}-)?\d\d-\d\d", value):
        return False
    if not printed.strip() or not re.search(r"\d", printed):
        return False
    small, has_year = date_parts(printed)
    if (len(value) == 10) != has_year:
        return False
    mm, dd = int(value[-5:-3]), int(value[-2:])
    return mm in small and dd in small

def total_ok(value, printed):
    v = re.sub(r"[^0-9]", "", printed)
    w = re.sub(r"[^0-9]", "", value)
    return bool(w) and (v == w or v.rstrip("0") == w.rstrip("0"))

def seller_ok(value, printed):
    a, b = re.sub(r"[^a-z0-9]", "", value.lower()), re.sub(r"[^a-z0-9]", "", printed.lower())
    return bool(a) and bool(b) and (a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8)

def decide(k, a):
    ans = str(a.get("answer", "")).strip()
    p = a["printed"]
    if k["field"] == "problem":
        return ("exclude", "gemini: problem confirmed") if ans.lower() == "yes" else \
               ("keep", "gemini: not a problem") if ans.lower() == "no" else ("unclear", "bad answer")
    if ans in ("A", "B"):
        side, value = k["key"][ans], k[ans]
    else:
        side, value = "new", ans
    value = "" if value == "(empty)" else value
    if k["field"] == "type":
        ok = True
    elif value == "":
        ok = p.strip() in ("", "(empty)")
    else:
        ok = {"date": date_ok, "total": total_ok, "seller_name": seller_ok}[k["field"]](value, p)
    if not ok:
        return "unclear", f"printed text {p!r} does not support {value!r}"
    if side == "label":
        return "keep", "gemini: label is right"
    return "fix", f"gemini: {value!r} (printed {p!r})"

ans = parse_answers()
rows = []
for q, k in keys.items():
    if q not in ans:
        continue
    d, why = decide(k, ans[q])
    value = ans[q]["answer"]
    if value in ("A", "B"):
        value = k[value]
    rows.append({"q": q, "id": k["id"], "field": k["field"], "decision": d, "value": "" if value == "(empty)" else value, "why": why})
(D / "decisions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
from collections import Counter
print(f"{len(ans)} answers, {len(rows)} matched to questions, {len(keys) - len(rows)} questions without an answer")
for (d, f), n in sorted(Counter((r["decision"], r["field"]) for r in rows).items()):
    print(f"  {d:8} {f:12} {n}")
