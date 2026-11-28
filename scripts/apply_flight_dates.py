"""Turn Gemini's flight booking dates (data/review/gemini_flights/answers_NN.raw.txt) into fixes.

Only fills std_invoice_time where the label has none. A date is used only when Gemini also
copied the printed label ("Booked on ...", "Date of issue ...") so it can be checked; ids in
--skip are left alone. "Flight booked on 07 January" (no year) becomes "01-07".
Appends to data/review/fixes.jsonl and prints what it added. Safe to rerun: ids already
fixed are skipped.
"""
import argparse, json, re
from pathlib import Path

MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
DATE_WORDS = re.compile(r"book|issue|purchase|reserv|created|date|confirm|invoice", re.I)

def answers(folder):
    for raw in sorted(folder.glob("answers_*.raw.txt")):
        batch = {p.stem for p in (folder / f"batch_{raw.name.split('.')[0].split('_')[1]}").glob("*.jpg")}
        text = re.sub(r"\s*\n\s*", " ", raw.read_text(encoding="utf-8"))
        for a in (json.loads(m) for m in re.findall(r"\{[^{}]*\}", text)):
            a["in_batch"] = a["id"] in batch
            yield a

def printed_matches(date, printed):
    """The day and month of `date` must appear in the copied text (catches a mistyped date)."""
    day, month = int(date[-2:]), int(date[-5:-3])
    names = [k for k, v in MONTHS.items() if v == month]
    has_month = any(n in printed.lower() for n in names) or re.search(rf"\b0?{month}\b", printed)
    return bool(has_month and re.search(rf"(?<!\d)0?{day}(?!\d)", printed))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=["3_FlightItinerary_129", "2_FlightTicket_485", "3_FlightItinerary_851", "3_FlightItinerary_866"],
                    help="checked on the image: not a booking date (boarding-pass flight date, print date)")
    ap.add_argument("--accept", nargs="*", default=[], help="checked on the image: date is right though no label was copied")
    args = ap.parse_args()
    root = Path(__file__).parent.parent
    labels = {json.loads(l)["id"]: json.loads(l) for l in open(root / "data/processed/labels.jsonl")}
    done = {json.loads(l)["id"] for l in open(root / "data/review/fixes.jsonl")
            if '"std_invoice_time"' in l and "flight_booking_date" in l}
    folder = root / "data/review/gemini_flights"
    sent = {p.stem for p in folder.glob("batch_*/*.jpg")}      # ids Gemini actually got (it can misread an id)
    out = []
    for a in answers(folder):
        rid, date, printed = a["id"], a.get("booking_date", "").strip(), a.get("printed_as", "").strip()
        if not a["in_batch"] or rid in args.skip or rid in done or labels[rid]["label"].get("std_invoice_time"):
            continue
        if not date:
            m = re.search(r"booked on (\d{1,2}) ([A-Za-z]{3})[a-z]*$", printed, re.I)
            if m and m[2].lower() in MONTHS:
                date = f"{MONTHS[m[2].lower()]:02d}-{int(m[1]):02d}"
        has_year = re.search(r"(19|20)\d{2}|\d[/.-]\d{1,2}[/.-]\d{2}\b|[A-Za-z]{3}\s*'?\d{2}\b", printed)
        if date and not has_year and re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            date = date[5:]                                   # year not printed: never guess it
        if not date or not re.fullmatch(r"(\d{4}-)?\d{2}-\d{2}", date) or not (DATE_WORDS.search(printed) or rid in args.accept):
            continue
        if re.search(r"print|d\.date|depart|travel|flight date", printed, re.I) or not printed_matches(date, printed):
            continue
        out.append({"id": rid, "field": "std_invoice_time", "from": "", "to": date,
                    "why": "flight_booking_date:" + printed[:60]})
    with open(root / "data/review/fixes.jsonl", "a", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    for o in out:
        print(f"{o['id']:26} {o['to']:11} {o['why'][20:]}")
    print(len(out), "fixes added")

if __name__ == "__main__":
    main()
