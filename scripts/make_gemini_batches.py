"""Make upload batches for a manual label check in Google AI Studio (Gemini).

Each image gets its receipt id printed in a white band on top, so Gemini can say which receipt
each answer belongs to. Images are split into folders of --batch-size.

Writes: data/review/gemini_<split>/batch_NN/<id>.jpg and prompt.txt
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ZIP = ("datasets/T0rl/ReceiptBench@2e20fb6c4a482f1b61d68cf250be297c49f196b5/"
       "ReceiptBench_image_v1.zip")


def stamp(im, rid, budget=1600):
    im = im.convert("RGB")
    w, h = im.size
    s = min(1.0, (budget * budget / (w * h)) ** 0.5)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC) if s < 1 else im
    band = 60
    out = Image.new("RGB", (max(im.width, 700), im.height + band), "white")
    out.paste(im, (0, band))
    d = ImageDraw.Draw(out)
    font = None
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"):
        try:
            font = ImageFont.truetype(name, 40)
            break
        except OSError:
            pass
    font = font or ImageFont.load_default()
    d.text((10, 8), f"ID: {rid}", fill="red", font=font)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--ids", help="file with receipt ids (instead of a split)")
    ap.add_argument("--name", help="output folder name, default gemini_<split>")
    args = ap.parse_args()
    root = Path(__file__).parent.parent
    labels = {}
    for line in open(root / "data/processed/labels.jsonl", encoding="utf-8"):
        r = json.loads(line)
        labels[r["id"]] = r
    source = Path(args.ids) if args.ids else root / f"splits/{args.split}.txt"
    ids = [i for i in source.read_text().split() if not labels[i].get("excluded")]
    order = {i: n for n, i in enumerate(ids)}
    out = root / "data/review" / (args.name or f"gemini_{args.split}")
    out.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfFileSystem
    done = 0
    with HfFileSystem().open(ZIP, "rb", block_size=1 << 20) as f:
        z = zipfile.ZipFile(f)
        for m in z.namelist():
            p = Path(m)
            if m.startswith("__MACOSX/") or p.name.startswith("._") or p.stem not in order:
                continue
            n = order[p.stem]
            folder = out / f"batch_{n // args.batch_size + 1:02d}"
            folder.mkdir(exist_ok=True)
            if (folder / f"{p.stem}.jpg").exists():           # resume after a dropped connection
                done += 1
                continue
            stamp(Image.open(io.BytesIO(z.read(m))), p.stem).save(folder / f"{p.stem}.jpg", quality=88)
            done += 1
    print(f"{done} of {len(ids)} images written to {out}")
    (out / "ids.txt").write_text("\n".join(ids) + "\n")


if __name__ == "__main__":
    main()
