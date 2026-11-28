"""Builds notebooks/01_data_prep.ipynb for expense-snap."""
import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


md("""
# Expense Snap · 01 Data prep (images)

What this notebook does:

1. Downloads the ReceiptBench images (about 5 GB, pinned revision) and checks the zip.
2. Matches every label to its image.
3. Shows sample `4_` images to confirm they are the non-English receipts.
4. Measures real token counts with the Qwen3.5-0.8B processor (image + prompt + JSON answer).
5. Builds review sheets for the flagged test receipts and the `$` receipts with no currency.

**Before running:** upload `expense-snap-colab.zip` to the top level of your Google Drive (My Drive).

**Runtime:** a CPU runtime is enough. Nothing here trains a model.

Results are saved to `My Drive/expense-snap-outputs/`.
""")

code(r'''
# 1. Setup: mount Drive and unpack our project files
from google.colab import drive
drive.mount('/content/drive')

import json, zipfile, pathlib, shutil
DRIVE = pathlib.Path('/content/drive/MyDrive')
PROJECT = pathlib.Path('/content/expense-snap')

# Find the bundle anywhere in Drive (top level first; also matches "expense-snap-colab (1).zip").
BUNDLE = DRIVE / 'expense-snap-colab.zip'
if not BUNDLE.exists():
    found = sorted(DRIVE.rglob('expense-snap-colab*.zip'), key=lambda p: p.stat().st_mtime, reverse=True)
    assert found, (f'expense-snap-colab.zip not found anywhere in {DRIVE}. '
                   'Check it finished uploading, to the same Google account Colab is using.')
    BUNDLE = found[0]
print('using bundle:', BUNDLE)

# Results go next to the bundle, in an "expense-snap-outputs" folder.
OUT = BUNDLE.parent / 'expense-snap-outputs'
OUT.mkdir(exist_ok=True)
print('results folder:', OUT)
if PROJECT.exists():
    shutil.rmtree(PROJECT)
with zipfile.ZipFile(BUNDLE) as z:
    z.extractall(PROJECT)
print(sorted(str(p.relative_to(PROJECT)) for p in PROJECT.rglob('*') if p.is_file())[:20])
''')

code(r'''
# 2. Install libraries. Only transformers is upgraded (needed for Qwen3.5).
# pandas, pillow, matplotlib and huggingface_hub come with Colab; we leave them as they are,
# because upgrading them breaks Colab's own tools.
!pip -q install -U "transformers>=4.57"
import transformers, pandas, PIL, huggingface_hub
print('transformers', transformers.__version__, '| pandas', pandas.__version__,
      '| pillow', PIL.__version__, '| huggingface_hub', huggingface_hub.__version__)
''')

code(r'''
# 3. Download the images at the same pinned revision as our labels, then verify the zip
import hashlib, shutil
from huggingface_hub import hf_hub_download

REVISION = '2e20fb6c4a482f1b61d68cf250be297c49f196b5'
EXPECTED_SHA256 = '3eddfd938e114ca6a65a29d578d6b44d166ed0c694fba68568a540f87c0499c4'
RB = pathlib.Path('/content/rb')
RB.mkdir(exist_ok=True)
print('free disk GB:', round(shutil.disk_usage('/content').free / 1e9, 1))

zip_path = pathlib.Path(hf_hub_download('T0rl/ReceiptBench', 'ReceiptBench_image_v1.zip',
                                        repo_type='dataset', revision=REVISION, local_dir=RB))
h = hashlib.sha256()
with open(zip_path, 'rb') as f:
    for block in iter(lambda: f.read(1 << 24), b''):
        h.update(block)
assert h.hexdigest() == EXPECTED_SHA256, 'zip checksum does not match'
print('zip OK:', zip_path, round(zip_path.stat().st_size / 1e9, 2), 'GB')
''')

code(r'''
# 4. Unzip (skip __MACOSX junk folders) and look at what is inside
IMG_DIR = RB / 'images'
if not IMG_DIR.exists():
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist()
                   if not m.startswith('__MACOSX/') and not pathlib.Path(m).name.startswith('._')]
        z.extractall(IMG_DIR, members=members)

from collections import Counter
files = [p for p in IMG_DIR.rglob('*') if p.is_file()]
print('files:', len(files))
print('extensions:', Counter(p.suffix.lower() for p in files).most_common())
print('top folders:', Counter(p.relative_to(IMG_DIR).parts[0] for p in files).most_common(5))
''')

code(r'''
# 5. Match every label to its image
from PIL import Image

IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff', '.gif', '.heic'}
labels = [json.loads(line) for line in open(PROJECT / 'data/processed/labels.jsonl', encoding='utf-8')]
by_id = {r['id']: r for r in labels}

images = {}
for p in files:
    if p.suffix.lower() in IMAGE_EXT:
        images.setdefault(p.stem, []).append(p)

no_image = sorted(set(by_id) - set(images))
no_label = sorted(set(images) - set(by_id))
several = {k: v for k, v in images.items() if len(v) > 1}
print('labels:', len(by_id), '| images:', len(images))
print('labels with no image:', len(no_image), no_image[:10])
print('images with no label:', len(no_label), no_label[:10])
print('ids with more than one image:', len(several), list(several.items())[:3])

# Image size and whether it opens. Only reads the header, so it's quick.
index, broken = {}, []
for rid, paths in images.items():
    if rid not in by_id:
        continue
    try:
        with Image.open(paths[0]) as im:
            w, h = im.size
        index[rid] = {'path': str(paths[0]), 'w': w, 'h': h}
    except Exception as e:
        broken.append((rid, str(e)[:80]))
print('broken images:', len(broken), broken[:5])

(OUT / 'image_index.json').write_text(json.dumps(
    {'index': index, 'no_image': no_image, 'no_label': no_label, 'broken': broken}, indent=1))
''')

code(r'''
# 6. Image shapes: how many are tall and thin (long receipts that may need cutting into chunks)
import pandas as pd
sizes = pd.DataFrame([{'id': k, **v} for k, v in index.items()])
sizes['ratio'] = sizes['h'] / sizes['w']
print(sizes[['w', 'h', 'ratio']].describe(percentiles=[.5, .9, .99]).round(2))
for r in (2, 3, 4, 6):
    print(f'height/width > {r}:', int((sizes['ratio'] > r).sum()))
''')

code(r'''
# 7. Is every 4_ file non-English? Look at the samples by eye.
import random
import matplotlib.pyplot as plt

def show(ids, title, n=12, seed=0):
    ids = random.Random(seed).sample(ids, min(n, len(ids)))
    fig, axes = plt.subplots(2, 6, figsize=(24, 10))
    for ax, rid in zip(axes.flat, ids):
        with Image.open(index[rid]['path']) as im:
            im = im.convert('RGB'); im.thumbnail((700, 700))
            ax.imshow(im)
        ax.set_title(rid, fontsize=9); ax.axis('off')
    fig.suptitle(title); plt.show()

four = [i for i in index if i.startswith('4_')]
other = [i for i in index if not i.startswith('4_')]
show(four, '4_ files: expected non-English')
show(other, 'other files: expected English')
''')

md("""
**Check above:** if the `4_` receipts are non-English and the others are English, the English filter in `check_labels.py` is right. If not, tell me what you saw.
""")

code(r'''
# 8. Token counts with the Qwen3.5-0.8B processor
# Counts image tokens + prompt + JSON answer for a sample, at three PIXEL BUDGETS.
# A budget limits the image AREA (not the long side), so tall receipts stay readable:
# a 4x-tall receipt at budget 1280x1280 becomes ~640 x 2560 instead of 320 x 1280.
import numpy as np
from transformers import AutoProcessor

MODEL = 'Qwen/Qwen3.5-0.8B'
proc = AutoProcessor.from_pretrained(MODEL)
tok = proc.tokenizer

FIELDS = ['type', 'std_start_time', 'orig_start_time', 'std_end_time', 'orig_end_time',
          'std_invoice_time', 'orig_invoice_time', 'place', 'departure', 'arrival',
          'std_curr', 'orig_curr', 'std_total', 'orig_total', 'seller_name',
          'seller_address', 'invoice_number', 'tax_number', 'detail']
PROMPT = 'Extract this receipt as JSON with these fields: ' + ', '.join(FIELDS) + '.'

def answer_text(label):
    return json.dumps({k: label.get(k) for k in FIELDS}, ensure_ascii=False, separators=(',', ':'))

image_token_id = getattr(proc, 'image_token_id', None)
if image_token_id is None:
    image_token_id = tok.convert_tokens_to_ids(getattr(proc, 'image_token', '<|image_pad|>'))
print('image token id:', image_token_id)

def resize(im, budget_side):
    """Shrink so that width x height <= budget_side**2, keeping the shape. Never enlarges."""
    im = im.convert('RGB')
    w, h = im.size
    s = (budget_side * budget_side / (w * h)) ** 0.5
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC) if s < 1 else im

def count(rid, budget_side):
    label = by_id[rid]['label']
    messages = [
        {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]},
        {'role': 'assistant', 'content': [{'type': 'text', 'text': answer_text(label)}]},
    ]
    text = proc.apply_chat_template(messages, tokenize=False)
    with Image.open(index[rid]['path']) as im:
        ratio = im.size[1] / im.size[0]
        im = resize(im, budget_side)
    ids = proc(text=[text], images=[im], return_tensors='np')['input_ids'][0]
    return {'id': rid, 'budget': f'{budget_side}x{budget_side}', 'ratio': round(ratio, 2),
            'width_after': im.size[0], 'total': len(ids),
            'image': int((ids == image_token_id).sum()),
            'answer': len(tok(answer_text(label))['input_ids'])}

english_ids = sorted(i for i in index if by_id[i]['language'] == 'english')  # sorted: same sample every run
sample = random.Random(42).sample(english_ids, min(600, len(english_ids)))
rows = []
for size in (1024, 1280, 1536):
    for rid in sample:
        try:
            rows.append(count(rid, size))
        except Exception as e:
            print('failed', rid, size, str(e)[:100])
tokens = pd.DataFrame(rows)
tokens.to_csv(OUT / 'token_counts_sample.csv', index=False)

print(tokens.groupby('budget')[['image', 'answer', 'total']].describe(percentiles=[.5, .9, .99]).round(0).T)
for budget, g in tokens.groupby('budget'):
    print(f'\nbudget {budget}:', {f'> {cap}': f"{(g['total'] > cap).mean():.1%}" for cap in (2048, 3072, 4096, 5120)})
    tall = g[g['ratio'] > 4]
    if len(tall):
        print(f'  receipts taller than 4x in sample: {len(tall)} | width after resize: '
              f"median {int(tall['width_after'].median())} px, min {int(tall['width_after'].min())} px")
''')

code(r'''
# 9. JSON answer length for ALL English labels (text only, fast)
ans = pd.Series({r['id']: len(tok(answer_text(r['label']))['input_ids'])
                 for r in labels if r['language'] == 'english'})
print(ans.describe(percentiles=[.5, .9, .99, .999]).round(0))
for cap in (512, 1024, 2048, 3072):
    print(f'answer > {cap} tokens:', int((ans > cap).sum()))
ans.to_csv(OUT / 'answer_tokens_all.csv', header=['answer_tokens'])
''')

code(r'''
# 10. Review sheets: flagged TEST receipts, and $ receipts with no currency code
import base64, io, csv, html

split_of = {}
for name in ('train', 'val', 'test'):
    for rid in (PROJECT / f'splits/{name}.txt').read_text().split():
        split_of[rid] = name

REVIEW_FLAGS = {'sum_mismatch', 'no_currency_but_symbol', 'currency_not_iso',
                'item_amount_not_number', 'total_not_number'}
def needs_review(r):
    return any(f in REVIEW_FLAGS or f.endswith(('_bad_format', '_future')) for f in r['flags'])

test_review = [r for r in labels if split_of.get(r['id']) == 'test' and needs_review(r) and r['id'] in index]
dollar_review = [r for r in labels if r['language'] == 'english' and r['id'] in index
                 and 'no_currency_but_symbol' in r['flags']
                 and any(str(s).strip() == '$' for s in r['label'].get('orig_curr') or [])]
print('test receipts to review:', len(test_review), '| $ receipts to review:', len(dollar_review))

def thumb(rid, side=900):
    with Image.open(index[rid]['path']) as im:
        im = im.convert('RGB'); im.thumbnail((side, side * 3))
        buf = io.BytesIO(); im.save(buf, 'JPEG', quality=70)
    return base64.b64encode(buf.getvalue()).decode()

def write_review(rows, name, per_page=100):
    folder = OUT / 'review' / name
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f'{name}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'split', 'flags', 'std_total', 'items_sum', 'std_curr', 'orig_curr',
                    'std_invoice_time', 'decision (ok / fix / drop)', 'correct value', 'note'])
        for r in rows:
            L = r['label']
            w.writerow([r['id'], split_of.get(r['id'], ''), ' '.join(r['flags']), L.get('std_total'),
                        r['derived']['items_sum'], L.get('std_curr'), ' '.join(map(str, L.get('orig_curr') or [])),
                        L.get('std_invoice_time'), '', '', ''])
    for page in range(0, len(rows), per_page):
        parts = ['<html><meta charset="utf-8"><body style="font-family:sans-serif">']
        for r in rows[page:page + per_page]:
            L = r['label']
            items = ''.join(f"<li>{html.escape(str(i.get('content')))}: {html.escape(str(i.get('amount')))}"
                            f"{' (tax)' if i.get('ifTax') else ''}</li>" for i in (L.get('detail') or [])[:40])
            parts.append(
                f"<div style='display:flex;gap:16px;border-bottom:1px solid #ccc;padding:12px'>"
                f"<img src='data:image/jpeg;base64,{thumb(r['id'])}' style='max-width:480px'>"
                f"<div><h3>{r['id']}</h3><p><b>flags:</b> {' '.join(r['flags'])}</p>"
                f"<p><b>total:</b> {html.escape(str(L.get('std_total')))} · <b>items sum:</b> {r['derived']['items_sum']}"
                f" · <b>currency:</b> {html.escape(str(L.get('std_curr')))} (printed: {html.escape(str(L.get('orig_curr')))})"
                f" · <b>date:</b> {html.escape(str(L.get('std_invoice_time')))}</p><ul>{items}</ul></div></div>")
        parts.append('</body></html>')
        (folder / f'{name}_page{page // per_page + 1:02d}.html').write_text(''.join(parts), encoding='utf-8')
    print('saved', len(rows), 'rows to', folder)

write_review(test_review, 'test_flagged')
write_review(dollar_review, 'dollar_currency')
''')

code(r'''
# 11. Final training list: drop receipts that don't fit the length limit
# Exact token count (image + prompt + answer) for EVERY English receipt at our chosen settings.
# Uses count() from cell 8, so run cell 8 first.
BUDGET = 1280      # image pixel budget: 1280 x 1280
MAX_LEN = 3072     # max tokens per training example

all_rows = []
for n, rid in enumerate(sorted(i for i in index if by_id[i]['language'] == 'english')):
    try:
        all_rows.append(count(rid, BUDGET))
    except Exception as e:
        print('failed', rid, str(e)[:100])
    if n % 1000 == 0:
        print('done', n)
totals = pd.DataFrame(all_rows).set_index('id')
totals.to_csv(OUT / f'token_totals_{BUDGET}.csv')

train_clean = (PROJECT / 'splits/train_clean.txt').read_text().split()
no_image = [i for i in train_clean if i not in totals.index]          # e.g. the broken images
too_long = [i for i in train_clean if i in totals.index and totals.at[i, 'total'] > MAX_LEN]
train_final = [i for i in train_clean if i in totals.index and totals.at[i, 'total'] <= MAX_LEN]

(OUT / 'train_final.txt').write_text('\n'.join(train_final) + '\n')
(OUT / 'train_removed.json').write_text(json.dumps(
    {'budget': BUDGET, 'max_len': MAX_LEN, 'too_long': too_long, 'no_image': no_image}, indent=1))

print(f'\ntrain_clean: {len(train_clean)}')
print(f'removed, too long (> {MAX_LEN} tokens): {len(too_long)}')
print(f'removed, no readable image: {len(no_image)}')
print(f'train_final: {len(train_final)}  -> saved to {OUT / "train_final.txt"}')
for name in ('val', 'test'):
    ids = [i for i in (PROJECT / f'splits/{name}.txt').read_text().split() if i in totals.index]
    over = int((totals.loc[ids, 'total'] > MAX_LEN).sum())
    print(f'{name}: {over} of {len(ids)} over {MAX_LEN} (kept: we test on every receipt)')
''')

md("""
**After running:**

- Download from `My Drive/expense-snap-outputs/`:
  - `image_index.json`
  - `token_counts_sample.csv`
  - `answer_tokens_all.csv`
  - `token_totals_1280.csv`, `train_final.txt` and `train_removed.json` (from cell 11)
- Paste the printed results from steps 5–9 back to me (or share the files).
- **Review sheets** (`review/…`):
  1. Open the HTML pages to see each receipt next to its label.
  2. Fill in the CSV (`decision`, `correct value`, `note`). You can open it in Google Sheets.
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": []},
      "kernelspec": {"name": "python3", "display_name": "Python 3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")
