"""Builds notebooks/02_baseline.ipynb for expense-snap. Run: python3 notebooks/build_02_baseline.py notebooks/02_baseline.ipynb"""
import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


md("""
# Expense Snap · 02 Baseline (no training)

What this notebook does:

1. Runs 5 open models, **with no training**, on the same test receipts:
   - Qwen3.5-0.8B, Qwen3.5-2B, Qwen3.5-4B
   - Qwen3-VL-2B, Qwen3-VL-4B
2. Marks every model with our scorer (`scripts/score.py`), so the comparison is fair.
3. Shows one comparison table. This decides which base model we train.

**Before running:**

- Upload the new `expense-snap-colab.zip` (it now includes the scorer) to the same Drive folder as before. Replace the old one.
- **Runtime → Change runtime type → a GPU.**
  - A100 is fastest; L4 and T4 also work, just slower.
  - The batch size and number format adjust themselves: T4 uses fp16, A100 / L4 use bf16.

**Two runs:**

1. **First run:** `N_SAMPLE = 100` (cell 4). Run all.
2. **Second run:** change it to `N_SAMPLE = 500` and run all again.
   - The 500 always include the first 100, and the answers already saved are reused.
   - So only the 400 new receipts are run.
- Optional: add your **personal** Hugging Face token in Colab **Secrets** (🔑, name `HF_TOKEN`) for faster downloads.

**Safe to stop:** answers are saved to Drive after every batch. If Colab disconnects, run all again and it continues where it stopped.
""")

code(r'''
# 1. Setup: mount Drive and unpack our project files
from google.colab import drive
drive.mount('/content/drive')

import json, zipfile, pathlib, shutil, sys
DRIVE = pathlib.Path('/content/drive/MyDrive')
PROJECT = pathlib.Path('/content/expense-snap')

BUNDLE = DRIVE / 'expense-snap-colab.zip'
if not BUNDLE.exists():
    found = sorted(DRIVE.rglob('expense-snap-colab*.zip'), key=lambda p: p.stat().st_mtime, reverse=True)
    assert found, f'expense-snap-colab.zip not found anywhere in {DRIVE}'
    BUNDLE = found[0]
print('using bundle:', BUNDLE)

if PROJECT.exists():
    shutil.rmtree(PROJECT)
with zipfile.ZipFile(BUNDLE) as z:
    z.extractall(PROJECT)
assert (PROJECT / 'scripts/score.py').exists(), 'old bundle: upload the new expense-snap-colab.zip (with score.py)'

OUT = BUNDLE.parent / 'expense-snap-outputs' / 'baseline'
OUT.mkdir(parents=True, exist_ok=True)
print('results folder:', OUT)
sys.path.insert(0, str(PROJECT / 'scripts'))
''')

code(r'''
# 2. Install: only transformers (+ accelerate) is upgraded. Colab's other libraries stay as they are.
!pip -q install -U "transformers>=4.57" accelerate
# Fast kernels for Qwen3.5's linear-attention layers (same answers, much faster). Pure Python/Triton, no compiling.
!pip -q install flash-linear-attention
import torch, transformers
print('transformers', transformers.__version__, '| torch', torch.__version__)
assert torch.cuda.is_available(), 'No GPU: Runtime -> Change runtime type -> L4 GPU'
print('GPU:', torch.cuda.get_device_name(0), '|', round(torch.cuda.get_device_properties(0).total_memory / 1e9), 'GB')

# T4 has no bf16 support, so it uses fp16 instead. A100 / L4 use bf16.
try:
    bf16_ok = torch.cuda.is_bf16_supported(including_emulation=False)
except TypeError:  # older torch
    bf16_ok = torch.cuda.get_device_capability(0)[0] >= 8
DTYPE = torch.bfloat16 if bf16_ok else torch.float16
print('number format:', DTYPE)
''')

code(r'''
# 3. Download the images (same pinned revision and checksum as notebook 01) and unzip
import hashlib
from huggingface_hub import hf_hub_download

REVISION = '2e20fb6c4a482f1b61d68cf250be297c49f196b5'
EXPECTED_SHA256 = '3eddfd938e114ca6a65a29d578d6b44d166ed0c694fba68568a540f87c0499c4'
RB = pathlib.Path('/content/rb'); RB.mkdir(exist_ok=True)
IMG_DIR = RB / 'images'

if not IMG_DIR.exists():
    zip_path = pathlib.Path(hf_hub_download('T0rl/ReceiptBench', 'ReceiptBench_image_v1.zip',
                                            repo_type='dataset', revision=REVISION, local_dir=RB))
    h = hashlib.sha256()
    with open(zip_path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    assert h.hexdigest() == EXPECTED_SHA256, 'zip checksum does not match'
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist()
                   if not m.startswith('__MACOSX/') and not pathlib.Path(m).name.startswith('._')]
        z.extractall(IMG_DIR, members=members)
    zip_path.unlink()  # free disk space
print('images ready:', sum(1 for _ in IMG_DIR.rglob('*') if _.is_file()))
''')

code(r'''
# 4. Labels, image paths, and the fixed 500-receipt test sample
import random
from PIL import Image

labels = {}
for line in open(PROJECT / 'data/processed/labels.jsonl', encoding='utf-8'):
    row = json.loads(line)
    labels[row['id']] = row

IMAGE_EXT = {'.jpg', '.jpeg', '.png'}
paths = {p.stem: p for p in IMG_DIR.rglob('*') if p.suffix.lower() in IMAGE_EXT}

def opens(rid):
    try:
        with Image.open(paths[rid]) as im:
            im.size
        return True
    except Exception:
        return False

test_ids = sorted(i for i in (PROJECT / 'splits/test.txt').read_text().split() if i in paths and opens(i))

# One fixed random order of the test receipts. The first 100 are the quick run; the first 500
# are the full baseline. So the 500 always CONTAIN the 100, and the later run only adds 400 new ones.
ORDER = test_ids[:]
random.Random(42).shuffle(ORDER)
(OUT / 'test_order.txt').write_text('\n'.join(ORDER) + '\n')

N_SAMPLE = 100          # quick run: 100. Full run: change to 500 and run all again.
SAMPLE = ORDER[:N_SAMPLE]
print('test receipts with a readable image:', len(test_ids), '| sample:', len(SAMPLE))
from collections import Counter
print('sample types:', Counter(labels[i]['type'] for i in SAMPLE).most_common())
''')

code(r'''
# 5. The prompt (the same for every model) and image resizing (pixel budget 1280 x 1280)
FIELDS = ['type', 'std_start_time', 'orig_start_time', 'std_end_time', 'orig_end_time',
          'std_invoice_time', 'orig_invoice_time', 'place', 'departure', 'arrival',
          'std_curr', 'orig_curr', 'std_total', 'orig_total', 'seller_name',
          'seller_address', 'invoice_number', 'tax_number', 'detail']

# Prompt version 2. It describes each field the way the ReceiptBench labels write it
# (checked against the labels), and adds one worked example taken from the TRAINING set.
# v1 described place / seller_address / departure / arrival as street addresses, which the
# labels don't use, so those fields scored ~0 for every model.
PROMPT_VERSION = 'p2'

EXAMPLE = {   # training receipt 1_DiningTicket_409 (never a test receipt), shown as text only
    "type": "other", "std_start_time": "2014-05-22", "orig_start_time": "5/22/2014",
    "std_end_time": "", "orig_end_time": "", "std_invoice_time": "2014-05-22",
    "orig_invoice_time": "5/22/2014", "place": "United States-Hamden", "departure": "", "arrival": "",
    "std_curr": "USD", "orig_curr": ["$"], "std_total": "14.36", "orig_total": "14.36",
    "seller_name": ["SmokeBoxBBQ"], "seller_address": ["United States-Hamden"],
    "invoice_number": "39", "tax_number": "0000074",
    "detail": [{"content": "1 FXN DIET BIRCH", "amount": "1.50", "ifTax": False},
               {"content": "1 FULL BOX", "amount": "12.00", "ifTax": False},
               {"content": "TAX", "amount": "0.86", "ifTax": True}]}

PROMPT = """Read this receipt or travel document and return ONLY a JSON object with exactly the keys below, in this order.
Use "" (or [] for lists) when something is not printed. Do not guess.

- type: "other" (shops, restaurants, fuel, everything else), "plane", "hotel", "taxi", "train", "bus", "metro", "ship", "boat" or "ferry".
- Dates: every std_* date is YYYY-MM-DD; every orig_* date is copied exactly as printed.
  - std_start_time / orig_start_time: the service date. For a shop or restaurant this is the purchase date; for a flight or train the departure date; for a hotel the check-in date; for a taxi the ride date.
  - std_end_time / orig_end_time: only for services that end later, e.g. hotel check-out or arrival date. Otherwise "".
  - std_invoice_time / orig_invoice_time: the date the receipt or invoice was issued (often the same as the purchase date). "" if no issue date is printed.
- Locations are written as "Country-City" (e.g. "India-Mumbai", "US-Boston"), or just "Country" if no city is known. Never a street address.
  - place: where the purchase or service happened.
  - seller_address: list with the seller's location as "Country-City" (e.g. ["United States-Hamden"]).
  - departure / arrival: for travel documents only, the start and end location as "Country-City". Otherwise "".
- std_curr: 3-letter currency code (USD, INR, GBP, EUR, EGP, CAD, ...). orig_curr: list of the currency marks printed (e.g. ["$"], ["Rs."], ["AED"]).
- std_total: the final total paid, as a plain number like "22.51". orig_total: the total as printed, digits only (e.g. "1,505.28").
- seller_name: list with the seller / company name(s), as printed.
- invoice_number: the receipt, invoice, bill or booking number. tax_number: the seller's tax registration number (GST, VAT, TRN, ...), digits and letters only.
- detail: list of every money line on the receipt: items, service charges, discounts (negative amounts) and taxes. Each line is {"content": "<line text as printed>", "amount": "<line amount>", "ifTax": true only for tax lines}.

Example of the expected output for a small restaurant receipt:
""" + json.dumps(EXAMPLE, ensure_ascii=False) + """

Now return the JSON for the receipt in the image."""

BUDGET = 1280
def load_image(rid):
    with Image.open(paths[rid]) as im:
        im = im.convert('RGB')
    w, h = im.size
    s = (BUDGET * BUDGET / (w * h)) ** 0.5
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC) if s < 1 else im

print(PROMPT)
''')

code(r'''
# 6. Run one model on the sample and save its answers (resumes if stopped)
import gc, time
from transformers import AutoProcessor, AutoModelForImageTextToText

MAX_NEW_TOKENS = 2048

# Batch size from GPU memory: A100 (40/80 GB) 16 receipts at once, L4 (24 GB) 4, T4 (16 GB) 2.
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
BATCH = 16 if GPU_GB > 35 else 4 if GPU_GB > 20 else 2
print(f'GPU memory {GPU_GB:.0f} GB -> batch size {BATCH}')

def run_model(model_id, batch_size=BATCH):
    name = model_id.split('/')[-1]
    out_file = OUT / f'preds_{name}_{PROMPT_VERSION}.jsonl'
    done = set()
    if out_file.exists():
        done = {json.loads(l)['id'] for l in out_file.read_text().splitlines() if l.strip()}
    todo = [i for i in SAMPLE if i not in done]
    done = done & set(SAMPLE)
    print(f'\n=== {name}: {len(done)} done, {len(todo)} to go')
    if not todo:
        return out_file

    proc = AutoProcessor.from_pretrained(model_id)
    proc.tokenizer.padding_side = 'left'
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=DTYPE, device_map='cuda').eval()

    def chat_text():
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
        try:   # Qwen3.5 can "think" first; we want only the JSON
            return proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        except TypeError:
            return proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text = chat_text()

    def generate(batch):
        inputs = proc(text=[text] * len(batch), images=[load_image(i) for i in batch],
                      return_tensors='pt', padding=True).to('cuda')
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 temperature=None, top_p=None, top_k=None)
        return proc.batch_decode(out[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)

    with open(out_file, 'a', encoding='utf-8') as f:
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            try:
                answers = generate(batch)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                answers = [generate([i])[0] for i in batch]   # retry one at a time
            for rid, ans in zip(batch, answers):
                f.write(json.dumps({'id': rid, 'output': ans}, ensure_ascii=False) + '\n')
            f.flush()
            print(f'  {len(done) + start + len(batch)}/{len(SAMPLE)}  ({time.strftime("%H:%M:%S")})')

    del model, proc
    gc.collect(); torch.cuda.empty_cache()
    return out_file
''')

code(r'''
# 7. Run the models, one after another (smallest first)
# Prompt p1 (100 receipts) showed Qwen3.5 beats Qwen3-VL at 2B and 4B, so we keep only Qwen3.5:
# 0.8B and 2B are the ones we will train; 4B is a reference for "does bigger help".
MODELS = [
    'Qwen/Qwen3.5-0.8B',
    'Qwen/Qwen3.5-2B',
    'Qwen/Qwen3.5-4B',
]
for m in MODELS:
    run_model(m)
''')

code(r'''
# 8. Look at one answer per model (sanity check before scoring)
# On T4 (fp16), a model can sometimes produce garbage like "!!!!!!" or empty text. If you see that, tell me.
rid = SAMPLE[0]
print('receipt:', rid, '\nlabel total:', labels[rid]['label']['std_total'], labels[rid]['label']['std_curr'])
for m in MODELS:
    f = OUT / f"preds_{m.split('/')[-1]}_{PROMPT_VERSION}.jsonl"
    if f.exists():
        rows = {json.loads(l)['id']: json.loads(l) for l in f.read_text().splitlines() if l.strip()}
        print(f'\n--- {m}\n', rows.get(rid, {}).get('output', '(missing)')[:800])
''')

code(r'''
# 9. Score every model with our scorer and compare
import importlib, pandas as pd
import score as S
importlib.reload(S)

gold = {i: labels[i]['label'] for i in SAMPLE}
table, field_table = [], {}
for m in MODELS:
    name = m.split('/')[-1]
    f = OUT / f'preds_{name}_{PROMPT_VERSION}.jsonl'
    if not f.exists():
        continue
    preds = S.load_preds(f)
    report, _ = S.score_all(gold, preds, SAMPLE)
    (OUT / f'score_{name}_{PROMPT_VERSION}_{N_SAMPLE}.json').write_text(json.dumps(report, indent=2))
    table.append({'model': name,
                  'micro F1': report['overall_micro']['f1'],
                  'macro F1': report['overall_macro_f1'],
                  'valid JSON': report['valid_json_rate'],
                  'store+date+total+currency all right': report['key_fields_all_right_rate'],
                  'answered': f"{len(preds)}/{len(SAMPLE)}"})
    field_table[name] = {k: v['f1'] for k, v in report['fields'].items()}

summary = pd.DataFrame(table).sort_values('micro F1', ascending=False)
fields = pd.DataFrame(field_table)
summary.to_csv(OUT / f'baseline_summary_{PROMPT_VERSION}_{N_SAMPLE}.csv', index=False)
fields.to_csv(OUT / f'baseline_fields_{PROMPT_VERSION}_{N_SAMPLE}.csv')
print(f'OVERALL ({N_SAMPLE} test receipts, no training, prompt {PROMPT_VERSION})')
print(summary.to_string(index=False))
print('\nF1 per field')
print(fields.round(3).to_string())
''')

md("""
**After running:** send me the two tables from step 9 (overall, and per field).

They are also saved to Drive in `expense-snap-outputs/baseline/`:

- `baseline_summary_<prompt>_<N>.csv` and `baseline_fields_<prompt>_<N>.csv`
- every model's raw answers (`preds_<model>.jsonl`) and full score (`score_<model>.json`)
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": [], "gpuType": "L4"}, "accelerator": "GPU",
      "kernelspec": {"name": "python3", "display_name": "Python 3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")
