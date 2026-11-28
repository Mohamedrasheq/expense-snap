"""Builds notebooks/04_test.ipynb for expense-snap. Run: python3 notebooks/build_04_test.py notebooks/04_test.ipynb"""
import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


md("""
# Expense Snap · 04 Full test (trained model v1)

What this notebook does:

1. Loads our trained model (`runs/v1/final` in the private model repo).
2. Answers **all 2,000 test receipts** (no training).
3. Scores them with our scorer: overall, normal vs long receipts, and per receipt type.

**Before running:**

- Upload the new `expense-snap-colab.zip` to the same Drive folder as before (replace the old one).
  It has the fixed labels and the new scorer (loop guard).
- Add your **personal** Hugging Face token in Colab **Secrets** (🔑 on the left), name `HF_TOKEN`,
  and switch on "Notebook access". It is needed because the model repo is private.
- **Runtime → Change runtime type → A100** (L4 also works, just slower). The GPU must support bf16.

**Safe to stop:** answers are saved to Drive after every batch. If Colab disconnects, run all again
and it continues where it stopped.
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
assert 'def extract_answer' in (PROJECT / 'scripts/score.py').read_text(), \
    'old bundle: upload the new expense-snap-colab.zip (scorer with the loop guard)'

OUT = BUNDLE.parent / 'expense-snap-outputs' / 'test_v1'
OUT.mkdir(parents=True, exist_ok=True)
print('results folder:', OUT)
sys.path.insert(0, str(PROJECT / 'scripts'))
''')

code(r'''
# 2. Install and check the GPU
!pip -q install -U "transformers>=5" accelerate
!pip -q install flash-linear-attention
import torch, transformers
print('transformers', transformers.__version__, '| torch', torch.__version__)
assert torch.cuda.is_available(), 'No GPU: Runtime -> Change runtime type -> A100'
assert torch.cuda.is_bf16_supported(), 'This GPU has no bf16 (e.g. T4): pick A100 or L4'
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
print('GPU:', torch.cuda.get_device_name(0), '|', round(GPU_GB), 'GB')
''')

code(r'''
# 3. Download our trained model (private repo: needs HF_TOKEN in Colab Secrets)
import os
from google.colab import userdata
from huggingface_hub import snapshot_download, hf_hub_download

os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
MODEL_REPO, RUN = 'rasheq/expense-snap-0.8b', 'v1'
local = snapshot_download(MODEL_REPO, allow_patterns=[f'runs/{RUN}/final/*', f'runs/{RUN}/test_order.txt'],
                          local_dir='/content/model')
MODEL_DIR = pathlib.Path(local) / f'runs/{RUN}/final'
TRAIN_ORDER = (pathlib.Path(local) / f'runs/{RUN}/test_order.txt').read_text().split()
print('model files:', sorted(p.name for p in MODEL_DIR.iterdir()))
''')

code(r'''
# 4. Download the images (same pinned revision and checksum as before) and unzip
import hashlib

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
# 5. Labels and the test list (same order as training used, so the first 100 are our usual sample)
import random
from collections import Counter
from PIL import Image

labels = {}
for line in open(PROJECT / 'data/processed/labels.jsonl', encoding='utf-8'):
    row = json.loads(line)
    labels[row['id']] = row
fixed = sum(any(f.get('why') == 'copied_from_orig_total' for f in r['fixes']) for r in labels.values())
assert fixed > 0, 'old labels in the bundle: upload the new expense-snap-colab.zip'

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
ORDER = test_ids[:]
random.Random(42).shuffle(ORDER)
assert ORDER == TRAIN_ORDER, 'test order differs from the one used in training'
(OUT / 'test_order.txt').write_text('\n'.join(ORDER) + '\n')

LONG = 3000   # label longer than this = "long receipt" (scored separately)
print('test receipts:', len(ORDER), '| long:', sum(labels[i]['label_chars'] > LONG for i in ORDER))
print('types:', Counter(labels[i]['type'] for i in ORDER).most_common())
''')

code(r'''
# 6. Prompt and image size: exactly as in training (scripts/train.py)
FIELDS = ['type', 'std_start_time', 'orig_start_time', 'std_end_time', 'orig_end_time',
          'std_invoice_time', 'orig_invoice_time', 'place', 'departure', 'arrival',
          'std_curr', 'orig_curr', 'std_total', 'orig_total', 'seller_name',
          'seller_address', 'invoice_number', 'tax_number', 'detail']
PROMPT = 'Extract this receipt as JSON with these fields: ' + ', '.join(FIELDS) + '.'

BUDGET = 1280
def load_image(rid):
    with Image.open(paths[rid]) as im:
        im = im.convert('RGB')
    w, h = im.size
    s = (BUDGET * BUDGET / (w * h)) ** 0.5
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC) if s < 1 else im

from transformers import AutoProcessor, AutoModelForImageTextToText
proc = AutoProcessor.from_pretrained(MODEL_DIR)
proc.tokenizer.padding_side = 'left'
messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
TEXT = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
print(TEXT)
''')

code(r'''
# 7. Answer all test receipts (saved to Drive after every batch; resumes if stopped)
import time
MAX_NEW_TOKENS = 2048     # same as before; longer only helps loops, not answers
BATCH = 16 if GPU_GB > 35 else 8
print('batch size:', BATCH)

model = AutoModelForImageTextToText.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map='cuda').eval()

PRED_FILE = OUT / f'preds_test_{len(ORDER)}.jsonl'
done = set()
if PRED_FILE.exists():
    done = {json.loads(l)['id'] for l in PRED_FILE.read_text().splitlines() if l.strip()}
todo = [i for i in ORDER if i not in done]
print(f'{len(done)} done, {len(todo)} to go')

def generate(batch):
    inputs = proc(text=[TEXT] * len(batch), images=[load_image(i) for i in batch],
                  return_tensors='pt', padding=True).to('cuda')
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
    return proc.batch_decode(out[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)

start_time = time.time()
with open(PRED_FILE, 'a', encoding='utf-8') as f:
    for start in range(0, len(todo), BATCH):
        batch = todo[start:start + BATCH]
        try:
            answers = generate(batch)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            answers = [generate([i])[0] for i in batch]   # retry one at a time
        for rid, ans in zip(batch, answers):
            f.write(json.dumps({'id': rid, 'output': ans}, ensure_ascii=False) + '\n')
        f.flush()
        n = start + len(batch)
        left = (time.time() - start_time) / n * (len(todo) - n) / 60
        print(f'  {len(done) + n}/{len(ORDER)}  ({time.strftime("%H:%M:%S")}, ~{left:.0f} min left)')
print('all answers saved:', PRED_FILE)
''')

code(r'''
# 8. Score: all receipts, normal vs long, and per type
import importlib, pandas as pd
import score as S
importlib.reload(S)

gold = {i: labels[i]['label'] for i in ORDER}
preds = S.load_preds(PRED_FILE)
assert set(preds) >= set(ORDER), f'{len(set(ORDER) - set(preds))} receipts have no answer yet: run step 7 again'

groups = {
    'all': ORDER,
    'first 100 (our usual sample)': ORDER[:100],
    'normal (label <= 3000 chars)': [i for i in ORDER if labels[i]['label_chars'] <= LONG],
    'long (label > 3000 chars)': [i for i in ORDER if labels[i]['label_chars'] > LONG],
}
rows, fields = [], {}
for name, ids in groups.items():
    report, _ = S.score_all(gold, preds, ids)
    (OUT / f"score_{name.split(' ')[0]}.json").write_text(json.dumps(report, indent=2))
    rows.append({'group': name, 'receipts': len(ids),
                 'micro F1': report['overall_micro']['f1'],
                 'macro F1': report['overall_macro_f1'],
                 'valid JSON': report['valid_json_rate'],
                 'cut off (loop)': report['answers_cut_off'],
                 'store+date+total+currency all right': report['key_fields_all_right_rate']})
    fields[name.split(' ')[0]] = {k: v['f1'] for k, v in report['fields'].items()}
    if name == 'all':
        by_type = report['by_type_micro_f1']

summary, field_table = pd.DataFrame(rows), pd.DataFrame(fields)
types = pd.DataFrame({'micro F1': by_type,
                      'receipts': Counter(labels[i]['label']['type'] for i in ORDER)})
summary.to_csv(OUT / 'test_summary.csv', index=False)
field_table.to_csv(OUT / 'test_fields.csv')
types.to_csv(OUT / 'test_by_type.csv')
print('OVERALL (trained model v1)'); print(summary.to_string(index=False))
print('\nF1 per field'); print(field_table.round(3).to_string())
print('\nMicro F1 per receipt type'); print(types.round(3).to_string())
''')

md("""
**After running:** send me the three tables from step 8 (overall, per field, per type).

Everything is also saved to Drive in `expense-snap-outputs/test_v1/`:

- `preds_test_<N>.jsonl`: every raw answer
- `score_*.json`, `test_summary.csv`, `test_fields.csv`, `test_by_type.csv`
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": [], "gpuType": "A100"}, "accelerator": "GPU",
      "kernelspec": {"name": "python3", "display_name": "Python 3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")
