"""Builds notebooks/07_test_base.ipynb for expense-snap. Run: python3 notebooks/build_07_test_base.py notebooks/07_test_base.ipynb"""
import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


md("""
# Expense Snap · 07 Untrained base models on the full test set

What this notebook does (no training):

1. Answers **every kept test receipt** (1,941) with two **untrained** models straight from Hugging Face:
   - **Qwen3.5-0.8B** (the base model v2 was trained from)
   - **Qwen3.5-4B** (5× bigger)
2. They get the **4-field question with the format rules spelled out** (date as YYYY-MM-DD, total as a
   number, empty if not printed), because an untrained model cannot know our format. Same image size,
   thinking off, greedy answers, as v2.
3. Scores both next to **v2** (its saved test answers) on the **same receipts, same cleaned labels, same scorer**.

**Before running:**

- Upload the new `expense-snap-colab.zip` to the same Drive folder as before (replace the old one).
- v2's test answers must be on Drive: `expense-snap-outputs/test_v2-clean/preds_test_1941_max256.jsonl`.
- Colab **Secrets** (🔑): `HF_TOKEN` = your **personal** Hugging Face token, "Notebook access" on.
- **Runtime → Change runtime type → L4** (or A100).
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
assert 'DETAILED_CORE_PROMPT' in (PROJECT / 'scripts/train.py').read_text(), 'old bundle: upload the new expense-snap-colab.zip'

OUTPUTS = BUNDLE.parent / 'expense-snap-outputs'
OUT = OUTPUTS / 'test_base'
OUT.mkdir(parents=True, exist_ok=True)
V2_FILE = OUTPUTS / 'test_v2-clean' / 'preds_test_1941_max256.jsonl'
assert V2_FILE.exists(), f'v2 answers not found: {V2_FILE}'
print('results folder:', OUT)
sys.path.insert(0, str(PROJECT / 'scripts'))
''')

code(r'''
# 2. Install and check the GPU
!pip -q install -U "transformers>=5" accelerate bitsandbytes
!pip -q install flash-linear-attention
import torch, transformers
print('transformers', transformers.__version__, '| torch', torch.__version__)
assert torch.cuda.is_available(), 'No GPU: Runtime -> Change runtime type -> L4 or A100'
assert torch.cuda.is_bf16_supported(), 'This GPU has no bf16 (e.g. T4): pick L4 or A100'
print('GPU:', torch.cuda.get_device_name(0), '|', round(torch.cuda.get_device_properties(0).total_memory / 1e9), 'GB')

import os
from google.colab import userdata
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
''')

code(r'''
# 3. Untrained Qwen3.5-0.8B answers every kept test receipt. Progress: "test answers N/1941".
!cd {PROJECT} && python scripts/train.py --predict --base --model Qwen/Qwen3.5-0.8B --fields core --prompt detailed --data-dir . --min-label-chars 0 --work /content/base_08b
f = sorted(pathlib.Path('/content/base_08b').glob('preds_test_*.jsonl'))[-1]
shutil.copy(f, OUT / 'preds_test_Qwen3.5-0.8B.jsonl')
print('saved', OUT / 'preds_test_Qwen3.5-0.8B.jsonl')
''')

code(r'''
# 4. Untrained Qwen3.5-4B answers every kept test receipt (slower: 5x bigger).
!cd {PROJECT} && python scripts/train.py --predict --base --model Qwen/Qwen3.5-4B --fields core --prompt detailed --data-dir . --min-label-chars 0 --work /content/base_4b
f = sorted(pathlib.Path('/content/base_4b').glob('preds_test_*.jsonl'))[-1]
shutil.copy(f, OUT / 'preds_test_Qwen3.5-4B.jsonl')
print('saved', OUT / 'preds_test_Qwen3.5-4B.jsonl')
''')

code(r'''
# 5. Score the untrained models next to v2 (same receipts, same cleaned labels, same 4-field scorer)
import importlib, pandas as pd
import score as S, score_core as C
importlib.reload(C)

gold = S.load_gold(PROJECT / 'data/processed/labels.jsonl')
meta = {json.loads(l)['id']: json.loads(l) for l in open(PROJECT / 'data/processed/labels.jsonl', encoding='utf-8')}
models = {'Expense Snap v2 (trained 0.8B)': V2_FILE}
for name in ['Qwen3.5-4B', 'Qwen3.5-0.8B']:
    path = OUT / f'preds_test_{name}.jsonl'
    if path.exists():
        models[f'{name}, untrained'] = path
    else:
        print('not found, skipped:', path)
preds = {m: S.load_preds(p) for m, p in models.items()}

TEST = [i for i in (PROJECT / 'splits/test.txt').read_text().split() if not meta[i]['excluded']]
ids = [i for i in TEST if all(i in p for p in preds.values())]
print('kept test receipts:', len(TEST), '| answered by every model:', len(ids))

rows, fields, types = [], {}, {}
for model, p in preds.items():
    report, _ = C.score_all(gold, p, ids)
    slug = 'v2' if 'v2' in model else model.split(',')[0]
    (OUT / f'core_{slug}.json').write_text(json.dumps(report, indent=2))
    rows.append({'model': model, 'receipts': len(ids),
                 'micro F1': report['overall_micro']['f1'],
                 'all 4 right': report['all_core_right_rate']})
    fields[model] = {k: v['f1'] for k, v in report['fields'].items()}
    types[model] = {t: v['all_right'] for t, v in report['by_type_all_right'].items()}

summary = pd.DataFrame(rows)
field_table = pd.DataFrame(fields)
type_table = pd.DataFrame(types)
summary.to_csv(OUT / 'base_summary.csv', index=False)
field_table.to_csv(OUT / 'base_fields.csv')
type_table.to_csv(OUT / 'base_by_type.csv')
print('OVERALL (4 core fields)'); print(summary.round(4).to_string(index=False))
print('\nPer field F1'); print(field_table.round(3).to_string())
print('\nAll 4 right, per receipt type'); print(type_table.round(3).to_string())
''')

md("""
**After running:** download the folder `expense-snap-outputs/test_base/` from Drive (or send me the three
tables from step 5).

Saved to Drive in `expense-snap-outputs/test_base/`: every raw answer of both untrained models and the score files.
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": [], "gpuType": "L4"}, "accelerator": "GPU",
      "kernelspec": {"name": "python3", "display_name": "Python 3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")
