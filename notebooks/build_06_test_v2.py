"""Builds notebooks/06_test_v2.ipynb for expense-snap. Run: python3 notebooks/build_06_test_v2.py notebooks/06_test_v2.ipynb"""
import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


md("""
# Expense Snap · 06 Test v2 (4 core fields)

What this notebook does (no training):

1. Loads the trained **v2-clean** model from the private model repo (`runs/v2-clean/final`).
2. Answers **every kept test receipt** (1,941) with it.
3. Scores v2 on the 4 core fields (`type`, `seller_name`, `date`, `total`) and puts it next to v1
   on the **same receipts, same cleaned labels, same scorer**.

**Before running:**

- Upload the new `expense-snap-colab.zip` to the same Drive folder as before (replace the old one).
- v1's test answers must be on Drive: `expense-snap-outputs/test_v1/preds_test_1996.jsonl` (from the v1 test).
- Colab **Secrets** (🔑): `HF_TOKEN` = your **personal** Hugging Face token, "Notebook access" on.
- **Runtime → Change runtime type → L4 or A100** (any GPU with bf16).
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
assert "kind = 'test'" in (PROJECT / 'scripts/train.py').read_text(), 'old bundle: upload the new expense-snap-colab.zip'
labels = [json.loads(l) for l in open(PROJECT / 'data/processed/labels.jsonl', encoding='utf-8')]
assert any(f['why'] == 'manual:brand rule, same as train (code check)' for r in labels for f in r['fixes']), \
    'old labels: upload the new expense-snap-colab.zip'

OUTPUTS = BUNDLE.parent / 'expense-snap-outputs'
OUT = OUTPUTS / 'test_v2-clean'
OUT.mkdir(parents=True, exist_ok=True)
V1_FILE = OUTPUTS / 'test_v1' / 'preds_test_1996.jsonl'
print('results folder:', OUT, '| v1 answers found:', V1_FILE.exists())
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
''')

code(r'''
# 3. Answer every kept test receipt with v2 (no training). Progress: "test answers N/1941".
import os
from google.colab import userdata
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
!cd {PROJECT} && python scripts/train.py --predict --fields core --run-name v2-clean --data-dir . --min-label-chars 0 --work /content/work
''')

code(r'''
# 4. Copy the answers to Drive
WORK = pathlib.Path('/content/work')
PRED_FILE = sorted(WORK.glob('preds_test_*.jsonl'))[-1]
shutil.copy(PRED_FILE, OUT / PRED_FILE.name)
print('saved', PRED_FILE.name, 'to', OUT)
''')

code(r'''
# 5. Score v2 next to v1 on the 4 core fields (same receipts, same cleaned labels, same scorer)
import importlib, pandas as pd
import score as S, score_core as C
importlib.reload(C)

gold = S.load_gold(PROJECT / 'data/processed/labels.jsonl')
meta = {json.loads(l)['id']: json.loads(l) for l in open(PROJECT / 'data/processed/labels.jsonl', encoding='utf-8')}
v2 = S.load_preds(OUT / PRED_FILE.name)
models = {'v2': v2}
if V1_FILE.exists():
    models['v1'] = S.load_preds(V1_FILE)
else:
    print('v1 answers not found on Drive, showing v2 only:', V1_FILE)

TEST = [i for i in (PROJECT / 'splits/test.txt').read_text().split() if not meta[i]['excluded']]
ids = [i for i in TEST if all(i in p for p in models.values())]
print('kept test receipts:', len(TEST), '| answered by every model:', len(ids))
LONG = 3000   # same split as the v1 test: label longer than this = "long receipt"
groups = {
    'all': ids,
    'normal': [i for i in ids if meta[i]['label_chars'] <= LONG],
    'long': [i for i in ids if meta[i]['label_chars'] > LONG],
}

rows, fields, by_type = [], {}, None
for model, preds in models.items():
    for name, group in groups.items():
        report, _ = C.score_all(gold, preds, group)
        (OUT / f'core_{model}_{name}.json').write_text(json.dumps(report, indent=2))
        rows.append({'model': model, 'group': name, 'receipts': len(group),
                     'micro F1': report['overall_micro']['f1'],
                     'all 4 right': report['all_core_right_rate'],
                     'valid JSON': report['valid_json_rate'],
                     'cut off': report['answers_cut_off']})
        if name == 'all':
            fields[model] = {k: v['f1'] for k, v in report['fields'].items()}
            fields[model + ' accuracy'] = {k: v['accuracy'] for k, v in report['fields'].items()}
            if model == 'v2':
                by_type = pd.DataFrame(report['by_type_all_right']).T

summary = pd.DataFrame(rows)
field_table = pd.DataFrame(fields)
summary.to_csv(OUT / 'core_summary.csv', index=False)
field_table.to_csv(OUT / 'core_fields.csv')
by_type.to_csv(OUT / 'core_by_type_v2.csv')
print('OVERALL (4 core fields)'); print(summary.round(4).to_string(index=False))
print('\nPer field (all kept test receipts)'); print(field_table.round(3).to_string())
print('\nv2: all 4 right, per receipt type'); print(by_type.to_string())
''')

md("""
**After running:** send me the three tables from step 5 (overall, per field, per type).

Saved to Drive in `expense-snap-outputs/test_v2-clean/`: every raw answer (`preds_test_<N>_max256.jsonl`)
and the score files (`core_*.json`, `core_*.csv`).
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": [], "gpuType": "L4"}, "accelerator": "GPU",
      "kernelspec": {"name": "python3", "display_name": "Python 3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")
