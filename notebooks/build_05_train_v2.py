"""Builds notebooks/05_train_v2.ipynb for expense-snap. Run: python3 notebooks/build_05_train_v2.py notebooks/05_train_v2.ipynb"""
import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


md("""
# Expense Snap · 05 Train v2 (4 core fields)

What this notebook does: **trains v2 only**. Validation and test are separate steps, done after training.

- Model: Qwen3.5-0.8B, full fine-tune, same settings as v1.
- The model learns only the **4 core fields**: `type`, `seller_name`, `date`, `total`.
- Labels: the cleaned labels (second reading of every train receipt, plus code checks).
- Training list: `splits/train_core.txt` minus removed receipts = **6,807 receipts**.
- While training, the loss on 200 val receipts is shown every 100 steps, to see that it is learning.
  This is not the validation step.
- Run name: `v2-clean` (a new folder, so it never resumes from an older run).

**Before running:**

- Upload the new `expense-snap-colab.zip` to the same Drive folder as before (replace the old one).
- Colab **Secrets** (🔑): `HF_TOKEN` = your **personal** Hugging Face token (write access), "Notebook access" on.
  Checkpoints and the final model are saved to the private model repo under `runs/v2-clean/`.
- **Runtime → Change runtime type → A100.**

**Safe to stop:** a checkpoint is uploaded to the Hub every 200 steps. If Colab disconnects,
run all cells again and training continues from the last checkpoint.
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
for need in ['scripts/train.py', 'scripts/core.py', 'splits/train_core.txt']:
    assert (PROJECT / need).exists(), f'old bundle ({need} missing): upload the new expense-snap-colab.zip'
assert 'n-test 0' in (PROJECT / 'scripts/train.py').read_text(), 'old bundle: upload the new expense-snap-colab.zip'
labels = [json.loads(l) for l in open(PROJECT / 'data/processed/labels.jsonl', encoding='utf-8')]
assert any('Total Due' in f['why'] for r in labels for f in r['fixes']), 'old labels: upload the new expense-snap-colab.zip'

OUT = BUNDLE.parent / 'expense-snap-outputs' / 'train_v2-clean'
OUT.mkdir(parents=True, exist_ok=True)
print('results folder:', OUT)
''')

code(r'''
# 2. Install and check the GPU
!pip -q install -U "transformers>=5" accelerate bitsandbytes
!pip -q install flash-linear-attention
import torch, transformers
print('transformers', transformers.__version__, '| torch', torch.__version__)
assert torch.cuda.is_available(), 'No GPU: Runtime -> Change runtime type -> A100'
assert torch.cuda.is_bf16_supported(), 'This GPU has no bf16 (e.g. T4): pick A100'
print('GPU:', torch.cuda.get_device_name(0), '|', round(torch.cuda.get_device_properties(0).total_memory / 1e9), 'GB')
''')

code(r'''
# 3. Hugging Face token (private repos) and a quick check of the training script (no GPU work).
#    Look for "train_core: 6807" in the labels line and "answer mask check ✅".
import os
from google.colab import userdata
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
!cd {PROJECT} && python scripts/train.py --check --fields core --data-dir . --work /content/check
''')

code(r'''
# 4. Train v2 (no test answers here). Progress lines show steps, loss and minutes left.
#    If Colab disconnects: run all cells again; it resumes from the last checkpoint on the Hub.
!cd {PROJECT} && python scripts/train.py --fields core --run-name v2-clean --data-dir . --n-test 0 --work /content/work
''')

code(r'''
# 5. Copy the training summary and loss history to Drive
RUN_DIR = pathlib.Path('/content/work/run')
for name in ['settings.json', 'train_summary.json', 'log_history.json', 'test_order.txt']:
    shutil.copy(RUN_DIR / name, OUT / name)
print(json.loads((RUN_DIR / 'train_summary.json').read_text()))
print('saved to', OUT)
''')

md("""
**After running:** send me the output of step 5 (the training summary).

The model is in the private model repo under `runs/v2-clean/final`.
Saved to Drive in `expense-snap-outputs/train_v2-clean/`: settings, training summary and loss history.
Validation and test come next, in their own step.
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": [], "gpuType": "A100"}, "accelerator": "GPU",
      "kernelspec": {"name": "python3", "display_name": "Python 3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")
