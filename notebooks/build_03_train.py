"""Builds notebooks/03_train.ipynb for expense-snap. Run: python3 notebooks/build_03_train.py notebooks/03_train.ipynb"""
import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


md("""
# Expense Snap · 03 Train Qwen3.5-0.8B (full fine-tune)

What this notebook does:

1. Trains **Qwen3.5-0.8B** on our 7,331 training receipts (`splits/train_final.txt`).
   - Full fine-tune: every weight is updated.
   - The model only learns from the **answer** part (the JSON), not from the prompt or image tokens.
2. Watches the **validation loss** (200 val receipts) while training, to spot overfitting.
3. Saves the trained model to Drive.
4. Runs it on the **same 100 test receipts** as the baseline and scores it with our scorer.
5. Re-scores the baseline answers with the fixed labels, so before vs after is a fair comparison.

**Before running:**

- Upload the newest `expense-snap-colab.zip` (with the total fix) to your Drive folder. Replace the old one.
- **Runtime → Change runtime type → A100 GPU.**
- Free Drive space: about **8 GB** (one checkpoint plus the final model).

**Two runs:**

1. **Test run first:** `PILOT = True` (cell 6). Run all. It trains for 30 steps on 200 receipts.
   - Check that the loss goes down and memory is fine. Send me the numbers.
2. **Full run:** change to `PILOT = False` and run all again.

**Safe to stop:** a checkpoint is saved to Drive every 100 steps. If Colab disconnects, run all again and training continues from the last checkpoint.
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

# The total fix must be in the labels (std_total copied from orig_total where it was empty).
fixed = sum('copied_from_orig_total' in l for l in open(PROJECT / 'data/processed/labels.jsonl'))
assert fixed > 0, 'old bundle: upload the new expense-snap-colab.zip (with the total fix)'
print('labels with the total fix:', fixed)

OUTPUTS = BUNDLE.parent / 'expense-snap-outputs'
BASELINE_OUT = OUTPUTS / 'baseline'
sys.path.insert(0, str(PROJECT / 'scripts'))
''')

code(r'''
# 2. Install: transformers + accelerate, fast kernels for Qwen3.5, and 8-bit Adam (bitsandbytes).
# Colab's other libraries stay as they are.
!pip -q install -U "transformers>=4.57" accelerate
!pip -q install flash-linear-attention bitsandbytes
import torch, transformers
print('transformers', transformers.__version__, '| torch', torch.__version__)
assert torch.cuda.is_available(), 'No GPU: Runtime -> Change runtime type -> A100 GPU'
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
print('GPU:', torch.cuda.get_device_name(0), '|', round(GPU_GB), 'GB')
assert torch.cuda.is_bf16_supported(), 'This GPU has no bf16 (T4?). Training needs an A100 (or L4).'
''')

code(r'''
# 3. Download the images (same pinned revision and checksum as notebooks 01 and 02) and unzip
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
# 4. Labels, images, and the three receipt lists: train, val (for the loss), test (the same 100 as the baseline)
import random
from collections import Counter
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

def read_split(name):
    return sorted(i for i in (PROJECT / f'splits/{name}.txt').read_text().split() if i in paths and opens(i))

train_ids = read_split('train_final')
val_all = read_split('val')
test_ids = read_split('test')

# Val: a fixed 200 for the loss during training (all 500 would slow training down).
VAL_IDS = val_all[:]
random.Random(42).shuffle(VAL_IDS)
VAL_IDS = VAL_IDS[:200]

# Test: exactly the same order and the same first 100 as notebook 02 (baseline).
ORDER = test_ids[:]
random.Random(42).shuffle(ORDER)
N_TEST = 100
TEST_SAMPLE = ORDER[:N_TEST]
saved_order = BASELINE_OUT / 'test_order.txt'
if saved_order.exists():
    assert saved_order.read_text().split()[:N_TEST] == TEST_SAMPLE, 'test sample differs from the baseline'
    print('test sample matches the baseline ✅')

assert not set(train_ids) & (set(val_all) | set(test_ids)), 'train overlaps val/test'
print('train:', len(train_ids), '| val (loss):', len(VAL_IDS), '| test:', len(TEST_SAMPLE))
print('train types:', Counter(labels[i]['type'] for i in train_ids).most_common())
''')

code(r'''
# 5. What the model sees (prompt + image) and what it must answer (compact JSON)
# Training uses a SHORT prompt: the model learns the field rules from 7,331 examples, so the long
# p2 prompt (rules + worked example) is not needed. This is also the prompt the token counts used.
from transformers import AutoProcessor

MODEL_ID = 'Qwen/Qwen3.5-0.8B'
FIELDS = ['type', 'std_start_time', 'orig_start_time', 'std_end_time', 'orig_end_time',
          'std_invoice_time', 'orig_invoice_time', 'place', 'departure', 'arrival',
          'std_curr', 'orig_curr', 'std_total', 'orig_total', 'seller_name',
          'seller_address', 'invoice_number', 'tax_number', 'detail']
PROMPT = 'Extract this receipt as JSON with these fields: ' + ', '.join(FIELDS) + '.'

def answer_text(label):
    return json.dumps({k: label.get(k) for k in FIELDS}, ensure_ascii=False, separators=(',', ':'))

BUDGET = 1280      # image pixel budget: 1280 x 1280 (limits the area, keeps the shape, never enlarges)
MAX_LEN = 3072     # the training list was filtered to <= 3,072 tokens

def load_image(rid):
    with Image.open(paths[rid]) as im:
        im = im.convert('RGB')
    w, h = im.size
    s = (BUDGET * BUDGET / (w * h)) ** 0.5
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC) if s < 1 else im

proc = AutoProcessor.from_pretrained(MODEL_ID)
tok = proc.tokenizer

def prompt_text():
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
    try:   # no "thinking": the answer starts straight away
        return proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False)
    except TypeError:
        return proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

PROMPT_TEXT = prompt_text()
END = '<|im_end|>'
assert tok.convert_tokens_to_ids(END) != tok.unk_token_id, 'end token not found'
# Training text = exactly what the model sees at test time + the answer + the end token.
print(PROMPT_TEXT + answer_text(labels[train_ids[0]]['label'])[:300] + ' ...' + END)
''')

code(r'''
# 6. Training settings
PILOT = True    # True: short test run (200 receipts, 30 steps). False: the full training.

RUN_NAME = 'pilot' if PILOT else 'qwen3.5-0.8b-full-v1'
RUN_DIR = OUTPUTS / 'train' / RUN_NAME          # checkpoints + logs (on Drive)
FINAL_DIR = RUN_DIR / 'final'                   # the trained model (bf16)
RUN_DIR.mkdir(parents=True, exist_ok=True)

BATCH = 4 if GPU_GB > 60 else 2                 # receipts per step on the GPU (80 GB A100: 4)
ACCUM = 16 // BATCH                             # gradient accumulation -> 16 receipts per update
SETTINGS = dict(
    model=MODEL_ID, train_receipts=200 if PILOT else len(train_ids), val_receipts=len(VAL_IDS),
    epochs=2, effective_batch=BATCH * ACCUM, batch=BATCH, accum=ACCUM,
    lr_language=1e-5,      # learning rate for the language part
    lr_vision=2e-6,        # smaller for the vision part: it already reads well, we only adjust it
    warmup=0.03, schedule='cosine', weight_decay=0.01, max_grad_norm=1.0,
    precision='bf16 mixed (fp32 master weights)', optimizer='8-bit AdamW',
    gradient_checkpointing=True, image_budget=BUDGET, max_len=MAX_LEN, seed=42,
)
TRAIN_SET = train_ids[:]
random.Random(42).shuffle(TRAIN_SET)
TRAIN_SET = TRAIN_SET[:SETTINGS['train_receipts']]
(RUN_DIR / 'settings.json').write_text(json.dumps(SETTINGS, indent=1))
for k, v in SETTINGS.items():
    print(f'{k:24} {v}')
''')

code(r'''
# 7. Batches: image + prompt + answer, with the prompt part hidden from the loss
proc.tokenizer.padding_side = 'right'
over_max = Counter()

def collate(batch_ids):
    ids = [b['id'] for b in batch_ids]
    answers = [answer_text(labels[i]['label']) + END for i in ids]
    texts = [PROMPT_TEXT + a for a in answers]
    enc = proc(text=texts, images=[load_image(i) for i in ids], return_tensors='pt', padding=True)
    lab = enc['input_ids'].clone()
    lab[:] = -100                                  # -100 = "don't learn from this token"
    lengths = enc['attention_mask'].sum(1).tolist()
    for row, (a, n) in enumerate(zip(answers, lengths)):
        n_ans = len(tok(a, add_special_tokens=False)['input_ids'])
        lab[row, n - n_ans:n] = enc['input_ids'][row, n - n_ans:n]   # learn only the answer tokens
        if n > MAX_LEN:
            over_max['over'] += 1
    enc['labels'] = lab
    return dict(enc)

class Ids(torch.utils.data.Dataset):
    def __init__(self, ids): self.ids = ids
    def __len__(self): return len(self.ids)
    def __getitem__(self, k): return {'id': self.ids[k]}

# Check one batch: the tokens the model learns from must be exactly the answer.
b = collate([{'id': i} for i in TRAIN_SET[:2]])
learned = tok.decode(b['labels'][0][b['labels'][0] != -100])
assert learned == answer_text(labels[TRAIN_SET[0]]['label']) + END, learned[:200]
print('tokens in example 1:', int(b['attention_mask'][0].sum()), '| learned (answer) tokens:',
      int((b['labels'][0] != -100).sum()))
print('answer check ✅  ->', learned[:150], '...')
''')

code(r'''
# 8. Load the model and the optimizer (two learning rates: language part, vision part)
import bitsandbytes as bnb
from transformers import AutoModelForImageTextToText

torch.manual_seed(42)
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.float32)  # fp32 master weights
model.config.use_cache = False
if hasattr(model.config, 'text_config'):
    model.config.text_config.use_cache = False

vision = [p for n, p in model.named_parameters() if 'visual' in n]
language = [p for n, p in model.named_parameters() if 'visual' not in n]
n = lambda ps: sum(p.numel() for p in ps) / 1e6
print(f'parameters: language {n(language):.0f}M | vision {n(vision):.0f}M | all trained')
assert vision, 'vision part not found by name; tell me'

optimizer = bnb.optim.AdamW8bit([
    {'params': language, 'lr': SETTINGS['lr_language']},
    {'params': vision, 'lr': SETTINGS['lr_vision']},
], weight_decay=SETTINGS['weight_decay'])
''')

code(r'''
# 9. Train (resumes from the last checkpoint on Drive if Colab disconnected)
from transformers import Trainer, TrainingArguments

args = TrainingArguments(
    output_dir=str(RUN_DIR),
    num_train_epochs=SETTINGS['epochs'],
    max_steps=30 if PILOT else -1,
    per_device_train_batch_size=BATCH,
    per_device_eval_batch_size=BATCH,
    gradient_accumulation_steps=ACCUM,
    lr_scheduler_type=SETTINGS['schedule'],
    warmup_ratio=SETTINGS['warmup'],
    max_grad_norm=SETTINGS['max_grad_norm'],
    bf16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={'use_reentrant': False},
    logging_steps=5 if PILOT else 10,
    eval_strategy='steps',
    eval_steps=15 if PILOT else 100,
    save_strategy='steps',
    save_steps=30 if PILOT else 100,
    save_total_limit=1,                # keep only the newest checkpoint (Drive space)
    prediction_loss_only=True,
    remove_unused_columns=False,
    dataloader_num_workers=4,
    report_to='none',
    seed=42,
)

trainer = Trainer(model=model, args=args, data_collator=collate,
                  train_dataset=Ids(TRAIN_SET), eval_dataset=Ids(VAL_IDS[:50] if PILOT else VAL_IDS),
                  optimizers=(optimizer, None))

has_checkpoint = any(RUN_DIR.glob('checkpoint-*'))
print('resuming from checkpoint' if has_checkpoint else 'starting fresh')
torch.cuda.reset_peak_memory_stats()
trainer.train(resume_from_checkpoint=has_checkpoint or None)

peak = torch.cuda.max_memory_allocated() / 1e9
logs = trainer.state.log_history
(RUN_DIR / 'log_history.json').write_text(json.dumps(logs, indent=1))
train_loss = [l['loss'] for l in logs if 'loss' in l]
val_loss = [l['eval_loss'] for l in logs if 'eval_loss' in l]
print(f'\npeak GPU memory: {peak:.1f} of {GPU_GB:.0f} GB')
print('train loss: first', round(train_loss[0], 3), '-> last', round(train_loss[-1], 3))
print('val loss  :', [round(v, 3) for v in val_loss])
print('examples over', MAX_LEN, 'tokens:', over_max['over'])
''')

code(r'''
# 10. Save the trained model to Drive (bf16, half the size)
model = trainer.model
model.config.use_cache = True
if hasattr(model.config, 'text_config'):
    model.config.text_config.use_cache = True
model.to(torch.bfloat16).save_pretrained(FINAL_DIR, safe_serialization=True)
proc.save_pretrained(FINAL_DIR)
print('saved:', FINAL_DIR)
if PILOT:
    print('\nPILOT done. Send me the numbers from cell 9. Then set PILOT = False (cell 6) and run all.')
''')

code(r'''
# 11. Run the trained model on the same 100 test receipts (skipped in the pilot)
import gc, time
MAX_NEW_TOKENS = 2048
GEN_BATCH = 16 if GPU_GB > 35 else 4
PRED_FILE = RUN_DIR / f'preds_test_{N_TEST}.jsonl'

def generate_all(model, ids, out_file, batch_size=GEN_BATCH):
    done = set()
    if out_file.exists():
        done = {json.loads(l)['id'] for l in out_file.read_text().splitlines() if l.strip()}
    todo = [i for i in ids if i not in done]
    print(f'{len(done & set(ids))} done, {len(todo)} to go')
    proc.tokenizer.padding_side = 'left'
    model.eval()

    def generate(batch):
        inputs = proc(text=[PROMPT_TEXT] * len(batch), images=[load_image(i) for i in batch],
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
                answers = [generate([i])[0] for i in batch]
            for rid, ans in zip(batch, answers):
                f.write(json.dumps({'id': rid, 'output': ans}, ensure_ascii=False) + '\n')
            f.flush()
            print(f'  {len(done) + start + len(batch)}/{len(ids)}  ({time.strftime("%H:%M:%S")})')

if not PILOT:
    del trainer, optimizer
    gc.collect(); torch.cuda.empty_cache()
    model = model.to('cuda')
    generate_all(model, TEST_SAMPLE, PRED_FILE)
    rid = TEST_SAMPLE[0]
    print('\nexample answer for', rid, ':\n', json.loads(PRED_FILE.read_text().splitlines()[0])['output'][:800])
''')

code(r'''
# 12. Score: trained 0.8B vs the baselines (all scored now, with the fixed labels)
import importlib, pandas as pd
import score as S
importlib.reload(S)

if not PILOT:
    gold = {i: labels[i]['label'] for i in TEST_SAMPLE}
    runs = {'Qwen3.5-0.8B trained (v1)': PRED_FILE}
    for m in ['Qwen3.5-0.8B', 'Qwen3.5-2B', 'Qwen3.5-4B']:
        f = BASELINE_OUT / f'preds_{m}_p2.jsonl'
        if f.exists():
            runs[f'{m} no training (p2)'] = f

    table, field_table = [], {}
    for name, f in runs.items():
        preds = S.load_preds(f)
        report, _ = S.score_all(gold, preds, TEST_SAMPLE)
        table.append({'model': name,
                      'micro F1': report['overall_micro']['f1'],
                      'macro F1': report['overall_macro_f1'],
                      'valid JSON': report['valid_json_rate'],
                      'store+date+total+currency all right': report['key_fields_all_right_rate'],
                      'answered': f"{len(preds)}/{len(TEST_SAMPLE)}"})
        field_table[name] = {k: v['f1'] for k, v in report['fields'].items()}
        if 'trained' in name:
            (RUN_DIR / f'score_test_{N_TEST}.json').write_text(json.dumps(report, indent=2))

    summary = pd.DataFrame(table).sort_values('micro F1', ascending=False)
    fields = pd.DataFrame(field_table)
    summary.to_csv(RUN_DIR / f'compare_summary_{N_TEST}.csv', index=False)
    fields.to_csv(RUN_DIR / f'compare_fields_{N_TEST}.csv')
    print(f'OVERALL ({N_TEST} test receipts, fixed labels)')
    print(summary.to_string(index=False))
    print('\nF1 per field')
    print(fields.round(3).to_string())
''')

md("""
**After the pilot:** send me the numbers from cell 9 (peak memory, train loss first → last, val loss).

**After the full run:** send me the two tables from cell 12. Then **disconnect and delete the runtime**.

Everything is saved on Drive in `expense-snap-outputs/train/<run name>/`:

- `final/`: the trained model
- `settings.json`, `log_history.json`: the settings and the loss curve
- `preds_test_100.jsonl`, `score_test_100.json`, `compare_*.csv`: test answers and scores
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": [], "gpuType": "A100"}, "accelerator": "GPU",
      "kernelspec": {"name": "python3", "display_name": "Python 3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")
