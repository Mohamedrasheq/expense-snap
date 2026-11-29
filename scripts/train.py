# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch",
#     "torchvision",
#     "transformers>=5",
#     "accelerate",
#     "bitsandbytes",
#     "flash-linear-attention",
#     "huggingface_hub",
#     "pillow",
# ]
# ///
"""Fine-tune Qwen3.5 (full fine-tune) to read receipts into ReceiptBench JSON.

Runs anywhere with a bf16 GPU (HF Jobs, Colab, a rented machine):

    hf jobs uv run --flavor l4x1 --timeout 45m --secrets HF_TOKEN scripts/train.py --pilot
    hf jobs uv run --flavor a100-large --timeout 4h --secrets HF_TOKEN scripts/train.py

What it does:
1. Downloads our fixed labels + splits (private dataset repo) and the ReceiptBench images
   (pinned revision, checksum checked).
2. Trains on splits/train_final.txt (v1) or splits/train_core.txt (v2). The loss is computed on the answer (JSON) tokens only.
3. Every --save-steps, uploads the latest checkpoint to the model repo, so a stopped job can resume.
4. Saves the final model (bf16) and answers on the first --n-test test receipts to the model repo
   (--n-test 0: train only).
   Scoring is done afterwards with scripts/score.py (19 fields) or scripts/score_core.py (4 fields).

--fields core (v2): the model learns only the 4 core fields (type, seller_name, date, total;
see scripts/core.py) and trains on splits/train_core.txt. --fields all (v1): all 19
ReceiptBench fields, splits/train_final.txt.

--data-dir: read labels and splits from a local project folder (e.g. the Colab bundle) instead of
the private dataset repo.

Everything for a run goes to <model repo>/runs/<run name>/.

--predict: no training. Loads runs/<run name>/final and answers the test receipts whose label is
longer than --min-label-chars, with --max-new-tokens as the answer limit.

--check: no GPU, no training. Builds one batch with blank images and checks that only the
answer tokens are learned. Use it to test the script locally.
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

FIELDS = ['type', 'std_start_time', 'orig_start_time', 'std_end_time', 'orig_end_time',
          'std_invoice_time', 'orig_invoice_time', 'place', 'departure', 'arrival',
          'std_curr', 'orig_curr', 'std_total', 'orig_total', 'seller_name',
          'seller_address', 'invoice_number', 'tax_number', 'detail']
END = '<|im_end|>'

# --- core fields: same rules as scripts/core.py (kept here so this file runs on its own) ---
CORE_FIELDS = ['type', 'seller_name', 'date', 'total']


def _text(value):
    if value is None:
        return ''
    if isinstance(value, (list, tuple)):
        return ' '.join(str(v).strip() for v in value if v is not None and str(v).strip())
    return str(value).strip()


def _total(value):
    text = _text(value)
    try:
        return '' if float(text.replace(',', '')) == 0 else text
    except ValueError:
        return text


def to_core(label):
    return {'type': _text(label.get('type')),
            'seller_name': _text(label.get('seller_name')),
            'date': _text(label.get('std_invoice_time')) or _text(label.get('std_start_time')),
            'total': _total(label.get('std_total'))}
# --- end core fields ---

MODE = {'fields': 'all', 'prompt': 'short'}   # set from --fields / --prompt in main()

# For untrained models (--base): they cannot know our answer format, so the rules are spelled out.
DETAILED_CORE_PROMPT = (
    'Extract this receipt as JSON with exactly these fields: type, seller_name, date, total.\n'
    '- type: one of plane, hotel, taxi, train, bus, ship, metro, other '
    '(other = shops, restaurants, fuel, parking, anything else).\n'
    '- seller_name: the brand or business name printed at the top of the receipt.\n'
    '- date: the receipt date as YYYY-MM-DD; if no year is printed, MM-DD.\n'
    '- total: the final amount paid, digits only with 2 decimals (e.g. 1250.00), no currency.\n'
    'If a field is not printed on the receipt, use "". Answer with one JSON object only, '
    'e.g. {"type":"taxi","seller_name":"GM CABS","date":"2025-07-27","total":"30.00"}')


def prompt_for(fields, style='short'):
    if fields == 'core' and style == 'detailed':
        return DETAILED_CORE_PROMPT
    names = CORE_FIELDS if fields == 'core' else FIELDS
    return 'Extract this receipt as JSON with these fields: ' + ', '.join(names) + '.'


IMAGES_REPO = 'T0rl/ReceiptBench'
IMAGES_FILE = 'ReceiptBench_image_v1.zip'
IMAGES_REVISION = '2e20fb6c4a482f1b61d68cf250be297c49f196b5'
IMAGES_SHA256 = '3eddfd938e114ca6a65a29d578d6b44d166ed0c694fba68568a540f87c0499c4'
IMAGE_EXT = {'.jpg', '.jpeg', '.png'}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='Qwen/Qwen3.5-0.8B', help='base model to fine-tune')
    p.add_argument('--data-repo', default='rasheq/expense-snap-data', help='private dataset repo: labels + splits')
    p.add_argument('--out-repo', default='rasheq/expense-snap-0.8b', help='private model repo for results')
    p.add_argument('--run-name', default=None, help='folder under runs/ (default: pilot, v1, or v2 with --fields core)')
    p.add_argument('--fields', choices=['all', 'core'], default='all',
                   help='all = 19 ReceiptBench fields (v1), core = 4 core fields (v2)')
    p.add_argument('--data-dir', default=None,
                   help='local project folder with data/processed/labels.jsonl and splits/ (default: the dataset repo)')
    p.add_argument('--pilot', action='store_true', help='short test run: 200 receipts, 30 steps')
    p.add_argument('--check', action='store_true', help='CPU check of the batches only, no training')
    p.add_argument('--epochs', type=float, default=2)
    p.add_argument('--lr', type=float, default=1e-5, help='learning rate, language part')
    p.add_argument('--lr-vision', type=float, default=2e-6, help='learning rate, vision part')
    p.add_argument('--effective-batch', type=int, default=16)
    p.add_argument('--budget', type=int, default=1280, help='image pixel budget (side of a square)')
    p.add_argument('--max-len', type=int, default=3072)
    p.add_argument('--save-steps', type=int, default=200)
    p.add_argument('--eval-steps', type=int, default=100)
    p.add_argument('--n-val', type=int, default=200)
    p.add_argument('--n-test', type=int, default=100)
    p.add_argument('--work', default='/tmp/expense-snap', help='local working folder')
    p.add_argument('--predict', action='store_true',
                   help='no training: load runs/<run name>/final and answer test receipts')
    p.add_argument('--min-label-chars', type=int, default=0,
                   help='--predict: only test receipts whose label is longer than this')
    p.add_argument('--base', action='store_true',
                   help='with --predict: answer with the untrained --model instead of runs/<run name>/final')
    p.add_argument('--prompt', choices=['short', 'detailed'], default='short',
                   help='detailed: 4-field prompt with the format rules (for untrained models)')
    p.add_argument('--max-new-tokens', type=int, default=None,
                   help='longest answer the model may write (default 2048, or 256 with --fields core)')
    a = p.parse_args()
    a.run_name = a.run_name or ('base-' + a.model.split('/')[-1] if a.base else
                                'pilot' if a.pilot else 'v2' if a.fields == 'core' else 'v1')
    a.max_new_tokens = a.max_new_tokens or (256 if a.fields == 'core' else 2048)
    a.train_list = 'train_core' if a.fields == 'core' else 'train_final'
    return a


def log(*msg):
    print(time.strftime('[%H:%M:%S]'), *msg, flush=True)


# ---------- data ----------

def answer_text(label):
    answer = to_core(label) if MODE['fields'] == 'core' else {k: label.get(k) for k in FIELDS}
    return json.dumps(answer, ensure_ascii=False, separators=(',', ':'))


def get_project_data(args, work):
    if args.data_dir:
        path = Path(args.data_dir)
        label_file = path / 'data/processed/labels.jsonl'
    else:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(args.data_repo, repo_type='dataset', local_dir=work / 'data'))
        label_file = path / 'data/labels.jsonl'
    labels = {}
    for line in open(label_file, encoding='utf-8'):
        row = json.loads(line)
        labels[row['id']] = row
    fixes = Counter(f.get('why') for r in labels.values() for f in r['fixes'])
    assert fixes['copied_from_orig_total'] > 0, 'labels without the total fix: use the latest labels.jsonl'
    if args.fields == 'core':
        assert fixes['day_month_swapped'] > 0 and fixes['usd_but_printed_other'] > 0, \
            'labels without the v2 date/currency fixes: use the latest labels.jsonl'
    names = {'train': args.train_list, 'val': 'val', 'test': 'test'}
    missing = [n for n in names.values() if not (path / f'splits/{n}.txt').exists()]
    assert not missing, f'split files not found: {missing} (use the latest bundle / dataset repo)'
    # Receipts removed after review (fakes, empty images, duplicates) are dropped from every split.
    assert any('excluded' in r for r in labels.values()), \
        'labels without the exclude flag: use the latest labels.jsonl'
    splits = {k: [i for i in (path / f'splits/{n}.txt').read_text().split()
                  if not labels.get(i, {}).get('excluded')] for k, n in names.items()}
    log(f'labels: {len(labels)} from {label_file} | fixes: {dict(fixes)} | splits:',
        {names[k]: len(v) for k, v in splits.items()})
    return labels, splits


def get_images(work):
    from huggingface_hub import hf_hub_download
    img_dir = work / 'images'
    if not img_dir.exists():
        zip_path = Path(hf_hub_download(IMAGES_REPO, IMAGES_FILE, repo_type='dataset',
                                        revision=IMAGES_REVISION, local_dir=work / 'rb'))
        h = hashlib.sha256()
        with open(zip_path, 'rb') as f:
            for block in iter(lambda: f.read(1 << 24), b''):
                h.update(block)
        assert h.hexdigest() == IMAGES_SHA256, 'image zip checksum does not match'
        with zipfile.ZipFile(zip_path) as z:
            members = [m for m in z.namelist()
                       if not m.startswith('__MACOSX/') and not Path(m).name.startswith('._')]
            z.extractall(img_dir, members=members)
        zip_path.unlink()
    paths = {p.stem: p for p in img_dir.rglob('*') if p.suffix.lower() in IMAGE_EXT}
    log('images:', len(paths))
    return paths


def opens(path):
    try:
        with Image.open(path) as im:
            im.size
        return True
    except Exception:
        return False


def make_lists(args, labels, splits, paths):
    """Same lists as the notebooks: test sample = first n_test of the seed-42 shuffle."""
    def readable(name):
        return sorted(i for i in splits[name] if i in paths and opens(paths[i]))
    train, val, test = readable('train'), readable('val'), readable('test')
    assert not set(train) & (set(val) | set(test)), 'train overlaps val/test'

    val_ids = val[:]
    random.Random(42).shuffle(val_ids)
    order = test[:]
    random.Random(42).shuffle(order)
    train_set = train[:]
    random.Random(42).shuffle(train_set)
    if args.pilot:
        train_set, val_ids = train_set[:200], val_ids[:50]
    else:
        val_ids = val_ids[:args.n_val]
    test_ids = order[:4] if args.pilot else order[:args.n_test]
    log('train:', len(train_set), '| val:', len(val_ids), '| test:', len(test_ids))
    log('train types:', Counter(labels[i]['type'] for i in train_set).most_common())
    return train_set, val_ids, test_ids, order


def resize(im, budget):
    """Shrink so that width x height <= budget**2, keeping the shape. Never enlarges."""
    im = im.convert('RGB')
    w, h = im.size
    s = (budget * budget / (w * h)) ** 0.5
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC) if s < 1 else im


# ---------- model inputs ----------

def make_prompt(proc):
    prompt = prompt_for(MODE['fields'], MODE['prompt'])
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
    try:   # no "thinking": the answer starts straight away
        return proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False)
    except TypeError:
        return proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def make_collate(proc, prompt_text, labels, load_image, max_len, counter):
    tok = proc.tokenizer

    def collate(items):
        ids = [x['id'] for x in items]
        answers = [answer_text(labels[i]['label']) + END for i in ids]
        enc = proc(text=[prompt_text + a for a in answers], images=[load_image(i) for i in ids],
                   return_tensors='pt', padding=True)
        lab = enc['input_ids'].clone()
        lab[:] = -100                                    # -100 = not learned
        for row, (a, n) in enumerate(zip(answers, enc['attention_mask'].sum(1).tolist())):
            n_ans = len(tok(a, add_special_tokens=False)['input_ids'])
            lab[row, n - n_ans:n] = enc['input_ids'][row, n - n_ans:n]   # learn the answer only
            counter['examples'] += 1
            counter['over_max_len'] += n > max_len
        enc['labels'] = lab
        return dict(enc)
    return collate


def check_answer_mask(collate, proc, labels, ids):
    batch = collate([{'id': i} for i in ids])
    tok = proc.tokenizer
    for row, rid in enumerate(ids):
        learned = tok.decode(batch['labels'][row][batch['labels'][row] != -100])
        assert learned == answer_text(labels[rid]['label']) + END, f'mask wrong for {rid}: {learned[:120]}'
    log('answer mask check ✅ | tokens in example 1:', int(batch['attention_mask'][0].sum()),
        '| learned:', int((batch['labels'][0] != -100).sum()))


# ---------- training settings ----------

def make_train_args(args, run_dir, batch, accum, n_train, bf16=True):
    import math
    from transformers import TrainingArguments
    total_steps = 30 if args.pilot else math.ceil(n_train / (batch * accum)) * math.ceil(args.epochs)
    return TrainingArguments(
        output_dir=str(run_dir / 'checkpoints'),
        num_train_epochs=args.epochs,
        max_steps=30 if args.pilot else -1,
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch,
        gradient_accumulation_steps=accum,
        lr_scheduler_type='cosine',
        warmup_steps=max(1, round(0.03 * total_steps)),   # 3% warm-up
        max_grad_norm=1.0,
        bf16=bf16,
        activation_checkpointing=True,          # = gradient checkpointing (renamed in transformers 5)
        activation_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=5 if args.pilot else 10,
        eval_strategy='steps',
        eval_steps=15 if args.pilot else args.eval_steps,
        save_strategy='steps',
        save_steps=30 if args.pilot else args.save_steps,
        save_total_limit=1,
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_num_workers=4,
        disable_tqdm=True,
        report_to='none',
        seed=42,
    )


# ---------- saving to the Hub ----------

def upload(api, args, folder, path_in_repo, message):
    api.upload_folder(repo_id=args.out_repo, repo_type='model', folder_path=str(folder),
                      path_in_repo=f'runs/{args.run_name}/{path_in_repo}'.rstrip('/'),
                      commit_message=message, delete_patterns='*' if path_in_repo else None)


def resume_checkpoint(api, args, work):
    """Download runs/<name>/last-checkpoint if a previous job saved one."""
    from huggingface_hub import snapshot_download
    prefix = f'runs/{args.run_name}/last-checkpoint/'
    files = [f for f in api.list_repo_files(args.out_repo) if f.startswith(prefix)]
    if not any(f.endswith('trainer_state.json') for f in files):
        return None
    local = snapshot_download(args.out_repo, allow_patterns=[prefix + '*'], local_dir=work / 'resume')
    log('resuming from the checkpoint saved on the Hub')
    return str(Path(local) / prefix)


# ---------- main ----------

def main():
    # Lets PyTorch reuse freed GPU memory instead of leaving unusable gaps (must be set before torch loads).
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    args = parse_args()
    MODE['fields'] = args.fields
    MODE['prompt'] = args.prompt
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(args.model)
    tok = proc.tokenizer
    assert tok.convert_tokens_to_ids(END) != tok.unk_token_id, 'end token not found'
    prompt_text = make_prompt(proc)
    counter = Counter()

    if args.check:   # CPU only: blank images + real labels
        labels, splits = get_project_data(args, work)
        ids = sorted(splits['train'])[:2]
        blank = lambda rid: Image.new('RGB', (640, 960), 'white')
        proc.tokenizer.padding_side = 'right'
        check_answer_mask(make_collate(proc, prompt_text, labels, blank, args.max_len, counter),
                          proc, labels, ids)
        for pilot in (True, False):   # the training settings must be accepted by this transformers
            args.pilot = pilot
            ta = make_train_args(args, work / 'run', 2, 8, len(splits['train']), bf16=False)
            log(f'training settings ok ({"pilot" if pilot else "full"}): warmup {ta.warmup_steps} steps')
        log('prompt the model sees:\n' + prompt_text)
        return

    if args.predict:
        return predict_only(args, work, proc, prompt_text)

    from huggingface_hub import HfApi
    from transformers import AutoModelForImageTextToText, Trainer, TrainerCallback, TrainingArguments
    import bitsandbytes as bnb

    assert torch.cuda.is_available(), 'no GPU'
    assert torch.cuda.is_bf16_supported(), 'this GPU has no bf16'
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    log(f'GPU: {torch.cuda.get_device_name(0)} | {gpu_gb:.0f} GB | torch {torch.__version__}')

    api = HfApi()
    labels, splits = get_project_data(args, work)
    paths = get_images(work)
    train_set, val_ids, test_ids, order = make_lists(args, labels, splits, paths)

    run_dir = work / 'run'
    run_dir.mkdir(exist_ok=True)
    (run_dir / 'test_order.txt').write_text('\n'.join(order) + '\n')

    # Receipts per step. Qwen3.5 scores ~248k vocabulary entries per token, so a 3k-token receipt
    # needs ~3 GB just for those scores: 24 GB GPUs (L4) can only take 1 at a time.
    batch = 4 if gpu_gb > 60 else 2 if gpu_gb > 30 else 1
    accum = args.effective_batch // batch
    settings = {k: v for k, v in vars(args).items() if k not in ('work', 'check')}
    settings.update(batch=batch, accum=accum, gpu=torch.cuda.get_device_name(0),
                    train_receipts=len(train_set), val_receipts=len(val_ids),
                    precision='bf16 mixed (fp32 master weights)', optimizer='8-bit AdamW',
                    gradient_checkpointing=True, seed=42)
    (run_dir / 'settings.json').write_text(json.dumps(settings, indent=1))
    log('settings:', json.dumps(settings))

    load_image = lambda rid: resize(Image.open(paths[rid]), args.budget)
    proc.tokenizer.padding_side = 'right'
    collate = make_collate(proc, prompt_text, labels, load_image, args.max_len, counter)
    check_answer_mask(collate, proc, labels, train_set[:2])

    torch.manual_seed(42)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.float32)
    model.config.use_cache = False
    if hasattr(model.config, 'text_config'):
        model.config.text_config.use_cache = False
    vision = [p for n, p in model.named_parameters() if 'visual' in n]
    language = [p for n, p in model.named_parameters() if 'visual' not in n]
    assert vision, 'vision part not found by name'
    log(f'parameters: language {sum(p.numel() for p in language) / 1e6:.0f}M | '
        f'vision {sum(p.numel() for p in vision) / 1e6:.0f}M')
    optimizer = bnb.optim.AdamW8bit([{'params': language, 'lr': args.lr},
                                     {'params': vision, 'lr': args.lr_vision}], weight_decay=0.01)

    class Ids(torch.utils.data.Dataset):
        def __init__(self, ids): self.ids = ids
        def __len__(self): return len(self.ids)
        def __getitem__(self, k): return {'id': self.ids[k]}

    class Progress(TrainerCallback):
        """Readable progress lines + checkpoint upload to the Hub."""
        def __init__(self):
            self.start = time.time()

        def on_log(self, a, state, control, logs=None, **kw):
            if logs and state.max_steps:
                per_step = (time.time() - self.start) / max(1, state.global_step - state_start[0])
                left = (state.max_steps - state.global_step) * per_step / 60
                show = {k: (f'{v:.2e}' if k == 'learning_rate' else round(v, 4)) if isinstance(v, float) else v
                        for k, v in logs.items()}
                log(f'step {state.global_step}/{state.max_steps} | {show} | '
                    f'{per_step:.1f}s/step | ~{left:.0f} min left | '
                    f'GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')

        def on_save(self, a, state, control, **kw):
            ckpt = Path(a.output_dir) / f'checkpoint-{state.global_step}'
            if ckpt.exists():
                upload(api, args, ckpt, 'last-checkpoint', f'{args.run_name}: checkpoint {state.global_step}')
                log('checkpoint uploaded to the Hub, step', state.global_step)

    train_args = make_train_args(args, run_dir, batch, accum, len(train_set))
    trainer = Trainer(model=model, args=train_args, data_collator=collate,
                      train_dataset=Ids(train_set), eval_dataset=Ids(val_ids),
                      optimizers=(optimizer, None), callbacks=[Progress()])

    resume = resume_checkpoint(api, args, work)
    state_start = [0]
    if resume:
        state_start[0] = json.loads((Path(resume) / 'trainer_state.json').read_text())['global_step']
    torch.cuda.reset_peak_memory_stats()
    log('training starts')
    trainer.train(resume_from_checkpoint=resume)

    history = trainer.state.log_history
    train_loss = [h['loss'] for h in history if 'loss' in h]
    val_loss = [h['eval_loss'] for h in history if 'eval_loss' in h]
    summary = {'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 1e9, 1), 'gpu_gb': round(gpu_gb),
               'train_loss_first': train_loss[0] if train_loss else None,
               'train_loss_last': train_loss[-1] if train_loss else None,
               'val_loss': val_loss}
    (run_dir / 'log_history.json').write_text(json.dumps(history, indent=1))
    (run_dir / 'train_summary.json').write_text(json.dumps(summary, indent=1))
    log('TRAINING DONE:', json.dumps(summary))

    # Final model in bf16 (half the size).
    final = run_dir / 'final'
    model = trainer.model
    model.config.use_cache = True
    if hasattr(model.config, 'text_config'):
        model.config.text_config.use_cache = True
    model = model.to(torch.bfloat16)
    model.save_pretrained(final)   # safetensors format by default
    proc.save_pretrained(final)
    shutil.rmtree(run_dir / 'checkpoints', ignore_errors=True)
    upload(api, args, run_dir, '', f'{args.run_name}: final model, settings, loss history')
    log('final model uploaded')

    # Answers on the fixed test sample (pilot: 4 receipts, just to test this step).
    # --n-test 0: train only; the test is run later with --predict.
    if not test_ids:
        log('no test answers (--n-test 0)')
        return
    del trainer, optimizer
    torch.cuda.empty_cache()
    answer_and_upload(api, args, model, proc, prompt_text, load_image, test_ids,
                      run_dir / f'preds_test_{len(test_ids)}.jsonl', gen_batch=16 if gpu_gb > 35 else 4)


def answer_and_upload(api, args, model, proc, prompt_text, load_image, ids, pred_file, gen_batch,
                      also_at=None):
    """Greedy answers for ids -> pred_file (uploaded to runs/<run name>/).
    also_at: also save the answer cut at that many tokens (what a lower limit would have given)."""
    import torch
    model.eval()
    proc.tokenizer.padding_side = 'left'
    with open(pred_file, 'w', encoding='utf-8') as f:
        for start in range(0, len(ids), gen_batch):
            chunk = ids[start:start + gen_batch]
            inputs = proc(text=[prompt_text] * len(chunk), images=[load_image(i) for i in chunk],
                          return_tensors='pt', padding=True).to('cuda')
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     temperature=None, top_p=None, top_k=None)
            new = out[:, inputs['input_ids'].shape[1]:]
            answers = proc.batch_decode(new, skip_special_tokens=True)
            short = proc.batch_decode(new[:, :also_at], skip_special_tokens=True) if also_at else answers
            end_id = proc.tokenizer.convert_tokens_to_ids(END)
            pad_id = proc.tokenizer.pad_token_id
            for row, (rid, ans, cut) in enumerate(zip(chunk, answers, short)):
                n_tokens = int(((new[row] != pad_id) & (new[row] != end_id)).sum())
                rec = {'id': rid, 'output': ans, 'answer_tokens': n_tokens,
                       'hit_limit': n_tokens >= args.max_new_tokens}
                if also_at:
                    rec[f'output_{also_at}'] = cut
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            log(f'test answers {start + len(chunk)}/{len(ids)}')
    log('example answer:', json.loads(pred_file.read_text().splitlines()[0])['output'][:600])
    if getattr(args, 'base', False):   # untrained model: answers stay local, nothing uploaded
        log(f'ALL DONE. Answers saved: {pred_file}')
        return
    api.upload_file(path_or_fileobj=str(pred_file), path_in_repo=f'runs/{args.run_name}/{pred_file.name}',
                    repo_id=args.out_repo, repo_type='model', commit_message=f'{args.run_name}: test answers')
    log(f'ALL DONE. Results: https://huggingface.co/{args.out_repo}/tree/main/runs/{args.run_name}')


def predict_only(args, work, proc, prompt_text):
    """--predict: answer the test receipts (--min-label-chars 0: all of them) with the already-trained model. No training."""
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForImageTextToText

    assert torch.cuda.is_available(), 'no GPU'
    api = HfApi()
    labels, splits = get_project_data(args, work)
    paths = get_images(work)
    ids = sorted(i for i in splits['test'] if i in paths and opens(paths[i])
                 and labels[i]['label_chars'] > args.min_label_chars)
    ids.sort(key=lambda i: labels[i]['label_chars'])   # similar lengths in one batch
    log(f'test receipts with label > {args.min_label_chars} chars: {len(ids)}')

    if args.base:   # the untrained model straight from Hugging Face
        log(f'untrained model: {args.model} | prompt: {args.prompt}')
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16).to('cuda')
    else:
        prefix = f'runs/{args.run_name}/final/'
        local = Path(snapshot_download(args.out_repo, allow_patterns=[prefix + '*'], local_dir=work / 'model'))
        model = AutoModelForImageTextToText.from_pretrained(local / prefix, dtype=torch.bfloat16).to('cuda')
    load_image = lambda rid: resize(Image.open(paths[rid]), args.budget)
    kind = 'test' if args.min_label_chars == 0 else 'long'
    name = f'preds_{kind}_{len(ids)}_max{args.max_new_tokens}.jsonl'
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    answer_and_upload(api, args, model, proc, prompt_text, load_image, ids, work / name,
                      gen_batch=(16 if gpu_gb > 35 else 8) // (4 if args.base and '4B' in args.model else 1) or 1,
                      also_at=2048 if args.max_new_tokens > 2048 else None)


if __name__ == '__main__':
    main()
