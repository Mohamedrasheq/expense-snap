# Expense Snap

A small receipt reader. A 0.8B vision-language model (fine-tuned **Qwen3.5-0.8B**) that looks at a
receipt photo and writes the 4 fields an expense needs:

```json
{"type":"taxi","seller_name":"GM CABS","date":"2025-07-27","total":"30.00"}
```

| Field | What it is |
|---|---|
| `type` | one of `plane`, `hotel`, `taxi`, `train`, `bus`, `ship`, `metro`, `other` |
| `seller_name` | the brand printed at the top (no branch, not the legal company name) |
| `date` | receipt date as `YYYY-MM-DD`, or `MM-DD` when no year is printed |
| `total` | the final amount, number only (the app works in one currency) |

Rule for every field: **if it is not printed on the receipt, the answer is empty.** The model never guesses.

Model on Hugging Face: [`rasheq/expense-snap-v2-0.8b`](https://huggingface.co/rasheq/expense-snap-v2-0.8b)

## Results

Our own test split of [ReceiptBench](https://github.com/T0rl/ReceiptBench) (English receipts),
**1,941 test receipts**, cleaned labels, same scorer for every model.

| Model | Micro F1 | All 4 fields right |
|---|---|---|
| **Expense Snap v2** (this model) | **0.937** | **77.4%** |
| Expense Snap v1 (earlier 19-field model, scored on the same 4 fields) | 0.914 | 69.9% |

### Before vs after training (97 test receipts)

The untrained models were run earlier on the first 100 test receipts (97 are still kept after the
clean-up). Same receipts, same cleaned labels, same 4-field scorer. The untrained models were asked for
all ReceiptBench fields and scored on these 4.

| Model | Micro F1 | All 4 fields right |
|---|---|---|
| **Expense Snap v2** (trained 0.8B) | **0.928** | **73%** |
| Expense Snap v1 (trained 0.8B) | 0.896 | 66% |
| Qwen3.5-4B, untrained | 0.879 | 57% |
| Qwen3-VL-4B, untrained | 0.816 | 40% |
| Qwen3.5-2B, untrained | 0.807 | 46% |
| Qwen3-VL-2B, untrained | 0.794 | 40% |
| Qwen3.5-0.8B, untrained (the base model) | 0.582 | 2% |

Training takes the 0.8B from 2% to 73% of receipts fully right, above the untrained 4B (5× bigger).

Per field (F1):

| Field | v1 | v2 |
|---|---|---|
| type | 0.986 | 0.987 |
| seller_name | 0.880 | 0.916 |
| date | 0.857 | 0.914 |
| total | 0.931 | 0.930 |

All 4 fields right, per receipt type (v2):

| Type | Receipts | All 4 right |
|---|---|---|
| taxi | 209 | 87.1% |
| plane | 385 | 85.5% |
| other (shops, restaurants, fuel, …) | 943 | 78.9% |
| bus | 46 | 69.6% |
| ship | 27 | 66.7% |
| hotel | 228 | 63.2% |
| metro | 26 | 53.8% |
| train | 77 | 51.9% |

**How to read these numbers**

- **Micro F1:** every field of every receipt is marked right or wrong; F1 balances wrong answers
  against missed ones. **All 4 right** is stricter: the share of receipts with every field correct.
- These are scores on **our own split and only 4 fields**. ReceiptBench's published numbers use
  19 fields and an unpublished split, so they cannot be compared directly.
- Weak spots: train and metro tickets, long hotel bills, ambiguous day/month dates (e.g. `06/12/14`).

## Data and labels

- Source: [ReceiptBench](https://github.com/T0rl/ReceiptBench) (MIT), English receipts only.
- Our fixed split (`scripts/make_split.py`, seed 42), stratified by receipt type.
  After removing bad receipts: **train 6,807 · val 469 · test 1,941**.
- Label clean-up for the 4 fields (`scripts/check_labels.py`):
  - rule fixes: day/month swaps by country, currency fixes, guessed years removed when no year is printed,
    stray spaces
  - every train image read a second time by another vision model; differences were sorted by code,
    and only answers backed by the text it quoted from the receipt were used
  - test receipts checked on the image
  - same brand rules in every split (brand, not branch; booking site at the top, not the airline inside)
  - removed: templates and samples, two receipts in one image, not-a-receipt documents, and train
    receipts that match a test receipt (same store, date and total)
- Tests (`tests/test_core.py`) check that no kept train receipt matches a test receipt and that
  no shop has its dates read in both day/month orders.

## Training

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen3.5-0.8B, full fine-tune, from the base weights |
| Epochs | 2 |
| Learning rate | 1e-5 language part, 2e-6 vision part, cosine, 3% warm-up |
| Effective batch | 16 |
| Precision | bf16 mixed (fp32 master weights), 8-bit AdamW, gradient checkpointing |
| Image size | pixel budget 1280 × 1280 (keeps the shape, never enlarges) |
| Max length | 3,072 tokens |
| Loss | on the answer tokens only |
| Prompt | `Extract this receipt as JSON with these fields: type, seller_name, date, total.` (thinking off) |

## Repository

| Path | What it does |
|---|---|
| `scripts/check_labels.py` | builds the cleaned labels (rule fixes + manual fixes + removals) |
| `scripts/make_split.py` | the fixed train / val / test split |
| `scripts/core.py` | turns a ReceiptBench label into the 4 core fields |
| `scripts/train.py` | fine-tuning and test answers (runs on Colab, Hugging Face Jobs or any bf16 GPU) |
| `scripts/score_core.py` | scorer for the 4 fields |
| `scripts/score.py` | scorer for all 19 ReceiptBench fields (v1) |
| `notebooks/05_train_v2.ipynb` | Colab: train v2 |
| `notebooks/06_test_v2.ipynb` | Colab: answer the test receipts and score them |
| `notebooks/build_*.py` | build the notebooks |
| `splits/` | receipt ids of each split |
| `tests/` | tests for the scorer and the label fixes |

## Run it yourself

```bash
# tests (Python 3.11+, no extra packages)
python3 tests/test_score.py
python3 tests/test_core.py

# score a file of model answers on the 4 fields
python3 scripts/score_core.py --pred preds.jsonl --split splits/test.txt --out reports/core_mymodel.json

# training (needs a bf16 GPU; uv installs the packages)
uv run scripts/train.py --fields core --data-dir . --run-name my-run --n-test 0
```

`train.py` reads labels from `data/processed/labels.jsonl` (built by `check_labels.py` from the
ReceiptBench labels) and downloads the ReceiptBench images from Hugging Face. The cleaned label
files (fixes and removals) are not published in this repository yet.

## Not done yet

- A per-field "unsure" flag and code checks on dates and totals (planned next).
- Comparison with large paid models on the same split.

## Licence

Code: MIT (see `LICENSE`). Model weights: Apache 2.0, as the Qwen3.5 base model.
ReceiptBench data: MIT.
