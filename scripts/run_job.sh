#!/usr/bin/env bash
# Start a training job on Hugging Face Jobs.
#
#   scripts/run_job.sh pilot    # test run: L4, stops after 45 min at most
#   scripts/run_job.sh full     # full run: A100, stops after 4 h at most
#   scripts/run_job.sh long     # no training: v1 answers the long test receipts (A100, answer limit 8192)
#
# Then watch it with:  hf jobs logs -f <JOB_ID>
set -euo pipefail

cd "$(dirname "$0")/.."
HF="$(command -v hf || echo "$HOME/.local/bin/hf")"

case "${1:-}" in
  pilot) FLAVOR=l4x1;       TIMEOUT=45m; EXTRA=(--pilot) ;;
  full)  FLAVOR=a100-large; TIMEOUT=4h;  EXTRA=() ;;
  long)  FLAVOR=a100-large; TIMEOUT=30m; EXTRA=(--predict --min-label-chars 3000 --max-new-tokens 8192) ;;
  *) echo "usage: scripts/run_job.sh pilot|full|long"; exit 1 ;;
esac

TOKEN_FILE="$HOME/.cache/huggingface/token"
[ -f "$TOKEN_FILE" ] || { echo "Not logged in to Hugging Face: run 'hf auth login' first"; exit 1; }

echo "Starting '$1' run on $FLAVOR (hard stop after $TIMEOUT)..."
HF_TOKEN="$(cat "$TOKEN_FILE")" "$HF" jobs uv run \
  --flavor "$FLAVOR" \
  --timeout "$TIMEOUT" \
  --secrets HF_TOKEN \
  --detach \
  scripts/train.py "${EXTRA[@]+"${EXTRA[@]}"}"

echo
echo "Watch progress:  hf jobs logs -f <JOB_ID>"
echo "Stop it:         hf jobs cancel <JOB_ID>"
