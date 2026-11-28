#!/usr/bin/env bash
# Save the Gemini answer currently on the clipboard for one train batch, then show coverage.
#   scripts/save_answer.sh 12
set -euo pipefail
cd "$(dirname "$0")/.."
b=$(printf "%02d" "$((10#$1))")
f="data/review/gemini_train/answers_${b}.raw.txt"
pbpaste >> "$f"; echo >> "$f"
python3 - "$b" <<'PY'
import re, sys
from pathlib import Path
b = sys.argv[1]; F = Path('data/review/gemini_train')
exp = {p.stem for p in (F / f'batch_{b}').glob('*.jpg')}
got = set(re.findall(r'"id":\s*"([^"]+)"', (F / f'answers_{b}.raw.txt').read_text()))
print(f"batch {b}: {len(exp & got)} of {len(exp)} answered, {len(exp - got)} missing"
      + ("" if got & exp else "  <-- WRONG BATCH? none of these ids are in this folder"))
PY
