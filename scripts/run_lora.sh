#!/usr/bin/env bash
# run_lora.sh -- one-command per-player LoRA fine-tune.
#
# Usage:
#   ./scripts/run_lora.sh <PLAYER> [extra src.finetune args]
#
# Examples:
#   ./scripts/run_lora.sh PLAYER
#   ./scripts/run_lora.sh PLAYER --max_iters 2000 --lr 3e-4
#
# Behavior:
#   - Errors out if data/<PLAYER>.jsonl is missing.
#   - If _train.jsonl / _val.jsonl are missing, auto-splits 80/5/15 (seed=42) via the
#     single canonical splitter, preprocessing/split_player.py.
#   - If models/lora/<PLAYER>/<PLAYER>_lora_resume.pt exists, resumes from there.
#   - Safe to interrupt with Ctrl+C; rerunning resumes automatically.

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <PLAYER> [extra args...]" >&2
    exit 1
fi

PLAYER="$1"
shift

# Repository root = the parent of this script's directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Python: ${PYBIN} / ${ALLIE_PYTHON} override, else python3, else python.
PY="${PYBIN:-${ALLIE_PYTHON:-}}"
if [ -z "$PY" ]; then
    if command -v python3 >/dev/null 2>&1; then PY=python3
    elif command -v python >/dev/null 2>&1; then PY=python
    else echo "[ERROR] python not found (set PYBIN=...)" >&2; exit 1; fi
fi
if ! "$PY" -V >/dev/null 2>&1; then
    echo "[ERROR] Python not found or not runnable: $PY" >&2
    exit 1
fi

DATA_DIR="$ROOT/data"
SRC="$DATA_DIR/${PLAYER}.jsonl"
TRAIN="$DATA_DIR/${PLAYER}_train.jsonl"
VAL="$DATA_DIR/${PLAYER}_val.jsonl"
TEST="$DATA_DIR/${PLAYER}_test.jsonl"

if [ ! -f "$SRC" ]; then
    echo "Data file not found: $SRC" >&2
    exit 1
fi

if [ ! -f "$TRAIN" ] || [ ! -f "$VAL" ]; then
    echo "[split] $SRC -> 80/5/15 train/val/test"
    # Single canonical splitter.
    "$PY" "$ROOT/preprocessing/split_player.py" \
        --player "$PLAYER" --data-dir "$DATA_DIR" --out-dir "$DATA_DIR"
fi

OUT="${LORA_OUT:-$ROOT/models/lora}"
mkdir -p "$OUT/$PLAYER"

RESUME="$OUT/$PLAYER/${PLAYER}_lora_resume.pt"
if [ -f "$RESUME" ]; then
    echo "[resume] Snapshot found, will continue from: $RESUME"
fi

DEVICE_INFO=$("$PY" -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")
echo "[run] player=$PLAYER  device=$DEVICE_INFO"
cd "$ROOT"
exec "$PY" -m src.finetune \
    --player "$PLAYER" \
    --train_file "$TRAIN" \
    --val_file "$VAL" \
    --output_dir "$OUT" \
    "$@"
