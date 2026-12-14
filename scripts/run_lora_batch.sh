#!/usr/bin/env bash
# run_lora_batch.sh -- sequentially LoRA fine-tune several players + print a summary.
#
# Usage:
#   ./scripts/run_lora_batch.sh PLAYER1 PLAYER2 ...
#   ./scripts/run_lora_batch.sh --file players.txt
#   ./scripts/run_lora_batch.sh PLAYER1 PLAYER2 -- --max_iters 2000 --lr 3e-4
#
# For each player it delegates to run_lora.sh (auto-split + resume handling):
#   - a player that already has a `completed` event in its stats.jsonl is SKIPPED (resume-safe)
#   - if one player fails the batch reports it and moves on
# A summary table is printed at the end via src.summary.
#
# Example configuration:
#   nohup ./scripts/run_lora_batch.sh --file players.txt -- \
#       --epochs 3 --eval_interval 500 --val_games 1000000 --early_stop_patience 3
#   (--val_games 1000000 effectively means "all val games".)

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_ROOT="${LORA_OUT:-$ROOT/models/lora}"

# Python: explicit PYBIN > python3 > python
PY="${PYBIN:-}"
if [ -z "$PY" ]; then
    if command -v python3 >/dev/null 2>&1; then PY=python3
    elif command -v python >/dev/null 2>&1; then PY=python
    else echo "[ERROR] python not found (set PYBIN=...)" >&2; exit 1; fi
fi

PLAYERS=()
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --file)
            shift
            if [ ! -f "$1" ]; then
                echo "Player list not found: $1" >&2
                exit 1
            fi
            while IFS= read -r line; do
                line="${line%%#*}"          # strip comments
                line="$(echo "$line" | xargs)"
                [ -n "$line" ] && PLAYERS+=("$line")
            done < "$1"
            shift
            ;;
        --)
            shift
            EXTRA_ARGS=("$@")
            break
            ;;
        --help|-h)
            echo "Usage: $0 PLAYER... [--file LIST] [-- extra src.finetune args]"
            exit 0
            ;;
        *)
            PLAYERS+=("$1")
            shift
            ;;
    esac
done

if [ "${#PLAYERS[@]}" -eq 0 ]; then
    echo "At least one player name is required. Use -h for help." >&2
    exit 1
fi

echo "=================================================="
echo "Batch LoRA  : ${#PLAYERS[@]} players"
echo "Players     : ${PLAYERS[*]}"
echo "Output root : $OUT_ROOT"
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
    echo "Extra args  : ${EXTRA_ARGS[*]}"
fi
echo "=================================================="

cd "$ROOT"
BATCH_START=$(date +%s)
SUCCESS=()
FAILED=()
SKIPPED=()

for p in "${PLAYERS[@]}"; do
    echo
    echo "=========================== $p ==========================="
    # Already finished? Skip if the stats.jsonl has a `completed` event.
    # (finetune keeps the resume snapshot after finishing; without this guard a
    #  restart would resume an early-stopped player and train it further.)
    STATS="$OUT_ROOT/$p/${p}_lora_stats.jsonl"
    if [ -f "$STATS" ] && grep -q '"event": "completed"' "$STATS"; then
        echo "[SKIP] $p already completed (completed event present)"
        SKIPPED+=("$p")
        continue
    fi
    P_START=$(date +%s)
    if "$SCRIPT_DIR/run_lora.sh" "$p" "${EXTRA_ARGS[@]}"; then
        P_END=$(date +%s)
        echo "[OK]   $p done ($((P_END - P_START))s)"
        SUCCESS+=("$p")
    else
        EXIT=$?
        P_END=$(date +%s)
        echo "[FAIL] $p exit=$EXIT ($((P_END - P_START))s)"
        FAILED+=("$p")
    fi
done

BATCH_END=$(date +%s)
echo
echo "=================================================="
echo "Batch done     : $((BATCH_END - BATCH_START))s"
echo "Succeeded      : ${#SUCCESS[@]} (${SUCCESS[*]:-})"
echo "Failed         : ${#FAILED[@]} (${FAILED[*]:-})"
echo "Skipped(done)  : ${#SKIPPED[@]}"
echo "=================================================="

# Summary table (via src.summary).
echo
"$PY" -m src.summary --stats_dir "$OUT_ROOT" "${PLAYERS[@]}" || true
