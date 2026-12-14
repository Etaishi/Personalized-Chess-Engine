#!/usr/bin/env bash
# smoke_test.sh -- quick end-to-end check on a couple of players before pushing.
#
# Runs a tiny fine-tuning pass (and an optional tiny retrieval pass) to prove the
# pipeline works after a fresh clone, without spending GPU hours. It verifies that
# the expected checkpoints and the `completed` stats event are produced.
#
# Prerequisites (see README -> Setup):
#   - vendored ALLIE at src/allie (modeling + pretrain_config)
#   - base checkpoint at models/medium/best.pt
#   - per-player data at data/<player>_{train,val,test}.jsonl (all local; no downloads)
#
# The population board encoder (models/board_pretrain/board_resnet.pt) is OPTIONAL: the
# retrieval pass below uses it when present and trains the encoder from scratch when not.
#
# Usage:
#   PLAYERS="PLAYER1 PLAYER2" bash scripts/smoke_test.sh
#   WITH_RETRIEVAL=1 bash scripts/smoke_test.sh       # also run the retrieval layer
set -uo pipefail

# Run from the repository root no matter where this script is invoked from: every path
# below (src/, data/, models/, results/) is relative to it.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Interpreter: $PYBIN if given, else the first of python3/python that actually runs on
# PATH (a Windows Store alias resolves but exits with "Python was not found").
PYBIN="${PYBIN:-}"
if [ -z "$PYBIN" ]; then
    for cand in python3 python; do
        if command -v "$cand" >/dev/null 2>&1 && "$cand" -V >/dev/null 2>&1; then
            PYBIN="$cand"; break
        fi
    done
fi
if [ -z "$PYBIN" ] || ! "$PYBIN" -V >/dev/null 2>&1; then
    echo "!! No working Python interpreter found (tried: python3, python)."
    echo "   Pass one explicitly, e.g.:"
    echo "     PYBIN=/usr/bin/python3 bash scripts/smoke_test.sh"
    exit 1
fi
echo "== interpreter: $("$PYBIN" -V 2>&1)  ($(command -v "$PYBIN"))"

PLAYERS="${PLAYERS:-}"
if [ -z "$PLAYERS" ]; then
    echo "[ERROR] set PLAYERS=\"PLAYER1 PLAYER2\" (space-separated player names)" >&2
    exit 1
fi
OUT="${OUT:-models/smoke}"
DATA_DIR="${DATA_DIR:-data}"
BOARD_INIT="${BOARD_INIT-auto}"

fail=0
check() { if [ -e "$1" ]; then echo "  [ok]   $1"; else echo "  [MISS] $1"; fail=1; fi; }

echo "== 0. prerequisites =="
check "src/allie/src/modeling/model.py"
check "src/allie/pretrain_config/medium.yaml"
check "models/medium/best.pt"
for p in $PLAYERS; do
    check "$DATA_DIR/${p}_train.jsonl"
    check "$DATA_DIR/${p}_val.jsonl"
    check "$DATA_DIR/${p}_test.jsonl"
done
if [ "$fail" -ne 0 ]; then
    echo "!! Missing prerequisites. Fetch the base model and data first (see README)."
    exit 1
fi

echo "== 0b. split parity (single implementation) =="
for p in $PLAYERS; do
    raw="$DATA_DIR/${p}.jsonl"
    if [ ! -f "$raw" ]; then
        echo "  [skip] $raw not present (splits were provided directly)"
        continue
    fi
    tmpdir="$(mktemp -d)"
    if "$PYBIN" preprocessing/split_player.py --player "$p" --data-dir "$DATA_DIR" \
            --out-dir "$tmpdir" >/dev/null; then
        if cmp -s "$tmpdir/${p}_test.jsonl" "$DATA_DIR/${p}_test.jsonl"; then
            echo "  [ok]   ${p}_test.jsonl matches the canonical splitter"
        else
            echo "  [WARN] ${p}_test.jsonl differs from the canonical splitter output"
        fi
    else
        echo "  [ERROR] split_player.py failed for $p"; fail=1
    fi
    rm -rf "$tmpdir"
done

echo "== 1. per-player fine-tune (tiny) =="
mkdir -p "$OUT"
for p in $PLAYERS; do
    echo ">>> $p"
    "$PYBIN" -m src.finetune \
        --player "$p" \
        --train_file "$DATA_DIR/${p}_train.jsonl" \
        --val_file   "$DATA_DIR/${p}_val.jsonl" \
        --output_dir "$OUT" \
        --epochs 1 --max_iters 6 --eval_interval 3 --log_interval 2 \
        --val_games 20 --skip_test_eval \
        || { echo "  [ERROR] fine-tune failed for $p"; fail=1; continue; }

    stats="$OUT/${p}/${p}_lora_stats.jsonl"
    if grep -q '"event": "completed"' "$stats" 2>/dev/null; then
        echo "  [ok] completed event in $stats"
    else
        echo "  [ERROR] no 'completed' event in $stats"; fail=1
    fi
    check "$OUT/${p}/${p}_lora_best.pt"
done

if [ "${WITH_RETRIEVAL:-0}" = "1" ]; then
    echo "== 2. retrieval kNN/CBR (tiny) =="
    echo "  board encoder: $BOARD_INIT (auto = pretrained board if present, else from scratch)"
    for p in $PLAYERS; do
        echo ">>> $p"
        # --models_root "$OUT": the fine-tune above wrote its LoRA checkpoint there, not to
        # the default models/lora. The sizes are a plumbing check, not a measurement.
        "$PYBIN" -m src.knn_router --player "$p" --board_init "$BOARD_INIT" \
            --models_root "$OUT" \
            --store_games 120 --val_games 40 --test_games 40 --irl_epochs 2 \
            --csv "$OUT/knn_irl.csv" --stats_dir "$OUT/stats" \
            || { echo "  [ERROR] retrieval failed for $p"; fail=1; }
    done
fi

echo
if [ "$fail" -eq 0 ]; then
    echo "== SMOKE TEST PASSED =="
else
    echo "== SMOKE TEST FAILED =="
fi
exit "$fail"
