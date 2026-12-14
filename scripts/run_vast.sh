#!/usr/bin/env bash
# run_vast.sh -- parallel retrieval run on a compute box.
#
# Everything is local: the code, models/medium/best.pt and data/ must already be
# present in this checkout (copy them over with rsync/scp). This script downloads no
# data and uploads nothing. (The pipeline's only Hub access happens earlier, at model
# construction, which reads the gpt2-medium config/weights -- see the README note.)
#
# BOARD ENCODER (optional): the IRL encoder starts from
# models/board_pretrain/board_resnet.pt when you have one and from a random init when
# you do not. The run works either way; a pretrained board is just a better starting
# point (see README -> "Optional: population board encoder").
#
# PARALLEL: each player is independent -> PARALLEL players run at once.
# Each player gets its own csv + log.
# Resume: if <player>_stats.json exists, that player is skipped -> restart resumes.
#
# Required env:
#   PLAYERS="PLAYER1 PLAYER2"  (or PLAYERS_FILE=players.txt)
# Optional:
#   PARALLEL=4        (players at once; default 4)
#   EXTRACT_CHUNK=64  (ALLIE forward batch)
#   BOARD_INIT=<path> (default "auto" = the board checkpoint above if present;
#                      "off" = force a from-scratch board encoder)
#
# Usage (in the project folder on the box):
#   export PLAYERS_FILE=players.txt PARALLEL=4
#   nohup bash scripts/run_vast.sh > run.log 2>&1 &

set -uo pipefail

# Run from the repository root (this script lives in scripts/).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# python: $PYBIN, else the first of python3/python that actually runs (a Windows Store
# alias resolves but exits with "Python was not found").
if [ -z "${PYBIN:-}" ]; then
    for cand in python3 python; do
        if command -v "$cand" >/dev/null 2>&1 && "$cand" -V >/dev/null 2>&1; then
            PYBIN="$cand"; break
        fi
    done
fi
if [ -z "${PYBIN:-}" ] || ! "$PYBIN" -V >/dev/null 2>&1; then
    echo "[ERROR] no working python interpreter found (tried: python3, python)." >&2
    echo "        Pass one explicitly: PYBIN=/usr/bin/python3 bash scripts/run_vast.sh" >&2
    exit 1
fi
echo "PYBIN=$PYBIN ($($PYBIN --version 2>&1))"

if [ -n "${PLAYERS_FILE:-}" ] && [ -f "${PLAYERS_FILE}" ]; then
    PLAYERS="$(grep -vE '^\s*(#|$)' "$PLAYERS_FILE" | tr '\n' ' ')"
fi
: "${PLAYERS:?PLAYERS or PLAYERS_FILE is required}"

OUT="results/retrieval_irl"
mkdir -p "$OUT/stats" "$OUT/csv" "$OUT/logs"
# Optional board encoder. "auto" -> models/board_pretrain/board_resnet.pt when present;
# Python resolves it (and prints which one was used) inside each player's run.
BOARD_INIT="${BOARD_INIT-auto}"
PARALLEL="${PARALLEL:-4}"

# 0) sanity check: the required input must be present locally (no downloads here)
if [ ! -f models/medium/best.pt ]; then
    echo "[ERROR] missing models/medium/best.pt - copy it into the checkout first" >&2
    exit 1
fi
echo "board encoder: $BOARD_INIT (auto = use the pretrained board if present)"

# single player: own csv + own log; skip if stats json exists (resume)
run_one() {
    local P="$1"
    if [ -f "$OUT/stats/${P}_stats.json" ]; then
        echo "[skip] $P (already present)"; return 0
    fi
    if $PYBIN -m src.knn_router --player "$P" --board_init "$BOARD_INIT" \
        --store_games 16000 --extract_chunk "${EXTRACT_CHUNK:-64}" \
        --csv "$OUT/csv/${P}.csv" --stats_dir "$OUT/stats" \
        > "$OUT/logs/${P}.log" 2>&1; then
        echo "[ok] $P"
    else
        echo "[ERROR] $P (see $OUT/logs/${P}.log)"
    fi
}

echo ">>> PARALLEL=$PARALLEL players"
pids=()
for P in $PLAYERS; do
    run_one "$P" &
    pids+=($!)
    # keep at most PARALLEL players running
    while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do sleep 2; done
done
for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null; done

# merge per-player csvs into a single table
echo ">>> merging csvs -> knn_irl.csv"
first=$(ls "$OUT"/csv/*.csv 2>/dev/null | head -1)
if [ -n "$first" ]; then
    head -1 "$first" > "$OUT/knn_irl.csv"
    for f in "$OUT"/csv/*.csv; do tail -n +2 "$f" >> "$OUT/knn_irl.csv"; done
fi

$PYBIN -m src.paired_stats "$OUT/knn_irl.csv" | tee "$OUT/stats_summary.txt" || true
echo "=== DONE ($(ls "$OUT"/stats/*.json 2>/dev/null | wc -l) players) -> $OUT ==="
