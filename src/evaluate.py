"""Phase-wise top-1 / top-3 / top-5 accuracy of a fine-tuned ALLIE model.

The metrics are identical to ``src.core.evaluate_full`` (eval masking, ply >= 10
skip, the same phase boundaries, ``precompute_eval_cache``); this CLI only formats them and
optionally writes a CSV. A fresh ``src.finetune`` run already prints this table at
the end and records it in ``<player>_lora_stats.jsonl``. Use this command only to
re-evaluate an existing checkpoint without retraining.

Usage:
    python -m src.evaluate --players PLAYER1 PLAYER2
    python -m src.evaluate --players PLAYER --test_games 500   # quick sample

Writes no files; stdout only (pass ``--csv path`` to also write a CSV).
"""

import argparse
import csv
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from . import paths
from .core import (
    PHASES,
    evaluate_full,
    load_ft_model,
    load_records,
    precompute_eval_cache,
    seed_all,
)

from modeling.data import UCITokenizer


def fmt_row(label, top1, top3, top5, n):
    gap = (top5 - top1) * 100
    return (f"  {label:<12} top1={top1*100:6.2f}  top3={top3*100:6.2f}  "
            f"top5={top5*100:6.2f}  re-rank_headroom(t5-t1)={gap:+6.2f}  n={n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", nargs="+", required=True)
    ap.add_argument("--base_config", default=paths.BASE_CONFIG)
    ap.add_argument("--base_checkpoint", default=paths.BASE_CHECKPOINT)
    ap.add_argument("--models_root", default=paths.MODELS_ROOT)
    ap.add_argument("--data_dir", default=paths.DATA_DIR)
    ap.add_argument("--test_games", type=int, default=None, help="None = full test split")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    config = OmegaConf.load(args.base_config)
    tokenizer = UCITokenizer(**config.data_config.tokenizer_config)
    # bf16 autocast on CUDA; a no-op (fp32) on CPU.
    ctx = torch.amp.autocast(
        device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()
    )

    agg = {p: {"top1": [], "top3": [], "top5": []} for p in list(PHASES) + ["all"]}
    csv_rows = []

    for player in args.players:
        test_file = paths.data_split(player, "test", args.data_dir)
        if not test_file.exists():
            print(f"[skip] no test: {test_file}")
            continue
        records = load_records(test_file)
        n = min(args.test_games, len(records)) if args.test_games else len(records)

        t0 = time.time()
        try:
            model, _ = load_ft_model(
                player, tokenizer, config, args.base_checkpoint, args.models_root
            )
        except FileNotFoundError as e:
            print(f"[skip] {e}")
            continue

        cache = precompute_eval_cache(records[:n], tokenizer)
        res = evaluate_full(model, tokenizer, records, ctx, n=n, cache=cache)
        dt = time.time() - t0

        print(f"\n=== {player}  (n_games={n}, {dt:.1f}s) ===")
        print(fmt_row("ALL", res["top1"], res["top3"], res["top5"], res["n_positions"]))
        for p in PHASES:
            if res["phase_n_positions"][p]:
                print(fmt_row(
                    p, res["phase_top1"][p], res["phase_top3"][p],
                    res["phase_top5"][p], res["phase_n_positions"][p],
                ))

        for p in list(PHASES) + ["all"]:
            if p == "all":
                t1, t3, t5, n_p = (res["top1"], res["top3"], res["top5"],
                                   res["n_positions"])
            else:
                t1, t3, t5 = (res["phase_top1"][p], res["phase_top3"][p],
                              res["phase_top5"][p])
                n_p = res["phase_n_positions"][p]
            if not n_p:
                continue
            agg[p]["top1"].append(t1)
            agg[p]["top3"].append(t3)
            agg[p]["top5"].append(t5)
            csv_rows.append([player, p, t1, t3, t5, n_p])

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 70)
    print("AGGREGATE MEAN (per player)")
    print("=" * 70)
    print(f"{'phase':<12}{'top1':>8}{'top3':>8}{'top5':>8}{'headroom(t5-t1)':>18}")
    for p in list(PHASES) + ["all"]:
        if not agg[p]["top1"]:
            continue
        a = lambda k: sum(agg[p][k]) / len(agg[p][k]) * 100
        print(f"{p:<12}{a('top1'):8.2f}{a('top3'):8.2f}{a('top5'):8.2f}"
              f"{a('top5') - a('top1'):18.2f}")

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["player", "phase", "top1", "top3", "top5", "n"])
            writer.writerows(csv_rows)
        print(f"\nCSV written: {csv_path}")


if __name__ == "__main__":
    main()
