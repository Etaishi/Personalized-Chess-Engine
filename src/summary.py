"""Summary tables from per-player training stats JSONL files.

Reads ``<stats_dir>/<player>/<player>_lora_stats.jsonl`` (written by
``src.finetune``) and prints the val/test tables.

Usage:
    python -m src.summary                        # all players under models/lora
    python -m src.summary PLAYER1 PLAYER2        # selected players
    python -m src.summary --stats_dir models/lora
    python -m src.summary --csv summary.csv      # CSV output
    python -m src.summary --details PLAYER       # all events for one player
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Optional

from . import paths


def load_events(stats_path: Path) -> list[dict]:
    if not stats_path.exists():
        return []
    events = []
    with open(stats_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def summarize(events: list[dict]) -> Optional[dict]:
    """Extract a summary from one player's event list."""
    if not events:
        return None

    # Latest run_start (there may be more than one after a resume)
    run_starts = [e for e in events if e["event"] == "run_start"]
    hparams = run_starts[-1].get("hparams", {}) if run_starts else {}
    trainable = (
        run_starts[-1].get("model", {}).get("trainable_params") if run_starts else None
    )

    # FP TEST baseline: original Allie on the test set (reference)
    baselines_fp_test = [e for e in events if e["event"] == "baseline_eval_fp_test"]
    baseline_fp_test = baselines_fp_test[0] if baselines_fp_test else None

    # Final test eval: best.pt on the test set
    final_tests = [e for e in events if e["event"] == "final_test_eval"]
    final_test = final_tests[-1] if final_tests else None

    # All evals
    evals = [e for e in events if e["event"] == "eval"]
    best_eval = max(evals, key=lambda e: e["top1"], default=None)
    # Val loss tracking (overfit signal)
    evals_with_loss = [e for e in evals if e.get("val_loss") is not None]
    min_loss_eval = min(evals_with_loss, key=lambda e: e["val_loss"], default=None)
    first_loss = evals_with_loss[0]["val_loss"] if evals_with_loss else None
    last_loss = evals_with_loss[-1]["val_loss"] if evals_with_loss else None

    # Total time (last interrupted or completed)
    finishes = [e for e in events if e["event"] in ("completed", "interrupted")]
    last_finish = finishes[-1] if finishes else None

    # Did it complete?
    completed = any(e["event"] == "completed" for e in events)

    out = {
        "n_runs": len(run_starts),
        "max_iters": hparams.get("max_iters"),
        "lr": hparams.get("lr"),
        "lora_r": hparams.get("lora_r"),
        "trainable_params": trainable,
        # Training-time val sample tracking (best.pt selection)
        "best_val_sample_top1": best_eval["top1"] if best_eval else None,
        "best_val_sample_top3": best_eval["top3"] if best_eval else None,
        "best_iter": best_eval["iter"] if best_eval else None,
        "n_evals": len(evals),
        "first_val_loss": first_loss,
        "min_val_loss": min_loss_eval["val_loss"] if min_loss_eval else None,
        "min_val_loss_iter": min_loss_eval["iter"] if min_loss_eval else None,
        "last_val_loss": last_loss,
        "loss_delta": (
            (last_loss - min_loss_eval["val_loss"]) if (last_loss is not None and min_loss_eval) else None
        ),
        "total_time_s": last_finish.get("total_time_s") if last_finish else None,
        "completed": completed,
        # Test-set numbers
        "test_fp_top1": baseline_fp_test["top1"] if baseline_fp_test else None,
        "test_fp_top3": baseline_fp_test["top3"] if baseline_fp_test else None,
        "test_fp_n": baseline_fp_test.get("n_positions") if baseline_fp_test else None,
        "test_final_top1": final_test["top1"] if final_test else None,
        "test_final_top3": final_test["top3"] if final_test else None,
        "test_final_n": final_test.get("n_positions") if final_test else None,
        "test_improvement_pct": (
            (final_test["top1"] - baseline_fp_test["top1"]) * 100
            if (final_test and baseline_fp_test)
            else None
        ),
    }
    return out


def find_stats_files(stats_dir: Path, players: list[str]) -> list[tuple[str, Path]]:
    found = []
    if players:
        for p in players:
            found.append((p, paths.lora_stats(p, stats_dir)))
        return found
    for sub in sorted(stats_dir.iterdir()):
        if not sub.is_dir():
            continue
        f = paths.lora_stats(sub.name, stats_dir)
        if f.exists():
            found.append((sub.name, f))
    return found


def _fmt_cell(v, w):
    if v is None:
        return "-".ljust(w)
    if isinstance(v, float):
        return f"{v:.2f}".ljust(w)
    return str(v).ljust(w)


def format_val_table(rows: list[dict]) -> str:
    """Training tracking: per-eval val sample + loss trajectory."""
    cols = [
        ("player", 22),
        ("best_val", 9),
        ("best_iter", 9),
        ("first_loss", 11),
        ("min_loss", 9),
        ("loss_Δ", 8),
        ("n_evals", 8),
        ("time_s", 8),
        ("status", 8),
    ]
    header = " ".join(name.ljust(w) for name, w in cols)
    lines = [header, "-" * len(header)]
    for r in rows:
        loss_delta = r["loss_delta"]
        line = " ".join([
            _fmt_cell(r["player"], cols[0][1]),
            _fmt_cell(f"{r['best_val_sample_top1']*100:.2f}%" if r["best_val_sample_top1"] is not None else None, cols[1][1]),
            _fmt_cell(r["best_iter"], cols[2][1]),
            _fmt_cell(f"{r['first_val_loss']:.3f}" if r["first_val_loss"] is not None else None, cols[3][1]),
            _fmt_cell(f"{r['min_val_loss']:.3f}" if r["min_val_loss"] is not None else None, cols[4][1]),
            _fmt_cell(f"{loss_delta:+.3f}" if loss_delta is not None else None, cols[5][1]),
            _fmt_cell(r["n_evals"], cols[6][1]),
            _fmt_cell(r["total_time_s"], cols[7][1]),
            _fmt_cell("done" if r["completed"] else "partial", cols[8][1]),
        ])
        lines.append(line)
    return "\n".join(lines)


def format_test_table(rows: list[dict]) -> str:
    """Test-set comparison: original ALLIE vs the best LoRA checkpoint."""
    cols = [
        ("player", 22),
        ("orig_allie", 11),
        ("lora_best", 11),
        ("Δ vs Allie", 11),
        ("top3 orig", 10),
        ("top3 lora", 11),
        ("n_pos", 8),
    ]
    header = " ".join(name.ljust(w) for name, w in cols)
    lines = [header, "-" * len(header)]
    for r in rows:
        line = " ".join([
            _fmt_cell(r["player"], cols[0][1]),
            _fmt_cell(f"{r['test_fp_top1']*100:.2f}%" if r["test_fp_top1"] is not None else None, cols[1][1]),
            _fmt_cell(f"{r['test_final_top1']*100:.2f}%" if r["test_final_top1"] is not None else None, cols[2][1]),
            _fmt_cell(f"{r['test_improvement_pct']:+.2f}%" if r["test_improvement_pct"] is not None else None, cols[3][1]),
            _fmt_cell(f"{r['test_fp_top3']*100:.2f}%" if r["test_fp_top3"] is not None else None, cols[4][1]),
            _fmt_cell(f"{r['test_final_top3']*100:.2f}%" if r["test_final_top3"] is not None else None, cols[5][1]),
            _fmt_cell(r["test_final_n"] or r["test_fp_n"], cols[6][1]),
        ])
        lines.append(line)
    return "\n".join(lines)


def format_table(rows: list[dict]) -> str:
    return "\n".join([
        "# VAL (training tracking: best.pt selection + overfit monitoring)",
        format_val_table(rows),
        "",
        "# TEST (original ALLIE vs LoRA)",
        format_test_table(rows),
    ])


def print_details(player: str, events: list[dict]) -> None:
    print(f"\n=== {player} ===")
    for e in events:
        ev = e["event"]
        ts = e.get("elapsed_s", 0)
        if ev == "run_start":
            hp = e.get("hparams", {})
            print(f"[{ts:7.1f}s] run_start  max_iters={hp.get('max_iters')} lr={hp.get('lr')} r={hp.get('lora_r')}")
        elif ev == "baseline_eval_fp_test":
            print(f"[{ts:7.1f}s] test_fp    top1={e['top1']*100:.2f}% top3={e['top3']*100:.2f}% mtp={e['mean_true_prob']:.3f} n={e['n_positions']} (original Allie / test)")
        elif ev == "final_test_eval":
            print(f"[{ts:7.1f}s] TEST_FINAL top1={e['top1']*100:.2f}% top3={e['top3']*100:.2f}% mtp={e['mean_true_prob']:.3f} n={e['n_positions']} (best LoRA / test)")
        elif ev == "eval":
            vl = e.get("val_loss")
            vl_s = f" val_loss={vl:.4f}" if vl is not None else ""
            print(f"[{ts:7.1f}s] eval i={e['iter']:5d} top1={e['top1']*100:.2f}% top3={e['top3']*100:.2f}% mtp={e['mean_true_prob']:.3f}{vl_s} lr={e['lr']:.2e}")
        elif ev == "best_update":
            print(f"[{ts:7.1f}s] BEST       i={e['iter']:5d} top1={e['val_acc']*100:.2f}% (+{e['delta']*100:.2f}%)")
        elif ev == "iter":
            print(f"[{ts:7.1f}s] iter i={e['iter']:5d} loss={e['loss']:.4f} (avg={e['loss_avg_window']:.4f}) gn={e['grad_norm']:.2f} t={e['iter_time_s']:.2f}s mem={e['gpu_mem_gb']:.2f}GB")
        elif ev == "interrupted":
            print(f"[{ts:7.1f}s] INTERRUPT  next_iter={e['next_iter']} best={e['best_val_acc']*100:.2f}% total={e['total_time_s']:.1f}s")
        elif ev == "completed":
            print(f"[{ts:7.1f}s] COMPLETED  best i={e['best_iter']} top1={e['best_val_acc']*100:.2f}% total={e['total_time_s']:.1f}s")
        elif ev == "resumed_from":
            print(f"[{ts:7.1f}s] resumed    from_iter={e['from_iter']} best={e['best_accuracy']*100:.2f}% (i={e['best_iter']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("players", nargs="*")
    ap.add_argument("--stats_dir", default=paths.MODELS_ROOT)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--details", default=None, help="List all events for a single player.")
    args = ap.parse_args()

    stats_dir = Path(args.stats_dir)
    if not stats_dir.exists():
        print(f"Directory not found: {stats_dir}")
        return

    if args.details:
        path = paths.lora_stats(args.details, stats_dir)
        events = load_events(path)
        if not events:
            print(f"No events found: {path}")
            return
        print_details(args.details, events)
        return

    files = find_stats_files(stats_dir, args.players)
    if not files:
        print(f"No stats files in: {stats_dir}")
        return

    rows = []
    for player, path in files:
        events = load_events(path)
        summary = summarize(events)
        if summary is None:
            continue
        summary["player"] = player
        rows.append(summary)

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"CSV written: {args.csv}")

    print(format_table(rows))


if __name__ == "__main__":
    main()
