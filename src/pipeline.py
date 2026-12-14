"""End-to-end per-player pipeline: splits -> fine-tune -> retrieval -> report.

One command runs every stage and writes all statistics.

Stages
------
0. Convert every ``<data>/*.pgn`` to ``<data>/<player>.jsonl`` with
   ``preprocessing/pgn_to_jsonl.py`` (skipped when there are no PGNs).
1. Discover players from ``<data>/*.jsonl`` (or take ``--players``). Ensure
   ``<data>/<player>_{train,val,test}.jsonl`` exist (split the raw
   ``<player>.jsonl`` with ``preprocessing/split_player.py`` when needed).
2. Optional population board pretraining (``--pretrain_board``).
3. Per-player LoRA fine-tuning (``src.finetune``); skipped when the stats file
   already has a ``completed`` event. The fine-tune run prints the test evaluation and
   writes it to ``<player>_lora_stats.jsonl``.
4. IRL + kNN/CBR retrieval (``src.knn_router``); one shared
   ``<out>/knn_irl.csv`` is upserted per player.
5. Report: ``summary.csv``, ``phase_metrics.csv``, ``paired_stats.json`` and ``report.md``
   under ``<out>/`` (plus ``logs/`` and ``stats/``).

Usage
-----
    python -m src.pipeline
    python -m src.pipeline --players PLAYER1 PLAYER2 PLAYER3
    python -m src.pipeline --skip_finetune
    python -m src.pipeline --pretrain_board

Resume: a completed fine-tune is skipped, and a player whose retrieval stats JSON exists
is skipped. ``--force`` re-runs the retrieval/report stages (and board pretraining); a
completed fine-tune stays skipped.
"""

import argparse
import csv
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from . import paths
from .paired_stats import stats as paired_stats

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
PKG = __package__ or "src"
PHASES = ("opening", "middlegame", "endgame")


# --------------------------------------------------------------------------- helpers
def discover_players(data_dir):
    """Return the sorted player names that have JSONL data under ``data_dir``."""
    data_dir = Path(data_dir)
    players = set()
    for split in ("train", "val", "test"):
        for path in data_dir.glob(f"*_{split}.jsonl"):
            players.add(path.stem[: -(len(split) + 1)])
    for path in data_dir.glob("*.jsonl"):
        if path.stem.endswith(("_train", "_val", "_test")):
            continue
        players.add(path.stem)
    return sorted(players)


def read_players(args):
    if args.players:
        return args.players
    players = discover_players(args.data_dir)
    if not players:
        raise SystemExit(
            f"no player data found in {args.data_dir}. Add data/<player>.pgn, run "
            "preprocessing/pgn_to_jsonl.py, or pass --players <PLAYER>."
        )
    return players


def read_events(path):
    if not path.is_file():
        return []
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def has_completed(stats_path):
    return any(e.get("event") == "completed" for e in read_events(stats_path))


def read_csv(path):
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_cmd(cmd, log_path):
    """Run one stage, appending its output to ``log_path``; return the exit code."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pretty = " ".join(str(c) for c in cmd)
    print(f"  $ {pretty}")
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n$ {pretty}\n")
        log.flush()
        return subprocess.run(
            [str(c) for c in cmd], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
        ).returncode


def convert_pgns(data_dir, log_dir):
    """Convert ``<data>/*.pgn`` to ``<data>/<player>.jsonl``; no-op without PGNs."""
    pgns = sorted(Path(data_dir).glob("*.pgn"))
    if not pgns:
        return
    print(f"[pgn] {len(pgns)} PGN file(s) -> JSONL")
    rc = run_cmd(
        [PY, "preprocessing/pgn_to_jsonl.py",
         "--input_dir", data_dir, "--output_dir", data_dir],
        log_dir / "pgn_to_jsonl.log",
    )
    if rc != 0:
        raise RuntimeError("PGN conversion failed (see logs/pgn_to_jsonl.log)")


def ensure_splits(player, data_dir, log_dir):
    train = data_dir / f"{player}_train.jsonl"
    val = data_dir / f"{player}_val.jsonl"
    test = data_dir / f"{player}_test.jsonl"
    if train.is_file() and val.is_file():
        return train, val, test
    raw = data_dir / f"{player}.jsonl"
    if not raw.is_file():
        raise FileNotFoundError(f"neither {train} nor {raw} exists")
    rc = run_cmd(
        [PY, "preprocessing/split_player.py", "--player", player,
         "--data-dir", data_dir, "--out-dir", data_dir],
        log_dir / f"{player}_split.log",
    )
    if rc != 0 or not (train.is_file() and val.is_file()):
        raise RuntimeError(f"split failed for {player} (see logs)")
    return train, val, test


def lora_metrics(stats_path):
    events = read_events(stats_path)
    if not events:
        return None
    base = next((e for e in reversed(events) if e.get("event") == "baseline_eval_fp_test"), None)
    final = next((e for e in reversed(events) if e.get("event") == "final_test_eval"), None)
    return {
        "completed": has_completed(stats_path),
        "base_top1": (base or {}).get("top1"),
        "lora_top1": (final or {}).get("top1"),
        "lora_top3": (final or {}).get("top3"),
        "lora_top5": (final or {}).get("top5"),
        "n_positions": (final or {}).get("n_positions"),
        "best_iter": (final or {}).get("best_iter"),
        "phase": {
            p: {
                "top1": (final or {}).get("phase_top1", {}).get(p),
                "top3": (final or {}).get("phase_top3", {}).get(p),
                "top5": (final or {}).get("phase_top5", {}).get(p),
                "n": (final or {}).get("phase_n_positions", {}).get(p),
            }
            for p in PHASES
        },
    }


def retrieval_metrics(csv_path, player):
    for row in read_csv(csv_path):
        if row.get("player") == player and row.get("rep", "irl") == "irl":
            allie = float(row["allie"]) / 100.0
            delta = float(row["adaptive_delta"]) / 100.0
            return {
                "allie": allie,
                "adaptive": allie + delta,
                "adaptive_delta": delta,
                "fixed_delta": float(row["fixed_delta"]) / 100.0,
                "knn_only": float(row["knn_only"]) / 100.0,
                "k": int(row["k"]),
                "T": float(row["T"]),
                "lam_max": float(row["lam_max"]),
                "gamma": float(row["gamma"]),
                "rep_uniq": float(row["rep_uniq"]),
                "n_test": int(row["n_test"]),
            }
    return None


def read_eval_csv(path):
    """Read the per-player CSV written by ``src.evaluate``."""
    rows = read_csv(path)
    all_row = next((r for r in rows if r.get("phase") == "all"), None)
    if not all_row:
        return None
    out = {
        "lora_top1": float(all_row["top1"]),
        "lora_top3": float(all_row["top3"]),
        "lora_top5": float(all_row["top5"]),
        "n_positions": int(all_row["n"]),
        "phase": {},
    }
    for r in rows:
        phase = r.get("phase")
        if phase in PHASES:
            out["phase"][phase] = {
                "top1": float(r["top1"]),
                "top3": float(r["top3"]),
                "top5": float(r["top5"]),
                "n": int(r["n"]),
            }
    return out


def run_eval(args, player, data_dir, models_root, out_dir, log_dir):
    csv_path = out_dir / "eval" / f"{player}.csv"
    cmd = [
        PY, "-m", f"{PKG}.evaluate",
        "--players", player,
        "--data_dir", data_dir,
        "--models_root", models_root,
        "--csv", csv_path,
    ]
    rc = run_cmd(cmd, log_dir / f"{player}_eval.log")
    return csv_path if rc == 0 else None


def _finite(value):
    if value is None:
        return None
    return value if math.isfinite(value) else None


# --------------------------------------------------------------------------- stages
def run_pretrain_board(args, data_dir, log_dir):
    ckpt = ROOT / paths.BOARD_CHECKPOINT
    if ckpt.is_file() and not args.force:
        print(f"[skip] board encoder already exists: {ckpt}")
        return
    cmd = [
        PY, "-m", f"{PKG}.pretrain_board",
        "--data_dir", data_dir,
        "--n_players", args.pretrain_n_players,
        "--games_per", args.pretrain_games,
        "--epochs", args.pretrain_epochs,
    ]
    rc = run_cmd(cmd, log_dir / "pretrain_board.log")
    if rc != 0:
        raise RuntimeError("board pretraining failed (see logs/pretrain_board.log)")


def run_finetune(args, player, train, val, test, models_root, log_dir):
    cmd = [
        PY, "-m", f"{PKG}.finetune",
        "--player", player,
        "--train_file", train,
        "--val_file", val,
        "--output_dir", models_root,
        "--epochs", args.epochs,
        "--eval_interval", args.eval_interval,
        "--val_games", args.val_games,
        "--early_stop_patience", args.early_stop_patience,
    ]
    if test.is_file():
        cmd += ["--test_file", test]
    if args.max_iters is not None:
        cmd += ["--max_iters", args.max_iters]
    if args.test_eval_games is not None:
        cmd += ["--test_eval_games", args.test_eval_games]
    if args.gradient_checkpointing:
        cmd.append("--gradient_checkpointing")
    return run_cmd(cmd, log_dir / f"{player}_finetune.log")


def run_retrieval(args, player, data_dir, models_root, csv_path, stats_dir, log_dir):
    cmd = [
        PY, "-m", f"{PKG}.knn_router",
        "--player", player,
        "--data_dir", data_dir,
        "--models_root", models_root,
        "--board_init", args.board_init,
        "--irl_epochs", args.irl_epochs,
        "--store_games", args.store_games,
        "--val_games", args.retrieval_val_games,
        "--test_games", args.retrieval_test_games,
        "--extract_chunk", args.extract_chunk,
        "--csv", csv_path,
        "--stats_dir", stats_dir,
    ]
    return run_cmd(cmd, log_dir / f"{player}_retrieval.log")


# --------------------------------------------------------------------------- report
def _pct(value):
    return "-" if value is None else f"{value * 100:.2f}"


def write_report(args, players, lora, retrieval, csv_path, out_dir, failures):
    summary_rows = []
    phase_rows = []
    for player in players:
        lm = lora.get(player) or {}
        rm = retrieval.get(player) or {}
        summary_rows.append({
            "player": player,
            "base_top1": lm.get("base_top1"),
            "lora_top1": lm.get("lora_top1"),
            "lora_top3": lm.get("lora_top3"),
            "lora_top5": lm.get("lora_top5"),
            "delta_top1": (
                (lm["lora_top1"] - lm["base_top1"])
                if lm.get("lora_top1") is not None and lm.get("base_top1") is not None
                else None
            ),
            "n_positions": lm.get("n_positions"),
            "best_iter": lm.get("best_iter"),
            "retrieval_allie": rm.get("allie"),
            "retrieval_adaptive": rm.get("adaptive"),
            "retrieval_fixed_delta": rm.get("fixed_delta"),
            "retrieval_delta": rm.get("adaptive_delta"),
            "knn_only": rm.get("knn_only"),
            "k": rm.get("k"),
            "T": rm.get("T"),
            "lam_max": rm.get("lam_max"),
            "gamma": rm.get("gamma"),
            "rep_uniq": rm.get("rep_uniq"),
            "n_test": rm.get("n_test"),
        })
        for phase in PHASES:
            pm = (lm.get("phase") or {}).get(phase) or {}
            if pm.get("n"):
                phase_rows.append({
                    "player": player,
                    "phase": phase,
                    "top1": pm.get("top1"),
                    "top3": pm.get("top3"),
                    "top5": pm.get("top5"),
                    "n": pm.get("n"),
                })

    # Paired statistics over the shared retrieval CSV (IRL representation only).
    irl_rows = [r for r in read_csv(csv_path) if r.get("rep", "irl") == "irl"]
    deltas = [float(r["adaptive_delta"]) for r in irl_rows]
    pstats = None
    if deltas:
        s = paired_stats(deltas)
        pstats = {
            "n": s["n"],
            "mean_pp": _finite(s["mean"]),
            "median_pp": _finite(s["med"]),
            "sd": _finite(s["sd"]),
            "se": _finite(s["se"]),
            "t": _finite(s["t"]),
            "cohen_d": _finite(s["d"]),
            "positive": s["pos"],
            "ci95": [_finite(s["ci"][0]), _finite(s["ci"][1])],
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    if summary_rows:
        with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    if phase_rows:
        with open(out_dir / "phase_metrics.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(phase_rows[0].keys()))
            writer.writeheader()
            writer.writerows(phase_rows)
    if pstats is not None:
        with open(out_dir / "paired_stats.json", "w", encoding="utf-8") as f:
            json.dump(pstats, f, indent=2)

    lines = [
        f"# Pipeline report - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        f"Players: {len(players)}  |  retrieval rows: {len(irl_rows)}  |  "
        f"failures: {len(failures)}",
        "",
        "## Test accuracy (base ALLIE -> LoRA)",
        "",
        "| player | base top1 | LoRA top1 | Δ | top3 | top5 | n |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in summary_rows:
        delta = r["delta_top1"]
        delta_s = "-" if delta is None else f"{delta*100:+.2f}"
        n_s = "-" if r["n_positions"] is None else str(r["n_positions"])
        lines.append(
            f"| {r['player']} | {_pct(r['base_top1'])} | {_pct(r['lora_top1'])} | "
            f"{delta_s} | {_pct(r['lora_top3'])} | {_pct(r['lora_top5'])} | {n_s} |"
        )
    lines += [
        "",
        "## Per-phase accuracy (LoRA, best checkpoint)",
        "",
        "| player | phase | top1 | top3 | top5 | n |",
        "|---|---|---|---|---|---|",
    ]
    for r in phase_rows:
        lines.append(
            f"| {r['player']} | {r['phase']} | {_pct(r['top1'])} | {_pct(r['top3'])} | "
            f"{_pct(r['top5'])} | {r['n']} |"
        )
    lines += [
        "",
        "## Retrieval (IRL representation, adaptive λ)",
        "",
        "| player | ALLIE | adaptive | Δ | k | T | λ | γ | rep_uniq | n_test |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary_rows:
        if r["retrieval_adaptive"] is None:
            continue
        lines.append(
            f"| {r['player']} | {_pct(r['retrieval_allie'])} | {_pct(r['retrieval_adaptive'])} | "
            f"{r['retrieval_delta']*100:+.2f} | {r['k']} | {r['T']} | {r['lam_max']} | "
            f"{r['gamma']} | {r['rep_uniq']:.3f} | {r['n_test']} |"
        )
    lines += ["", "## Paired statistics (retrieval vs ALLIE)", ""]
    if pstats:
        t_s = "-" if pstats["t"] is None else f"{pstats['t']:.2f}"
        d_s = "-" if pstats["cohen_d"] is None else f"{pstats['cohen_d']:.2f}"
        lines += [
            f"- n = {pstats['n']}",
            f"- mean Δ = {pstats['mean_pp']:+.3f} pp (median {pstats['median_pp']:+.3f})",
            f"- 95% CI = [{pstats['ci95'][0]:+.3f}, {pstats['ci95'][1]:+.3f}]",
            f"- t = {t_s}, Cohen d = {d_s}, "
            f"positive = {pstats['positive']}/{pstats['n']}",
        ]
    else:
        lines.append("_No retrieval rows._")
    if failures:
        lines += ["", "## Failures", ""] + [f"- {p}: {msg}" for p, msg in failures]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 70)
    print("PIPELINE SUMMARY")
    print("=" * 70)
    for r in summary_rows:
        d = r["retrieval_delta"]
        d_s = "-" if d is None else f"{d*100:+.2f}"
        print(
            f"  {r['player']:<22} base={_pct(r['base_top1']):>6}  "
            f"LoRA={_pct(r['lora_top1']):>6}  retrieval Δ={d_s}"
        )
    if pstats:
        print(
            f"\n  retrieval paired: mean {pstats['mean_pp']:+.3f} pp, "
            f"95% CI [{pstats['ci95'][0]:+.3f}, {pstats['ci95'][1]:+.3f}], "
            f"positive {pstats['positive']}/{pstats['n']}"
        )
    print(f"\n  report : {out_dir / 'report.md'}")
    print(f"  summary: {out_dir / 'summary.csv'}")
    print(f"  phases : {out_dir / 'phase_metrics.csv'}")
    if pstats:
        print(f"  paired : {out_dir / 'paired_stats.json'}")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--players", nargs="+", default=None,
                    help="players to run; default: every player found under --data_dir")
    ap.add_argument("--data_dir", default=paths.DATA_DIR)
    ap.add_argument("--models_root", default=paths.MODELS_ROOT)
    ap.add_argument("--output_dir", default="results/pipeline")
    ap.add_argument("--board_init", default="auto",
                    help="'auto' (default), 'off', or an explicit encoder path")
    ap.add_argument("--skip_pgn", action="store_true",
                    help="do not auto-convert data/*.pgn to JSONL before running")
    ap.add_argument("--skip_finetune", action="store_true")
    ap.add_argument("--skip_retrieval", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="re-run retrieval/report (and board pretraining) even if outputs exist")
    ap.add_argument("--pretrain_board", action="store_true",
                    help="pretrain the population board encoder first if it is missing")
    ap.add_argument("--pretrain_n_players", type=int, default=0,
                    help="0 = all players with a <player>_train.jsonl split")
    ap.add_argument("--pretrain_games", type=int, default=2000)
    ap.add_argument("--pretrain_epochs", type=int, default=8)
    # fine-tune
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max_iters", type=int, default=None)
    ap.add_argument("--eval_interval", type=int, default=500)
    ap.add_argument("--val_games", type=int, default=1000000)
    ap.add_argument("--early_stop_patience", type=int, default=3)
    ap.add_argument("--test_eval_games", type=int, default=None)
    ap.add_argument("--gradient_checkpointing", action="store_true")
    # retrieval
    ap.add_argument("--irl_epochs", type=int, default=15)
    ap.add_argument("--store_games", type=int, default=16000)
    ap.add_argument("--retrieval_val_games", type=int, default=400)
    ap.add_argument("--retrieval_test_games", type=int, default=1500)
    ap.add_argument("--extract_chunk", type=int, default=8)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    models_root = Path(args.models_root)
    out_dir = Path(args.output_dir)
    stats_dir = out_dir / "stats"
    log_dir = out_dir / "logs"
    csv_path = out_dir / "knn_irl.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_pgn:
        try:
            convert_pgns(data_dir, log_dir)
        except Exception as exc:
            raise SystemExit(f"PGN conversion failed: {exc}")

    players = read_players(args)

    failures = []
    print(f"Pipeline: {len(players)} players | data={data_dir} | models={models_root}")
    print(f"Output: {out_dir}")

    # 1) splits (needed by fine-tune, board pretraining and retrieval)
    usable = []
    for player in players:
        try:
            ensure_splits(player, data_dir, log_dir)
            usable.append(player)
        except Exception as exc:
            print(f"[FAIL] {player}: {exc}")
            failures.append((player, str(exc)))
    players = usable

    # 2) optional board pretraining
    if args.pretrain_board and players:
        try:
            run_pretrain_board(args, data_dir, log_dir)
        except Exception as exc:
            print(f"[FAIL] pretrain_board: {exc}")
            failures.append(("pretrain_board", str(exc)))

    # 3) fine-tune
    if not args.skip_finetune:
        for player in players:
            stats_path = models_root / player / f"{player}_lora_stats.jsonl"
            if has_completed(stats_path):
                print(f"[skip] fine-tune {player}: completed")
            else:
                train, val, test = (
                    data_dir / f"{player}_train.jsonl",
                    data_dir / f"{player}_val.jsonl",
                    data_dir / f"{player}_test.jsonl",
                )
                rc = run_finetune(args, player, train, val, test, models_root, log_dir)
                if rc != 0:
                    msg = f"fine-tune exit={rc}"
                    print(f"[FAIL] {player}: {msg}")
                    failures.append((player, msg))
                    continue

    # 4) retrieval -> shared CSV (upsert per player)
    if not args.skip_retrieval:
        for player in players:
            stats_json = stats_dir / f"{player}_stats.json"
            if stats_json.is_file() and not args.force:
                print(f"[skip] retrieval {player}: stats exist")
                continue
            rc = run_retrieval(args, player, data_dir, models_root, csv_path, stats_dir, log_dir)
            if rc != 0:
                msg = f"retrieval exit={rc}"
                print(f"[FAIL] {player}: {msg}")
                failures.append((player, msg))

    # 5) report (always generated, even if some players failed)
    lora = {}
    for player in players:
        lm = lora_metrics(models_root / player / f"{player}_lora_stats.jsonl")
        if lm is not None and lm.get("lora_top1") is not None:
            needs_eval = lm.get("lora_top5") is None or any(
                (lm["phase"].get(ph) or {}).get("top3") is None
                for ph in PHASES if (lm["phase"].get(ph) or {}).get("n")
            )
            if needs_eval:
                print(f"[eval] {player}: computing top-5 / per-phase table")
                ev_csv = run_eval(args, player, data_dir, models_root, out_dir, log_dir)
                em = read_eval_csv(ev_csv) if ev_csv else None
                if em:
                    lm.update({
                        "lora_top1": em["lora_top1"],
                        "lora_top3": em["lora_top3"],
                        "lora_top5": em["lora_top5"],
                        "n_positions": em["n_positions"],
                        "phase": em["phase"],
                    })
        lora[player] = lm
    retrieval = {p: retrieval_metrics(csv_path, p) for p in players}
    write_report(args, players, lora, retrieval, csv_path, out_dir, failures)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
