"""kNN-LM keyed by the IRL board representation.

``train_irl`` -> R -> R's penultimate features are the kNN key.

The store is the player's own training positions (played move per position); the blend is
``P = λ*P_kNN + (1-λ)*P_ALLIE`` (kNN-LM), with k/T/λ chosen on val and λ=0 giving the ALLIE
floor.

Imports from ``irl_board`` (extract/pack/train_irl/board_feats/BoardCNN) and
``knn_irl`` (knn_search/evaluate/add_phase_id).

Usage: python -m src.knn_router --player PLAYER --board_init auto
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch



from omegaconf import OmegaConf
from modeling.data import UCITokenizer
from . import paths
from .core import PHASES, load_records
from .core import precompute_eval_cache, DEVICE, seed_all
from .core import BOARD_OPTIONAL_HINT, load_ft_model, resolve_board_init
import statistics
from collections import Counter

import torch.nn.functional as F
from .irl_board import extract, pack, train_irl, gather_legal
from .knn_irl import evaluate, add_phase_id


def data_stats(records):
    """Descriptive statistics of the player's games."""
    elos, wins, draws, plies = [], 0, 0, []
    op = Counter()
    for r in records:
        col = r.get("player-color")
        e = r.get("white-elo") if col == "white" else r.get("black-elo")
        if e:
            elos.append(int(e))
        res = r.get("result")
        if res == "1/2-1/2":
            draws += 1
        elif (res == "1-0" and col == "white") or (res == "0-1" and col == "black"):
            wins += 1
        mv = r["moves-uci"].split()
        plies.append(len(mv))
        op[" ".join(mv[10:20])] += 1                 # ply 10-20 repertoire
    n = max(len(records), 1)
    return {
        "n_games": len(records),
        "player_elo": round(statistics.mean(elos)) if elos else None,
        "win_rate": round(wins / n, 3),
        "draw_rate": round(draws / n, 3),
        "avg_ply": round(statistics.mean(plies), 1) if plies else None,
        "opening_uniqueness": round(len(op) / max(sum(op.values()), 1), 3),  # 1=always different (varied), low=repetitive
    }


@torch.no_grad()
def model_acc(net, pk, batch=4096):
    c = t = 0
    for s in range(0, pk["tgtidx"].shape[0], batch):
        sl = slice(s, s + batch)
        g = gather_legal(net(pk["planes"][sl]), pk["leg"][sl], pk["lmask"][sl])
        c += (g.argmax(1) == pk["tgtidx"][sl]).sum().item(); t += g.shape[0]
    return c / t if t else 0.0


def evaluate_adaptive(pk, idx, dist, ds_vals, T, lam_max, gamma, chunk=4096):
    """ADAPTIVE λ: at each position λ_q = lam_max * conf^gamma.
    conf = the highest probability of the kNN distribution (how much the neighbors agree).
    gamma=0 -> fixed λ_max. Close/agreeing neighbors -> high λ."""
    LEG, LM, ALOGP, TGT, PH = pk["leg"], pk["lmask"], pk["alogp"], pk["tgtidx"], pk["phase_id"]
    P_allie = F.softmax(ALOGP.masked_fill(~LM, -1e9), dim=1)
    nb = ds_vals[idx]
    hits = []
    for s in range(0, LEG.shape[0], chunk):
        sl = slice(s, s + chunk)
        w = F.softmax(-dist[sl] / T, dim=1)
        match = (nb[sl].unsqueeze(-1) == LEG[sl].unsqueeze(1)) & LM[sl].unsqueeze(1)
        P_kNN = (w.unsqueeze(-1) * match.float()).sum(1)        # [c, MAXLEG]
        conf = P_kNN.max(1).values.clamp(0, 1)                  # [c] retrieval confidence
        lam_q = (lam_max * conf.pow(gamma)).clamp(0, 1).unsqueeze(1)
        P = lam_q * P_kNN + (1 - lam_q) * P_allie[sl]
        P = P.masked_fill(~LM[sl], -1.0)
        hits.append(P.argmax(1) == TGT[sl])
    hit = torch.cat(hits)
    acc = hit.float().mean().item()
    pa = {p: (hit[PH == i].float().mean().item() if (PH == i).any() else None)
          for i, p in enumerate(PHASES)}
    return acc, pa


def knn_search_lowmem(query, keys, k, qchunk=256):
    """Memory-efficient kNN search: float16 keys + chunked distances."""
    keys = keys.half()
    k = min(k, keys.shape[0])  # a datastore smaller than k cannot return k neighbours
    M = keys.shape[0]
    k_norm = torch.empty(M, device=keys.device, dtype=torch.float32)
    for s in range(0, M, 200000):
        k_norm[s:s + 200000] = (keys[s:s + 200000].float() ** 2).sum(1)
    qh = query.half()
    dist_o, idx_o = [], []
    for s in range(0, qh.shape[0], qchunk):
        q = qh[s:s + qchunk]
        d = (q.float() ** 2).sum(1, keepdim=True) + k_norm.unsqueeze(0) - 2 * (q @ keys.T).float()
        dk = d.topk(k, largest=False)
        dist_o.append(dk.values); idx_o.append(dk.indices)
    return torch.cat(dist_o), torch.cat(idx_o)


knn_search = knn_search_lowmem


@torch.no_grad()
def board_feats_lowmem(net, pk, batch=2048):
    """Memory-safe ``board_feats``: chunked, float16, accumulated on CPU."""
    out = []
    P = pk["planes"]
    for s in range(0, P.shape[0], batch):
        out.append(net.features(P[s:s + batch]).half().cpu())
    return torch.cat(out)


def eval_rep(name, ds_keys, va_keys, te_keys, ds_vals, va, te, base_va, base_te):
    """kNN-LM for the IRL representation: FIXED+ADAPTIVE grid on val, applied to test."""
    K_LIST = (8, 16, 32, 64, 128, 256)
    T_LIST = (0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0)
    LAM_LIST = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    GAMMA_LIST = (0.5, 1.0, 2.0, 4.0)
    best_fix = (base_va, (8, 1.0, 0.0))
    best_ada = (base_va, (8, 1.0, 0.0, 0.0))
    # topk returns sorted -> do a SINGLE search at k=max and slice the smaller k's (identical,
    # one full distance pass instead of a separate knn_search per k: 6 val searches -> 1).
    kmax = max(K_LIST)
    dist_va, idx_va = knn_search(va_keys, ds_keys, kmax)
    for k in K_LIST:
        dist, idx = dist_va[:, :k], idx_va[:, :k]
        for T in T_LIST:
            for lam in LAM_LIST:
                acc, _ = evaluate(va, idx, dist, ds_vals, T, lam)
                if acc > best_fix[0]:
                    best_fix = (acc, (k, T, lam))
            for lam_max in LAM_LIST:
                for g in GAMMA_LIST:
                    acc, _ = evaluate_adaptive(va, idx, dist, ds_vals, T, lam_max, g)
                    if acc > best_ada[0]:
                        best_ada = (acc, (k, T, lam_max, g))
    kf, Tf, lamf = best_fix[1]
    ka, Ta, lma, ga = best_ada[1]
    # for test also a SINGLE search (k=max), sliced down to kf/ka
    dist_te, idx_te = knn_search(te_keys, ds_keys, kmax)
    fix_te, _ = evaluate(te, idx_te[:, :kf], dist_te[:, :kf], ds_vals, Tf, lamf)
    ada_te, ph_a = evaluate_adaptive(te, idx_te[:, :ka], dist_te[:, :ka], ds_vals, Ta, lma, ga)
    knn_only = evaluate(te, idx_te[:, :ka], dist_te[:, :ka], ds_vals, Ta, 1.0)[0]
    median_nn = dist_te[:, 0].float().median().item()
    print(f"  [{name}] ALLIE={base_te*100:.2f}  FIXED={fix_te*100:.2f} "
          f"({(fix_te-base_te)*100:+.2f})  ADAPTIVE={ada_te*100:.2f} ({(ada_te-base_te)*100:+.2f})  "
          f"(k={ka},T={Ta},λ={lma},γ={ga})")
    return dict(name=name, fix_te=fix_te, ada_te=ada_te, ph_a=ph_a, knn_only=knn_only,
                median_nn=median_nn, k=ka, T=Ta, lam_max=lma, gamma=ga)


ROUTER_CSV_FIELDS = [
    "player", "rep", "allie", "fixed_delta", "adaptive_delta", "knn_only",
    "median_nn", "rep_uniq", "player_elo", "k", "T", "lam_max", "gamma", "n_test",
]


def write_router_rows(csv_path, player, rows):
    """Upsert one row per (player, rep) into the paired-stats CSV.

    Rows belonging to ``player`` are replaced; every other player's rows are
    preserved. Callers pass each row as a positional list matching
    ``ROUTER_CSV_FIELDS``.
    """
    csv_path = Path(csv_path)
    kept = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ROUTER_CSV_FIELDS:
                raise RuntimeError(
                    f"{csv_path}: unexpected header {reader.fieldnames}; refusing to "
                    f"rewrite it (expected {ROUTER_CSV_FIELDS})"
                )
            new_reps = {row[1] for row in rows}
            kept = [
                r for r in reader
                if not (r["player"] == player and r["rep"] in new_reps)
            ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ROUTER_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(kept)
        for row in rows:
            writer.writerow(dict(zip(ROUTER_CSV_FIELDS, row)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", required=True)
    ap.add_argument("--data_dir", default=paths.DATA_DIR)
    ap.add_argument("--models_root", default=paths.MODELS_ROOT)
    ap.add_argument("--base_config", default=paths.BASE_CONFIG)
    ap.add_argument("--base_checkpoint", default=paths.BASE_CHECKPOINT)
    ap.add_argument("--board_init", default=None,
                    help="OPTIONAL pretrained board encoder. 'auto' uses "
                         "models/board_pretrain/board_resnet.pt when it exists; without it "
                         "the encoder starts random and IRL personalizes it from scratch.")
    ap.add_argument("--irl_epochs", type=int, default=15)
    ap.add_argument("--store_games", type=int, default=16000, help="full train split")
    ap.add_argument("--val_games", type=int, default=400)
    ap.add_argument("--test_games", type=int, default=1500)
    ap.add_argument("--extract_chunk", type=int, default=8,
                    help="ALLIE forward batch (games/batch); larger values are faster on a big GPU")
    ap.add_argument("--csv", default=None,
                    help="paired-stats CSV to update (one row per player/rep, re-runs "
                         "replace instead of append; for n>=10 paired stats)")
    ap.add_argument("--stats_dir", default=None, help="write a per-player stats JSON")
    args = ap.parse_args()

    # Deterministic IRL board-CNN weight init + shuffle, so the delta is stable run to run.
    seed_all(42)
    config = OmegaConf.load(args.base_config)
    tokenizer = UCITokenizer(**config.data_config.tokenizer_config)
    vocab = len(tokenizer)
    ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    def load(split):
        return load_records(paths.data_split(args.player, split, args.data_dir))

    tr_rec, va_rec, te_rec = load("train"), load("val"), load("test")
    print(f"[{args.player}] train={len(tr_rec)} val={len(va_rec)} test={len(te_rec)}")

    print("Loading ALLIE FT...")
    model_allie, _ = load_ft_model(args.player, tokenizer, config, args.base_checkpoint, args.models_root)

    def feats(rec, n, lab):
        t = time.time()
        cache = precompute_eval_cache(rec[:n], tokenizer)
        it = extract(model_allie, tokenizer, rec, ctx, n, cache, chunk_size=args.extract_chunk)
        print(f"  {lab}: {len(it)} positions ({time.time()-t:.1f}s)")
        return pack(it, DEVICE)

    print("Extracting features (board planes + ALLIE logp)...")
    tr = add_phase_id(feats(tr_rec, args.store_games, "datastore"))
    va = add_phase_id(feats(va_rec, args.val_games, "val"))
    te = add_phase_id(feats(te_rec, args.test_games, "test"))
    del model_allie
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- IRL reward ----
    # Optional starting point: the population-pretrained board encoder.
    board_init = resolve_board_init(args.board_init)
    init_sd = None
    if board_init is None:
        print(BOARD_OPTIONAL_HINT)
    else:
        ck = torch.load(board_init, map_location="cpu")
        init_sd = {k: v.to(DEVICE) for k, v in ck["state_dict"].items()}
        print(f"Board encoder: board_init ({board_init})")
    reps = ["irl"]

    print(f"STAGE-1 IRL reward ({args.irl_epochs} epochs)...")
    R = train_irl(tr, va, vocab, DEVICE, epochs=args.irl_epochs, init_sd=init_sd)
    nets = {"irl": R}

    # ---- retrieval: selected representation(s) ----
    base_va = (va["alogp"].masked_fill(~va["lmask"], -1e9).argmax(1) == va["tgtidx"]).float().mean().item()
    base_te = (te["alogp"].masked_fill(~te["lmask"], -1e9).argmax(1) == te["tgtidx"]).float().mean().item()
    board_acc = {name: model_acc(net, te) for name, net in nets.items()}   # board policy acc

    print(f"Extracting representations ({', '.join(reps)}) before tr is freed...")
    ds_vals = tr["tgttok"].clone()
    rep_keys = {}
    for name in reps:
        net = nets[name]
        rep_keys[name] = (board_feats_lowmem(net, tr),                 # ds on CPU, float16
                          board_feats_lowmem(net, va).to(DEVICE),
                          board_feats_lowmem(net, te).to(DEVICE))
    for kk in list(tr.keys()):                              # free the big tr pack
        tr[kk] = None
    del tr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results = {}
    for name in reps:
        ds_cpu, vak, tek = rep_keys[name]
        ds_keys = ds_cpu.to(DEVICE)
        results[name] = eval_rep(name, ds_keys, vak, tek, ds_vals, va, te, base_va, base_te)
        del ds_keys, vak, tek
        rep_keys[name] = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ordered = [results[n] for n in reps]
    print("\n" + "=" * 66)
    print(f"kNN-LM (retrieval) - representation(s): {', '.join(reps)} - {args.player}")
    print("=" * 66)
    print(f"  ALLIE-only              = {base_te*100:6.2f}%")
    for r in ordered:
        print(f"  {r['name'].upper():>4} rep (adaptive)   = {r['ada_te']*100:6.2f}%  "
              f"(delta {(r['ada_te']-base_te)*100:+.2f}pp)")

    ds = data_stats(tr_rec[:args.store_games])

    if args.csv:
        rows = [
            [args.player, r["name"], f"{base_te*100:.4f}",
             f"{(r['fix_te']-base_te)*100:.4f}", f"{(r['ada_te']-base_te)*100:.4f}",
             f"{r['knn_only']*100:.4f}", f"{r['median_nn']:.4f}",
             ds["opening_uniqueness"], ds["player_elo"],
             r["k"], r["T"], r["lam_max"], r["gamma"], int(te["tgtidx"].shape[0])]
            for r in ordered
        ]
        write_router_rows(args.csv, args.player, rows)
        print(f"  [csv] {args.csv} updated ({', '.join(reps)})")

    if args.stats_dir:
        import json as _json
        import os
        stats = {
            "player": args.player,
            "data": {**ds, "n_test_positions": int(te["tgtidx"].shape[0])},
            "allie_acc": round(base_te * 100, 2),
            "board_policy_acc": {name: round(a * 100, 2) for name, a in board_acc.items()},
            "reps": {r["name"]: {
                "fixed_delta_pp": round((r["fix_te"] - base_te) * 100, 3),
                "adaptive_delta_pp": round((r["ada_te"] - base_te) * 100, 3),
                "knn_only_acc": round(r["knn_only"] * 100, 2),
                "median_nn_distance": round(r["median_nn"], 2),
                "phase_adaptive": {p: (round(r["ph_a"][p] * 100, 2) if r["ph_a"][p] is not None else None) for p in PHASES},
                "best_params": {"k": r["k"], "T": r["T"], "lam_max": r["lam_max"], "gamma": r["gamma"]},
            } for r in ordered},
        }
        os.makedirs(args.stats_dir, exist_ok=True)
        out = os.path.join(args.stats_dir, f"{args.player}_stats.json")
        with open(out, "w", encoding="utf-8") as f:
            _json.dump(stats, f, indent=2, ensure_ascii=False)
        deltas_str = ", ".join(f"{r['name'].upper()} Δ={(r['ada_te']-base_te)*100:+.2f}" for r in ordered)
        print(f"  [stats] {out}  (rep_uniq={ds['opening_uniqueness']}, {deltas_str})")


if __name__ == "__main__":
    main()
