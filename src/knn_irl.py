"""kNN-LM keyed by the IRL board representation (not ALLIE's phi).

The key is the board-CNN representation of the IRL-trained board encoder:
spatial, as opposed to ALLIE's sequential representation. Keeping the retrieval
key separate from the softmax head's input lets the kNN component contribute
information the language model does not already encode.

Pipeline:
  CASE STORE: training positions (IRL board representation, played move).
  RETRIEVAL: test IRL representation -> k-NN (L2). P_kNN(w) ∝ Σ exp(-d/T)·1[v=w].
  ENSEMBLE: P = λ*P_kNN + (1-λ)*P_ALLIE. k, T, λ chosen on val. λ=0 -> ALLIE floor.

Usage: python -m src.knn_irl --player PLAYER --board_init models/board_pretrain/board_resnet.pt
"""

import argparse
import time

import torch
import torch.nn.functional as F



from omegaconf import OmegaConf
from modeling.data import UCITokenizer
from . import paths
from .core import PHASES, load_records
from .core import precompute_eval_cache, DEVICE, seed_all
from .core import BOARD_OPTIONAL_HINT, load_ft_model, resolve_board_init
from .irl_board import extract, pack, BoardCNN, board_feats, train_irl


def knn_search(query, keys, k, chunk=256):
    Q = query; K = keys
    k_norm = (K * K).sum(1)
    dist_o, idx_o = [], []
    for s in range(0, Q.shape[0], chunk):
        q = Q[s:s + chunk]
        d = (q * q).sum(1, keepdim=True) + k_norm.unsqueeze(0) - 2 * (q @ K.T)
        dk = d.topk(k, largest=False)
        dist_o.append(dk.values); idx_o.append(dk.indices)
    return torch.cat(dist_o), torch.cat(idx_o)


def evaluate(pk, idx, dist, ds_vals, T, lam, chunk=4096):
    """P = λ*P_kNN + (1-λ)*P_ALLIE; over legal moves, phase-broken down (vectorized+chunk)."""
    LEG, LM, ALOGP, TGT, PH = pk["leg"], pk["lmask"], pk["alogp"], pk["tgtidx"], pk["phase_id"]
    P_allie = F.softmax(ALOGP.masked_fill(~LM, -1e9), dim=1)
    nb = ds_vals[idx]                                        # [Q, k] token ids
    hits = []
    for s in range(0, LEG.shape[0], chunk):
        sl = slice(s, s + chunk)
        w = F.softmax(-dist[sl] / T, dim=1)
        match = (nb[sl].unsqueeze(-1) == LEG[sl].unsqueeze(1)) & LM[sl].unsqueeze(1)
        P_kNN = (w.unsqueeze(-1) * match.float()).sum(1)
        P = lam * P_kNN + (1 - lam) * P_allie[sl]
        P = P.masked_fill(~LM[sl], -1.0)
        hits.append(P.argmax(1) == TGT[sl])
    hit = torch.cat(hits)
    acc = hit.float().mean().item()
    pa = {p: (hit[PH == i].float().mean().item() if (PH == i).any() else None)
          for i, p in enumerate(PHASES)}
    return acc, pa


def add_phase_id(pk):
    pid = {p: i for i, p in enumerate(PHASES)}
    pk["phase_id"] = torch.tensor([pid[p] for p in pk["phase"]], device=DEVICE)
    return pk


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
    ap.add_argument("--irl_epochs", type=int, default=15, help="if >0, personalize the board with IRL")
    ap.add_argument("--store_games", type=int, default=16000, help="datastore (all train ~16K)")
    ap.add_argument("--val_games", type=int, default=600)
    ap.add_argument("--test_games", type=int, default=2500)
    args = ap.parse_args()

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
        it = extract(model_allie, tokenizer, rec, ctx, n, cache)
        print(f"  {lab}: {len(it)} positions ({time.time()-t:.1f}s)")
        return pack(it, DEVICE)

    print("Extracting features (board planes + ALLIE logp)...")
    tr = add_phase_id(feats(tr_rec, args.store_games, "datastore"))
    va = add_phase_id(feats(va_rec, args.val_games, "val"))
    te = add_phase_id(feats(te_rec, args.test_games, "test"))
    del model_allie
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Board encoder. Optional: board_init is a pretrained starting point; if irl_epochs>0,
    # IRL personalizes it (from scratch when there is no board_init).
    board_init = resolve_board_init(args.board_init)
    init_sd = None
    if board_init is None:
        print(BOARD_OPTIONAL_HINT)
    else:
        ck = torch.load(board_init, map_location="cpu")
        init_sd = {k: v.to(DEVICE) for k, v in ck["state_dict"].items()}
        print(f"Board encoder: board_init ({board_init})")
    if args.irl_epochs > 0:
        print(f"Personalizing the board with IRL ({args.irl_epochs} epochs)...")
        R = train_irl(tr, va, vocab, DEVICE, epochs=args.irl_epochs, init_sd=init_sd)
    else:
        R = BoardCNN(vocab).to(DEVICE)
        if init_sd:
            R.load_state_dict(init_sd, strict=False)
        R.eval()

    print("Extracting datastore + query board representations (the kNN keys)...")
    ds_keys = board_feats(R, tr); ds_vals = tr["tgttok"]
    va_keys = board_feats(R, va); te_keys = board_feats(R, te)

    base_va = (va["alogp"].masked_fill(~va["lmask"], -1e9).argmax(1) == va["tgtidx"]).float().mean().item()
    base_te = (te["alogp"].masked_fill(~te["lmask"], -1e9).argmax(1) == te["tgtidx"]).float().mean().item()

    print("kNN-LM grid (val: k, T, λ)...")
    best = (base_va, (8, 10.0, 0.0))
    for k in (8, 16, 32, 64, 128):
        dist, idx = knn_search(va_keys, ds_keys, k)
        for T in (1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 1000.0):
            for lam in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
                acc, _ = evaluate(va, idx, dist, ds_vals, T, lam)
                if acc > best[0]:
                    best = (acc, (k, T, lam))
    k, T, lam = best[1]
    print(f"  best val: {best[0]*100:.2f}%  (k={k}, T={T}, λ={lam})")

    dist, idx = knn_search(te_keys, ds_keys, k)
    ens_te, ph = evaluate(te, idx, dist, ds_vals, T, lam)

    print("\n" + "=" * 62)
    print(f"kNN-LM (key = board representation) - {args.player}")
    print("=" * 62)
    print(f"  ALLIE-only       test top1 = {base_te*100:6.2f}%")
    print(f"  kNN(board)+ALLIE test top1 = {ens_te*100:6.2f}%  (delta {(ens_te-base_te)*100:+.2f}pp, k={k},T={T},λ={lam})")
    print(f"  VAL: allie={base_va*100:.2f}%  best={best[0]*100:.2f}%")
    for p in PHASES:
        if ph[p] is not None:
            print(f"    {p:<12} {ph[p]*100:6.2f}%")
    print("  -> λ>0 means the board representation adds signal on top of ALLIE.")


if __name__ == "__main__":
    main()
