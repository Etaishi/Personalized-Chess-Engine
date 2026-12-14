"""Population board pretraining: the producer of the IRL board encoder.

OPTIONAL stage: nothing else depends on it existing. Without a pretrained board the
IRL encoder starts from a random initialization and IRL personalizes it from scratch;
pretraining it on a pool of players gives per-player IRL a broader starting point. Run it
when ``data/`` holds more than one player, the runners pick the result up automatically
(``--board_init auto``).

Transfer-learning step: pretrain the board ResNet on the pooled games of many players
(a population board -> move model). ALLIE is **not** required: this is pure supervised
board -> player-move learning.

Output: ``models/board_pretrain/board_resnet.pt``, a checkpoint
``{"state_dict", "val_top1", "n_planes", "k_hist"}`` loaded by
``src.irl_board`` / ``src.knn_*`` via ``--board_init``, from which
IRL adapts by transfer learning.

The architecture is identical to ``src.irl_board.BoardCNN`` (``N_PLANES``,
``K_HIST``, ResNet), which is why those symbols are imported from there: the weights
must load one-to-one.

Where train and val come from: only ``<player>_train.jsonl`` is read. Each selected
player contributes ``recs[:--games_per]`` to the training set and the next
``--val_games_per`` games to the validation slice, so the encoder is selected on
held-out *games of the same players*. ``_val.jsonl`` / ``_test.jsonl`` are never opened.
The ``val_top1`` printed here is a model-selection signal, not a generalisation
estimate, and it is not comparable with ``src.evaluate``'s test top-1.

Usage (from the repository root):

    python -m src.pretrain_board --games_per 2000 --epochs 8   # all players
"""

import argparse
import random
import time
from collections import deque
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from modeling.data import UCITokenizer

from . import paths
from .core import DEVICE, load_records, precompute_eval_cache, seed_all
from .irl_board import (
    BoardCNN,
    K_HIST,
    MAXLEG,
    N_PLANES,
    gather_legal,
    piece_planes,
    stack_history,
)


def extract_board_targets(records, tokenizer, n):
    """ALLIE-free targets: per player move, history planes + legal ids + target index."""
    cache = precompute_eval_cache(records[:n], tokenizer)
    items = []
    for ri, entry in enumerate(cache):
        rec = records[ri]
        moves = rec["moves-uci"].split()
        board = chess.Board()
        hist = deque(maxlen=K_HIST)
        ply = 0
        for it in entry["items"]:
            hm = it["pos"] - 2
            while ply < hm and ply < len(moves):
                hist.append(piece_planes(board))
                try:
                    board.push_uci(moves[ply])
                except Exception:
                    break
                ply += 1
            if it["n_legal"] > MAXLEG:
                continue
            cur = deque(hist, maxlen=K_HIST)
            cur.append(piece_planes(board))
            items.append({
                "planes": stack_history(cur, board.turn == chess.WHITE),
                "legal": np.array(it["legal_token_ids"].tolist(), np.int64),
                "tgt_idx": it["target_idx"],
            })
    return items


def pack(items, device):
    n = len(items)
    planes = np.zeros((n, N_PLANES, 8, 8), np.uint8)
    leg = np.zeros((n, MAXLEG), np.int64)
    lmask = np.zeros((n, MAXLEG), bool)
    tgt = np.zeros(n, np.int64)
    for i, it in enumerate(items):
        planes[i] = it["planes"]
        c = len(it["legal"])
        leg[i, :c] = it["legal"]
        lmask[i, :c] = True
        tgt[i] = it["tgt_idx"]

    def to(a):
        return torch.tensor(a, device=device)

    return dict(planes=to(planes), leg=to(leg), lmask=to(lmask), tgt=to(tgt))


def main():
    ap = argparse.ArgumentParser(
        description="OPTIONAL: population-pretrain the board ResNet used by the IRL "
                    "layer (the stages that use it also run without it)."
    )
    ap.add_argument("--data_dir", default=paths.DATA_DIR,
                    help="directory holding <player>_train.jsonl splits")
    ap.add_argument("--n_players", type=int, default=0,
                    help="pool size; 0 (default) = every player with a <player>_train.jsonl split")
    ap.add_argument(
        "--player_selection", choices=("random", "first"), default="random",
        help="which players to pool. 'random' draws a seeded sample over all players "
             "(no name bias); 'first' takes the alphabetically first N.",
    )
    ap.add_argument("--player_seed", type=int, default=42,
                    help="seed for --player_selection=random (separate from the training seed)")
    ap.add_argument("--games_per", type=int, default=2000, help="games per player")
    ap.add_argument("--val_games_per", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--base_config", default=paths.BASE_CONFIG)
    ap.add_argument("--out", default=paths.BOARD_CHECKPOINT)
    args = ap.parse_args()

    seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    config = OmegaConf.load(args.base_config)
    tokenizer = UCITokenizer(**config.data_config.tokenizer_config)
    vocab = len(tokenizer)

    # Population pool: every player that has a _train.jsonl split.
    all_players = sorted(
        p.name[: -len("_train.jsonl")]
        for p in Path(args.data_dir).glob("*_train.jsonl")
    )
    if not all_players:
        raise SystemExit(f"No <player>_train.jsonl splits found in {args.data_dir}.")
    if args.n_players <= 0 or len(all_players) <= args.n_players:
        players, how = all_players, "all"
    elif args.player_selection == "first":
        # The alphabetically first N.
        players, how = all_players[: args.n_players], "alphabetically first"
    else:
        rng = random.Random(args.player_seed)
        players = sorted(rng.sample(all_players, args.n_players))
        how = f"seeded sample, seed={args.player_seed}"
    print(f"Pool: {len(players)}/{len(all_players)} players ({how}), "
          f"{args.games_per} games/player")

    tr_items, va_items = [], []
    t0 = time.time()
    for i, pl in enumerate(players):
        recs = load_records(paths.data_split(pl, "train", args.data_dir))
        tr_items += extract_board_targets(recs, tokenizer, args.games_per)
        va_items += extract_board_targets(recs[args.games_per:], tokenizer, args.val_games_per)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(players)} players done, "
                  f"train_pos={len(tr_items)} ({time.time() - t0:.0f}s)")
    print(f"Total: train={len(tr_items)} val={len(va_items)} positions "
          f"({time.time() - t0:.0f}s)")

    tr = pack(tr_items, DEVICE)
    va = pack(va_items, DEVICE)
    del tr_items, va_items

    # Fail here, with the cause named, rather than inside the training loop.
    if tr["tgt"].shape[0] == 0:
        raise SystemExit(
            "No training positions were extracted. The selected players' train games are "
            "too short (moves below the opening skip) or empty."
        )
    if va["tgt"].shape[0] == 0:
        raise SystemExit(
            f"Empty validation slice: recs[--games_per:] holds no extra games for any "
            f"selected player, so there is nothing to select the encoder on. Lower "
            f"--games_per (now {args.games_per}), raise --val_games_per "
            f"(now {args.val_games_per}), or pool more players."
        )

    model = BoardCNN(vocab).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n = tr["tgt"].shape[0]

    def val_top1():
        model.eval()
        with torch.no_grad():
            correct = total = 0
            for s in range(0, va["tgt"].shape[0], 4096):
                sl = slice(s, s + 4096)
                g = gather_legal(model(va["planes"][sl]), va["leg"][sl], va["lmask"][sl])
                correct += (g.argmax(1) == va["tgt"][sl]).sum().item()
                total += g.shape[0]
        return correct / total

    best = -1.0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for s in range(0, n, args.bs):
            b = perm[s: s + args.bs]
            g = gather_legal(model(tr["planes"][b]), tr["leg"][b], tr["lmask"][b])
            loss = F.cross_entropy(g, tr["tgt"][b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = val_top1()
        print(f"  epoch {ep + 1}/{args.epochs}: val top1 = {v * 100:.2f}%")
        if v > best:
            best = v
            torch.save(
                {"state_dict": model.state_dict(), "val_top1": v,
                 "n_planes": N_PLANES, "k_hist": K_HIST},
                args.out,
            )
    print(f"\nBest val top1 = {best * 100:.2f}%  -> {args.out}")
    print("Optional input: the runners pick it up through `--board_init auto` as soon as "
          "this file exists.")


if __name__ == "__main__":
    main()
