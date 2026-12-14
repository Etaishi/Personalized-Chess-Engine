"""IRL board encoder: extraction, RewardNet and its position representation.

The retrieval stage (``src.knn_router``) uses this module:

* ``extract`` turns games into (history planes, legal moves, ALLIE logp, target) items,
* ``train_irl`` learns ``R(s,a)`` so that the player's move gets the highest score
  (MaxEnt-IRL; no outcome reward),
* ``BoardCNN.features`` / ``board_feats`` return the penultimate position representation
  used as the kNN key.

There is no standalone analysis command; the encoder is trained inside the retrieval run.
"""

from collections import deque

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from modeling.data import json_to_game
from modeling.utils import to_device

from .core import DEVICE, _phase_of

MAXLEG = 80
K_HIST = 3                       # history length in positions (including the current one)
PIECE_PLANES = 12
N_PLANES = K_HIST * PIECE_PLANES + 1   # +1 side-to-move


def piece_planes(board):
    pl = np.zeros((PIECE_PLANES, 8, 8), np.uint8)
    for sq, piece in board.piece_map().items():
        r = chess.square_rank(sq); f = chess.square_file(sq)
        idx = (piece.piece_type - 1) + (0 if piece.color == chess.WHITE else 6)
        pl[idx, r, f] = 1
    return pl


def stack_history(hist_deque, side_to_move_white):
    """hist_deque: newest last, each [12,8,8]. -> [N_PLANES,8,8]."""
    out = np.zeros((N_PLANES, 8, 8), np.uint8)
    items = list(hist_deque)[-K_HIST:]
    # newest planes first
    for j, p in enumerate(reversed(items)):
        out[j * PIECE_PLANES:(j + 1) * PIECE_PLANES] = p
    if side_to_move_white:
        out[-1, :, :] = 1
    return out


# ===========================================================================
# Extraction: history planes + ALLIE logp + trajectory (next-state) links
# ===========================================================================
@torch.no_grad()
def extract(model, tokenizer, records, ctx, n, cache, chunk_size=8):
    model.eval()
    items = []                  # global list
    records = records[:n]
    cache_slice = cache[:n]
    for cs in range(0, len(records), chunk_size):
        chunk = records[cs:cs + chunk_size]
        chunk_cache = cache_slice[cs:cs + chunk_size]
        games, vcache, vrec = [], [], []
        for i, rec in enumerate(chunk):
            try:
                games.append(json_to_game(rec)); vcache.append(chunk_cache[i]); vrec.append(rec)
            except Exception:
                continue
        if not games:
            continue
        try:
            batch = to_device(tokenizer.pad_and_collate(games), DEVICE)
            with ctx:
                out = model(**batch)
        except Exception:
            continue
        logits_all = out["logits"].float().cpu()
        for b in range(len(vcache)):
            entry = vcache[b]
            seq_len = logits_all[b].shape[0]
            moves = vrec[b]["moves-uci"].split()
            board = chess.Board()
            hist = deque(maxlen=K_HIST)
            ply = 0
            prev_idx = None         # global index of the previous player-item in the same game
            for it in entry["items"]:
                pos = it["pos"]
                if pos >= seq_len:
                    continue
                hm = pos - 2
                while ply < hm and ply < len(moves):
                    hist.append(piece_planes(board))
                    try:
                        board.push_uci(moves[ply])
                    except Exception:
                        break
                    ply += 1
                # also add the current position to history
                cur_hist = deque(hist, maxlen=K_HIST)
                cur_hist.append(piece_planes(board))
                nleg = it["n_legal"]
                if nleg > MAXLEG:
                    continue
                legal = it["legal_token_ids"]
                logp = F.log_softmax(logits_all[b][pos][legal], dim=0).numpy().astype(np.float32)
                gidx = len(items)
                items.append({
                    "planes": stack_history(cur_hist, board.turn == chess.WHITE),
                    "legal": np.array(legal.tolist(), np.int64),
                    "allie_logp": logp,
                    "tgt_idx": it["target_idx"],
                    "tgt_tok": int(legal[it["target_idx"]]),
                    "phase": _phase_of(hm),
                    "next": None,          # trajectory: the next player-item
                })
                if prev_idx is not None:
                    items[prev_idx]["next"] = gidx
                prev_idx = gidx
    return items


def pack(items, device):
    N = len(items)
    PLANES = np.zeros((N, N_PLANES, 8, 8), np.uint8)
    LEG = np.zeros((N, MAXLEG), np.int64)
    LMASK = np.zeros((N, MAXLEG), bool)
    ALOGP = np.full((N, MAXLEG), -30.0, np.float32)
    TGTIDX = np.zeros(N, np.int64)       # index within the legal moves
    TGTTOK = np.zeros(N, np.int64)       # vocab token id
    NEXT = np.full(N, -1, np.int64)
    PH = []
    for i, it in enumerate(items):
        PLANES[i] = it["planes"]
        c = len(it["legal"])
        LEG[i, :c] = it["legal"]; LMASK[i, :c] = True; ALOGP[i, :c] = it["allie_logp"]
        TGTIDX[i] = it["tgt_idx"]; TGTTOK[i] = it["tgt_tok"]
        if it["next"] is not None:
            NEXT[i] = it["next"]
        PH.append(it["phase"])
    t = lambda a: torch.tensor(a, device=device)
    return dict(planes=t(PLANES), leg=t(LEG), lmask=t(LMASK), alogp=t(ALOGP),
                tgtidx=t(TGTIDX), tgttok=t(TGTTOK), nxt=t(NEXT), phase=PH)


# ===========================================================================
# CNN body (the IRL RewardNet / board policy)
# ===========================================================================
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1); self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1); self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(x + h)


class BoardCNN(nn.Module):
    """AlphaZero/MAIA-style ResNet board encoder."""
    def __init__(self, vocab, ch=128, blocks=6):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(N_PLANES, ch, 3, padding=1),
                                  nn.BatchNorm2d(ch), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(ch) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Conv2d(ch, 32, 1), nn.BatchNorm2d(32), nn.ReLU(),
                                  nn.Flatten(), nn.Linear(32 * 8 * 8, vocab))

    def forward(self, planes):
        return self.head(self.body(self.stem(planes.float())))

    def features(self, planes):
        """Penultimate position representation (before the head's Linear) -> [N, 32*8*8]."""
        h = self.body(self.stem(planes.float()))
        h = F.relu(self.head[1](self.head[0](h)))   # conv1x1 -> bn -> relu
        return self.head[3](h)                       # flatten


def gather_legal(vocab_vals, leg, lmask):
    g = torch.gather(vocab_vals, 1, leg.clamp(min=0))
    return g.masked_fill(~lmask, -1e9)


# ===========================================================================
# STAGE-1: IRL reward net R(s,a). Player move positive, other legal moves
# negative. AIRL-style: R = logit(D), with no outcome reward.
# ===========================================================================
def train_irl(tr, va, vocab, device, epochs=25, lr=1e-3, bs=512, init_sd=None):
    """MaxEnt-IRL form: R(s,a) such that the player policy is pi(a|s) ∝ exp(R(s,a)).
    In practice: train R(s,·) over the legal moves with CE so that the player's move gets
    the highest score (log-expert-policy reward, no outcome reward).
    init_sd: pretrained board-ResNet (transfer learning). Early stopping: val top1."""
    R = BoardCNN(vocab).to(device)
    if init_sd is not None:
        R.load_state_dict(init_sd, strict=False)
    opt = torch.optim.Adam(R.parameters(), lr=lr)
    N = tr["tgtidx"].shape[0]
    leg, lmask, tgtidx = tr["leg"], tr["lmask"], tr["tgtidx"]

    def r_top1(pack_):
        R.eval()
        with torch.no_grad():
            c = t = 0
            for s in range(0, pack_["tgtidx"].shape[0], 4096):
                sl = slice(s, s + 4096)
                g = gather_legal(R(pack_["planes"][sl]), pack_["leg"][sl], pack_["lmask"][sl])
                c += (g.argmax(1) == pack_["tgtidx"][sl]).sum().item(); t += g.shape[0]
        return c / t

    best = -1; best_state = None
    for ep in range(epochs):
        R.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            b = perm[s:s + bs]
            g = gather_legal(R(tr["planes"][b]), leg[b], lmask[b])   # [B, MAXLEG] reward-logit
            loss = F.cross_entropy(g, tgtidx[b])                    # player move gets the highest score
            opt.zero_grad(); loss.backward(); opt.step()
        v = r_top1(va)
        if v > best:
            best = v; best_state = {k: x.detach().clone() for k, x in R.state_dict().items()}
    R.load_state_dict(best_state); R.eval()
    print(f"  IRL reward (R-only) val top1 = {best*100:.2f}%")
    return R


# ===========================================================================
# Position representation used as the kNN key
# ===========================================================================
@torch.no_grad()
def board_feats(board_net, pack_, batch=4096):
    N = pack_["tgtidx"].shape[0]
    feats = []
    for s in range(0, N, batch):
        feats.append(board_net.features(pack_["planes"][s:s + batch]))
    return torch.cat(feats)
