"""Shared model and evaluation utilities.

Every stage imports its metrics from here, so accuracy and loss are computed
identically across the pipeline.

Also owns the device selection (CUDA if available, else CPU).
"""

import json
import logging
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from modeling.data import json_to_game, json_to_partial_game
from modeling.model import (
    CausalLMWithControlToken,
    CausalLMWithRegressionHead,
    initialize_model,
)
from modeling.utils import to_device

from . import paths

logger = logging.getLogger(__name__)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- metric constants shared by training, evaluation and reporting ------------------
PHASES = ("opening", "middlegame", "endgame")

# Half-moves below this are ignored by both training and eval: the first few moves
# are shared book knowledge, not the player's style.
SKIP_PLY = 10

# Phase boundaries in halfmove (ply) terms. With SKIP_PLY=10, "opening" spans
# 10 <= hm < 20; earlier moves are already excluded from eval entirely.
PHASE_OPENING_END = 20     # halfmove < 20 -> opening
PHASE_MIDDLEGAME_END = 60  # 20 <= halfmove < 60 -> middlegame; >= 60 -> endgame

# Required fields in every per-player JSONL split.
REQUIRED_FIELDS = (
    "time-control",
    "white-elo",
    "black-elo",
    "result",
    "termination",
    "moves-uci",
    "moves-seconds",
    "player-color",
)


def seed_all(seed: int = 42) -> int:
    """Set the seed for every random source used by the pipeline.

    Seeds Python, NumPy, torch and CUDA, and enables deterministic cuDNN.
    Deterministic cuDNN is slower than autotuned kernels but keeps runs
    reproducible.
    """
    import os
    import random

    import numpy as np

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return seed


def resolve_board_init(spec):
    """Resolve ``--board_init`` to a checkpoint path or ``None``.

    * ``None`` (flag absent) -- no pretrained encoder,
    * ``"auto"``             -- ``paths.BOARD_CHECKPOINT`` if it exists, else none,
    * ``"off"`` / ``"none"`` -- no pretrained encoder,
    * a path                 -- that checkpoint; it must exist.
    """
    if spec is None:
        return None
    text = str(spec).strip()
    if text.lower() in ("", "none", "off"):
        return None
    if text.lower() == "auto":
        default = Path(paths.BOARD_CHECKPOINT)
        return default if default.is_file() else None
    path = Path(text)
    if not path.is_file():
        raise SystemExit(
            f"--board_init {text}: no such file. Omit the flag (or pass 'off') to train the "
            f"board encoder from scratch, or produce it with "
            f"`python -m src.pretrain_board`."
        )
    return path


# Printed by every stage that can use a board encoder, so the chosen initialization
# is visible in the log.
BOARD_OPTIONAL_HINT = (
    "Board encoder: none -> random init, personalized from scratch "
    "(optional: python -m src.pretrain_board -> then --board_init auto)"
)


def add_file_handler(log_path: Path, mode: str = "a"):
    fh = logging.FileHandler(log_path, mode=mode, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
    logging.getLogger().addHandler(fh)


def get_lr(iter_num, warmup_iters, max_iters, lr, min_lr):
    if iter_num < warmup_iters:
        return lr * iter_num / warmup_iters
    if iter_num > max_iters:
        return min_lr
    if max_iters <= warmup_iters:
        # No decay phase fits inside the run (the ramp is the whole schedule).
        # Without this the cosine branch divides by max_iters - warmup_iters == 0
        # at the final iteration.
        return lr
    decay_ratio = (iter_num - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)


def load_records(path, require_color: bool = True) -> list[dict]:
    """Read a per-player JSONL split and validate the record contract.

    A missing or mistyped field raises ``ValueError`` naming the file, line and
    field. Soft anomalies (a ``moves-seconds`` list whose length disagrees with
    ``moves-uci``, or a non-zero clock value where the contract says zeroed) are
    logged as warnings and do not stop the run.
    """
    path = Path(path)
    records: list[dict] = []
    length_mismatch = 0
    nonzero_clock = 0
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: not valid JSON ({e})") from e
            if not isinstance(rec, dict):
                raise ValueError(
                    f"{path}:{lineno}: expected a JSON object, got {type(rec).__name__}"
                )
            missing = [k for k in REQUIRED_FIELDS if k not in rec]
            if missing:
                raise ValueError(
                    f"{path}:{lineno}: missing required field(s): {', '.join(missing)}"
                )
            moves = rec["moves-uci"]
            if not isinstance(moves, str) or not moves.split():
                raise ValueError(
                    f"{path}:{lineno}: 'moves-uci' must be a non-empty string"
                )
            if require_color and rec["player-color"] not in ("white", "black"):
                raise ValueError(
                    f"{path}:{lineno}: 'player-color' must be 'white' or 'black', "
                    f"got {rec['player-color']!r}"
                )
            seconds = rec["moves-seconds"]
            if not isinstance(seconds, list):
                raise ValueError(f"{path}:{lineno}: 'moves-seconds' must be a list")
            if len(seconds) != len(moves.split()):
                length_mismatch += 1
            if any(seconds):
                nonzero_clock += 1
            records.append(rec)

    if not records:
        raise ValueError(f"{path}: no records found")
    if length_mismatch:
        logger.warning(
            f"{path}: {length_mismatch}/{len(records)} record(s) have "
            "len(moves-seconds) != len(moves-uci)"
        )
    if nonzero_clock:
        logger.warning(
            f"{path}: {nonzero_clock}/{len(records)} record(s) carry a non-zero "
            "'moves-seconds'; the clock channel is documented as zeroed "
            "(see the preprocessing section of README.md)"
        )
    return records


def get_player_halfmoves(record, skip_ply=SKIP_PLY):
    """Halfmove indices at which the player (not the opponent) was to move.

    ``records`` must come from ``load_records``, which guarantees ``player-color``
    and ``moves-uci``.
    """
    color = record["player-color"]
    moves = record["moves-uci"].split()
    n = len(moves)

    if color == "white":
        return [i for i in range(skip_ply, n - 1) if i % 2 == 0]
    return [i for i in range(skip_ply, n - 1) if i % 2 == 1]


def apply_player_mask(labels: torch.Tensor, records: list, skip_ply: int = SKIP_PLY):
    """Set non-player-move labels to -100 (in place).

    Locks the training loss to the same position set as evaluation: both are
    measured only on the player's own moves. No extra compute; only label-tensor
    masking.

    Token layout: move i occupies token position 3 + i; with the HF causal-LM internal
    shift, labels[k] represents the token predicted at position k.

    Masking:
      - Positions 0..2 (white_elo, black_elo, time_control): left untouched
        (elos are already -100; time_control is a small structural signal).
      - Position 3+h (move h):
          * h < skip_ply      -> -100 (opening; eval excludes it too)
          * h >= n_moves      -> -100 (EOS/RESIGNED/pad)
          * parity does not match the player's color -> -100 (opponent move)
          * otherwise: original label

    ``records`` must come from ``load_records`` (``player-color`` guaranteed present).

    Returns: (kept, total) - non-pad label counts, for stats logging.
    """
    L = labels.shape[1]
    positions = torch.arange(L, device=labels.device)
    halfmoves = positions - 3
    is_prefix = positions < 3

    kept = 0
    total = 0
    for b, record in enumerate(records):
        color = record["player-color"]
        n_moves = len(record["moves-uci"].split())
        parity_ok = (halfmoves % 2 == 0) if color == "white" else (halfmoves % 2 == 1)
        in_opening = halfmoves < skip_ply
        in_range = halfmoves < n_moves
        keep = is_prefix | (parity_ok & ~in_opening & in_range)
        row = labels[b]
        row_nonpad = (row != -100)
        total += int(row_nonpad.sum().item())
        labels[b] = torch.where(keep, row, torch.full_like(row, -100))
        kept += int(((labels[b] != -100) & row_nonpad).sum().item())
    return kept, total


def precompute_eval_cache(records, tokenizer, skip_ply=SKIP_PLY):
    """Per-record precompute for eval (single board walk, O(N) per game).

    Returns a list of dicts, one per record:
        {
          "color": str,                 # "white" | "black" (validated by load_records)
          "items": list of {
              "pos": int,              # logit position (2 + halfmove)
              "target_token_id": int,  # vocab id of the target move
              "legal_token_ids": torch.LongTensor,  # vocab ids of legal moves
              "target_idx": int,       # index of the target within legal_moves
              "n_legal": int,
          }
        }

    The cache is model-independent; build it once at the start of a run.
    """
    import chess

    cache = []
    for record in records:
        entry = {"color": record["player-color"], "items": []}
        try:
            moves = record["moves-uci"].split()
            player_halfmoves = set(get_player_halfmoves(record, skip_ply))
            if not player_halfmoves:
                cache.append(entry)
                continue

            board = chess.Board()
            max_hm = min(max(player_halfmoves) + 1, len(moves))
            for hm in range(max_hm):
                if hm in player_halfmoves and hm < len(moves) - 1:
                    target = moves[hm]
                    legal_uci = [m.uci() for m in board.legal_moves]
                    if target in legal_uci:
                        target_idx = legal_uci.index(target)
                        legal_token_ids = torch.tensor(
                            [tokenizer.token_to_id[m] for m in legal_uci],
                            dtype=torch.int64,
                        )
                        entry["items"].append({
                            "pos": 2 + hm,
                            "target_token_id": tokenizer.token_to_id[target],
                            "legal_token_ids": legal_token_ids,
                            "target_idx": target_idx,
                            "n_legal": len(legal_uci),
                        })
                if hm < len(moves):
                    try:
                        board.push_uci(moves[hm])
                    except Exception:
                        break
        except Exception:
            pass
        cache.append(entry)
    return cache


@torch.no_grad()
def evaluate_full(model, tokenizer, val_records, ctx, n=50, chunk_size=16, skip_ply=SKIP_PLY, cache=None):
    """Combined eval: accuracy (top1/top3/mtp) + val_loss in one forward, chunk batching.

    - A single forward produces both logits and loss.
    - chunk_size games are processed per pad_and_collate call.
    Accuracy counts only player moves (eval masking).
    Loss is full-game, game-weighted average (fair even if the last chunk is smaller).

    cache: output of precompute_eval_cache(val_records[:n], tokenizer).
        - None: compute legal moves on the fly with json_to_partial_game.
        - list: use the precomputed legal moves and target ids.
        The cache length must align with val_records[:n] by index.
    """
    model.eval()
    correct = 0
    top3_correct = 0
    top5_correct = 0
    true_probs_sum = 0.0
    total = 0
    white_correct = white_total = 0
    black_correct = black_total = 0
    total_loss = 0.0
    total_lm = total_v = total_t = 0.0
    n_loss = n_lm = n_v = n_t = 0

    phase_correct = {p: 0 for p in PHASES}
    phase_top3 = {p: 0 for p in PHASES}
    phase_top5 = {p: 0 for p in PHASES}
    phase_total = {p: 0 for p in PHASES}
    phase_nll_sum = {p: 0.0 for p in PHASES}

    records = val_records[:n]
    cache_slice = cache[:n] if cache is not None else None

    for chunk_start in range(0, len(records), chunk_size):
        chunk = records[chunk_start:chunk_start + chunk_size]
        chunk_cache = (
            cache_slice[chunk_start:chunk_start + chunk_size]
            if cache_slice is not None else None
        )

        games = []
        valid_records = []
        valid_cache = [] if chunk_cache is not None else None
        for i, record in enumerate(chunk):
            try:
                games.append(json_to_game(record))
                valid_records.append(record)
                if valid_cache is not None:
                    valid_cache.append(chunk_cache[i])
            except Exception:
                continue
        if not games:
            continue

        try:
            batch = tokenizer.pad_and_collate(games)
            batch = to_device(batch, DEVICE)
            with ctx:
                outputs = model(**batch)
        except Exception:
            continue

        loss_val = outputs["loss"].item()
        if math.isfinite(loss_val):
            n_games = len(games)
            total_loss += loss_val * n_games
            n_loss += n_games
            if "lm_loss" in outputs:
                total_lm += outputs["lm_loss"].item() * n_games
                n_lm += n_games
            if "value_loss" in outputs:
                total_v += outputs["value_loss"].item() * n_games
                n_v += n_games
            if "time_loss" in outputs:
                total_t += outputs["time_loss"].item() * n_games
                n_t += n_games

        logits_all = outputs["logits"].float().cpu()  # [B, seq_len, vocab]

        for b, record in enumerate(valid_records):
            try:
                logits_game = logits_all[b]
                seq_len = logits_game.shape[0]

                if valid_cache is not None:
                    entry = valid_cache[b]
                    color = entry["color"]
                    items = entry["items"]
                    if not items:
                        continue

                    for item in items:
                        pos = item["pos"]
                        if pos >= seq_len:
                            continue
                        legal_tensor = item["legal_token_ids"]
                        target_idx = item["target_idx"]
                        n_legal = item["n_legal"]

                        logits = logits_game[pos]
                        probs = F.softmax(logits[legal_tensor], dim=0)
                        true_prob = probs[target_idx].item()
                        topk = probs.argsort(descending=True)[: min(5, n_legal)].tolist()

                        hit = topk[0] == target_idx
                        hit3 = target_idx in topk[:3]
                        hit5 = target_idx in topk

                        if hit:
                            correct += 1
                        if hit3:
                            top3_correct += 1
                        if hit5:
                            top5_correct += 1
                        true_probs_sum += true_prob
                        total += 1

                        if color == "white":
                            white_total += 1
                            if hit:
                                white_correct += 1
                        elif color == "black":
                            black_total += 1
                            if hit:
                                black_correct += 1

                        phase = _phase_of(pos - 2)
                        phase_total[phase] += 1
                        if hit:
                            phase_correct[phase] += 1
                        if hit3:
                            phase_top3[phase] += 1
                        if hit5:
                            phase_top5[phase] += 1
                        phase_nll_sum[phase] += -math.log(max(true_prob, 1e-12))
                else:
                    moves = record["moves-uci"].split()
                    color = record["player-color"]
                    player_halfmoves = get_player_halfmoves(record, skip_ply)
                    if not player_halfmoves:
                        continue

                    for halfmove in player_halfmoves:
                        if halfmove >= len(moves) - 1:
                            continue
                        pos = 2 + halfmove
                        if pos >= seq_len:
                            continue

                        target = moves[halfmove]
                        partial = json_to_partial_game(record, halfmove)
                        legal_moves = partial.legal_moves
                        if target not in legal_moves:
                            continue

                        logits = logits_game[pos]
                        legal_tensor = torch.tensor(
                            [tokenizer.token_to_id[m] for m in legal_moves],
                            dtype=torch.int64,
                        )
                        probs = F.softmax(logits[legal_tensor], dim=0)
                        target_idx = legal_moves.index(target)
                        true_prob = probs[target_idx].item()
                        topk = probs.argsort(descending=True)[: min(5, len(legal_moves))].tolist()
                        predicted = legal_moves[topk[0]]

                        hit = predicted == target
                        hit3 = target_idx in topk[:3]
                        hit5 = target_idx in topk

                        if hit:
                            correct += 1
                        if hit3:
                            top3_correct += 1
                        if hit5:
                            top5_correct += 1
                        true_probs_sum += true_prob
                        total += 1

                        if color == "white":
                            white_total += 1
                            if hit:
                                white_correct += 1
                        elif color == "black":
                            black_total += 1
                            if hit:
                                black_correct += 1

                        phase = _phase_of(halfmove)
                        phase_total[phase] += 1
                        if hit:
                            phase_correct[phase] += 1
                        if hit3:
                            phase_top3[phase] += 1
                        if hit5:
                            phase_top5[phase] += 1
                        phase_nll_sum[phase] += -math.log(max(true_prob, 1e-12))
            except Exception:
                continue

    model.train()

    if total == 0:
        acc_part = {
            "top1": 0.0, "top3": 0.0, "top5": 0.0, "mean_true_prob": 0.0,
            "n_positions": 0, "white_top1": None, "black_top1": None,
        }
    else:
        acc_part = {
            "top1": correct / total,
            "top3": top3_correct / total,
            "top5": top5_correct / total,
            "mean_true_prob": true_probs_sum / total,
            "n_positions": total,
            "white_top1": (white_correct / white_total) if white_total else None,
            "black_top1": (black_correct / black_total) if black_total else None,
        }

    loss_part = {
        "val_loss": (total_loss / n_loss) if n_loss else None,
        "val_lm_loss": (total_lm / n_lm) if n_lm else None,
        "val_value_loss": (total_v / n_v) if n_v else None,
        "val_time_loss": (total_t / n_t) if n_t else None,
        "n_games_loss": n_loss,
    }

    phase_part = {
        "phase_top1": {
            p: (phase_correct[p] / phase_total[p]) if phase_total[p] else None
            for p in PHASES
        },
        "phase_top3": {
            p: (phase_top3[p] / phase_total[p]) if phase_total[p] else None
            for p in PHASES
        },
        "phase_top5": {
            p: (phase_top5[p] / phase_total[p]) if phase_total[p] else None
            for p in PHASES
        },
        "phase_n_positions": dict(phase_total),
        "phase_lm_nll": {
            p: (phase_nll_sum[p] / phase_total[p]) if phase_total[p] else None
            for p in PHASES
        },
    }

    return {**acc_part, **loss_part, **phase_part}


def _get_inner_gpt2(model):
    """Unwrap the GPT-2 backbone from the wrappers applied by initialize_model."""
    m = model
    while isinstance(m, (CausalLMWithControlToken, CausalLMWithRegressionHead)):
        m = m.model
    return m


@torch.no_grad()
def compute_lora_norms(model):
    """Frobenius norms of the active LoRA adapters.

    Returned fields (all scalar, averaged over all LoRA modules):
      - lora_A_norm_mean : mean ||A||_F over the A matrices
      - lora_B_norm_mean : mean ||B||_F over the B matrices (starts near 0 and
        grows as LoRA learns)
      - lora_BA_norm_mean: mean effective delta-W norm, including scaling=(alpha/r)
        ||(B @ A) * scaling||_F (the actual layer change added to the backbone)
      - lora_BA_norm_max : delta norm of the most active layer
    """
    a_norms = []
    b_norms = []
    ba_norms = []
    for module in model.modules():
        lora_A = getattr(module, "lora_A", None)
        lora_B = getattr(module, "lora_B", None)
        scaling = getattr(module, "scaling", None)
        if lora_A is None or lora_B is None:
            continue
        try:
            keys = list(lora_A.keys())
        except Exception:
            continue
        for k in keys:
            A = lora_A[k].weight.detach()
            B = lora_B[k].weight.detach()
            s = 1.0
            if isinstance(scaling, dict):
                s = float(scaling.get(k, 1.0))
            elif scaling is not None:
                try:
                    s = float(scaling)
                except Exception:
                    s = 1.0
            a_norms.append(torch.linalg.norm(A).item())
            b_norms.append(torch.linalg.norm(B).item())
            ba = (B @ A) * s
            ba_norms.append(torch.linalg.norm(ba).item())
    if not a_norms:
        return {
            "lora_A_norm_mean": None,
            "lora_B_norm_mean": None,
            "lora_BA_norm_mean": None,
            "lora_BA_norm_max": None,
            "lora_n_modules": 0,
        }
    return {
        "lora_A_norm_mean": sum(a_norms) / len(a_norms),
        "lora_B_norm_mean": sum(b_norms) / len(b_norms),
        "lora_BA_norm_mean": sum(ba_norms) / len(ba_norms),
        "lora_BA_norm_max": max(ba_norms),
        "lora_n_modules": len(a_norms),
    }


def _phase_of(halfmove: int) -> str:
    """Map a halfmove index to its game phase (boundaries: ``PHASE_*_END`` above)."""
    if halfmove < PHASE_OPENING_END:
        return "opening"
    if halfmove < PHASE_MIDDLEGAME_END:
        return "middlegame"
    return "endgame"


def _try_reverse_bettertransformer(model):
    """BetterTransformer is incompatible with peft; reverse it if possible."""
    try:
        from optimum.bettertransformer import BetterTransformer

        gpt2 = _get_inner_gpt2(model)
        reversed_gpt2 = BetterTransformer.reverse(gpt2)

        m = model
        while isinstance(m, (CausalLMWithControlToken, CausalLMWithRegressionHead)):
            if not isinstance(m.model, (CausalLMWithControlToken, CausalLMWithRegressionHead)):
                m.model = reversed_gpt2
                break
            m = m.model
        return model
    except Exception as e:
        logger.warning(f"BetterTransformer.reverse failed: {e}")
        return model


def _apply_lora(model, r=16, alpha=32, dropout=0.05, target_modules=None):
    """Attach LoRA to the GPT-2 attention/MLP projection layers.

    target_modules are nn.Linear names: c_attn (Q/K/V), c_proj (attn out), and
    c_fc & c_proj inside the MLP.
    """
    from peft import LoraConfig, get_peft_model

    gpt2 = _get_inner_gpt2(model)

    if target_modules is None:
        target_modules = ["c_attn", "c_proj", "c_fc"]

    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=list(target_modules),
        task_type="CAUSAL_LM",
    )
    peft_gpt2 = get_peft_model(gpt2, config)

    m = model
    while isinstance(m, (CausalLMWithControlToken, CausalLMWithRegressionHead)):
        if not isinstance(m.model, (CausalLMWithControlToken, CausalLMWithRegressionHead)):
            m.model = peft_gpt2
            break
        m = m.model
    return model


def load_ft_model(player, tokenizer, config, base_checkpoint, models_root):
    """Load the base ALLIE + the player's LoRA best.pt and return the fine-tuned model."""
    best_path = Path(models_root) / player / f"{player}_lora_best.pt"
    if not best_path.exists():
        raise FileNotFoundError(f"best.pt not found: {best_path}")
    ckpt_best = torch.load(best_path, map_location="cpu")
    lc = ckpt_best.get("lora_config", {})

    model = initialize_model(tokenizer, **config.model_config)
    base = torch.load(base_checkpoint, map_location="cpu")
    model.load_state_dict(base["model"])
    model = _try_reverse_bettertransformer(model)
    model = _apply_lora(
        model,
        r=lc.get("r", 16),
        alpha=lc.get("alpha", 32),
        dropout=lc.get("dropout", 0.05),
        target_modules=lc.get("target_modules"),
    )
    missing, unexpected = model.load_state_dict(
        {k: v.to(DEVICE) for k, v in ckpt_best["trainable_state"].items()},
        strict=False,
    )
    model = model.to(DEVICE)
    return model, ckpt_best.get("best_val_acc")
