"""Single source of truth for the pipeline's artifact paths.

Every stage reads its inputs and writes its outputs through these names, so each path
is spelled out exactly once. They are relative to the repository root, the working
directory every entry point (``python -m src.<module>``) is run from.

Individual paths can still be redirected with the matching CLI flag (``--data_dir``,
``--models_root``, ``--base_checkpoint``, ``--board_init``, ``--out``, ``--stats_dir``).
"""

from pathlib import Path

# --- canonical locations (relative to the repository root) -------------------------
DATA_DIR = "data"
MODELS_ROOT = "models/lora"
BASE_CONFIG = "src/allie/pretrain_config/medium.yaml"
BASE_CHECKPOINT = "models/medium/best.pt"
BOARD_CHECKPOINT = "models/board_pretrain/board_resnet.pt"
RETRIEVAL_RESULTS_DIR = "results/retrieval_irl"


# --- derived paths -----------------------------------------------------------------
def data_split(player: str, split: str, data_dir: str = DATA_DIR) -> Path:
    """``<data_dir>/<player>_<split>.jsonl``; ``split`` is ``train`` / ``val`` / ``test``.

    The splits themselves are produced by ``preprocessing/split_player.py``, never by
    ad-hoc slicing at a call site.
    """
    return Path(data_dir) / f"{player}_{split}.jsonl"


def lora_dir(player: str, models_root: str = MODELS_ROOT) -> Path:
    """``<models_root>/<player>``: one directory per fine-tuned player."""
    return Path(models_root) / player


def lora_ckpt(player: str, which: str = "best", models_root: str = MODELS_ROOT) -> Path:
    """``<models_root>/<player>/<player>_lora_<which>.pt`` (``best`` / ``last`` / ``resume``)."""
    return lora_dir(player, models_root) / f"{player}_lora_{which}.pt"


def retrieval_csv(name: str = "knn_irl", results_dir: str = RETRIEVAL_RESULTS_DIR) -> Path:
    """``<results_dir>/<name>.csv``: the paired-stats table.

    Produced by the retrieval stage and consumed by ``src.paired_stats``.
    """
    return Path(results_dir) / f"{name}.csv"


def lora_log(player: str, models_root: str = MODELS_ROOT) -> Path:
    """``<models_root>/<player>/<player>_lora.log``: the run's human-readable log."""
    return lora_dir(player, models_root) / f"{player}_lora.log"


def lora_stats(player: str, models_root: str = MODELS_ROOT) -> Path:
    """``<models_root>/<player>/<player>_lora_stats.jsonl``: the run's event log."""
    return lora_dir(player, models_root) / f"{player}_lora_stats.jsonl"
