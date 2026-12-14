"""JSONL event/stats logger used during fine-tuning.

Each line is one event:
    {"event": "...", "ts": <float>, "elapsed_s": <float>, ...fields...}

Event types (emitted by ``src.finetune``):
    run_start               run begins (hparams, env, trainable param count)
    baseline_eval_fp_test   pre-training full eval of the base model on the test split
    eval                    every eval_interval (top1, top3, mean_true_prob, best_so_far)
    best_update             val_acc hit a new best
    iter                    every log_interval (loss, lr, grad_norm, time, gpu_mem)
    resumed_from            training resumed from a snapshot
    interrupted             stopped via Ctrl+C (resume point written)
    final_test_eval         post-training eval on the test split
    completed               training finished normally (best, total_time)

On resume the file is opened in append mode; run boundaries are marked by run_start.
"""

import json
import socket
import time
from pathlib import Path
from typing import Any


class StatsLogger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a", encoding="utf-8", buffering=1)
        self.start_time = time.time()

    def log(self, event: str, **fields: Any) -> None:
        record = {
            "event": event,
            "ts": time.time(),
            "elapsed_s": round(time.time() - self.start_time, 3),
            **fields,
        }
        self.f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def reset_elapsed(self) -> None:
        self.start_time = time.time()

    def close(self) -> None:
        if not self.f.closed:
            self.f.close()

    def __enter__(self) -> "StatsLogger":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _git_revision() -> tuple:
    """(HEAD sha, dirty) of the current checkout, or (None, None) outside a repo."""
    import subprocess

    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        )
        if rev.returncode != 0:
            return None, None
        status = subprocess.run(
            # Treat CRLF worktree files as unchanged so the dirty flag reflects
            # content changes rather than line-ending normalization.
            ["git", "-c", "core.autocrlf=true", "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        )
        return rev.stdout.strip(), bool(status.stdout.strip())
    except Exception:
        return None, None


def sha256_file(path) -> str | None:
    """Hex SHA-256 of a file (chunked), or None if it cannot be read.

    Pins the provenance of a run: which data and which base checkpoint produced a
    given number.
    """
    import hashlib

    if not path:
        return None
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except Exception:
        return None


def env_snapshot() -> dict[str, Any]:
    """Environment info for the run_start event (versions + git revision)."""
    import sys

    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "python": sys.version.split()[0],
    }
    sha, dirty = _git_revision()
    if sha:
        info["git_sha"] = sha
        info["git_dirty"] = dirty
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["device_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
    except Exception:
        pass
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except Exception:
        pass
    try:
        import peft

        info["peft"] = peft.__version__
    except Exception:
        pass
    return info
