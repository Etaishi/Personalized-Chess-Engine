"""The single, canonical train/val/test split (80/5/15, seed 42).

This module is the **only** place the split arithmetic lives. Run it directly
after :mod:`pgn_to_jsonl` has produced ``data/<player>.jsonl``; see the
architecture invariant "one split implementation".

Contract
--------
* The shuffle is ``random.Random(seed)`` applied to the *file's own line order*.
  That order is part of the contract: do not sort or canonicalise the input, or
  existing split files stop matching.
* ``n_train = int(0.80 * n)``, ``n_val = int(0.05 * n)`` and test is the remainder.
* Lines are copied through untouched (byte-for-byte), so the split files are exactly
  comparable regardless of which caller produced them.

Usage::

    python preprocessing/split_player.py --player PLAYER --data-dir data
    python preprocessing/split_player.py --player PLAYER --data-dir data --test-only
    python preprocessing/split_player.py --player PLAYER --out-dir /tmp/x
"""

import argparse
import random
from pathlib import Path

SPLIT_SEED = 42
TRAIN_FRAC = 0.80
VAL_FRAC = 0.05


def read_lines(path):
    """Non-empty lines of a JSONL file, newline preserved."""
    with open(path, encoding="utf-8") as f:
        return [line for line in f if line.strip()]


def write_lines(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def split_lines(lines, seed=SPLIT_SEED):
    """Return ``(train, val, test)`` lists of lines. Deterministic in ``lines`` order.

    Permuting an index list (rather than the lines themselves) yields the same
    permutation ``random.shuffle`` would, while staying independent of the element
    type, so raw JSONL lines and parsed records split identically.
    """
    order = list(range(len(lines)))
    random.Random(seed).shuffle(order)
    n = len(order)
    n_train = int(TRAIN_FRAC * n)
    n_val = int(VAL_FRAC * n)
    train = [lines[i] for i in order[:n_train]]
    val = [lines[i] for i in order[n_train:n_train + n_val]]
    test = [lines[i] for i in order[n_train + n_val:]]
    return train, val, test


def split_player(player, data_dir="data", out_dir=None, test_only=False, seed=SPLIT_SEED):
    """Split ``<data_dir>/<player>.jsonl`` and write the files into ``out_dir``.

    Returns ``(n_train, n_val, n_test)``. With ``test_only=True`` only
    ``<player>_test.jsonl`` is written.
    """
    data_dir = Path(data_dir)
    out_dir = Path(out_dir) if out_dir else data_dir
    src = data_dir / f"{player}.jsonl"
    if not src.is_file():
        raise FileNotFoundError(src)

    train, val, test = split_lines(read_lines(src), seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not test_only:
        write_lines(out_dir / f"{player}_train.jsonl", train)
        write_lines(out_dir / f"{player}_val.jsonl", val)
    write_lines(out_dir / f"{player}_test.jsonl", test)
    return len(train), len(val), len(test)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--player", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default=None, help="default: the data dir")
    ap.add_argument("--test-only", action="store_true",
                    help="write only <player>_test.jsonl")
    ap.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = ap.parse_args()

    n_train, n_val, n_test = split_player(
        args.player, args.data_dir, args.out_dir, args.test_only, args.seed
    )
    print(f"  train={n_train} val={n_val} test={n_test}")


if __name__ == "__main__":
    main()
