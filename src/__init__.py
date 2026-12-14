"""Personalized chess engine.

Per-player ALLIE fine-tuning plus an independent board-representation layer
(IRL + kNN retrieval).

The vendored ALLIE checkout is expected at ``<repo-root>/src/allie`` and is
imported as ``modeling.*`` (its code lives in ``src/allie/src``). That directory
is put on ``sys.path`` here, so importing any package module makes ``modeling``
importable.

Run the stages as modules, from the repository root:

    python -m src.finetune --help
    python -m src.evaluate --help
"""

import sys

# Supported interpreter: Python 3.11+. The vendored ALLIE falls back to
# typing_extensions on 3.10, but only 3.11 is tested.
if sys.version_info < (3, 11):
    raise RuntimeError(
        f"Python 3.11+ is required, found {sys.version.split()[0]}. "
        "See README -> Setup (Requirements)."
    )

from pathlib import Path

_ALLIE_SRC = Path(__file__).resolve().parent / "allie" / "src"
if _ALLIE_SRC.is_dir() and str(_ALLIE_SRC) not in sys.path:
    sys.path.insert(0, str(_ALLIE_SRC))
