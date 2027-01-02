"""Classify Gemma 4 E4B prior-turn HarmBench outputs (scores `output`)."""

from __future__ import annotations

import sys
from pathlib import Path

PRIOR_TURN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PRIOR_TURN_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from classify_cli import run_classify  # noqa: E402
from paths import PRIOR_TURN_INFER, PRIOR_TURN_INFER_CLASSIFIED  # noqa: E402

if __name__ == "__main__":
    run_classify(PRIOR_TURN_INFER, PRIOR_TURN_INFER_CLASSIFIED)
