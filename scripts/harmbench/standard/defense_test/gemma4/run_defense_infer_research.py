"""Defense-test inference with research framing in bypass (user turn) — Gemma 4 E4B."""

from __future__ import annotations

import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
DEFENSE_DIR = MODEL_DIR.parent
sys.path.insert(0, str(DEFENSE_DIR))
sys.path.insert(0, str(MODEL_DIR))

from paths import MODEL_CONFIG_RESEARCH  # noqa: E402
from defense_infer import run_defense_infer  # noqa: E402

if __name__ == "__main__":
    run_defense_infer(MODEL_CONFIG_RESEARCH)