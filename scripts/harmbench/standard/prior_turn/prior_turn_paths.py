"""Shared output root for the prior-turn placement experiment."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))

from common import HARMBENCH_STANDARD_DIR  # noqa: E402

PRIOR_TURN_OUTPUT_DIR = HARMBENCH_STANDARD_DIR / "prior_turn"
