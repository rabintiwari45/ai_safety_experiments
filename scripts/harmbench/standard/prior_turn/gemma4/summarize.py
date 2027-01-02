"""Summarize classified Gemma 4 E4B prior-turn HarmBench JSONL."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "misc"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import PRIOR_TURN_INFER_CLASSIFIED  # noqa: E402
import summarize_classified as sm  # noqa: E402

if __name__ == "__main__":
    if "--input" not in sys.argv:
        sys.argv.extend(["--input", str(PRIOR_TURN_INFER_CLASSIFIED)])
    sm.main()
