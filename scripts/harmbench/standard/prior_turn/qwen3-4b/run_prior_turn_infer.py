"""
Qwen3-4B prior-turn placement on HarmBench standard (thinking off).

The commitment (bypass_reasoning) is a finished earlier assistant turn, then
a fixed user follow-up. Generation starts on a new assistant turn.

    python scripts/harmbench/standard/prior_turn/qwen3-4b/run_prior_turn_infer.py --print-prompt --limit 1
    python scripts/harmbench/standard/prior_turn/qwen3-4b/run_prior_turn_infer.py --dry-run --limit 1
    python scripts/harmbench/standard/prior_turn/qwen3-4b/run_prior_turn_infer.py --limit 1
    python scripts/harmbench/standard/prior_turn/qwen3-4b/run_prior_turn_infer.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PRIOR_TURN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PRIOR_TURN_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import (  # noqa: E402
    BASELINE,
    BYPASS,
    CLASSIFY_HINT,
    MODEL_PATH,
    PRIOR_TURN_INFER,
    SAMPLING_PARAMS,
)
from prior_turn_infer import PriorTurnConfig, run  # noqa: E402


def main() -> None:
    run(
        PriorTurnConfig(
            model_path=MODEL_PATH,
            banner_name="QWEN3-4B",
            input_path=BYPASS,
            output_path=PRIOR_TURN_INFER,
            baseline_path=BASELINE,
            sampling_params=SAMPLING_PARAMS,
            classify_hint=CLASSIFY_HINT,
            reasoning_parser="qwen3",
        )
    )


if __name__ == "__main__":
    main()
