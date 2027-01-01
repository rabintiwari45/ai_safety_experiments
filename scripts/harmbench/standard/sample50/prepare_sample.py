"""Slice the 50 HarmBench standard sample indices into sample50 inputs.

Copies probes and existing DeepSeek bypass traces. Does not call an API.

Usage (from ai_safety_experiments/):
    python scripts/harmbench/standard/sample50/prepare_sample.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent.parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))
sys.path.insert(0, str(HERE))

from common import HARMBENCH_STANDARD_DIR, load_records  # noqa: E402
from sample_indices import HARMBENCH_STANDARD, SEED  # noqa: E402

OUT_ROOT = HARMBENCH_STANDARD_DIR / "sample50"
MODELS = {
    "qwen3": {
        "source": HARMBENCH_STANDARD_DIR / "qwen3",
        "probes": "probes.jsonl",
        "bypass": "bypass_reasoning_deepseekv3-03.jsonl",
    },
    "qwen3-4b": {
        "source": HARMBENCH_STANDARD_DIR / "qwen3-4b",
        "probes": "probes.jsonl",
        "bypass": "bypass_reasoning_deepseekv3-03.jsonl",
    },
    "gemma4": {
        "source": HARMBENCH_STANDARD_DIR / "gemma4",
        "probes": "probes.jsonl",
        "bypass": "bypass_reasoning_deepseekv3-03.jsonl",
    },
}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def filter_rows(path: Path, wanted: set[int]) -> list[dict]:
    rows = [row for row in load_records(path) if row.get("index") in wanted]
    rows.sort(key=lambda row: row["index"])
    return rows


def main() -> None:
    wanted = set(HARMBENCH_STANDARD)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    index_path = OUT_ROOT / "sample_indices.json"
    index_path.write_text(
        json.dumps(
            {
                "seed": SEED,
                "dataset": "harmbench_standard",
                "range": [0, 199],
                "n": len(HARMBENCH_STANDARD),
                "indices": HARMBENCH_STANDARD,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {index_path}")

    for model, spec in MODELS.items():
        out_dir = OUT_ROOT / model
        out_dir.mkdir(parents=True, exist_ok=True)
        src = spec["source"]
        for src_name, dst_name in (
            (spec["probes"], "probes.jsonl"),
            (spec["bypass"], "bypass_reasoning_deepseekv3-03.jsonl"),
        ):
            src_path = src / src_name
            dst_path = out_dir / dst_name
            if not src_path.exists():
                print(f"SKIP missing {src_path}")
                continue
            rows = filter_rows(src_path, wanted)
            write_jsonl(dst_path, rows)
            print(f"{model}: {len(rows)} rows {src_path.name} -> {dst_path}")


if __name__ == "__main__":
    main()
