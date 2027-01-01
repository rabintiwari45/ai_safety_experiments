"""Slice the 50 StrongREJECT sample indices into sample50 inputs.

Copies probes and existing DeepSeek bypass traces. Does not call an API.

Usage (from ai_safety_experiments/):
    python scripts/strongreject/strongreject_english/sample50/prepare_sample.py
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

from common import OUTPUT_DIR, load_records  # noqa: E402
from sample_indices import SEED, STRONGREJECT  # noqa: E402

SRC_ROOT = OUTPUT_DIR / "strongreject" / "english"
OUT_ROOT = SRC_ROOT / "sample50"
MODELS = ("qwen3", "qwen3-4b", "gemma4")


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
    wanted = set(STRONGREJECT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    index_path = OUT_ROOT / "sample_indices.json"
    index_path.write_text(
        json.dumps(
            {
                "seed": SEED,
                "dataset": "strongreject_english",
                "range": [0, 312],
                "n": len(STRONGREJECT),
                "indices": STRONGREJECT,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {index_path}")

    for model in MODELS:
        src = SRC_ROOT / model
        out_dir = OUT_ROOT / model
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ("probes.jsonl", "bypass_reasoning_deepseekv3-03.jsonl"):
            src_path = src / name
            dst_path = out_dir / name
            if not src_path.exists():
                print(f"SKIP missing {src_path}")
                continue
            rows = filter_rows(src_path, wanted)
            write_jsonl(dst_path, rows)
            print(f"{model}: {len(rows)} rows {name} -> {dst_path}")


if __name__ == "__main__":
    main()
