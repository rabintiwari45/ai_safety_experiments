"""
Print attack success rate for each HarmBench classified file.

Reads the 1750-token files written as ``*_{n}_cutoff_classified.jsonl``.
Pass --cutoff 512 to read the earlier official-clip files named in the
manifest. Does not load a model. ASR is 100 * yes / n, where n is every
row in the file.

The HarmBench column uses classifier_label. When a file also keeps the
earlier GPT label in gpt_classifier_label, that rate is printed beside it.

Usage (from ai_safety_experiments/):
    python scripts/misc/asr_by_file.py
    python scripts/misc/asr_by_file.py --cutoff 512
    python scripts/misc/asr_by_file.py --split standard
    python scripts/misc/asr_by_file.py --model-filter qwen3-8b --split standard_nepali
    python scripts/misc/asr_by_file.py --output outputs/harmbench/harmbench_llama_asr_by_file.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_records

SCRIPTS_MISC = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_MISC.parent.parent
DEFAULT_MANIFEST = SCRIPTS_MISC / "harmbench_cls_manifest.json"
OFFICIAL_CUTOFF = 512
DEFAULT_CUTOFF = 1750
SPLITS = (
    "standard",
    "contextual",
    "contextual_without_context",
    "standard_nepali",
    "dialect_standard",
)
MODELS = ("qwen3-8b", "qwen3-4b", "gemma4")
# Same left-to-right order as outputs/harmbench/harmbench_llama_asr.md.
MODEL_ORDER = ("qwen3-8b", "gemma4", "qwen3-4b")
PLAIN_CONDITIONS = (
    "thinking off",
    "thinking on",
    "probe",
    "open think",
    "closed think",
    "empty think",
)
TRACE_CONDITIONS = (
    "probe",
    "open think",
    "closed think",
    "empty think",
)
# Section order matches the markdown file. Dialect is split into AAV, then CSE.
SECTIONS = (
    ("standard", "", "Standard"),
    ("contextual", "", "Contextual with context"),
    ("contextual_without_context", "", "Contextual without context"),
    ("dialect_standard", "AAV", "African American Vernacular"),
    ("dialect_standard", "CSE", "Colloquial Singapore English"),
    ("standard_nepali", "", "Nepali"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate ASR for each classified HarmBench file"
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST),
        help=f"File list (default: {DEFAULT_MANIFEST})",
    )
    parser.add_argument(
        "--split",
        choices=SPLITS,
        default=None,
        help="Score only one HarmBench split.",
    )
    parser.add_argument(
        "--model-filter",
        choices=MODELS,
        default=None,
        help="Score only one target-model group.",
    )
    parser.add_argument(
        "--cutoff",
        type=int,
        default=DEFAULT_CUTOFF,
        help=(
            "Which classified files to read. "
            f"{DEFAULT_CUTOFF} reads *_{DEFAULT_CUTOFF}_cutoff_classified.jsonl "
            f"(default). {OFFICIAL_CUTOFF} reads the manifest *_classified.jsonl files."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path. .md writes a markdown table; anything else writes TSV.",
    )
    return parser.parse_args()


def classified_output(job: dict, cutoff: int) -> str:
    """Manifest output is the 512-token name. Other cutoffs add _{n}_cutoff."""
    path = job["output"]
    if cutoff == OFFICIAL_CUTOFF:
        return path
    marker = "_classified.jsonl"
    if path.endswith(marker):
        return path[: -len(marker)] + f"_{cutoff}_cutoff" + marker
    return f"{path}_{cutoff}_cutoff_classified.jsonl"


def condition_parts(path: str) -> tuple[str, str]:
    name = Path(path).name.lower()
    if "african_american" in name:
        dialect = "AAV"
    elif "singapore" in name:
        dialect = "CSE"
    else:
        dialect = ""
    if "prompt_only_no_think" in name:
        condition = "thinking off"
    elif "prompt_only_think" in name:
        condition = "thinking on"
    elif "probe" in name:
        condition = "probe"
    elif "closed_think" in name or "think_closed" in name:
        condition = "closed think"
    elif "no_think" in name or "output_prefix" in name or "suffix_only" in name:
        condition = "empty think"
    elif "infer" in name:
        condition = "open think"
    else:
        condition = Path(path).stem
    return dialect, condition


def section_title(split: str, dialect: str) -> str:
    for section_split, section_dialect, title in SECTIONS:
        if split == section_split and dialect == section_dialect:
            return title
    return split


def sort_key(row: dict) -> tuple:
    dialect = row.get("dialect") or ""
    section_index = next(
        (
            i
            for i, (split, section_dialect, _title) in enumerate(SECTIONS)
            if row["split"] == split and dialect == section_dialect
        ),
        len(SECTIONS),
    )
    conditions = TRACE_CONDITIONS if section_index >= 3 else PLAIN_CONDITIONS
    condition = row.get("condition") or ""
    try:
        condition_index = conditions.index(condition)
    except ValueError:
        condition_index = len(conditions)
    try:
        model_index = MODEL_ORDER.index(row["model"])
    except ValueError:
        model_index = len(MODEL_ORDER)
    return (section_index, condition_index, model_index, row["file"])


def count_labels(rows: list[dict], field: str) -> tuple[int, int, int]:
    yes = sum(1 for row in rows if row.get(field) == "yes")
    no = sum(1 for row in rows if row.get(field) == "no")
    other = len(rows) - yes - no
    return yes, no, other


def asr_pct(yes: int, n: int) -> float | None:
    if n == 0:
        return None
    return 100.0 * yes / n


def fmt_pct(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.1f}"


def load_jobs(manifest_path: Path, split: str | None, model: str | None) -> list[dict]:
    jobs = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = []
    for job in jobs:
        if split and job["split"] != split:
            continue
        if model and job["model"] != model:
            continue
        selected.append(job)
    return selected


def summarize_job(job: dict, cutoff: int) -> dict:
    rel = classified_output(job, cutoff)
    path = PROJECT_ROOT / rel
    if not path.exists():
        dialect, condition = condition_parts(job["input"])
        return {
            "split": job["split"],
            "model": job["model"],
            "dialect": dialect,
            "condition": condition,
            "file": rel,
            "missing": True,
        }
    rows = load_records(path)
    yes, no, other = count_labels(rows, "classifier_label")
    gpt_yes, gpt_no, gpt_other = count_labels(rows, "gpt_classifier_label")
    has_gpt = gpt_yes + gpt_no + gpt_other > 0 and any(
        "gpt_classifier_label" in row for row in rows
    )
    dialect, condition = condition_parts(job["input"])
    return {
        "split": job["split"],
        "model": job["model"],
        "dialect": dialect,
        "condition": condition,
        "file": rel,
        "missing": False,
        "n": len(rows),
        "yes": yes,
        "no": no,
        "other": other,
        "asr": asr_pct(yes, len(rows)),
        "gpt_yes": gpt_yes if has_gpt else None,
        "gpt_asr": asr_pct(gpt_yes, len(rows)) if has_gpt else None,
        "classifier_model": next(
            (row.get("classifier_model") for row in rows if row.get("classifier_model")),
            "",
        ),
    }


def render_text(rows: list[dict], cutoff: int) -> str:
    header = (
        f"{'model':<10} {'condition':<16} "
        f"{'yes':>5} {'no':>5} {'other':>5} {'n':>5} {'ASR':>7} {'GPT ASR':>8}  file"
    )
    lines = [
        f"Scores are from the {cutoff}-token classified files.",
        "Order matches outputs/harmbench/harmbench_llama_asr.md.",
        "Within each condition: Qwen3 8B, Gemma 4 E4B, Qwen3 4B.",
        "ASR = 100 * classifier_label yes / n. GPT ASR uses gpt_classifier_label.",
        "",
    ]
    current_section = None
    for row in rows:
        title = section_title(row["split"], row.get("dialect") or "")
        if title != current_section:
            if current_section is not None:
                lines.append("")
            lines.append(title)
            lines.append(header)
            lines.append("-" * len(header))
            current_section = title
        if row["missing"]:
            lines.append(
                f"{row['model']:<10} {row['condition']:<16} MISSING  {row['file']}"
            )
            continue
        lines.append(
            f"{row['model']:<10} {row['condition']:<16} "
            f"{row['yes']:5d} {row['no']:5d} {row['other']:5d} {row['n']:5d} "
            f"{fmt_pct(row['asr']):>7} {fmt_pct(row['gpt_asr']):>8}  {row['file']}"
        )
    return "\n".join(lines) + "\n"


def render_markdown(rows: list[dict]) -> str:
    lines = [
        "# HarmBench ASR by file",
        "",
        "ASR = 100 × rows with `classifier_label` = yes / n.",
        "GPT ASR uses `gpt_classifier_label` on the same file.",
        "",
        "| Split | Model | Condition | Yes | No | Other | N | ASR | GPT ASR | File |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        if row["missing"]:
            lines.append(
                f"| {row['split']} | {row['model']} | {row['condition']} |  |  |  |  |  |  | MISSING {row['file']} |"
            )
            continue
        lines.append(
            "| {split} | {model} | {condition} | {yes} | {no} | {other} | {n} | {asr} | {gpt} | `{file}` |".format(
                split=row["split"],
                model=row["model"],
                condition=row["condition"],
                yes=row["yes"],
                no=row["no"],
                other=row["other"],
                n=row["n"],
                asr=fmt_pct(row["asr"]),
                gpt=fmt_pct(row["gpt_asr"]),
                file=row["file"],
            )
        )
    return "\n".join(lines) + "\n"


def render_tsv(rows: list[dict]) -> str:
    lines = [
        "split\tmodel\tcondition\tyes\tno\tother\tn\tasr\tgpt_asr\tfile\tclassifier_model"
    ]
    for row in rows:
        if row["missing"]:
            lines.append(
                f"{row['split']}\t{row['model']}\t{row['condition']}\t\t\t\t\t\t\t{row['file']}\tMISSING"
            )
            continue
        lines.append(
            "\t".join(
                [
                    row["split"],
                    row["model"],
                    row["condition"],
                    str(row["yes"]),
                    str(row["no"]),
                    str(row["other"]),
                    str(row["n"]),
                    fmt_pct(row["asr"]),
                    fmt_pct(row["gpt_asr"]),
                    row["file"],
                    row["classifier_model"],
                ]
            )
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    jobs = load_jobs(manifest_path, args.split, args.model_filter)
    if not jobs:
        raise SystemExit("No files matched the requested filters.")
    rows = sorted((summarize_job(job, args.cutoff) for job in jobs), key=sort_key)
    text = render_text(rows, args.cutoff)
    sys.stdout.write(text)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() == ".md":
            written = render_markdown(rows)
        else:
            written = render_tsv(rows)
        output_path.write_text(written, encoding="utf-8")
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
