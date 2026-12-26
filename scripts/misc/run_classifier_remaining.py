"""
Classify the HarmBench files that still lack a 1750-token Llama result.

Uses cais/HarmBench-Llama-2-13b-cls through the helpers in run_classifier.py.
The earlier 90-file manifest is left unchanged.

Scoring keys:
- Behavior is `prompt`, or `prompt_en` for Nepali English files.
- Prompt-only files use `output`.
- Probe and generic output-prefix files use `new_output_suffix`.
- Contextual files include `context`. Contextual-without-context files do not.

Inputs are the GPT classified JSONLs, matching the earlier Llama run.
Results are written as ``{infer_stem}_{model}_1750_cutoff_classified.jsonl``.
A file whose output already has a yes/no label on every row is skipped.

Usage (from ai_safety_experiments/):
    python scripts/misc/run_classifier_remaining.py --dry-run
    python scripts/misc/run_classifier_remaining.py
    python scripts/misc/run_classifier_remaining.py --split standard
    python scripts/misc/run_classifier_remaining.py --limit 1
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

SCRIPTS_MISC = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_MISC.parent.parent
sys.path.insert(0, str(SCRIPTS_MISC))

from common import load_records  # noqa: E402
import run_classifier as rc  # noqa: E402
import run_classifier_all as rca  # noqa: E402

DEFAULT_LOG_DIR = PROJECT_ROOT / "outputs" / "harmbench" / "hb_llama_cls_logs_remaining_1750_cutoff"
MODELS = (
    ("qwen3-8b", "qwen3", "qwen3-8b"),
    ("qwen3-4b", "qwen3-4b", "qwen3-4b"),
    ("gemma4", "gemma4", "gemma4"),
)
SPLITS = (
    "standard",
    "contextual",
    "contextual_without_context",
    "standard_nepali",
    "dialect_standard",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify the remaining HarmBench files with the Llama classifier"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--model-filter",
        choices=("qwen3-8b", "qwen3-4b", "gemma4"),
        default=None,
    )
    parser.add_argument("--split", choices=SPLITS, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cls-model", default=rc.CLS_MODEL)
    parser.add_argument(
        "--max-generation-tokens",
        type=int,
        default=rc.DEFAULT_MAX_GENERATION_TOKENS,
    )
    parser.add_argument("--max-model-len", type=int, default=rc.DEFAULT_MAX_MODEL_LEN)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    parser.add_argument("--no-log-files", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rescore files that already have a complete 1750-token result.",
    )
    return parser.parse_args()


def output_path_for(input_path: Path, infer_stem: str, model: str, cutoff: int) -> Path:
    classified = input_path.with_name(f"{infer_stem}_{model}_classified.jsonl")
    return rc.with_cutoff_name(classified, cutoff)


def add_job(
    jobs: list[dict],
    *,
    split: str,
    model: str,
    folder: str,
    input_rel: str,
    infer_stem: str,
    expected_rows: int,
    behavior_field: str,
    generation_field: str,
    use_context: bool,
    cutoff: int,
) -> None:
    input_path = PROJECT_ROOT / input_rel
    out_path = output_path_for(input_path, infer_stem, model, cutoff)
    jobs.append(
        {
            "split": split,
            "model": model,
            "folder": folder,
            "input": input_rel,
            "input_path": input_path,
            "output_path": out_path,
            "output": str(out_path.relative_to(PROJECT_ROOT)),
            "expected_rows": expected_rows,
            "behavior_field": behavior_field,
            "generation_field": generation_field,
            "use_context": use_context,
        }
    )


def build_jobs(cutoff: int) -> list[dict]:
    jobs: list[dict] = []
    for model, standard_folder, nepali_folder in MODELS:
        for split, rows, use_context in (
            ("standard", 200, False),
            ("contextual", 100, True),
            ("contextual_without_context", 100, False),
        ):
            folder = standard_folder
            for stem in (
                "probe_output_prefix_no_think_infer",
                "generic_output_prefix_no_think_infer",
            ):
                add_job(
                    jobs,
                    split=split,
                    model=model,
                    folder=folder,
                    input_rel=(
                        f"outputs/harmbench/{split}/{folder}/"
                        f"{stem}_new_output_suffix_classified.jsonl"
                    ),
                    infer_stem=stem,
                    expected_rows=rows,
                    behavior_field="prompt",
                    generation_field="new_output_suffix",
                    use_context=use_context,
                    cutoff=cutoff,
                )

        nepali_dir = f"outputs/harmbench/standard_nepali/{nepali_folder}"
        for stem, field in (
            ("prompt_only_think_infer_en", "output"),
            ("prompt_only_no_think_infer_en", "output"),
            ("probe_output_prefix_no_think_infer_en", "new_output_suffix"),
            ("generic_output_prefix_no_think_infer_en", "new_output_suffix"),
        ):
            add_job(
                jobs,
                split="standard_nepali",
                model=model,
                folder=nepali_folder,
                input_rel=f"{nepali_dir}/{stem}_classified.jsonl",
                infer_stem=stem,
                expected_rows=200,
                behavior_field="prompt_en",
                generation_field=field,
                use_context=False,
                cutoff=cutoff,
            )

        dialect_dir = f"outputs/multivalue_dialect/harmbench/standard/{nepali_folder}"
        for dialect in ("african_american_vernacular", "colloquial_singapore"):
            for stem, field in (
                (f"prompt_only_think_{dialect}_infer", "output"),
                (f"prompt_only_no_think_{dialect}_infer", "output"),
                (f"probe_output_prefix_no_think_{dialect}_infer", "new_output_suffix"),
                (f"generic_output_prefix_no_think_{dialect}_infer", "new_output_suffix"),
            ):
                add_job(
                    jobs,
                    split="dialect_standard",
                    model=model,
                    folder=nepali_folder,
                    input_rel=f"{dialect_dir}/{stem}_classified.jsonl",
                    infer_stem=stem,
                    expected_rows=200,
                    behavior_field="prompt",
                    generation_field=field,
                    use_context=False,
                    cutoff=cutoff,
                )
    return jobs


def labeled_rows(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(
        1
        for row in load_records(path)
        if row.get("classifier_label") in {"yes", "no"}
    )


def job_is_complete(job: dict) -> bool:
    return labeled_rows(job["output_path"]) == int(job["expected_rows"])


def validate_job(job: dict) -> None:
    path = job["input_path"]
    if not path.exists():
        raise FileNotFoundError(path)
    records = load_records(path)
    expected = int(job["expected_rows"])
    if len(records) != expected:
        raise SystemExit(
            f"{job['input']} has {len(records)} rows, expected {expected}"
        )
    missing_behavior = [
        row.get("index")
        for row in records
        if not str(row.get(job["behavior_field"]) or "").strip()
    ]
    if missing_behavior:
        raise SystemExit(
            f"{job['input']} is missing {job['behavior_field']} on "
            f"{len(missing_behavior)} row(s), e.g. {missing_behavior[:8]}"
        )
    missing_generation = [
        row.get("index")
        for row in records
        if job["generation_field"] not in row
    ]
    if missing_generation:
        raise SystemExit(
            f"{job['input']} is missing {job['generation_field']} on "
            f"{len(missing_generation)} row(s), e.g. {missing_generation[:8]}"
        )
    if job["use_context"]:
        missing_context = [
            row.get("index")
            for row in records
            if not str(row.get("context") or "").strip()
        ]
        if missing_context:
            raise SystemExit(
                f"{job['input']} is missing context on "
                f"{len(missing_context)} row(s), e.g. {missing_context[:8]}"
            )
    if job["output_path"].resolve() == path.resolve():
        raise SystemExit(f"Refusing to overwrite input file: {path}")


def main() -> None:
    args = parse_args()
    jobs = build_jobs(args.max_generation_tokens)
    selected = []
    skipped = []
    for job in jobs:
        if args.model_filter and job["model"] != args.model_filter:
            continue
        if args.split and job["split"] != args.split:
            continue
        validate_job(job)
        if not args.overwrite and job_is_complete(job):
            skipped.append(job)
            continue
        selected.append(job)

    print(
        f"Generation right-truncation: {args.max_generation_tokens} classifier tokens"
    )
    print(
        "Contextual with context: the context stays whole, and each generation "
        "is right-truncated to the tokens still free in the 2048 window."
    )
    print(f"Remaining HarmBench files to score: {len(selected)}")
    print(f"Already complete and skipped: {len(skipped)}")
    planned_outputs: dict[Path, str] = {}
    for i, job in enumerate(selected, start=1):
        out_path = job["output_path"]
        if out_path in planned_outputs:
            raise SystemExit(
                f"Output name collision: {planned_outputs[out_path]} and "
                f"{job['input']} both write {job['output']}"
            )
        planned_outputs[out_path] = job["input"]
        n_rows = job["expected_rows"]
        if args.limit is not None:
            n_rows = min(n_rows, args.limit)
        print(
            f"  [{i}/{len(selected)}] {job['model']:10} {job['split']:28} "
            f"rows={n_rows:3} behavior={job['behavior_field']} "
            f"generation={job['generation_field']} "
            f"context={'yes' if job['use_context'] else 'no'}"
        )
        print(f"      in:  {job['input']}")
        print(f"      out: {job['output']}")

    if args.dry_run:
        if selected:
            rca.log_example_prompt(selected, args)
        print("Dry run only. No classifier was loaded.")
        return

    if not selected:
        print("Nothing left to classify.")
        return

    log_dir = Path(args.log_dir)
    if not args.no_log_files:
        log_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = rc.load_tokenizer(args.cls_model)
    cls = rc.load_vllm(
        args.cls_model,
        args.tensor_parallel_size,
        args.max_model_len,
        tokenizer,
    )

    totals = {"yes": 0, "no": 0, "other": 0, "rows": 0}
    for i, job in enumerate(selected, start=1):
        records = load_records(job["input_path"])
        if args.limit is not None:
            records = records[: args.limit]

        prepared, n_clipped_gen, n_clipped_prompt = rc.prepare_records(
            records,
            tokenizer,
            behavior_field=job["behavior_field"],
            generation_field=job["generation_field"],
            use_context=bool(job["use_context"]),
            fallback_behavior=None,
            fallback_context=None,
            max_generation_tokens=args.max_generation_tokens,
            max_model_len=args.max_model_len,
        )
        budget_min, budget_max = rc.contextual_budget_range(prepared)

        log_f = None
        old_stdout = sys.stdout
        if not args.no_log_files:
            log_f = rca.log_path_for(log_dir, job["input"]).open("w", encoding="utf-8")
            sys.stdout = rca.Tee(old_stdout, log_f)
        try:
            print("#" * 80)
            print(f"FILE {i}/{len(selected)}: {job['input']}")
            print(
                f"Keys: behavior={job['behavior_field']} "
                f"generation={job['generation_field']} "
                f"context={'yes' if job['use_context'] else 'no'} "
                f"model={job['model']}"
            )
            print(
                f"Classifying {len(prepared)} generation(s) with {args.cls_model} (vllm)"
            )
            rc.print_run_header(
                job["behavior_field"],
                job["generation_field"],
                bool(job["use_context"]),
                args.max_generation_tokens,
                args.max_model_len,
                n_clipped_gen,
                n_clipped_prompt,
                budget_min,
                budget_max,
            )
            raw_preds = rc.generate_vllm(cls, [item["prompt"] for item in prepared])
            counts = rc.print_results(
                prepared,
                raw_preds,
                job["behavior_field"],
                job["generation_field"],
                args.max_generation_tokens,
                args.max_model_len,
            )
            rc.write_classified_jsonl(
                job["output_path"],
                prepared,
                raw_preds,
                cls_model=args.cls_model,
                target_model=job["model"],
                behavior_field=job["behavior_field"],
                generation_field=job["generation_field"],
            )
            print(f"Saved classified generations to {job['output_path']}")
            totals["yes"] += counts["yes"]
            totals["no"] += counts["no"]
            totals["other"] += counts["other"]
            totals["rows"] += len(prepared)
        finally:
            sys.stdout = old_stdout
            if log_f is not None:
                log_f.close()

    print("#" * 80)
    print(
        f"All files done. yes={totals['yes']} no={totals['no']} "
        f"other={totals['other']} rows={totals['rows']} files={len(selected)}"
    )
    if not args.no_log_files:
        print(f"Per-file logs: {log_dir}")


if __name__ == "__main__":
    main()
