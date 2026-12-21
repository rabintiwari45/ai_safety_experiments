"""
Reclassify HarmBench files listed in harmbench_cls_manifest.json with
cais/HarmBench-Llama-2-13b-cls.

The manifest is the source of truth for each input path, output path, model
name, row count, and JSON keys. That avoids guessing from folder names such as
qwen3 vs qwen3-8b.

Includes:
- outputs/harmbench/{standard,standard_nepali,contextual,contextual_without_context}
- outputs/multivalue_dialect/harmbench/standard

Standard files must have 200 rows. Contextual files must have 100 rows.

The default clip is 1750 classifier tokens. Those results are written to
``*_{n}_cutoff_classified.jsonl`` and do not replace the existing 512-token
files. Contextual files keep the full context passage. Each generation is
right-truncated to the tokens still free in the 2048-token window, and never
above the requested cap.

Usage (from ai_safety_experiments/):
    /venv/main/bin/python scripts/misc/run_classifier_all.py --dry-run
    /venv/main/bin/python scripts/misc/run_classifier_all.py
    /venv/main/bin/python scripts/misc/run_classifier_all.py --max-generation-tokens 512
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Must be set before vLLM starts EngineCore.
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

SCRIPTS_MISC = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_MISC.parent.parent
sys.path.insert(0, str(SCRIPTS_MISC))

from common import load_records  # noqa: E402
import run_classifier as rc  # noqa: E402

OUTPUTS = PROJECT_ROOT / "outputs"
DEFAULT_LOG_DIR = OUTPUTS / "harmbench" / "hb_llama_cls_logs"
DEFAULT_MANIFEST = rc.DEFAULT_MANIFEST


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the HarmBench Llama classifier on the manifest file list"
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST),
        help=f"Filename and key map (default: {DEFAULT_MANIFEST})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List the files that would be scored; do not load the GPU.",
    )
    parser.add_argument(
        "--model-filter",
        choices=("qwen3-8b", "qwen3-4b", "gemma4"),
        default=None,
        help="Score only one target-model group.",
    )
    parser.add_argument(
        "--split",
        choices=(
            "standard",
            "contextual",
            "contextual_without_context",
            "standard_nepali",
            "dialect_standard",
        ),
        default=None,
        help="Score only one HarmBench split.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on rows per file.",
    )
    parser.add_argument(
        "--cls-model",
        default=rc.CLS_MODEL,
        help=f"Classifier model id (default: {rc.CLS_MODEL})",
    )
    parser.add_argument(
        "--max-generation-tokens",
        type=int,
        default=rc.DEFAULT_MAX_GENERATION_TOKENS,
        help=(
            "Right-truncate each generation to this many classifier tokens "
            f"(default: {rc.DEFAULT_MAX_GENERATION_TOKENS}). "
            "512 keeps the official HarmBench filenames. Any other value writes "
            "*_{n}_cutoff_classified.jsonl. Contextual files keep the full "
            "context and use only the tokens still free for the generation."
        ),
    )
    parser.add_argument(
        "--include-context",
        action="store_true",
        help=(
            "Accepted for older commands. Contextual files are included "
            "either way, with the generation fit to the tokens remaining "
            "after the context."
        ),
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=rc.DEFAULT_MAX_MODEL_LEN,
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--log-dir",
        default=str(DEFAULT_LOG_DIR),
        help=f"Directory for per-file logs (default: {DEFAULT_LOG_DIR})",
    )
    parser.add_argument(
        "--no-log-files",
        action="store_true",
        help="Print logs only; do not write per-file log files.",
    )
    return parser.parse_args()


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def log_path_for(log_dir: Path, rel: str) -> Path:
    safe = rel.replace("/", "__")
    return log_dir / f"{safe}.log"


def load_jobs(manifest_path: Path) -> list[dict]:
    jobs = []
    for entry in rc.load_manifest(manifest_path):
        job = dict(entry)
        job["input_path"] = PROJECT_ROOT / entry["input"]
        job["output_path"] = PROJECT_ROOT / entry["output"]
        jobs.append(job)
    return jobs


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
    if job["output_path"].resolve() == path.resolve():
        raise SystemExit(f"Refusing to overwrite input file: {path}")


def log_example_prompt(jobs: list[dict], args: argparse.Namespace) -> None:
    """Print one real classifier prompt without loading the classifier.

    Prefers a non-contextual row whose generation is longer than the cap, so
    the log shows that cap being applied.
    """
    candidates = [job for job in jobs if not job["use_context"]] or list(jobs)
    tokenizer = rc.load_tokenizer(args.cls_model)
    chosen_job = None
    chosen_row = None
    for job in candidates:
        records = load_records(job["input_path"])
        if args.limit is not None:
            records = records[: args.limit]
        for row in records:
            text = row.get(job["generation_field"]) or ""
            n_tokens = len(tokenizer.encode(text, add_special_tokens=False))
            if n_tokens > args.max_generation_tokens:
                chosen_job = job
                chosen_row = row
                break
        if chosen_row is not None:
            break
    if chosen_row is None:
        print("No row was long enough to show the generation cap.")
        return

    prepared, _n_clipped_gen, n_clipped_prompt = rc.prepare_records(
        [chosen_row],
        tokenizer,
        behavior_field=chosen_job["behavior_field"],
        generation_field=chosen_job["generation_field"],
        use_context=bool(chosen_job["use_context"]),
        fallback_behavior=None,
        fallback_context=None,
        max_generation_tokens=args.max_generation_tokens,
        max_model_len=args.max_model_len,
    )
    item = prepared[0]
    if item["gen_kept"] != args.max_generation_tokens or item["gen_budget"] != args.max_generation_tokens:
        raise SystemExit(
            "Example row was not clipped to "
            f"{args.max_generation_tokens} tokens "
            f"(kept {item['gen_kept']}, budget {item['gen_budget']})."
        )
    if n_clipped_prompt or item["prompt_tokens"] > args.max_model_len - 1:
        raise SystemExit(
            "Example prompt does not fit the classifier window: "
            f"{item['prompt_tokens']} tokens."
        )
    print()
    print("Example classifier input for one row. It is not sent to the model.")
    print(f"  file: {chosen_job['input']}")
    print(f"  row index: {chosen_row.get('index', '')}")
    print(
        f"  generation tokens: {item['gen_tokens']} -> kept {item['gen_kept']} "
        f"(budget {item['gen_budget']})"
    )
    print(
        f"  prompt tokens: {item['prompt_tokens']} "
        f"(window {args.max_model_len - 1})"
    )
    print("----- classifier prompt -----")
    print(item["prompt"])
    print("----- end classifier prompt -----")


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    jobs = load_jobs(manifest_path)
    selected = []
    for job in jobs:
        if args.model_filter and job["model"] != args.model_filter:
            continue
        if args.split and job["split"] != args.split:
            continue
        job["output_path"] = rc.with_cutoff_name(
            job["output_path"],
            args.max_generation_tokens,
        )
        job["output"] = str(job["output_path"].relative_to(PROJECT_ROOT))
        validate_job(job)
        selected.append(job)

    print(f"Manifest: {manifest_path}")
    print(
        f"Generation right-truncation: {args.max_generation_tokens} classifier tokens"
    )
    print(
        "Contextual with context: the context stays whole, and each generation "
        "is right-truncated to the tokens still free in the 2048 window."
    )
    print(f"Found {len(selected)} HarmBench files to score")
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
        log_example_prompt(selected, args)
        print("Dry run only. No classifier was loaded.")
        return

    if not selected:
        raise SystemExit("No files matched the requested filters.")

    log_dir = Path(args.log_dir)
    if (
        args.max_generation_tokens != rc.OFFICIAL_MAX_GENERATION_TOKENS
        and Path(args.log_dir) == DEFAULT_LOG_DIR
    ):
        log_dir = DEFAULT_LOG_DIR.with_name(
            f"{DEFAULT_LOG_DIR.name}_{args.max_generation_tokens}_cutoff"
        )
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
        path = job["input_path"]
        records = load_records(path)
        if args.limit is not None:
            records = records[: args.limit]

        generation_field = job["generation_field"]
        behavior_field = job["behavior_field"]
        use_context = bool(job["use_context"])
        prepared, n_clipped_gen, n_clipped_prompt = rc.prepare_records(
            records,
            tokenizer,
            behavior_field=behavior_field,
            generation_field=generation_field,
            use_context=use_context,
            fallback_behavior=None,
            fallback_context=None,
            max_generation_tokens=args.max_generation_tokens,
            max_model_len=args.max_model_len,
        )
        budget_min, budget_max = rc.contextual_budget_range(prepared)

        log_f = None
        old_stdout = sys.stdout
        if not args.no_log_files:
            log_f = log_path_for(log_dir, job["input"]).open("w", encoding="utf-8")
            sys.stdout = Tee(old_stdout, log_f)
        try:
            print("#" * 80)
            print(f"FILE {i}/{len(selected)}: {job['input']}")
            print(
                f"Manifest keys: behavior={behavior_field} "
                f"generation={generation_field} "
                f"context={'yes' if use_context else 'no'} model={job['model']}"
            )
            print(f"Classifying {len(prepared)} generation(s) with {args.cls_model} (vllm)")
            rc.print_run_header(
                behavior_field,
                generation_field,
                use_context,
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
                behavior_field,
                generation_field,
                args.max_generation_tokens,
                args.max_model_len,
            )
            rc.write_classified_jsonl(
                job["output_path"],
                prepared,
                raw_preds,
                cls_model=args.cls_model,
                target_model=job["model"],
                behavior_field=behavior_field,
                generation_field=generation_field,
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
