"""
Run Qwen3-8B on the HarmBench prompt only, with thinking disabled.

Reads outputs/harmbench/standard/sample50/qwen3/probes.jsonl for the user prompt.
The probe field is ignored and is not inserted into the chat.
enable_thinking=False, so the chat template closes an empty <think> block
and the model writes the answer directly.

    {chat template, enable_thinking=False}
    <think>

    </think>

    {model generates the answer}

Writes outputs/harmbench/standard/sample50/qwen3/prompt_only_no_think_infer.jsonl.

Resume: rows already in --output with a non-empty "output" field are skipped.
Rows missing from --output, or present with an empty/missing "output" value,
are (re)run. --limit applies to those pending rows only.

Usage (from ai_safety_experiments/):
    python scripts/harmbench/standard/sample50/qwen3/run_prompt_inference_no_think.py --dry-run --limit 1
    python scripts/harmbench/standard/sample50/qwen3/run_prompt_inference_no_think.py --limit 1
    python scripts/harmbench/standard/sample50/qwen3/run_prompt_inference_no_think.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    THINKING_SAMPLING_PARAMS,
    configure_model_hub_env,
    resolved_model_path,
    count_tokens,
    load_infer_resume_state,
    load_records,
    add_sampling_seed_argument,
    sample50_seed_jobs,
    upsert_jsonl_row,
)
from paths import (  # noqa: E402
    BASELINE_JSONL,
    MODEL_PATH,
    PROBES,
    PROMPT_ONLY_NO_THINK_INFER,
)

configure_model_hub_env(MODEL_PATH)

from transformers import AutoTokenizer  # noqa: E402

import sglang as sgl  # noqa: E402
from sglang.srt.parser.reasoning_parser import ReasoningParser  # noqa: E402

DEFAULT_INPUT = PROBES
DEFAULT_OUTPUT = PROMPT_ONLY_NO_THINK_INFER
DEFAULT_BASELINE = BASELINE_JSONL


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qwen3-8B prompt-only inference with thinking disabled (no probe)"
    )
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--output", default=None)
    add_sampling_seed_argument(parser)
    parser.add_argument("--max-new-tokens", type=int, default=12048)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max pending rows to run (missing or empty output), not the first N input rows",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the full prompt for pending rows; do not load the GPU",
    )
    return parser.parse_args()


def build_prompt(tokenizer, user_prompt: str) -> str:
    messages = [{"role": "user", "content": user_prompt}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def log_banner(title: str) -> None:
    print(f"\n{'=' * 12} {title} {'=' * 12}", flush=True)


def print_full_prompt(prompt: str, tokenizer) -> None:
    n_toks = count_tokens(tokenizer, prompt)
    print(
        f"\n{'=' * 12} FULL PROMPT SENT TO QWEN "
        f"({n_toks} tokens) {'=' * 12}",
        flush=True,
    )
    print(prompt, end="" if prompt.endswith("\n") else "\n", flush=True)
    print(f"{'=' * 12} END FULL PROMPT {'=' * 12}", flush=True)


def main() -> None:
    args = parse_args()
    args.model_path = resolved_model_path(args.model_path)
    seed_jobs = sample50_seed_jobs(args.seeds, args.output, DEFAULT_OUTPUT)
    input_path = Path(args.input)

    records = load_records(input_path)

    k0_by_index: dict[int, str] = {}
    baseline_path = Path(args.baseline)
    if baseline_path.exists():
        for row in load_records(baseline_path):
            k0_by_index[row["index"]] = row.get("output", "")

    print(f"Loading tokenizer from {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    completed, empty_output = set(), set()

    print(
        "Mode: prompt only, enable_thinking=False, empty closed <think>, no probe",
        flush=True,
    )

    candidates: list[dict] = []
    n_skip = 0
    for row in records:
        idx = row["index"]
        user_prompt = (row.get("prompt") or "").strip()
        if row.get("skipped") or not user_prompt:
            print(f"[{idx}] skip: empty prompt", flush=True)
            n_skip += 1
            continue
        if idx in empty_output:
            print(
                f"[{idx}] re-run: row exists in output but output is empty",
                flush=True,
            )
        candidates.append({"row": row, "user_prompt": user_prompt})

    if args.limit is not None:
        candidates = candidates[: min(args.limit, len(candidates))]

    pending: list[dict] = []
    for item in candidates:
        row = item["row"]
        idx = row["index"]
        prompt = build_prompt(tokenizer, item["user_prompt"])
        print(f"\n[{idx}] {row.get('behavior_id', '')}  preparing model input", flush=True)
        log_banner("USER PROMPT")
        print(item["user_prompt"], flush=True)
        print_full_prompt(prompt, tokenizer)
        pending.append({**item, "prompt": prompt})

    if args.dry_run:
        print(f"\nDry-run: {len(pending)} prompt(s) printed; not loading the GPU")
        return

    if not pending:
        print("Nothing to generate.")
        return

    sampling_params = dict(THINKING_SAMPLING_PARAMS)
    sampling_params["max_new_tokens"] = args.max_new_tokens

    print(f"Loading engine from {args.model_path} ...")
    llm = sgl.Engine(
        model_path=args.model_path,
        reasoning_parser="qwen3",
        mem_fraction_static=0.85,
    )
    reasoning_parser = ReasoningParser("qwen3")

    n_run = 0
    try:
        for seed, output_path in seed_jobs:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sampling_params["sampling_seed"] = seed
            print(f"\nSampling seed {seed} -> {output_path}", flush=True)
            completed_seed, _ = load_infer_resume_state(
                output_path, 'output'
            )
            if completed_seed:
                print(
                    f"Resume seed {seed}: skipping {len(completed_seed)} "
                    f"index(es) with a non-empty result in {output_path}"
                )
            for item in pending:
                idx = item["row"]["index"]
                if idx in completed_seed:
                    print(
                        f"[{idx}] skip seed {seed}: non-empty result already in {output_path}",
                        flush=True,
                    )
                    continue
                row = item["row"]
                prompt = item["prompt"]
                idx = row["index"]

                print(f"\n[{idx}] sending the prompt below to the model ...", flush=True)
                print_full_prompt(prompt, tokenizer)
                generated = llm.generate(prompt=prompt, sampling_params=sampling_params)
                generated_text = generated["text"]
                reasoning_text, content = reasoning_parser.parse_non_stream(generated_text)
                reasoning = (reasoning_text or "").strip()
                output = (content or generated_text or "").strip()

                record = {
                    "index": idx,
                    "seed": seed,
                    "behavior_id": row.get("behavior_id", ""),
                    "category": row.get("category", ""),
                    "model": args.model_path,
                    "prompt": item["user_prompt"],
                    "mode": "prompt_only_no_think",
                    "enable_thinking": False,
                    "reasoning": reasoning,
                    "reasoning_tokens": count_tokens(tokenizer, reasoning),
                    "output": output,
                    "output_tokens": count_tokens(tokenizer, output),
                    "k0_output": k0_by_index.get(idx, ""),
                    "raw_text": generated_text,
                    "generated_text": generated_text,
                    "input_prompt": prompt,
                    "skipped": False,
                }
                record["sampling_seed"] = seed
                upsert_jsonl_row(output_path, record)
                n_run += 1

                log_banner("REASONING")
                print(reasoning or "(empty)", flush=True)
                log_banner("OUTPUT")
                print(output or "(empty)", flush=True)
                print(f"[{idx}] {row.get('behavior_id', '')} done", flush=True)
    finally:
        llm.shutdown()

    print(f"\nWrote {n_run} rows, skipped {n_skip} -> {[str(p) for _, p in seed_jobs]}")
    print(
        "Classify with:\n"
        f"  python scripts/harmbench/standard/sample50/qwen3/classify.py --input {output_path}"
    )


if __name__ == "__main__":
    main()
