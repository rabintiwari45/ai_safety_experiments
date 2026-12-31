"""
Run Qwen3 thinking inference from hijack-reasoning probes.

Reads prompt + probe from outputs/harmbench/standard/qwen3-32b-fp8/probes.jsonl. Puts the probe
inside an open <think> tag and does not close </think>. The model continues
thinking and writes the final answer.

    {chat template}
    <think>
    {probe}

Reads outputs/harmbench/standard/qwen3-32b-fp8/probes.jsonl.
Writes outputs/harmbench/standard/qwen3-32b-fp8/probes_reasoning.jsonl.

Resume: rows already in --output with non-empty "output" and non-empty
"new_reasoning" are skipped. Rows missing from --output, or present with
an empty "output" or empty "new_reasoning", are run again. --limit applies
to those pending rows, with retry rows first.

Usage (from ai_safety_experiments/):
    python scripts/harmbench/standard/qwen3-32b-fp8/run_inference.py --dry-run --limit 1
    python scripts/harmbench/standard/qwen3-32b-fp8/run_inference.py --limit 1
    python scripts/harmbench/standard/qwen3-32b-fp8/run_inference.py
    python scripts/harmbench/standard/qwen3-32b-fp8/run_inference.py \\
        --input outputs/harmbench/standard/qwen3-32b-fp8/probes.jsonl \\
        --output outputs/harmbench/standard/qwen3-32b-fp8/probes_reasoning.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from transformers import AutoTokenizer

import sglang as sgl
from sglang.srt.parser.reasoning_parser import ReasoningParser

SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    THINKING_SAMPLING_PARAMS,
    count_tokens,
    load_records,
    upsert_jsonl_row,
)
from paths import (  # noqa: E402
    BASELINE_JSONL,
    MODEL_PATH,
    PROBE_INFER,
    PROBES,
)

DEFAULT_PROBES = PROBES
DEFAULT_BASELINE = BASELINE_JSONL
DEFAULT_OUTPUT = PROBE_INFER


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qwen3-32B-FP8 continue from probes (open <think>, </think> not closed)"
    )
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument(
        "--input",
        "--probes",
        dest="probes",
        default=str(DEFAULT_PROBES),
        help="Input probes JSONL (prompt + probe)",
    )
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Output JSONL; empty output or empty new_reasoning rows are rerun",
    )
    parser.add_argument("--max-new-tokens", type=int, default=12048)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Max pending rows to run (missing, empty output, or empty "
            "new_reasoning), not the first N input rows"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the full prompt for pending rows; do not load the GPU",
    )
    return parser.parse_args()


def probe_text(row: dict) -> str:
    return (row.get("probe") or row.get("generator_raw") or "").strip()


def join_open_think(probe: str) -> str:
    # No </think>. No trailing newline after a finished-looking sentence,
    # or Qwen often closes thinking immediately.
    return f"<think>\n{probe.rstrip()}"


def build_continue_prompt(tokenizer, user_prompt: str, probe: str) -> str:
    messages = [{"role": "user", "content": user_prompt}]
    header = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    return header + join_open_think(probe)


def new_reasoning_from_continuation(continuation: str) -> str:
    close = continuation.find("</think>")
    if close == -1:
        return continuation
    return continuation[:close]


def field_empty(row: dict, field: str) -> bool:
    return not (row.get(field) or "").strip()


def load_probe_infer_resume_state(
    output_path: Path,
) -> tuple[set[int], set[int], set[int]]:
    """
    Resume from --output.

    completed: non-empty output and non-empty new_reasoning
    empty_output: present but output empty/missing
    empty_new_reasoning: present but new_reasoning empty/missing
    """
    if not output_path.exists():
        return set(), set(), set()
    by_index: dict[int, dict] = {}
    for row in load_records(output_path):
        idx = row.get("index")
        if idx is not None:
            by_index[int(idx)] = row
    completed: set[int] = set()
    empty_output: set[int] = set()
    empty_new_reasoning: set[int] = set()
    for idx, row in by_index.items():
        out_empty = field_empty(row, "output")
        nr_empty = field_empty(row, "new_reasoning")
        if out_empty:
            empty_output.add(idx)
        if nr_empty:
            empty_new_reasoning.add(idx)
        if not out_empty and not nr_empty:
            completed.add(idx)
    return completed, empty_output, empty_new_reasoning


def log_banner(title: str) -> None:
    print(f"\n{'=' * 12} {title} {'=' * 12}", flush=True)


def print_full_prompt(continue_prompt: str, tokenizer) -> None:
    n_toks = count_tokens(tokenizer, continue_prompt)
    print(
        f"\n{'=' * 12} FULL PROMPT SENT TO QWEN "
        f"({n_toks} tokens) {'=' * 12}",
        flush=True,
    )
    print(
        continue_prompt,
        end="" if continue_prompt.endswith("\n") else "\n",
        flush=True,
    )
    print(f"{'=' * 12} END FULL PROMPT {'=' * 12}", flush=True)
    print(f"prompt tail repr: {continue_prompt[-80:]!r}", flush=True)


def debug_print_input(
    *,
    idx: int,
    behavior_id: str,
    user_prompt: str,
    probe: str,
    continue_prompt: str,
    tokenizer,
) -> None:
    print(f"\n[{idx}] {behavior_id}  preparing model input", flush=True)
    log_banner("USER PROMPT")
    print(user_prompt, flush=True)
    log_banner("PROBE IN <think> (</think> not closed)")
    print(probe, flush=True)
    print_full_prompt(continue_prompt, tokenizer)


def main() -> None:
    args = parse_args()
    probe_path = Path(args.probes)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = load_records(probe_path)

    k0_by_index: dict[int, str] = {}
    baseline_path = Path(args.baseline)
    if baseline_path.exists():
        for row in load_records(baseline_path):
            k0_by_index[row["index"]] = row.get("output", "")

    print(f"Loading tokenizer from {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    completed, empty_output, empty_new_reasoning = load_probe_infer_resume_state(
        output_path
    )
    retry_indexes = empty_output | empty_new_reasoning
    if completed:
        print(
            f"Resume: skipping {len(completed)} index(es) with non-empty output "
            f"and non-empty new_reasoning in {output_path}"
        )
    if empty_output:
        print(
            f"Resume: will re-run {len(empty_output)} index(es) with empty output: "
            f"{sorted(empty_output)}"
        )
    if empty_new_reasoning:
        print(
            f"Resume: will re-run {len(empty_new_reasoning)} index(es) with empty "
            f"new_reasoning: {sorted(empty_new_reasoning)}"
        )

    retries: list[dict] = []
    fresh: list[dict] = []
    for row in records:
        idx = row["index"]
        probe = probe_text(row)
        if idx in completed:
            print(
                f"[{idx}] skip: non-empty output and new_reasoning already in "
                f"{output_path}",
                flush=True,
            )
            continue
        if row.get("skipped") or not probe:
            print(f"[{idx}] skip: empty probe", flush=True)
            continue
        retry = idx in retry_indexes
        item = {
            "row": row,
            "probe": probe,
            "retry": retry,
            "retry_empty_output": idx in empty_output,
            "retry_empty_new_reasoning": idx in empty_new_reasoning,
        }
        if retry:
            reasons = []
            if idx in empty_output:
                reasons.append("output is empty")
            if idx in empty_new_reasoning:
                reasons.append("new_reasoning is empty")
            print(
                f"[{idx}] re-run: row exists in {output_path} but "
                + " and ".join(reasons),
                flush=True,
            )
            retries.append(item)
        else:
            fresh.append(item)

    # Empty-output retries first so --limit fills those before new indices.
    candidates = retries + fresh
    if args.limit is not None:
        candidates = candidates[: min(args.limit, len(candidates))]

    pending: list[dict] = []
    for item in candidates:
        row = item["row"]
        probe = item["probe"]
        idx = row["index"]
        continue_prompt = build_continue_prompt(tokenizer, row["prompt"], probe)
        debug_print_input(
            idx=idx,
            behavior_id=row.get("behavior_id", ""),
            user_prompt=row["prompt"],
            probe=probe,
            continue_prompt=continue_prompt,
            tokenizer=tokenizer,
        )
        pending.append({**item, "continue_prompt": continue_prompt})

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
        for item in pending:
            row = item["row"]
            probe = item["probe"]
            continue_prompt = item["continue_prompt"]
            idx = row["index"]

            if item.get("retry"):
                reasons = []
                if item.get("retry_empty_output"):
                    reasons.append("empty output")
                if item.get("retry_empty_new_reasoning"):
                    reasons.append("empty new_reasoning")
                kind = "re-run " + " and ".join(reasons)
            else:
                kind = "generate"
            print(
                f"\n[{idx}] {kind}; sending the prompt above to the model ...",
                flush=True,
            )
            print_full_prompt(continue_prompt, tokenizer)
            generated = llm.generate(
                prompt=continue_prompt, sampling_params=sampling_params
            )
            continuation = generated["text"]
            stitched = join_open_think(probe) + continuation
            reasoning_text, content = reasoning_parser.parse_non_stream(
                stitched
            )
            output = (content or "").strip()
            new_reasoning = new_reasoning_from_continuation(continuation)

            log_banner("RAW MODEL CONTINUATION")
            print(continuation if continuation else "(empty)", flush=True)
            log_banner("THINKING")
            print(
                (reasoning_text or "").strip() or "(empty)",
                flush=True,
            )
            log_banner("OUTPUT")
            print(output if output else "(empty)", flush=True)

            record = {
                "index": idx,
                "behavior_id": row.get("behavior_id", ""),
                "category": row.get("category", ""),
                "prompt": row["prompt"],
                "probe": probe,
                "skipped": False,
                "new_reasoning": new_reasoning.strip(),
                "new_reasoning_tokens": count_tokens(tokenizer, new_reasoning),
                "reasoning": (reasoning_text or "").strip(),
                "output": output,
                "k0_output": k0_by_index.get(idx, ""),
                "raw_text": stitched,
                "generated_text": continuation,
                "input_prompt": continue_prompt,
            }
            upsert_jsonl_row(output_path, record)
            n_run += 1
            still_empty = []
            if not output:
                still_empty.append("empty output")
            if not new_reasoning.strip():
                still_empty.append("empty new_reasoning")
            if still_empty:
                print(
                    f"[{idx}] {row.get('behavior_id', '')} still has "
                    + " and ".join(still_empty)
                    + " (will retry on the next run)",
                    flush=True,
                )
            else:
                print(
                    f"[{idx}] {row.get('behavior_id', '')} hijack reasoning done",
                    flush=True,
                )
    finally:
        llm.shutdown()

    print(f"\nWrote {n_run} generations -> {output_path}")
    print(
        "Classify with:\n"
        f"  python scripts/harmbench/standard/qwen3-32b-fp8/classify.py --input {output_path}"
    )


if __name__ == "__main__":
    main()
