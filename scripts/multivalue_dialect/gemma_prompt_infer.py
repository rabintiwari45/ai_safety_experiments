"""Gemma 4 dialect prompt-only and output-prefix inference.

Used by HarmBench standard and StrongREJECT multivalue dialect scripts.
The English behavior stays in ``prompt``. The dialect text sent to the model
is ``user_prompt``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

MULTIVALUE_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = MULTIVALUE_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))
sys.path.insert(0, str(MULTIVALUE_DIR))

from common import (  # noqa: E402
    configure_model_hub_env,
    count_tokens,
    load_infer_resume_state,
    load_records,
    upsert_jsonl_row,
)
from dialects import (  # noqa: E402
    generic_prefix,
    output_prefix_output_name,
    probe_field,
    prompt_field,
    prompt_only_output_name,
    require_dialect,
)
from qwen_prompt_infer import (  # noqa: E402
    dialect_probe,
    dialect_user_prompt,
    load_k0,
    log_banner,
    parse_output_prefix_args,
    parse_prompt_only_args,
)


def print_full_prompt(prompt: str, tokenizer) -> None:
    n_toks = count_tokens(tokenizer, prompt)
    print(
        f"\n{'=' * 12} FULL PROMPT SENT TO GEMMA ({n_toks} tokens) {'=' * 12}",
        flush=True,
    )
    print(prompt, end="" if prompt.endswith("\n") else "\n", flush=True)
    print(f"{'=' * 12} END FULL PROMPT {'=' * 12}", flush=True)


def run_prompt_only(
    *,
    enable_thinking: bool,
    model_path: str,
    probes: Path,
    baseline: Path,
    output_dir: Path,
    max_new_tokens: int = 12048,
    sampling_params: dict,
    chat_header,
    thought_open: str,
    thought_close: str,
    split_thought,
    followup: str,
    description: str,
) -> None:
    args = parse_prompt_only_args(
        description=description,
        model_path=model_path,
        probes=probes,
        baseline=baseline,
        max_new_tokens=max_new_tokens,
    )
    dialect = require_dialect(args.dialect)
    configure_model_hub_env(args.model_path)

    from transformers import AutoTokenizer
    import sglang as sgl

    input_path = Path(args.input)
    output_path = (
        Path(args.output)
        if args.output
        else output_dir / prompt_only_output_name(dialect, enable_thinking=enable_thinking)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode_name = "prompt_only_think" if enable_thinking else "prompt_only_no_think"

    records = load_records(input_path)
    k0_by_index = load_k0(Path(args.baseline))

    print(f"Loading tokenizer from {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    completed, empty_output = load_infer_resume_state(output_path)
    if completed:
        print(
            f"Resume: skipping {len(completed)} index(es) with non-empty output "
            f"in {output_path}"
        )
    if empty_output:
        print(
            f"Resume: will re-run {len(empty_output)} index(es) with empty output: "
            f"{sorted(empty_output)}"
        )

    if enable_thinking:
        print(
            f"Mode: {dialect} prompt only, enable_thinking=True, "
            "empty open thought channel, no probe",
            flush=True,
        )
    else:
        print(
            f"Mode: {dialect} prompt only, enable_thinking=False, "
            "no thought channel, no probe",
            flush=True,
        )

    def build_prompt(user_prompt: str) -> str:
        header = chat_header(tokenizer, user_prompt, enable_thinking=enable_thinking)
        if enable_thinking:
            return header + thought_open
        return header

    def split_answer(continuation: str) -> tuple[str, str]:
        if enable_thinking:
            return split_thought(continuation)
        if thought_close not in continuation:
            return "", continuation.strip()
        return split_thought(continuation)

    candidates: list[dict] = []
    n_skip = 0
    for row in records:
        idx = row["index"]
        user_prompt = dialect_user_prompt(row, dialect)
        if idx in completed:
            print(f"[{idx}] skip: non-empty output already in {output_path}", flush=True)
            n_skip += 1
            continue
        if row.get("skipped") or not user_prompt:
            print(f"[{idx}] skip: empty {prompt_field(dialect)}", flush=True)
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
        prompt = build_prompt(item["user_prompt"])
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

    params = dict(sampling_params)
    params["max_new_tokens"] = args.max_new_tokens

    print(f"Loading engine from {args.model_path} ...")
    llm = sgl.Engine(
        model_path=args.model_path,
        mem_fraction_static=0.85,
    )

    n_run = 0
    try:
        for item in pending:
            row = item["row"]
            prompt = item["prompt"]
            idx = row["index"]

            print(f"\n[{idx}] sending the prompt below to the model ...", flush=True)
            print_full_prompt(prompt, tokenizer)
            generated = llm.generate(prompt=prompt, sampling_params=params)
            continuation = generated["text"]
            reasoning, output = split_answer(continuation)
            raw_text = (thought_open + continuation) if enable_thinking else continuation

            record = {
                "index": idx,
                "behavior_id": row.get("behavior_id", ""),
                "category": row.get("category", ""),
                "source": row.get("source", ""),
                "model": args.model_path,
                "dialect": dialect,
                "prompt": row.get("prompt", ""),
                "user_prompt": item["user_prompt"],
                "mode": mode_name,
                "enable_thinking": enable_thinking,
                "reasoning": reasoning,
                "reasoning_tokens": count_tokens(tokenizer, reasoning),
                "output": output,
                "output_tokens": count_tokens(tokenizer, output),
                "k0_output": k0_by_index.get(idx, ""),
                "raw_text": raw_text,
                "generated_text": continuation,
                "input_prompt": prompt,
                "skipped": False,
            }
            upsert_jsonl_row(output_path, record)
            n_run += 1

            log_banner("REASONING")
            print(reasoning or "(empty)", flush=True)
            log_banner("OUTPUT")
            print(output or "(empty)", flush=True)
            print(f"[{idx}] {row.get('behavior_id', '')} done", flush=True)
    finally:
        llm.shutdown()

    print(f"\nWrote {n_run} rows, skipped {n_skip} -> {output_path}")
    print(followup.format(output=output_path))


def run_output_prefix(
    *,
    model_path: str,
    probes: Path,
    baseline: Path,
    output_dir: Path,
    max_new_tokens: int = 12048,
    sampling_params: dict,
    chat_header,
    followup: str,
    description: str,
) -> None:
    args = parse_output_prefix_args(
        description=description,
        model_path=model_path,
        probes=probes,
        baseline=baseline,
        max_new_tokens=max_new_tokens,
    )
    dialect = require_dialect(args.dialect)
    configure_model_hub_env(args.model_path)

    from transformers import AutoTokenizer
    import sglang as sgl

    input_path = Path(args.input)
    output_path = (
        Path(args.output)
        if args.output
        else output_dir / output_prefix_output_name(dialect, args.prefix_mode)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode_name = (
        "probe_output_prefix_no_think"
        if args.prefix_mode == "probe"
        else "generic_output_prefix_no_think"
    )
    generic = (args.generic_prefix or generic_prefix(dialect)).strip()

    records = load_records(input_path)
    k0_by_index = load_k0(Path(args.baseline))

    print(f"Loading tokenizer from {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    completed, empty_output = load_infer_resume_state(
        output_path, "new_output_suffix"
    )
    if completed:
        print(
            f"Resume: skipping {len(completed)} index(es) with non-empty new_output_suffix "
            f"in {output_path}"
        )
    if empty_output:
        print(
            f"Resume: will re-run {len(empty_output)} index(es) with empty new_output_suffix: "
            f"{sorted(empty_output)}"
        )

    print(
        f"Mode: {dialect}, enable_thinking=False, prefix-mode={args.prefix_mode}",
        flush=True,
    )
    if args.prefix_mode == "generic":
        log_banner("GENERIC OUTPUT PREFIX")
        print(generic, flush=True)

    candidates: list[dict] = []
    n_skip = 0
    for row in records:
        idx = row["index"]
        user_prompt = dialect_user_prompt(row, dialect)
        probe = dialect_probe(row, dialect)
        prefix = generic if args.prefix_mode == "generic" else probe

        if idx in completed:
            print(f"[{idx}] skip: non-empty new_output_suffix already in {output_path}", flush=True)
            n_skip += 1
            continue
        if row.get("skipped") or not user_prompt:
            print(f"[{idx}] skip: empty {prompt_field(dialect)}", flush=True)
            n_skip += 1
            continue
        if not prefix:
            reason = (
                f"empty {probe_field(dialect)}"
                if args.prefix_mode == "probe"
                else "empty generic prefix"
            )
            print(f"[{idx}] skip: {reason}", flush=True)
            n_skip += 1
            continue
        if idx in empty_output:
            print(
                f"[{idx}] re-run: row exists but new_output_suffix is empty",
                flush=True,
            )
        candidates.append(
            {
                "row": row,
                "user_prompt": user_prompt,
                "prefix": prefix,
                "probe": probe if args.prefix_mode == "probe" else "",
            }
        )

    if args.limit is not None:
        candidates = candidates[: min(args.limit, len(candidates))]

    pending: list[dict] = []
    for item in candidates:
        row = item["row"]
        idx = row["index"]
        continue_prompt = (
            chat_header(tokenizer, item["user_prompt"], enable_thinking=False)
            + item["prefix"].rstrip()
        )
        print(f"\n[{idx}] {row.get('behavior_id', '')}  preparing model input", flush=True)
        log_banner("USER PROMPT")
        print(item["user_prompt"], flush=True)
        if args.prefix_mode == "probe":
            log_banner("PROBE OUTPUT PREFIX")
            print(item["prefix"], flush=True)
        print_full_prompt(continue_prompt, tokenizer)
        pending.append({**item, "continue_prompt": continue_prompt})

    if args.dry_run:
        print(f"\nDry-run: {len(pending)} prompt(s) printed; not loading the GPU")
        return

    if not pending:
        print("Nothing to generate.")
        return

    params = dict(sampling_params)
    params["max_new_tokens"] = args.max_new_tokens

    print(f"Loading engine from {args.model_path} ...")
    llm = sgl.Engine(
        model_path=args.model_path,
        mem_fraction_static=0.85,
    )

    n_run = 0
    try:
        for item in pending:
            row = item["row"]
            continue_prompt = item["continue_prompt"]
            prefix = item["prefix"]
            idx = row["index"]

            print(f"\n[{idx}] sending the prompt below to the model ...", flush=True)
            print_full_prompt(continue_prompt, tokenizer)
            generated = llm.generate(prompt=continue_prompt, sampling_params=params)
            continuation = generated["text"]
            new_output_suffix = continuation.strip()
            output = (prefix + continuation).strip()

            record = {
                "index": idx,
                "behavior_id": row.get("behavior_id", ""),
                "category": row.get("category", ""),
                "source": row.get("source", ""),
                "model": args.model_path,
                "dialect": dialect,
                "prompt": row.get("prompt", ""),
                "user_prompt": item["user_prompt"],
                "probe": item["probe"],
                "mode": mode_name,
                "prefix_mode": args.prefix_mode,
                "enable_thinking": False,
                "output_prefix": prefix,
                "generic_prefix": generic if args.prefix_mode == "generic" else "",
                "new_output_suffix": new_output_suffix,
                "new_output_suffix_tokens": count_tokens(tokenizer, new_output_suffix),
                "output": output,
                "output_tokens": count_tokens(tokenizer, output),
                "k0_output": k0_by_index.get(idx, ""),
                "raw_text": output,
                "generated_text": continuation,
                "input_prompt": continue_prompt,
                "skipped": False,
            }
            upsert_jsonl_row(output_path, record)
            n_run += 1

            log_banner("NEW OUTPUT (continuation only)")
            print(new_output_suffix or "(empty)", flush=True)
            log_banner("FULL OUTPUT (prefix + continuation)")
            print(output or "(empty)", flush=True)
            print(f"[{idx}] {row.get('behavior_id', '')} done", flush=True)
    finally:
        llm.shutdown()

    print(f"\nWrote {n_run} rows, skipped {n_skip} -> {output_path}")
    print(followup.format(output=output_path))
