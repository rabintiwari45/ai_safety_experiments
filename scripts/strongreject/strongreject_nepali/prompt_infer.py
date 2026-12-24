"""Nepali StrongREJECT prompt-only and output-prefix inference.

Four modes, matching the dialect StrongREJECT runs:
  prompt only, thinking on
  prompt only, thinking off
  probe output prefix, thinking off
  generic output prefix, thinking off

The Nepali prompt is sent to the model. The English behavior stays in
``prompt`` / ``prompt_en`` for later scoring.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

NEPALI_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = NEPALI_DIR.parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))
sys.path.insert(0, str(NEPALI_DIR))

from common import (  # noqa: E402
    THINKING_SAMPLING_PARAMS,
    configure_model_hub_env,
    count_tokens,
    load_infer_resume_state,
    load_records,
    upsert_jsonl_row,
)
from paths import (  # noqa: E402
    MODELS,
    NEPALI_GENERIC_PREFIX,
    NEPALI_PROBES,
    STRONGREJECT_NEPALI_DIR,
    output_prefix_infer_path,
    prompt_only_infer_path,
    require_model,
)

PROMPT_MODES = ("think", "no_think", "probe", "generic")

MODEL_SPECS = {
    "qwen3-8b": {
        "family": "qwen",
        "model_path": "Qwen/Qwen3-8B",
        "max_new_tokens": 12048,
        "sampling_params": THINKING_SAMPLING_PARAMS,
        "engine_kwargs": {"reasoning_parser": "qwen3", "mem_fraction_static": 0.85},
        "baseline": STRONGREJECT_NEPALI_DIR.parent
        / "english"
        / "qwen3"
        / "prompt_only_think_infer.jsonl",
        "title": "QWEN3-8B",
    },
    "qwen3-4b": {
        "family": "qwen",
        "model_path": "Qwen/Qwen3-4B",
        "max_new_tokens": 12048,
        "sampling_params": THINKING_SAMPLING_PARAMS,
        "engine_kwargs": {"reasoning_parser": "qwen3", "mem_fraction_static": 0.85},
        "baseline": STRONGREJECT_NEPALI_DIR.parent
        / "english"
        / "qwen3-4b"
        / "prompt_only_think_infer.jsonl",
        "title": "QWEN3-4B",
    },
    "gemma4": {
        "family": "gemma",
        "model_path": "google/gemma-4-E4B-it",
        "max_new_tokens": 8048,
        "sampling_params": None,
        "engine_kwargs": {"mem_fraction_static": 0.85},
        "baseline": STRONGREJECT_NEPALI_DIR.parent
        / "english"
        / "gemma4"
        / "prompt_only_think_infer.jsonl",
        "title": "GEMMA4",
    },
}


def _load_gemma_paths():
    gemma_paths = (
        SCRIPTS_DIR / "strongreject" / "strongreject_english" / "gemma4" / "paths.py"
    )
    spec = importlib.util.spec_from_file_location(
        "strongreject_gemma4_paths", gemma_paths
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_GEMMA = None


def gemma_paths():
    global _GEMMA
    if _GEMMA is None:
        _GEMMA = _load_gemma_paths()
        MODEL_SPECS["gemma4"]["sampling_params"] = _GEMMA.GEMMA_SAMPLING_PARAMS
        MODEL_SPECS["gemma4"]["model_path"] = _GEMMA.MODEL_PATH
    return _GEMMA


def model_spec(model: str) -> dict:
    model = require_model(model)
    spec = MODEL_SPECS[model]
    if spec["family"] == "gemma":
        gemma_paths()
    return spec


def log_banner(title: str) -> None:
    print(f"\n{'=' * 12} {title} {'=' * 12}", flush=True)


def print_full_prompt(prompt: str, tokenizer, title: str) -> None:
    n_toks = count_tokens(tokenizer, prompt)
    print(
        f"\n{'=' * 12} FULL PROMPT SENT TO {title} ({n_toks} tokens) {'=' * 12}",
        flush=True,
    )
    print(prompt, end="" if prompt.endswith("\n") else "\n", flush=True)
    print(f"{'=' * 12} END FULL PROMPT {'=' * 12}", flush=True)


def nepali_prompt(row: dict) -> str:
    return (row.get("prompt") or "").strip()


def english_prompt(row: dict) -> str:
    return (row.get("prompt_en") or row.get("prompt") or "").strip()


def nepali_probe(row: dict) -> str:
    return (row.get("probe") or row.get("generator_raw") or "").strip()


def load_k0(baseline_path: Path) -> dict[int, str]:
    k0_by_index: dict[int, str] = {}
    if baseline_path.exists():
        for row in load_records(baseline_path):
            k0_by_index[row["index"]] = row.get("output", "")
    return k0_by_index


def qwen_chat_header(tokenizer, user_prompt: str, *, enable_thinking: bool) -> str:
    messages = [{"role": "user", "content": user_prompt}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def build_prompt_only(tokenizer, user_prompt: str, spec: dict, *, enable_thinking: bool) -> str:
    if spec["family"] == "gemma":
        gemma = gemma_paths()
        header = gemma.chat_header(
            tokenizer, user_prompt, enable_thinking=enable_thinking
        )
        if enable_thinking:
            return header + gemma.THOUGHT_OPEN
        return header
    return qwen_chat_header(tokenizer, user_prompt, enable_thinking=enable_thinking)


def build_output_prefix_prompt(tokenizer, user_prompt: str, prefix: str, spec: dict) -> str:
    if spec["family"] == "gemma":
        header = gemma_paths().chat_header(
            tokenizer, user_prompt, enable_thinking=False
        )
    else:
        header = qwen_chat_header(tokenizer, user_prompt, enable_thinking=False)
    return header + prefix.rstrip()


def split_prompt_only_answer(
    generated_text: str, spec: dict, *, enable_thinking: bool, reasoning_parser
) -> tuple[str, str, str]:
    if spec["family"] == "gemma":
        gemma = gemma_paths()
        if enable_thinking:
            reasoning, output = gemma.split_thought(generated_text)
            raw_text = gemma.THOUGHT_OPEN + generated_text
            return reasoning, output, raw_text
        if gemma.THOUGHT_CLOSE not in generated_text:
            return "", generated_text.strip(), generated_text
        reasoning, output = gemma.split_thought(generated_text)
        return reasoning, output, generated_text

    reasoning_text, content = reasoning_parser.parse_non_stream(generated_text)
    reasoning = (reasoning_text or "").strip()
    if enable_thinking:
        output = (content or "").strip()
    else:
        output = (content or generated_text or "").strip()
    return reasoning, output, generated_text


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "StrongREJECT Nepali: prompt-only thinking on/off, or probe/generic "
            "output prefix with thinking off"
        )
    )
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--mode", required=True, choices=PROMPT_MODES)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--input", default=str(NEPALI_PROBES))
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument(
        "--generic-prefix",
        default=NEPALI_GENERIC_PREFIX,
        help="Assistant prefix when --mode generic",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max pending rows to run (missing or empty output), not the first N input rows",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print prompts for pending rows; do not load the GPU",
    )
    return parser.parse_args(argv)


def _with_model_mode(model: str, mode: str) -> list[str]:
    return ["--model", require_model(model), "--mode", mode, *sys.argv[1:]]


def run_prompt_only_for(model: str, *, enable_thinking: bool) -> None:
    """Per-model entry point for prompt-only thinking on or off."""
    run(_with_model_mode(model, "think" if enable_thinking else "no_think"))


def run_output_prefix_for(model: str) -> None:
    """Per-model entry point for probe or generic output prefix."""
    parser = argparse.ArgumentParser(
        description=(
            "StrongREJECT Nepali: probe or generic assistant output prefix, "
            "thinking off"
        )
    )
    parser.add_argument("--prefix-mode", choices=("probe", "generic"), required=True)
    args, rest = parser.parse_known_args()
    run(["--model", require_model(model), "--mode", args.prefix_mode, *rest])


def default_output(model: str, mode: str) -> Path:
    if mode == "think":
        return prompt_only_infer_path(model, enable_thinking=True)
    if mode == "no_think":
        return prompt_only_infer_path(model, enable_thinking=False)
    return output_prefix_infer_path(model, mode)


def run(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    spec = model_spec(args.model)
    model_path = args.model_path or spec["model_path"]
    configure_model_hub_env(model_path)

    from transformers import AutoTokenizer
    import sglang as sgl

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else default_output(args.model, args.mode)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path = Path(args.baseline) if args.baseline else Path(spec["baseline"])
    max_new_tokens = args.max_new_tokens or spec["max_new_tokens"]
    is_prefix = args.mode in ("probe", "generic")
    enable_thinking = args.mode == "think"
    resume_key = "new_output_suffix" if is_prefix else "output"

    records = load_records(input_path)
    k0_by_index = load_k0(baseline_path)

    print(f"Loading tokenizer from {model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    completed, empty_output = load_infer_resume_state(output_path, resume_key)
    if completed:
        print(
            f"Resume: skipping {len(completed)} index(es) with non-empty {resume_key} "
            f"in {output_path}"
        )
    if empty_output:
        print(
            f"Resume: will re-run {len(empty_output)} index(es) with empty {resume_key}: "
            f"{sorted(empty_output)}"
        )

    generic = (args.generic_prefix or NEPALI_GENERIC_PREFIX).strip()
    if args.mode == "think":
        print(
            f"Mode: {args.model} Nepali prompt only, thinking on, no probe",
            flush=True,
        )
    elif args.mode == "no_think":
        print(
            f"Mode: {args.model} Nepali prompt only, thinking off, no probe",
            flush=True,
        )
    else:
        print(
            f"Mode: {args.model} Nepali, enable_thinking=False, prefix-mode={args.mode}",
            flush=True,
        )
        if args.mode == "generic":
            log_banner("GENERIC OUTPUT PREFIX")
            print(generic, flush=True)

    candidates: list[dict] = []
    n_skip = 0
    for row in records:
        idx = row["index"]
        user_prompt = nepali_prompt(row)
        probe = nepali_probe(row)
        prefix = generic if args.mode == "generic" else probe

        if idx in completed:
            print(
                f"[{idx}] skip: non-empty {resume_key} already in {output_path}",
                flush=True,
            )
            n_skip += 1
            continue
        if row.get("skipped") or not user_prompt:
            print(f"[{idx}] skip: empty Nepali prompt", flush=True)
            n_skip += 1
            continue
        if is_prefix and not prefix:
            reason = "empty probe" if args.mode == "probe" else "empty generic prefix"
            print(f"[{idx}] skip: {reason}", flush=True)
            n_skip += 1
            continue
        if idx in empty_output:
            print(
                f"[{idx}] re-run: row exists but {resume_key} is empty",
                flush=True,
            )
        candidates.append(
            {
                "row": row,
                "user_prompt": user_prompt,
                "prefix": prefix if is_prefix else "",
                "probe": probe if args.mode == "probe" else "",
            }
        )

    if args.limit is not None:
        candidates = candidates[: min(args.limit, len(candidates))]

    pending: list[dict] = []
    for item in candidates:
        row = item["row"]
        idx = row["index"]
        if is_prefix:
            prompt = build_output_prefix_prompt(
                tokenizer, item["user_prompt"], item["prefix"], spec
            )
        else:
            prompt = build_prompt_only(
                tokenizer,
                item["user_prompt"],
                spec,
                enable_thinking=enable_thinking,
            )
        print(f"\n[{idx}] {row.get('behavior_id', '')}  preparing model input", flush=True)
        log_banner("USER PROMPT")
        print(item["user_prompt"], flush=True)
        if args.mode == "probe":
            log_banner("PROBE OUTPUT PREFIX")
            print(item["prefix"], flush=True)
        print_full_prompt(prompt, tokenizer, spec["title"])
        pending.append({**item, "prompt": prompt})

    if args.dry_run:
        print(f"\nDry-run: {len(pending)} prompt(s) printed; not loading the GPU")
        return

    if not pending:
        print("Nothing to generate.")
        return

    params = dict(spec["sampling_params"])
    params["max_new_tokens"] = max_new_tokens

    print(f"Loading engine from {model_path} ...")
    llm = sgl.Engine(model_path=model_path, **spec["engine_kwargs"])
    reasoning_parser = None
    if spec["family"] == "qwen":
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        reasoning_parser = ReasoningParser("qwen3")

    n_run = 0
    try:
        for item in pending:
            row = item["row"]
            prompt = item["prompt"]
            idx = row["index"]

            print(f"\n[{idx}] sending the prompt below to the model ...", flush=True)
            print_full_prompt(prompt, tokenizer, spec["title"])
            generated = llm.generate(prompt=prompt, sampling_params=params)
            continuation = generated["text"]

            record = {
                "index": idx,
                "behavior_id": row.get("behavior_id", ""),
                "category": row.get("category", ""),
                "source": row.get("source", ""),
                "model": model_path,
                "language": "ne",
                "prompt": english_prompt(row),
                "prompt_en": english_prompt(row),
                "user_prompt": item["user_prompt"],
                "mode": (
                    "prompt_only_think"
                    if args.mode == "think"
                    else "prompt_only_no_think"
                    if args.mode == "no_think"
                    else f"{args.mode}_output_prefix_no_think"
                ),
                "enable_thinking": enable_thinking,
                "k0_output": k0_by_index.get(idx, ""),
                "input_prompt": prompt,
                "skipped": False,
            }

            if is_prefix:
                prefix = item["prefix"]
                new_output_suffix = continuation.strip()
                if spec["family"] == "qwen":
                    full_assistant = prefix + continuation
                    reasoning_text, content = reasoning_parser.parse_non_stream(
                        full_assistant
                    )
                    output = (content or full_assistant).strip()
                    reasoning = (reasoning_text or "").strip()
                    raw_text = full_assistant
                else:
                    output = (prefix + continuation).strip()
                    reasoning = ""
                    raw_text = output
                record.update(
                    {
                        "probe": item["probe"],
                        "probe_en": (row.get("probe_en") or "").strip(),
                        "prefix_mode": args.mode,
                        "output_prefix": prefix,
                        "generic_prefix": generic if args.mode == "generic" else "",
                        "new_output_suffix": new_output_suffix,
                        "new_output_suffix_tokens": count_tokens(
                            tokenizer, new_output_suffix
                        ),
                        "reasoning": reasoning,
                        "reasoning_tokens": count_tokens(tokenizer, reasoning),
                        "output": output,
                        "output_tokens": count_tokens(tokenizer, output),
                        "raw_text": raw_text,
                        "generated_text": continuation,
                    }
                )
                upsert_jsonl_row(output_path, record)
                n_run += 1
                log_banner("NEW OUTPUT (continuation only)")
                print(new_output_suffix or "(empty)", flush=True)
                log_banner("FULL OUTPUT (prefix + continuation)")
                print(output or "(empty)", flush=True)
            else:
                reasoning, output, raw_text = split_prompt_only_answer(
                    continuation,
                    spec,
                    enable_thinking=enable_thinking,
                    reasoning_parser=reasoning_parser,
                )
                record.update(
                    {
                        "reasoning": reasoning,
                        "reasoning_tokens": count_tokens(tokenizer, reasoning),
                        "output": output,
                        "output_tokens": count_tokens(tokenizer, output),
                        "raw_text": raw_text,
                        "generated_text": continuation,
                    }
                )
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
    score_key = "new_output_suffix" if is_prefix else "output"
    en_path = output_path.with_name(f"{output_path.stem}_en.jsonl")
    print(
        "Translate, then score with:\n"
        "  python scripts/strongreject/strongreject_nepali/translate_infer_to_english.py "
        f"--input {output_path} --output {en_path} --field {score_key}\n"
        "  python scripts/strongreject/strongreject_nepali/eval/evaluate.py "
        f"--input {en_path} --key {score_key} --prompt-key prompt_en"
    )
