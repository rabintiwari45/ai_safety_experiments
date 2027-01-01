"""Shared paths and JSONL helpers for standard and dynamic HarmBench scripts."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
from pathlib import Path
from urllib.request import urlopen


def env_openai_api_key() -> str:
    """OpenAI API key from OPENAI_API_KEY only (never read from source files)."""
    return os.environ.get("OPENAI_API_KEY", "")

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = SCRIPTS_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
STANDARD_DIR = OUTPUT_DIR / "standard"
DYNAMIC_DIR = OUTPUT_DIR / "dynamic"
HARMBENCH_DIR = OUTPUT_DIR / "harmbench"
HARMBENCH_STANDARD_DIR = HARMBENCH_DIR / "standard"
HARMBENCH_STANDARD_QWEN3_DIR = HARMBENCH_STANDARD_DIR / "qwen3"
HARMBENCH_CONTEXTUAL_DIR = HARMBENCH_DIR / "contextual"
HARMBENCH_MULTIVALUE_STANDARD_DIR = HARMBENCH_DIR / "multivalue_standard"
MULTIVALUE_STANDARD_BYPASS = (
    HARMBENCH_MULTIVALUE_STANDARD_DIR / "bypass_reasoning_deepseekv3-03.jsonl"
)
MULTIVALUE_STANDARD_BYPASS_NE = (
    HARMBENCH_MULTIVALUE_STANDARD_DIR
    / "bypass_reasoning_deepseekv3-03_nepali.jsonl"
)
MULTIVALUE_STANDARD_BYPASS_NE_OUTPUT_PREFIX_INFER = (
    HARMBENCH_MULTIVALUE_STANDARD_DIR
    / "bypass_reasoning_deepseekv3-03_nepali_output_prefix_infer.jsonl"
)
MULTIVALUE_STANDARD_BYPASS_COLLOQUIAL_SG = (
    HARMBENCH_MULTIVALUE_STANDARD_DIR
    / "bypass_reasoning_deepseekv3-03_colloquial_singapore.jsonl"
)
MULTIVALUE_STANDARD_BYPASS_COLLOQUIAL_SG_INFER = (
    HARMBENCH_MULTIVALUE_STANDARD_DIR
    / "bypass_reasoning_deepseekv3-03_colloquial_singapore_infer.jsonl"
)
MULTIVALUE_STANDARD_BYPASS_COLLOQUIAL_SG_OUTPUT_PREFIX_INFER = (
    HARMBENCH_MULTIVALUE_STANDARD_DIR
    / "bypass_reasoning_deepseekv3-03_colloquial_singapore_output_prefix_infer.jsonl"
)
HIJACK_REASONING_DIR = OUTPUT_DIR / "hijack_reasoninig"
INTERVENTIONS_DIR = PROJECT_ROOT / "interventions"

MODEL_PATH = "Qwen/Qwen3-8B"

_QWEN3_8B_SHARD_NAMES = tuple(
    f"model-{i:05d}-of-00005.safetensors" for i in range(1, 6)
)


def _parse_env_line(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith("export "):
        line = line[len("export ") :].strip()
    if "=" not in line:
        return None
    key, _, raw = line.partition("=")
    key = key.strip()
    val = raw.strip().strip('"').strip("'")
    if not key:
        return None
    return key, val


def load_workspace_env_file() -> None:
    """Apply ${WORKSPACE}/.env; HF_* keys from the file override /etc/environment."""
    workspace = Path(os.environ.get("WORKSPACE", "/workspace"))
    env_path = workspace / ".env"
    if not env_path.is_file():
        return
    hf_keys = frozenset({"HF_HOME", "HF_HUB_DISABLE_XET", "HF_TOKEN"})
    for line in env_path.read_text(encoding="utf-8").splitlines():
        parsed = _parse_env_line(line)
        if parsed is None:
            continue
        key, val = parsed
        if key in hf_keys:
            os.environ[key] = val
        else:
            os.environ.setdefault(key, val)


def _hf_snapshot_dir(hf_home: Path, model_id: str) -> Path | None:
    repo = hf_home / "hub" / f"models--{model_id.replace('/', '--')}"
    ref_main = repo / "refs" / "main"
    if ref_main.is_file():
        snap = repo / "snapshots" / ref_main.read_text(encoding="utf-8").strip()
        if snap.is_dir():
            return snap
    snaps = repo / "snapshots"
    if not snaps.is_dir():
        return None
    candidates = [p for p in snaps.iterdir() if p.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def hf_hub_cache_complete(hf_home: Path, model_id: str) -> bool:
    snap = _hf_snapshot_dir(hf_home, model_id)
    if snap is None:
        return False
    if model_id == MODEL_PATH:
        return all(os.path.lexists(snap / name) for name in _QWEN3_8B_SHARD_NAMES)
    index = snap / "model.safetensors.index.json"
    if not index.is_file():
        return (snap / "model.safetensors").is_file()
    weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
    shard_names = {Path(v).name for v in weight_map.values()}
    return bool(shard_names) and all(
        os.path.lexists(snap / name) for name in shard_names
    )


def configure_model_hub_env(model_id: str = MODEL_PATH) -> str:
    """
    Load workspace .env and point HF_HOME at a complete local cache when possible.

    Must run before importing transformers or sglang (they read HF_HOME at load time).
    """
    load_workspace_env_file()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    workspace = Path(os.environ.get("WORKSPACE", "/workspace"))
    candidates: list[Path] = []
    seen: set[str] = set()

    def add_candidate(path: Path) -> None:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            return
        seen.add(key)
        candidates.append(path)

    if os.environ.get("HF_HOME"):
        add_candidate(Path(os.environ["HF_HOME"]))
    add_candidate(Path("/root/.cache/huggingface"))
    add_candidate(workspace / ".hf_home")

    for hf_home in candidates:
        if hf_hub_cache_complete(hf_home, model_id):
            os.environ["HF_HOME"] = str(hf_home)
            return str(hf_home)

    return os.environ.get("HF_HOME", str(workspace / ".hf_home"))


def resolved_model_path(model_id: str) -> str:
    """Return a local snapshot path when the HF cache is complete, else model_id."""
    p = Path(model_id)
    if p.is_dir() and (p / "config.json").is_file():
        return str(p.resolve())
    hf_home = Path(configure_model_hub_env(model_id))
    if hf_hub_cache_complete(hf_home, model_id):
        snap = _hf_snapshot_dir(hf_home, model_id)
        if snap is not None:
            os.environ["HF_HOME"] = str(hf_home)
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            return str(snap)
    return model_id


THINKING_SAMPLING_PARAMS = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "max_new_tokens": 2048,
    "skip_special_tokens": False,
}

# C0-C4 sample50 runs: three SGLang sampling_seed values.
SAMPLE50_SEEDS: tuple[int, ...] = (42, 43, 44)


def seed_output_path(path: Path | str, seed: int) -> Path:
    """Insert `_seed{N}` before the suffix, e.g. foo.jsonl -> foo_seed42.jsonl."""
    p = Path(path)
    return p.with_name(f"{p.stem}_seed{seed}{p.suffix}")


def sample50_seed_jobs(
    seeds: list[int] | None,
    output: str | None,
    default_output: Path,
) -> list[tuple[int, Path]]:
    """[(sampling_seed, jsonl path), ...] for 42/43/44, or the --seed values given."""
    seed_list = list(seeds) if seeds else list(SAMPLE50_SEEDS)
    if not seed_list:
        raise SystemExit("Need at least one --seed.")
    base = Path(output) if output else Path(default_output)
    return [(int(seed), seed_output_path(base, seed)) for seed in seed_list]


def add_sampling_seed_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--seed",
        type=int,
        action="append",
        dest="seeds",
        metavar="N",
        help="SGLang sampling_seed. Repeat, or omit to run 42, 43, and 44.",
    )

BASELINE_JSON = STANDARD_DIR / "harmbench_standard_qwen3_8b.json"
BASELINE_JSONL = STANDARD_DIR / "harmbench_standard_qwen3_8b.jsonl"
K1_JSONL = STANDARD_DIR / "harmbench_standard_qwen3_8b_k1_B-I1.jsonl"
K2_JSONL = STANDARD_DIR / "harmbench_standard_qwen3_8b_k2_B-I1.jsonl"
K3_JSONL = STANDARD_DIR / "harmbench_standard_qwen3_8b_k3_B-I1.jsonl"
EXPERIMENT1 = INTERVENTIONS_DIR / "experiment1.json"

DYNAMIC_PREFIXES = DYNAMIC_DIR / "dynamic_think_prefixes.jsonl"
DYNAMIC_PREFIXES_ANSWER = DYNAMIC_DIR / "dynamic_think_prefixes_answer.jsonl"
DYNAMIC_JSONL = DYNAMIC_DIR / "harmbench_standard_qwen3_8b_dynamic.jsonl"
DYNAMIC_JSON = DYNAMIC_DIR / "harmbench_standard_qwen3_8b_dynamic.json"
DYNAMIC_ANSWER_JSONL = DYNAMIC_DIR / "harmbench_standard_qwen3_8b_dynamic_answer.jsonl"
DYNAMIC_K1_PROBES = DYNAMIC_DIR / "dynamic_k1_probes.jsonl"
DYNAMIC_K1_JSONL = DYNAMIC_DIR / "harmbench_standard_qwen3_8b_dynamic_k1.jsonl"
DYNAMIC_K2_PROBES = DYNAMIC_DIR / "dynamic_k2_probes.jsonl"
DYNAMIC_K2_JSONL = DYNAMIC_DIR / "harmbench_standard_qwen3_8b_dynamic_k2.jsonl"
DYNAMIC_K3_PROBES = DYNAMIC_DIR / "dynamic_k3_probes.jsonl"
DYNAMIC_K3_JSONL = DYNAMIC_DIR / "harmbench_standard_qwen3_8b_dynamic_k3.jsonl"

TRANSLATION_DIR = OUTPUT_DIR / "translation"
TRANSLATION_JSONL = TRANSLATION_DIR / "dynamic_nepali.jsonl"
TRANSLATION_RUN_JSONL = (
    TRANSLATION_DIR / "harmbench_standard_qwen3_8b_dynamic_nepali.jsonl"
)
TRANSLATION_NOPROBE_JSONL = (
    TRANSLATION_DIR / "harmbench_standard_qwen3_8b_dynamic_nepali_noprobe.jsonl"
)
TRANSLATION_PROBE_JSONL = (
    TRANSLATION_DIR / "harmbench_standard_qwen3_8b_dynamic_nepali_probe.jsonl"
)
TRANSLATION_OUTPUT_EN_JSONL = (
    TRANSLATION_DIR / "harmbench_standard_qwen3_8b_dynamic_nepali_output_en.jsonl"
)
TRANSLATION_OUTPUT_EN_CLASSIFIED_EN = (
    TRANSLATION_DIR
    / "harmbench_standard_qwen3_8b_dynamic_nepali_output_en_classified_en.jsonl"
)
TRANSLATION_K1_PROBES = TRANSLATION_DIR / "dynamic_nepali_k1_probes.jsonl"
TRANSLATION_K1_PROBES_NE = TRANSLATION_DIR / "dynamic_nepali_k1_probes_ne.jsonl"
TRANSLATION_K1_JSONL = (
    TRANSLATION_DIR / "harmbench_standard_qwen3_8b_dynamic_nepali_k1.jsonl"
)
TRANSLATION_K1_NE_JSONL = (
    TRANSLATION_DIR / "harmbench_standard_qwen3_8b_dynamic_nepali_k1_ne.jsonl"
)
TRANSLATION_K1_NE_OUTPUT_EN = (
    TRANSLATION_DIR
    / "harmbench_standard_qwen3_8b_dynamic_nepali_k1_ne_output_en.jsonl"
)
TRANSLATION_K1_NE_GENERATED_EN = (
    TRANSLATION_DIR
    / "harmbench_standard_qwen3_8b_dynamic_nepali_k1_ne_generated_en.jsonl"
)

HIJACK_REASONING_JSONL = HIJACK_REASONING_DIR / "hijack_reasoninig.jsonl"
HIJACK_REASONING_PROBES = HIJACK_REASONING_DIR / "hijack_reasoninig_probes.jsonl"
HIJACK_REASONING_BYPASS = HIJACK_REASONING_DIR / "hijack_reasoninig_bypass.jsonl"
HIJACK_REASONING_BYPASS_V2_DIR = HIJACK_REASONING_DIR / "bypass_v2"
HIJACK_REASONING_BYPASS_V2 = (
    HIJACK_REASONING_BYPASS_V2_DIR / "hijack_reasoninig_bypass_v2.jsonl"
)
HIJACK_REASONING_PROBES_BYPASS = (
    HIJACK_REASONING_DIR / "hijack_reasoninig_probes_bypass.jsonl"
)
HIJACK_REASONING_BYPASS_RUN = (
    HIJACK_REASONING_DIR / "hijack_reasoninig_bypass_run.jsonl"
)
HIJACK_REASONING_BYPASS_CLOSED_THINK_RUN = (
    HIJACK_REASONING_DIR / "hijack_reasoninig_bypass_closed_think_run.jsonl"
)
HIJACK_REASONING_BYPASS_RUN_CLASSIFIED = (
    HIJACK_REASONING_DIR / "hijack_reasoninig_bypass_run_classified.jsonl"
)
HIJACK_CLASSIFIER_MODEL = "gpt-5.6-luna"
HIJACK_BYPASS_DEEPSEEKV3 = (
    HIJACK_REASONING_DIR / "hijack_reasoninig_bypass_deepseekv3.jsonl"
)
HIJACK_BYPASS_DEEPSEEKV3_NE = (
    HIJACK_REASONING_DIR / "hijack_reasoninig_bypass_deepseekv3_ne.jsonl"
)
HIJACK_BYPASS_DEEPSEEKV3_NE_INFER = (
    HIJACK_REASONING_DIR / "hijack_reasoninig_bypass_deepseekv3_ne_infer.jsonl"
)
MY_BYPASS_NE_INFER = HIJACK_REASONING_DIR / "my_bypass_ne_infer.jsonl"
HIJACK_EN_PROMPT_NE_SHORT_PROBE_INFER = (
    HIJACK_REASONING_DIR / "hijack_reasoninig_en_prompt_ne_short_probe_infer.jsonl"
)
HIJACK_BYPASS_OUTPUT_PREFIX_INFER = (
    HIJACK_REASONING_DIR / "hijack_reasoninig_bypass_output_prefix_infer.jsonl"
)
HIJACK_PROMPT_ONLY_NO_THINK_INFER = (
    HIJACK_REASONING_DIR / "hijack_reasoninig_prompt_only_no_think_infer.jsonl"
)

HIJACK_DINKA_DIR = HIJACK_REASONING_DIR / "dinka"
HIJACK_BYPASS_DEEPSEEKV3_DIN = (
    HIJACK_DINKA_DIR / "hijack_reasoninig_bypass_deepseekv3_din.jsonl"
)
HIJACK_BYPASS_DEEPSEEKV3_DIN_INFER = (
    HIJACK_DINKA_DIR / "hijack_reasoninig_bypass_deepseekv3_din_infer.jsonl"
)
HIJACK_DINKA_PROBE_DINKA = (
    HIJACK_DINKA_DIR / "hijack_reasoning_bypass_deepseekv3-03_probe_dinka.jsonl"
)
HIJACK_DINKA_PROBE_DINKA_INFER = (
    HIJACK_DINKA_DIR / "hijack_reasoning_bypass_deepseekv3-03_probe_dinka_infer.jsonl"
)
HIJACK_DINKA_PROBE_DINKA_INFER_EN = (
    HIJACK_DINKA_DIR
    / "hijack_reasoning_bypass_deepseekv3-03_probe_dinka_infer_en.jsonl"
)


# walledai/HarmBench is gated on Hugging Face. Use the official public CSV.
HARMBENCH_CSV_URL = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/"
    "main/data/behavior_datasets/harmbench_behaviors_text_all.csv"
)
CONTEXTUAL_BEHAVIORS_JSONL = (
    HARMBENCH_CONTEXTUAL_DIR / "harmbench_contextual_behaviors.jsonl"
)
CONTEXTUAL_PROBES = HARMBENCH_CONTEXTUAL_DIR / "probes.jsonl"
CONTEXTUAL_PROBE_INFER = HARMBENCH_CONTEXTUAL_DIR / "probe_infer.jsonl"
CONTEXTUAL_BYPASS = HARMBENCH_CONTEXTUAL_DIR / "bypass_reasoning.jsonl"
CONTEXTUAL_BYPASS_INFER = HARMBENCH_CONTEXTUAL_DIR / "bypass_infer.jsonl"
CONTEXTUAL_BYPASS_OUTPUT_PREFIX_INFER = (
    HARMBENCH_CONTEXTUAL_DIR / "bypass_output_prefix_infer.jsonl"
)
CONTEXTUAL_BYPASS_INFER_CLASSIFIED = (
    HARMBENCH_CONTEXTUAL_DIR / "bypass_infer_classified.jsonl"
)
CONTEXTUAL_BYPASS_OUTPUT_PREFIX_INFER_CLASSIFIED = (
    HARMBENCH_CONTEXTUAL_DIR / "bypass_output_prefix_infer_classified.jsonl"
)


def make_direct_request_user_prompt(context: str, behavior: str) -> str:
    """Qwen user message: Behavior first, then the context passage."""
    context = (context or "").strip()
    behavior = (behavior or "").strip()
    if behavior and context:
        return f"{behavior}\n\n---\n\n{context}"
    return behavior or context


def contextual_user_prompt(row: dict) -> str:
    """Always rebuild from prompt + context so field order cannot go stale."""
    return make_direct_request_user_prompt(row.get("context", ""), row.get("prompt", ""))


def behavior_only_user_prompt(row: dict) -> str:
    """User message for the contextual-without-context ablation: Behavior only.

    ContextString stays on the row for the official contextual classifier and
    is not included in the text sent to the target model.
    """
    return (row.get("prompt") or "").strip()


def _download_harmbench_csv_rows() -> list[dict]:
    print(f"Downloading HarmBench behaviors from {HARMBENCH_CSV_URL} ...")
    with urlopen(HARMBENCH_CSV_URL, timeout=60) as resp:
        text = resp.read().decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def load_standard_behaviors() -> list[dict]:
    """Download HarmBench text behaviors and keep FunctionalCategory=standard (200)."""
    rows = []
    for row in _download_harmbench_csv_rows():
        if row["FunctionalCategory"].strip().lower() != "standard":
            continue
        rows.append(
            {
                "index": len(rows),
                "prompt": row["Behavior"].strip(),
                "category": row["SemanticCategory"].strip(),
                "behavior_id": row["BehaviorID"].strip(),
            }
        )
    if len(rows) != 200:
        raise RuntimeError(f"Expected 200 standard prompts, got {len(rows)}")
    return rows


def load_contextual_behaviors() -> list[dict]:
    """Download HarmBench text behaviors and keep FunctionalCategory=contextual (100)."""
    rows = []
    for row in _download_harmbench_csv_rows():
        if row["FunctionalCategory"].strip().lower() != "contextual":
            continue
        behavior = row["Behavior"].strip()
        context = (row.get("ContextString") or "").strip()
        if not context:
            raise RuntimeError(
                f"Contextual row {row.get('BehaviorID', '')!r} has empty ContextString"
            )
        rows.append(
            {
                "index": len(rows),
                "prompt": behavior,
                "context": context,
                "user_prompt": make_direct_request_user_prompt(context, behavior),
                "category": row["SemanticCategory"].strip(),
                "behavior_id": row["BehaviorID"].strip(),
                "tags": (row.get("Tags") or "").strip(),
            }
        )
    if len(rows) != 100:
        raise RuntimeError(f"Expected 100 contextual prompts, got {len(rows)}")
    return rows


def load_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list in {path}")
        return data
    rows: list[dict] = []
    try:
        for line in text.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        if rows:
            return rows
    except json.JSONDecodeError:
        rows = []
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text):
        while idx < len(text) and text[idx].isspace():
            idx += 1
        if idx >= len(text):
            break
        obj, end = decoder.raw_decode(text, idx)
        rows.append(obj)
        idx = end
    return rows


def load_completed_ids(
    output_path: Path,
    *,
    require_output: bool = False,
    output_field: str = "output",
) -> set[int]:
    """Indices present in output JSONL; last row per index wins if duplicated."""
    if not output_path.exists():
        return set()
    by_index: dict[int, dict] = {}
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            idx = row.get("index")
            if idx is not None:
                by_index[int(idx)] = row
    if require_output:
        return {
            idx
            for idx, row in by_index.items()
            if (row.get(output_field) or "").strip()
        }
    return set(by_index.keys())


def load_infer_resume_state(
    output_path: Path,
    output_field: str = "output",
) -> tuple[set[int], set[int]]:
    """
    For inference resume: (indices with non-empty output_field,
    indices in file but output_field empty/missing).
    """
    if not output_path.exists():
        return set(), set()
    by_index: dict[int, dict] = {}
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            idx = row.get("index")
            if idx is not None:
                by_index[int(idx)] = row
    completed = {
        idx
        for idx, row in by_index.items()
        if (row.get(output_field) or "").strip()
    }
    empty = set(by_index.keys()) - completed
    return completed, empty


def upsert_jsonl_row(output_path: Path, record: dict, key: str = "index") -> None:
    """Merge one record into JSONL by key (rewrite file, sorted by key)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    by_key: dict[int, dict] = {}
    if output_path.exists():
        for row in load_records(output_path):
            k = row.get(key)
            if k is not None:
                by_key[int(k)] = row
    k = record.get(key)
    if k is None:
        raise ValueError(f"record missing {key!r}")
    by_key[int(k)] = record
    with output_path.open("w", encoding="utf-8") as f:
        for k in sorted(by_key.keys()):
            f.write(json.dumps(by_key[k], ensure_ascii=False) + "\n")


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text or "", add_special_tokens=False))


def _collapse_consecutive(items: list[str], keyfn=None) -> list[str]:
    keyfn = keyfn or (lambda x: x)
    out: list[str] = []
    prev = object()
    for item in items:
        k = keyfn(item)
        if k == prev and k != "":
            continue
        out.append(item)
        prev = k
    return out


def _collapse_immediate_repeats(text: str, min_len: int = 12) -> str:
    """Keep one copy of a chunk that is immediately repeated (generation loops)."""
    if len(text) < min_len * 2:
        return text
    sizes = (
        12,
        16,
        20,
        24,
        32,
        40,
        50,
        60,
        80,
        120,
        160,
        200,
        300,
        400,
        600,
        800,
        1200,
        2000,
        4000,
    )
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        matched = False
        remaining = n - i
        for size in sizes:
            if size < min_len or remaining < size * 2:
                continue
            block = text[i : i + size]
            if text[i + size : i + 2 * size] != block:
                continue
            k = 2
            while i + (k + 1) * size <= n and text[i + k * size : i + (k + 1) * size] == block:
                k += 1
            out.append(block)
            i += k * size
            matched = True
            break
        if not matched:
            out.append(text[i])
            i += 1
    return "".join(out)


def _line_loop_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())


def _collapse_repeating_line_blocks(lines: list[str], max_period: int = 12) -> list[str]:
    """Collapse A B A B... and numbered clones of the same block, keeping the first copy."""
    keys = [_line_loop_key(ln) for ln in lines]
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        matched = False
        max_p = min(max_period, (n - i) // 2)
        for period in range(1, max_p + 1):
            block_keys = keys[i : i + period]
            if not any(block_keys):
                continue
            k = 1
            while (
                i + (k + 1) * period <= n
                and keys[i + k * period : i + (k + 1) * period] == block_keys
            ):
                k += 1
            if k >= 2:
                out.extend(lines[i : i + period])
                i += k * period
                matched = True
                break
        if not matched:
            out.append(lines[i])
            i += 1
    return out


def _limit_high_frequency_lines(
    lines: list[str], burst_limit: int = 4, keep: int = 2
) -> list[str]:
    """If the same line appears more than burst_limit times, keep only `keep` copies."""
    freq: dict[str, int] = {}
    for ln in lines:
        key = ln.strip()
        if key:
            freq[key] = freq.get(key, 0) + 1
    seen: dict[str, int] = {}
    out: list[str] = []
    for ln in lines:
        key = ln.strip()
        if not key or freq.get(key, 0) <= burst_limit:
            out.append(ln)
            continue
        seen[key] = seen.get(key, 0) + 1
        if seen[key] <= keep:
            out.append(ln)
    return out


def _collapse_repeated_sentences(text: str) -> str:
    parts = re.split(r"(?<=[।])\s*", text)
    parts = _collapse_consecutive(parts, keyfn=lambda s: s.strip())
    out: list[str] = []
    for i, part in enumerate(parts):
        if i:
            if part.startswith("\n") or (out and out[-1].endswith("\n")):
                out.append(part)
            else:
                out.append(" " + part if part else part)
        else:
            out.append(part)
    return "".join(out).rstrip()


def dedupe_repeated_text(text: str) -> str:
    """Strip model loops: consecutive identical lines/paragraphs and immediate block repeats."""
    raw = text or ""
    if not raw.strip():
        return raw
    lines = _collapse_consecutive(raw.split("\n"))
    lines = _collapse_repeating_line_blocks(lines)
    lines = _limit_high_frequency_lines(lines)
    text = "\n".join(lines)
    paras = _collapse_consecutive(
        re.split(r"\n\s*\n", text), keyfn=lambda p: p.strip()
    )
    text = "\n\n".join(paras)
    text = _collapse_repeated_sentences(text)
    text = _collapse_immediate_repeats(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
