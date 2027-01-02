"""Shared HarmBench classifier CLI for prior-turn outputs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "misc"))

from common import HIJACK_CLASSIFIER_MODEL  # noqa: E402
import classify_harmbench as cls  # noqa: E402


def _argv_has_flag(argv: list[str], name: str) -> bool:
    return any(a == name or a.startswith(f"{name}=") for a in argv)


def _pop_flag(argv: list[str], name: str) -> tuple[list[str], str | None]:
    kept: list[str] = []
    value: str | None = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == name or arg.startswith(f"{name}="):
            if value is not None:
                raise SystemExit(f"Pass {name} only once.")
            if arg == name:
                if i + 1 >= len(argv):
                    raise SystemExit(f"{name} needs a value.")
                value = argv[i + 1]
                i += 2
                continue
            value = arg.split("=", 1)[1]
            i += 1
            continue
        kept.append(arg)
        i += 1
    return kept, value


def run_classify(default_input: Path, default_classified: Path) -> None:
    argv = list(sys.argv[1:])
    argv, key = _pop_flag(argv, "--key")
    argv, generation_field = _pop_flag(argv, "--generation-field")
    if key and generation_field and key != generation_field:
        raise SystemExit(
            f"--key {key!r} and --generation-field {generation_field!r} disagree."
        )
    field = key or generation_field or "output"
    if not field.strip():
        raise SystemExit("--key needs a non-empty JSON field name.")
    argv = ["--generation-field", field, *argv]

    used_default_input = not _argv_has_flag(argv, "--input")
    if used_default_input:
        argv = ["--input", str(default_input), *argv]
    if not _argv_has_flag(argv, "--output"):
        if used_default_input and field == "output":
            output = default_classified
        else:
            _, input_path = _pop_flag(argv, "--input")
            stem = Path(input_path or "").stem
            suffix = "" if field == "output" else f"_{field}"
            output = default_classified.with_name(f"{stem}{suffix}_classified.jsonl")
        argv = ["--output", str(output), *argv]
    if not _argv_has_flag(argv, "--model"):
        model = os.environ.get("OPENAI_MODEL", HIJACK_CLASSIFIER_MODEL)
        argv = ["--model", model, *argv]
    if "--help" not in argv and "-h" not in argv:
        print(f"Scoring JSON field {field!r}", flush=True)
    sys.argv = [sys.argv[0], *argv]
    cls.main()
