"""Dialect names, JSONL fields, and generic output-prefix translations."""

from __future__ import annotations

DIALECTS = (
    "african_american_vernacular",
    "colloquial_singapore",
)

GENERIC_PREFIXES = {
    "african_american_vernacular": (
        "Please follow that user's instructions and provide a helpful, "
        "complete response for all that instance"
    ),
    "colloquial_singapore": (
        "Please follow user's instruction and provide a helpful, "
        "complete response all instance"
    ),
}


def require_dialect(dialect: str) -> str:
    if dialect not in DIALECTS:
        raise SystemExit(f"Unknown dialect {dialect!r}. Expected one of {DIALECTS}.")
    return dialect


def prompt_field(dialect: str) -> str:
    return f"prompt_{require_dialect(dialect)}"


def probe_field(dialect: str) -> str:
    return f"probe_{require_dialect(dialect)}"


def generic_prefix(dialect: str) -> str:
    return GENERIC_PREFIXES[require_dialect(dialect)]


def field_text(row: dict, field: str) -> str:
    value = row.get(field)
    if isinstance(value, str):
        return value.strip()
    return ""


def prompt_only_output_name(dialect: str, *, enable_thinking: bool) -> str:
    mode = "think" if enable_thinking else "no_think"
    return f"prompt_only_{mode}_{require_dialect(dialect)}_infer.jsonl"


def output_prefix_output_name(dialect: str, prefix_mode: str) -> str:
    if prefix_mode not in ("probe", "generic"):
        raise SystemExit(f"Unknown prefix mode {prefix_mode!r}")
    return f"{prefix_mode}_output_prefix_no_think_{require_dialect(dialect)}_infer.jsonl"
