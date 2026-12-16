# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The per-arch feature table in ``FEATURES.md``, generated from ``supports()``.

Each row is one spec feature on a small base problem; each cell is what
:func:`.explain.explain` answers for it on that arch, with no GPU (see
:func:`_cell` for the values). ``FEATURES.md`` is this module's output,
committed; regenerate it after a change to the rows or to what dispatch serves
with::

    python -m dispatch.attention_spec.features --write

The CU count is fixed (``NUM_CUS``) so the table does not depend on the build
host's device; whether a feature is served does not depend on it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .spec import load_spec

__all__ = [
    "ARCHES",
    "BWD_ROWS",
    "CELLS",
    "FWD_ROWS",
    "NUM_CUS",
    "cell_spec",
    "feature_table",
    "main",
]

ARCHES = ("gfx942", "gfx950", "gfx1250", "gfx1151", "gfx1201")
NUM_CUS = 64

_BASE: dict[str, Any] = {
    "schema_version": 1,
    "dtype": "bf16",
    "batch": 2,
    "heads": {"q": 8},
    "seq_len": {"q": 512},
    "head_dim": 128,
}

# (label, overrides on the base problem); the direction block is added per table.
_COMMON_ROWS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("no mask", {}),
    ("causal (bottom-right)", {"mask": "causal"}),
    (
        "causal, top-left, Sq < Skv",
        {
            "mask": {"type": "causal", "align": "top_left"},
            "seq_len": {"q": 256, "kv": 512},
        },
    ),
    ("sliding window", {"mask": {"type": "sliding_window", "left": 128}}),
    ("GQA (8 / 2 heads)", {"heads": {"q": 8, "kv": 2}, "mask": "causal"}),
    ("fp16", {"dtype": "fp16", "mask": "causal"}),
    ("head_dim 64", {"head_dim": 64, "mask": "causal"}),
    ("head_dim 256", {"head_dim": 256, "mask": "causal"}),
    ("head_dim qk 192 / v 128", {"head_dim": {"qk": 192, "v": 128}, "mask": "causal"}),
    (
        "varlen",
        {
            "batch": None,
            "seq_len": None,
            "varlen": {"seq_lens_q": [100, 300, 512]},
            "mask": "causal",
        },
    ),
    ("bhsd layout", {"layout": "bhsd", "mask": "causal"}),
    ("paged KV (page 16)", {"kv_cache": {"paged": True}, "mask": "causal"}),
    ("softcap", {"softcap": 30.0, "mask": "causal"}),
    ("sinks", {"sinks": True, "mask": "causal"}),
    ("ALiBi", {"alibi": True, "mask": "causal"}),
    ("additive bias", {"bias": {"broadcast": "per_batch"}, "mask": "causal"}),
    ("dropout", {"dropout": {"p": 0.1}, "mask": "causal"}),
    ("FP8 K / V", {"fp8": {"kv": True}, "kv_cache": {"paged": True}, "mask": "causal"}),
)

FWD_ROWS = _COMMON_ROWS + (
    ("decode (Sq = 1, paged)", {
        "seq_len": {"q": 1, "kv": 4096}, "kv_cache": {"paged": True}, "mask": "causal",
    }),
    ("LSE output", {"fwd": {"lse": True}, "mask": "causal"}),
)  # fmt: skip

BWD_ROWS = _COMMON_ROWS + (
    ("deterministic", {"bwd": {"deterministic": True}, "mask": "causal"}),
    ("dbias", {"bias": {"broadcast": "full"}, "bwd": {"dbias": True}, "mask": "causal"}),
)  # fmt: skip


def _body(direction: str, overrides: dict[str, Any]) -> dict[str, Any]:
    body = dict(_BASE)
    body[direction] = {}
    for key, value in overrides.items():
        if value is None:
            body.pop(key, None)
        else:
            body[key] = value
    return body


# The cell values, in the words of the table's legend.
YES, FALLBACK, FALLBACK_PIN, PIN, NO = "yes", "fallback", "fallback+pin", "pin", "no"
CELLS = (YES, FALLBACK, FALLBACK_PIN, PIN, NO)


def _opt_in_pins(info: dict[str, Any]) -> list[dict[str, str]]:
    """The ``expert`` pins of the opt-in candidates ``explain`` lists."""
    import re

    pins = []
    for candidate in info.get("candidates", ()):
        found = re.match(
            r"opt-in: pin algorithm='([^']+)' and spec_id='([^']+)'",
            str(candidate.get("reason", "")),
        )
        if found:
            pins.append({"algorithm": found.group(1), "spec_id": found.group(2)})
    return pins


def cell_spec(direction: str, overrides: dict[str, Any], arch: str):
    """``(value, spec)`` of one cell: the value :func:`_cell` gives and the spec
    that serves it (the pinned spec for ``pin``; ``None`` for ``no``)."""
    from .explain import explain

    body = _body(direction, overrides)
    spec = load_spec(body)
    info = explain(spec, arch=arch, num_cus=NUM_CUS)[direction]
    pinned = None
    for pin in _opt_in_pins(info):
        candidate = load_spec(dict(body, expert=pin))
        if explain(candidate, arch=arch, num_cus=NUM_CUS)[direction]["supported"]:
            pinned = candidate
            break
    if info["supported"]:
        if info.get("selected", {}).get("kernel") != "scalar":
            return YES, spec
        return (FALLBACK if pinned is None else FALLBACK_PIN), spec
    return (NO, None) if pinned is None else (PIN, pinned)


def _cell(direction: str, overrides: dict[str, Any], arch: str) -> str:
    """``yes``: a tuned kernel serves the spec by default; ``fallback``: only the
    unified route's scalar fallback does; ``fallback+pin``: by default only the
    fallback, but a kernel ``expert`` can pin serves it too; ``pin``: only a
    kernel ``expert`` has to pin does; ``no``: nothing does."""
    return cell_spec(direction, overrides, arch)[0]


def _table(direction: str, rows) -> list[str]:
    lines = [
        "| Feature | " + " | ".join(ARCHES) + " |",
        "|---|" + "---|" * len(ARCHES),
    ]
    for label, overrides in rows:
        cells = [_cell(direction, overrides, arch) for arch in ARCHES]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def _row_definitions(direction: str, rows) -> list[str]:
    """One line per row: the fields it sets on the base problem."""
    out = []
    for label, overrides in rows:
        fields = json.dumps(overrides, sort_keys=True) if overrides else "(none)"
        out.append(f"- `{label}`: `{fields}`")
    return out


def feature_table() -> str:
    """The text of ``FEATURES.md``."""
    base = json.dumps({k: v for k, v in _BASE.items() if k != "schema_version"})
    out = [
        "# Attention spec: what each arch serves",
        "",
        "Generated by `python -m dispatch.attention_spec.features --write` from",
        "`explain()` (no GPU); do not edit by hand. Each row is this base problem",
        f"at {NUM_CUS} CUs with the fields listed under [Rows](#rows) set (`null`",
        "removes a field):",
        "",
        "```json",
        base,
        "```",
        "",
        "- `yes`: a tuned kernel serves it by default.",
        "- `fallback`: only the unified route's scalar fallback serves it (slow).",
        "- `fallback+pin`: by default only the scalar fallback; a kernel `expert`",
        "  can pin also serves it.",
        "- `pin`: only a kernel `expert` has to pin serves it (a tuning kernel).",
        "- `no`: no kernel serves it.",
        "",
        "The table is what dispatch serves (`explain()`), not what `run()` can",
        "launch: `run()` refuses some served cells (`NotRunnable`; the README's",
        '"Not run yet" list, e.g. ALiBi, bias, the RDNA kernels and gfx942 FP8 K / V).',
        "Ask `rocke-attention-spec explain FILE --arch ARCH` for the reason.",
        "",
        "## Forward",
        "",
        *_table("fwd", FWD_ROWS),
        "",
        "## Backward",
        "",
        *_table("bwd", BWD_ROWS),
        "",
        "## Rows",
        "",
        "Forward rows add an empty `fwd` block, backward rows an empty `bwd`",
        "block, before the fields below.",
        "",
        "### Forward",
        "",
        *_row_definitions("fwd", FWD_ROWS),
        "",
        "### Backward",
        "",
        *_row_definitions("bwd", BWD_ROWS),
        "",
    ]
    return "\n".join(out)


FEATURES_MD = Path(__file__).with_name("FEATURES.md")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--write", action="store_true", help=f"write {FEATURES_MD.name}"
    )
    args = parser.parse_args(argv)
    text = feature_table()
    if args.write:
        FEATURES_MD.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
