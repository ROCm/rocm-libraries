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
import sys
from pathlib import Path
from typing import Any

from .spec import load_spec

__all__ = ["ARCHES", "BWD_ROWS", "FWD_ROWS", "NUM_CUS", "feature_table", "main"]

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
YES, FALLBACK, PIN, NO = "yes", "fallback", "pin", "no"
CELLS = (YES, FALLBACK, PIN, NO)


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


def _cell(direction: str, overrides: dict[str, Any], arch: str) -> str:
    """``yes``: a tuned kernel serves the spec by default; ``fallback``: only the
    unified route's scalar fallback does; ``pin``: only a kernel ``expert`` has to
    pin does; ``no``: nothing does."""
    from .explain import explain

    body = _body(direction, overrides)
    spec = load_spec(body)
    info = explain(spec, arch=arch, num_cus=NUM_CUS)[direction]
    if info["supported"]:
        kernel = info.get("selected", {}).get("kernel")
        return FALLBACK if kernel == "scalar" else YES
    for pin in _opt_in_pins(info):
        pinned = load_spec(dict(body, expert=pin))
        if explain(pinned, arch=arch, num_cus=NUM_CUS)[direction]["supported"]:
            return PIN
    return NO


def _table(direction: str, rows) -> list[str]:
    lines = [
        "| Feature | " + " | ".join(ARCHES) + " |",
        "|---|" + "---|" * len(ARCHES),
    ]
    for label, overrides in rows:
        cells = [_cell(direction, overrides, arch) for arch in ARCHES]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def feature_table() -> str:
    """The text of ``FEATURES.md``."""
    out = [
        "# Attention spec: what each arch serves",
        "",
        "Generated by `python -m dispatch.attention_spec.features --write` from",
        "`explain()` (no GPU); do not edit by hand. Each row is one feature added",
        f"to a bf16 B=2, H=8, Sq=Skv=512, D=128 problem at {NUM_CUS} CUs; every row",
        "but `no mask` also sets a causal mask, and `FP8 K / V` a paged cache.",
        "",
        "- `yes`: a tuned kernel serves it by default.",
        "- `fallback`: only the unified route's scalar fallback serves it (slow).",
        "- `pin`: only a kernel `expert` has to pin serves it (a tuning kernel).",
        "- `no`: no kernel serves it.",
        "",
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
