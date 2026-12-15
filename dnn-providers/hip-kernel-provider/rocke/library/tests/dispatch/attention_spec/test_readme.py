# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The README's "Why was my spec declined?" table quotes what ``explain`` says.

Each row's "Reason contains" cell is matched, fragment by fragment (``...``
separates fragments), against the reason ``explain`` gives for a spec that
triggers it, so the table cannot drift from the decline text.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from dispatch.attention_spec import load_spec
from dispatch.attention_spec.explain import explain

README = (
    Path(__file__).resolve().parents[3] / "dispatch" / "attention_spec" / "README.md"
)

_BASE = {
    "schema_version": 1, "dtype": "bf16", "batch": 2, "heads": {"q": 8},
    "seq_len": {"q": 512}, "head_dim": 128, "mask": "causal",
}  # fmt: skip

# The start of each row's first cell -> (overrides, arch, direction, unsupported).
TRIGGERS = {
    "`layout: NOT_YET_IMPLEMENTED": (
        {"layout": "packed_qkv", "fwd": {}}, "gfx950", "fwd", ()),
    "`dropout: NOT_YET_IMPLEMENTED` (forward)": (
        {"dropout": {"p": 0.1}, "fwd": {}}, "gfx950", "fwd", ()),
    "`cannot serve features": ({"softcap": 30.0, "fwd": {}}, "gfx950", "fwd", ()),
    "`mask: ": ({"mask": "none", "fwd": {}}, "gfx942", "fwd", ()),
    "`hdim_q=": ({"head_dim": 48, "fwd": {}}, "gfx950", "fwd", ()),
    "`kv_block_size=": (
        {"kv_cache": {"paged": True, "page_size": 7}, "fwd": {}}, "gfx950", "fwd", ()),
    # A decline that lists every candidate names the opt-in ones too.
    "`opt-in: ": ({"head_dim": 48, "fwd": {}}, "gfx950", "fwd", ()),
    "`not representable as a spec": (
        {"fwd": {}}, "gfx950", "fwd", ("seq_len_q: a run-time length",)),
}  # fmt: skip
# Rows that quote two reasons: the second one's trigger.
SECOND = {
    "`dropout: NOT_YET_IMPLEMENTED` (forward)": (
        {"dropout": {"p": 0.1}, "bwd": {}}, "gfx950", "bwd", ()),
}  # fmt: skip


def _rows() -> list[str]:
    text = README.read_text(encoding="utf-8").split("## Why was my spec declined?")[1]
    table = [
        line for line in text.split("\n## ")[0].splitlines() if line.startswith("|")
    ]
    return [line.split("|")[1].strip() for line in table[2:]]


def _fragments(code: str) -> list[str]:
    return [f.strip() for f in code.split("...") if f.strip()]


def _reason(trigger) -> str:
    overrides, arch, direction, unsupported = trigger
    spec = load_spec(dict(_BASE, **overrides))
    info = explain(spec, arch=arch, num_cus=256, unsupported=unsupported)[direction]
    assert not info["supported"]
    return info["reason"]


def test_every_row_has_a_trigger():
    rows = _rows()
    assert len(rows) == len(TRIGGERS)
    for row in rows:
        assert any(row.startswith(key) for key in TRIGGERS), row


@pytest.mark.parametrize("key", sorted(TRIGGERS))
def test_the_quoted_reason_is_what_explain_says(key):
    (row,) = [r for r in _rows() if r.startswith(key)]
    codes = re.findall(r"`([^`]+)`", row)
    reasons = [_reason(TRIGGERS[key])]
    if key in SECOND:
        reasons.append(_reason(SECOND[key]))
    # Each quoted reason matches one of the row's triggers; the plain feature
    # names in parentheses (e.g. `alibi`) are not quoted reasons.
    quoted = [c for c in codes if ":" in c or "=" in c or " " in c]
    assert quoted, row
    for code in quoted:
        assert any(
            all(fragment in reason for fragment in _fragments(code))
            for reason in reasons
        ), (code, reasons)
