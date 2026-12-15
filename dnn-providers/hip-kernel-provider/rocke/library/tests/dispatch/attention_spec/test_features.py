# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``FEATURES.md`` is the generator's current output, and every row is a valid spec.

A kernel or dispatch change that moves a cell must regenerate the table in the
same change: ``python -m dispatch.attention_spec.features --write``.
"""

from __future__ import annotations

import pytest

from dispatch.attention_spec import features
from dispatch.attention_spec.spec import load_spec


def _tables(text: str) -> dict[str, list[list[str]]]:
    """``{"Forward": rows, "Backward": rows}``, each row its cells."""
    out: dict[str, list[list[str]]] = {}
    section = None
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            out[section] = []
        elif section and line.startswith("|") and not line.startswith("|---"):
            out[section].append([c.strip() for c in line.strip("|").split("|")])
    return out


def test_the_committed_table_is_current():
    committed = features.FEATURES_MD.read_text(encoding="utf-8")
    assert (
        committed == features.feature_table()
    ), "FEATURES.md is stale: run `python -m dispatch.attention_spec.features --write`"


@pytest.fixture(scope="module")
def committed():
    return _tables(features.FEATURES_MD.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "section, rows", [("Forward", features.FWD_ROWS), ("Backward", features.BWD_ROWS)]
)
def test_the_committed_table_has_the_generator_rows_and_columns(
    committed, section, rows
):
    header, *body = committed[section]
    assert header == ["Feature", *features.ARCHES]
    assert [row[0] for row in body] == [label for label, _ in rows], (
        "FEATURES.md rows differ from features.py: run "
        "`python -m dispatch.attention_spec.features --write`"
    )
    for row in body:
        assert set(row[1:]) <= set(features.CELLS), row


def test_every_column_is_a_known_arch():
    from rocke.core.arch.target import known_arches

    assert set(features.ARCHES) <= set(known_arches())


@pytest.mark.parametrize(
    "direction, label, overrides",
    [("fwd", *row) for row in features.FWD_ROWS]
    + [("bwd", *row) for row in features.BWD_ROWS],
)
def test_every_row_is_a_valid_spec(direction, label, overrides):
    load_spec(features._body(direction, overrides))


class TestCell:
    def test_a_default_tuned_kernel_is_yes(self):
        assert features._cell("fwd", {"mask": "causal"}, "gfx950") == features.YES

    def test_the_scalar_fallback_is_marked(self):
        assert features._cell("fwd", {"mask": "causal"}, "gfx1250") == (
            features.FALLBACK
        )

    def test_a_kernel_served_only_by_a_pin_is_marked(self):
        # gfx942's unified kernels are causal only; its dense kernel, an
        # opt-in, serves full attention when pinned.
        assert features._cell("fwd", {}, "gfx942") == features.PIN

    def test_nothing_served_is_no(self):
        assert features._cell("fwd", {"dropout": {"p": 0.1}}, "gfx950") == features.NO
