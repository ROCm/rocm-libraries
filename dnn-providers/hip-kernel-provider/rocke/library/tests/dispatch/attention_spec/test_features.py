# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``FEATURES.md`` is the generator's current output, and every row is a valid spec."""

from __future__ import annotations

import pytest

from dispatch.attention_spec import features
from dispatch.attention_spec.spec import load_spec


def test_the_committed_table_is_current():
    committed = features.FEATURES_MD.read_text(encoding="utf-8")
    assert (
        committed == features.feature_table()
    ), "FEATURES.md is stale: run `python -m dispatch.attention_spec.features --write`"


@pytest.mark.parametrize(
    "direction, label, overrides",
    [("fwd", *row) for row in features.FWD_ROWS]
    + [("bwd", *row) for row in features.BWD_ROWS],
)
def test_every_row_is_a_valid_spec(direction, label, overrides):
    load_spec(features._body(direction, overrides))


def test_every_arch_is_a_column():
    header = features.feature_table().split("## Forward")[1].splitlines()[2]
    assert all(arch in header for arch in features.ARCHES)
