# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Ranking snapshots use fixed inputs even when native enumeration changes."""

import pytest

import helpers
from test_ranking_regression import MATRIX_INSTRUCTION_ORDER


def test_recorded_instruction_order_survives_native_permutation(monkeypatch):
    instructions = [tuple(mi) for mi in MATRIX_INSTRUCTION_ORDER["gfx942"]["f16"]]
    monkeypatch.setattr(
        helpers, "get_matrix_instructions", lambda *_: list(reversed(instructions))
    )
    configs = helpers.create_config_list(
        helpers.HARDWARE["gfx942"],
        "f16",
        mt_sizes=[64],
        depth_unroll=[64],
        occupancy_values=[1],
        wgm_values=[1],
        matrix_instructions=instructions,
    )
    assert [(c.mi.m, c.mi.n, c.mi.k) for c in configs] == instructions


@pytest.mark.parametrize("change", ["missing", "duplicate", "unsupported"])
def test_recorded_instruction_inventory_must_match_hardware(change):
    instructions = [tuple(mi) for mi in MATRIX_INSTRUCTION_ORDER["gfx942"]["f16"]]
    if change == "missing":
        instructions.pop()
    elif change == "duplicate":
        instructions.append(instructions[0])
    else:
        instructions[0] = (999, 999, 999)
    with pytest.raises(ValueError, match="Recorded matrix instructions"):
        helpers.create_config_list(
            helpers.HARDWARE["gfx942"], "f16", matrix_instructions=instructions
        )
