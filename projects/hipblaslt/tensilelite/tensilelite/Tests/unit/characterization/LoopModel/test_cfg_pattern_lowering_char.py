# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Characterization: CfgPattern dispatch, hand-authored LoopIR, decoupled PGR meta."""

from __future__ import annotations

import pytest

from tensilelite.LoopModel.loopir import (
    PROLOGUE,
    STEADY,
    DRAIN,
    Program,
    Region,
)
from tensilelite.Lowering.cfg_patterns import (
    CfgPattern,
    LinearPhase,
    NestedPipeline,
    PipelinePhases,
)
from tensilelite.Lowering.gir import check_plan
from tensilelite.Lowering.loopir_to_gir import lower_to_gir
from test_loopmodel import (
    BF16_NT_KMN,
    build_gir,
    decode_theta,
    theta,
)


def test_cfg_pattern_selects_pipeline_for_decoded_program():
    decoded = decode_theta(theta(dict(BF16_NT_KMN)))
    pattern = CfgPattern.match_root(decoded.program)
    assert isinstance(pattern, (PipelinePhases, NestedPipeline))


def test_decoupled_pgr_lowers_clean_with_unequal_depths():
    """Unequal PGRA/B → placed GIR with check_plan clean (existing skew path)."""
    th = theta(dict(
        BF16_NT_KMN,
        PrefetchGlobalRead=2,
        NumLdsBlk=2,
        PrefetchGlobalReadA=1,
        PrefetchGlobalReadB=2,
    ))
    gir = build_gir(th)
    assert not check_plan(gir)
    pattern = CfgPattern.match_root(decode_theta(th).program)
    assert isinstance(pattern, (PipelinePhases, NestedPipeline))


def test_hand_authored_linear_regions_lower_via_linear_phase():
    """Minimal hand-authored Program (no decoder) lowers through LinearPhase."""
    # PROLOGUE without STEADY → LinearPhase; with both, PipelinePhases would win.
    program = Program(
        (),
        (),
        (),
        (Region(PROLOGUE), Region(DRAIN)),
        (),
    )
    assert isinstance(CfgPattern.match_root(program), LinearPhase)
    gir = lower_to_gir(program, profile=None, include_dependencies=False, verify=False)
    assert "prologue" in gir.blocks
    assert "drain" in gir.blocks
