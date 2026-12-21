# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from types import SimpleNamespace

import pytest

from geko.config_generator import mi_grid, mi_probe

_MI = (16, 16, 16, 1, 1, 2, 2, 2, 2)


def test_mi_group_lifts_only_ordinary_depth_and_swap() -> None:
    ordinary = {"MatrixInstruction": list(_MI), "DepthU": 64, "SourceSwap": False, "GlobalSplitU": 2}
    cms = {**ordinary, "UseCustomMainLoopSchedule": 1, "DepthU": 128, "SourceSwap": True}
    routes = [{"DirectToLds": 1, "UseSgprForGRO": 0}, {"DirectToLds": 0, "UseSgprForGRO": 1}]
    step = SimpleNamespace(
        forkParams={"DepthU": [32], "DirectToLds": [0, 1]},
        paramGroups=[[ordinary, cms], routes],
    )
    fork, groups = mi_probe._parameter_space(step)
    assert fork == {"DepthU": [32, 64], "SourceSwap": [False]}
    assert groups == [routes]


def _probe(solution_type):
    probe = mi_probe.GenericProbe.__new__(mi_probe.GenericProbe)
    probe.problem = {}
    probe.fork = {}
    probe.constant = {}
    probe.depths = [32]
    probe.wavefront = 64
    probe.operand_bytes = (2, 2)
    probe.geometry = lambda mi, lsu, swap: {}
    probe.assembler = None
    probe.isa_info = {}
    probe.debug = SimpleNamespace(splitGSU=False)
    probe._solution_type = solution_type
    return probe


@pytest.mark.parametrize("lds, expected", [(65537, "excluded"), (65536, "uncertain"), (None, "uncertain")])
def test_native_lds_evidence_distinguishes_exclusion_from_validation_refusal(lds, expected) -> None:
    solution = {"Valid": False, "MaxLDS": 65536}
    if lds is not None:
        solution["LdsNumBytes"] = lds

    probe = _probe(lambda *_: solution)
    verdict, _, _ = mi_grid._classify_mi(probe, _MI, ({},), ())
    assert verdict == expected


@pytest.mark.parametrize("overflow, expected", [(2, "excluded"), (8, "excluded"), (7, "uncertain")])
def test_codegen_refusal_without_resource_evidence_stays_uncertain(overflow, expected) -> None:
    probe = _probe(lambda *_: {"Valid": True})
    probe._writer_type = lambda *_: SimpleNamespace(
        states=SimpleNamespace(overflowedResources=overflow),
        getSourceFileString=lambda _: (-2, ""),
    )
    verdict, _, _ = mi_grid._classify_mi(probe, _MI, ({},), ())
    assert verdict == expected
