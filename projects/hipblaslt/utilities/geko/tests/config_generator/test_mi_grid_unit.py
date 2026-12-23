# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from geko.config_generator import mi_grid, mi_probe
from geko.config_generator.config_generator import run
from geko.config_generator.load_input_config import (
    apply_input_config_defaults,
    get_gemm_problem,
    validate_input_config,
)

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


def test_gfx1250_probe_classifies_generated_cluster_shapes(
    hipblaslt_path, tensilelite_sys_path, tmp_path: Path
) -> None:
    if not hipblaslt_path:
        pytest.skip("Requires --hipblaslt-path")

    from tensilelite import LibraryIO
    from tensilelite.BenchmarkStructs import BenchmarkProcess

    config = dict(
        ARCH="gfx1250", DataType="B", DestDataType="B", ComputeDataType="S",
        TRANSA="T", TRANSB="N", Sizes=[[4096, 4096, 1, 4096]], SIZE_OPTION=0,
        backend="ductile", search_space="generic", StreamK=False, BUILDABLE_MIS=False,
    )
    validate_input_config(config)
    apply_input_config_defaults(config)
    get_gemm_problem(config)
    run(config, hipblaslt_path, tmp_path, write_shell_scripts=False)
    path, = tmp_path.glob("BBS_TN_*.yaml")
    problem, phases = LibraryIO.read(str(path))["BenchmarkProblems"][0]
    step = BenchmarkProcess(problem, phases, False, keyPathPrefix="BenchmarkProblems[0][1]",
                            srcFile=str(path), gfxName="gfx1250")[0]
    fork, _ = mi_probe._parameter_space(step)
    unit, multicast, *_ = fork["ClusterDim"]
    fast = mi_grid._profiles([{"ClusterDim": unit}, {"ClusterDim": list(unit)}])
    fallback = mi_grid._profiles([{"ClusterDim": unit}, {"ClusterDim": multicast}])

    # Substitute only source-generation outcomes; no gfx1250 compiler is needed.
    probe = _probe(lambda settings, *_: {"Valid": settings["ClusterDim"] == multicast})
    probe.build_full = lambda _: True
    assert mi_grid._classify_mi(probe, _MI, fast, fallback) == ("built", 1, 2)
