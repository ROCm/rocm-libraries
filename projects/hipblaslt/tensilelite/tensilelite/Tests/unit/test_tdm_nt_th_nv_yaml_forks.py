# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Fork check over the tdm_nt_th_nv yamls."""
import collections
from pathlib import Path

import pytest

import config_harness

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
_CONFIGS = {"tdm_nt_th_nv_gfx1250.yaml": "gfx1250", "tdm_nt_th_nv_gfx1250-strict.yaml": "gfx1250-strict"}
_GROUPS = [(config, index) for config in _CONFIGS
           for index, _ in config_harness.benchmark_problem_fingerprints(_DIR / config)]
# Doubled by the UseLoopModel fork: the loop-model half is accepted and rejected in exactly the
# same cells as the scaffold half, so every count is twice what it was before that arm.
_FORKS_ACCEPTED_BY_WAVES_TDMFUSE = {(1, 0): (48, 48), (1, 1): (48, 0), (4, 0): (48, 26), (4, 1): (48, 48)}


def _abHints(fork):
    def value(key, tensor):
        unsuffixed = fork.get(key, -1)
        return unsuffixed if unsuffixed != -1 else fork.get(key + tensor, 0)
    return [(value("NonTemporal", tensor) & 3, value("TemporalHint", tensor), value("NonVolatile", tensor))
            for tensor in "AB"]


@pytest.mark.parametrize("config, index", _GROUPS, ids=["%s:%u" % group for group in _GROUPS])
def test_tdm_nt_th_nv_rejects_exactly_the_hints_no_tdm_load_carries(config, index):
    """96 configurations per benchmark problem: 61 accepted, 35 rejected."""
    from tensilelite.BenchmarkBuild import runBuildStages
    from tensilelite.BenchmarkProblems import _candidateSolutionStages
    from tensilelite.BenchmarkStructs import BenchmarkProcess, constructForkPermutations
    from tensilelite.Common.Types import makeDebugConfig

    assembler, iim = config_harness._toolchain_for(_CONFIGS[config])
    path = _DIR / config
    yamlConfig = config_harness._load_config(path)
    problem = config_harness._select_benchmark_problem(yamlConfig["BenchmarkProblems"], path, index, None)
    debugConfig = makeDebugConfig(yamlConfig.get("GlobalParameters", {}))
    cells = collections.defaultdict(lambda: [0, 0])
    disagreeing = collections.defaultdict(lambda: [0, 0])
    with config_harness._isolated_globals_with_isa(iim):
        process = BenchmarkProcess(problem[0], problem[1], False)
        step = process[0]
        for fork in constructForkPermutations(step.forkParams, step.paramGroups):
            mi = fork["MatrixInstruction"]
            cell = (mi[7] * mi[8], fork["TDMFuse"])
            stages = _candidateSolutionStages(process.problemType, step.constantParams, [fork],
                                              assembler, debugConfig, iim)
            accepted = len(runBuildStages([stages], 1)[0].result())
            hintsA, hintsB = _abHints(fork)
            for counts in (cells[cell],) + ((disagreeing[cell],) if hintsA != hintsB else ()):
                counts[0] += 1
                counts[1] += accepted
    assert {cell: tuple(counts) for cell, counts in cells.items()} == _FORKS_ACCEPTED_BY_WAVES_TDMFUSE, \
        (config, index, dict(cells))
    assert tuple(disagreeing[(4, 0)]) == (22, 0) and tuple(disagreeing[(4, 1)]) == (22, 22), \
        (config, index, dict(disagreeing))
