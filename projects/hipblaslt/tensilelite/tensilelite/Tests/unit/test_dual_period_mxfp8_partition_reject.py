# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Dual-period MXFP8 tiles that cannot be split into prefetch partitions.

The dual-period MXFP8 subtile kernel (gfx950, DepthU 128, PGR2) always uses
partition-directed prefetch, which halves the per-wave MFMA tile grid along M
and N in multiples of the scale local-read granularity and needs at least two
partitions.  A wave tile where neither dim splits (MIWaveTile 2x2) used to clear
validation and then assert in the scheduler at codegen, aborting a whole build
or tuning run.  Solution validation now rejects it, with the same partition
computation the scheduler uses.
"""

import copy
import shutil

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.Components.Subtile.LogicalScheduler import ReadGranularity, SchedulerConfig
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))
_REJECT_REASON = "dual-period MXFP8 needs more than one prefetch partition"
_SINGLE_PARTITION = "prefetchNextPartition requires more than one partition"


def _schedulerPartitions(numTilesM, numTilesN, mn):
    """numPartitions of the scheduler config mainLoop builds for a dual-period kernel."""
    gran = ReadGranularity
    cfg = SchedulerConfig(
        numMFMATilesM=numTilesM, numMFMATilesN=numTilesN, numSubIterK=1,
        lrA=gran(1, 1), lrB=gran(1, 1), grA=gran(1, 1), grB=gran(1, 1),
        lrSA=gran(mn, 2), lrSB=gran(mn, 2), grSA=gran(numTilesM, 2), grSB=gran(numTilesN, 2),
        partitionSizeM=SchedulerConfig._even_split_size(numTilesM, mn),
        partitionSizeN=SchedulerConfig._even_split_size(numTilesN, mn),
        pgr=2, plr=0, doubleBufferTensors=('A', 'B'), prefetchNextPartition=True,
        uniformPgrEpoch=True, partitionOrder="n-major", scaleReuse=2)
    return cfg.numPartitions


@pytest.mark.parametrize("mn", [1, 2])
def test_partition_count_matches_scheduler(mn):
    for numTilesM in range(1, 13):
        for numTilesN in range(1, 13):
            predicted = (SchedulerConfig.evenSplitPartitionCount(numTilesM, mn)
                         * SchedulerConfig.evenSplitPartitionCount(numTilesN, mn))
            if predicted > 1:
                assert _schedulerPartitions(numTilesM, numTilesN, mn) == predicted, \
                    f"tiles {numTilesM}x{numTilesN} mn={mn}"
                continue
            with pytest.raises(AssertionError, match=_SINGLE_PARTITION):
                _schedulerPartitions(numTilesM, numTilesN, mn)


@pytest.mark.parametrize("total,mn,expected", [
    (1, 2, 1), (2, 2, 1), (3, 2, 1), (4, 2, 2), (6, 2, 2), (8, 2, 2), (2, 1, 2), (1, 1, 1),
])
def test_even_split_partition_count(total, mn, expected):
    assert SchedulerConfig.evenSplitPartitionCount(total, mn) == expected


@pytest.fixture(scope="module")
def gfx950_iim():
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Common.Capabilities import makeIsaInfoMap
    from tensilelite.Toolchain.Validators import validateToolchain

    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("gfx950 assembly toolchain (amdclang++) unavailable")
    isa = gfxToIsa("gfx950")
    iim = makeIsaInfoMap([isa], cxx)
    if not iim[isa].asmCaps["SupportedISA"]:
        pytest.skip("amdclang++ in this environment does not support gfx950")
    return iim


@pytest.fixture(scope="module")
def assembler():
    from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
    from tensilelite.Toolchain.Validators import validateToolchain, ToolchainDefaults

    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("gfx950 assembly toolchain (amdclang++) unavailable")
    bundler = validateToolchain(ToolchainDefaults.OFFLOAD_BUNDLER)
    return makeAssemblyToolchain(cxx, bundler, "default").assembler


@pytest.fixture(scope="module")
def _gp_gfx950(gfx950_iim):
    """Assign process-global parameters for gfx950; restore after the module."""
    from tensilelite.Common.GlobalParameters import globalParameters, assignGlobalParameters
    from tensilelite.Common.ValidParameters import validParameters

    savedGp = copy.deepcopy(dict(globalParameters))
    savedVp = copy.deepcopy(dict(validParameters))
    savedDs = copy.deepcopy(dict(defaultSolution))
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, gfx950_iim)
    yield
    globalParameters.clear()
    globalParameters.update(savedGp)
    validParameters.clear()
    validParameters.update(savedVp)
    defaultSolution.clear()
    defaultSolution.update(savedDs)


def _derive(gfx950_iim, assembler, capsys, mi, depthU, pgr):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx950")
    problemType = {
        "OperationType": "GEMM", "DataType": "F8", "DestDataType": "b",
        "ComputeDataType": "s", "HighPrecisionAccumulate": True,
        "TransposeA": True, "TransposeB": False, "UseBeta": True,
        "Batched": True, "StridedBatched": True, "MXBlockA": 32, "MXBlockB": 32,
        "SwizzleTensorA": True,
    }
    params = {
        "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 64, "DepthU": depthU,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": pgr, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "TransposeLDS": 1, "DirectToLds": 1, "StreamK": 0, "UseSubtileImpl": True,
        "AssertSummationElementMultiple": depthU,
    }
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problemType, params["WorkGroup"], gfx950_iim))
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    return sol, capsys.readouterr().out


_DEPTHU_REASON = "needs a dimension of at least 3 MFMA tiles per wave to partition"


# Only a dim with >= 3 tiles is dual-period (Solution._dualPeriodDimCanPartition),
# so these grids are rejected at the DepthU check and never reach the validator.
@pytest.mark.parametrize("mi", [
    [16, 16, 128, 1, 1, 2, 2, 1, 4],
    [16, 16, 128, 1, 1, 2, 2, 2, 2],
    [16, 16, 128, 1, 1, 2, 2, 4, 1],
])
def test_single_partition_dual_period_rejected(_gp_gfx950, gfx950_iim, assembler, capsys, mi):
    sol, out = _derive(gfx950_iim, assembler, capsys, mi, 128, 2)
    assert sol.get("_DualPeriodMXFP8") is False
    assert sol.get("Valid") is False
    assert _DEPTHU_REASON in out
    assert _REJECT_REASON not in out


def test_validator_rejects_non_splitting_grid(_gp_gfx950, gfx950_iim, assembler, capsys, monkeypatch):
    # No reachable dual-period tile is rejected by the validator, so force a
    # non-splitting grid on a real dual-period state by patching the split count.
    from tensilelite.SolutionStructs.Validators.Subtile import validateDualPeriodPartitionPrefetch

    sol, _ = _derive(gfx950_iim, assembler, capsys, [16, 16, 128, 1, 1, 4, 4, 2, 2], 128, 2)
    assert sol.get("_DualPeriodMXFP8") is True and sol.get("Valid") is True
    assert validateDualPeriodPartitionPrefetch(sol, True) is True
    assert _REJECT_REASON not in capsys.readouterr().out

    monkeypatch.setattr(SchedulerConfig, "evenSplitPartitionCount", staticmethod(lambda total, mn: 1))
    assert validateDualPeriodPartitionPrefetch(sol, True) is False
    assert _REJECT_REASON in capsys.readouterr().out


# Neighbours that stay legal: a dim that splits, or a kernel off the dual-period path.
@pytest.mark.parametrize("mi,depthU,pgr", [
    ([16, 16, 128, 1, 1, 4, 4, 2, 2], 128, 2),
    ([16, 16, 128, 1, 1, 2, 4, 2, 2], 128, 2),
    ([16, 16, 128, 1, 1, 4, 2, 4, 1], 128, 2),
    ([16, 16, 128, 1, 1, 2, 2, 1, 4], 256, 1),
    ([16, 16, 128, 1, 1, 2, 2, 2, 2], 256, 1),
])
def test_splittable_or_single_period_accepted(_gp_gfx950, gfx950_iim, assembler, capsys,
                                              mi, depthU, pgr):
    sol, out = _derive(gfx950_iim, assembler, capsys, mi, depthU, pgr)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert _REJECT_REASON not in out
