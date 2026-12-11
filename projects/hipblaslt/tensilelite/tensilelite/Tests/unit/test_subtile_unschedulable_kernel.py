# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A subtile candidate whose VGPR tile allocation never converges is dropped.

The MX multi-DU free-list allocator iterates the unrolled schedule until the
carried tile assignment repeats.  Some partition splits never repeat (2x18 MFMA
tiles split [8, 8, 2] along N).  That used to be an assert, which aborted the
whole build or tuning run; it now raises UnschedulableKernelError, a
RuntimeError that getSourceFileString turns into a per-kernel error code.
"""

import copy
import shutil
from types import SimpleNamespace

import pytest

from tensilelite.Components.Subtile.LogicalScheduler import (
    LogicalScheduler,
    ReadGranularity,
    SchedulerConfig,
    UnschedulableKernelError,
)

pytestmark = pytest.mark.unit


def _multiDuConfig(partitionSizeN):
    """The scheduler config mainLoop builds for MXFP8 MIWaveTile 2x18, DepthU 256, PGR1."""
    gran = ReadGranularity
    return SchedulerConfig(
        numMFMATilesM=2, numMFMATilesN=18, numSubIterK=1,
        lrA=gran(1, 1), lrB=gran(1, 1), grA=gran(1, 1), grB=gran(2, 1),
        lrSA=gran(2, 2), lrSB=gran(2, 2), grSA=gran(2, 2), grSB=gran(18, 2),
        partitionSizeM=2, partitionSizeN=partitionSizeN, pgr=1)


def test_non_converging_allocation_raises_unschedulable():
    cfg = _multiDuConfig(9)
    assert cfg._partitionSizesN == [8, 8, 2]
    with pytest.raises(UnschedulableKernelError, match="did not converge after 8 unroll"):
        LogicalScheduler(cfg).build()


@pytest.mark.parametrize("partitionSizeN", [18, 6])
def test_converging_neighbours_still_build(partitionSizeN):
    LogicalScheduler(_multiDuConfig(partitionSizeN)).build()


def test_unschedulable_is_tolerated_by_get_source_file_string(monkeypatch):
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    def raiseUnschedulable(kernel):
        raise UnschedulableKernelError("assign_vgpr_tiles did not converge")

    kwa = object.__new__(KernelWriterAssembly)
    kwa.states = SimpleNamespace()
    monkeypatch.setattr(kwa, "_getKernelSource", raiseUnschedulable, raising=False)
    errcode, code = kwa.getSourceFileString({"KernelLanguage": "Assembly"})
    assert (errcode, code) == (-2, "")


@pytest.fixture
def restoreGlobals():
    """Restore the process-global parameters assignGlobalParameters mutates."""
    from tensilelite.Common.GlobalParameters import defaultSolution, globalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved = [(d, copy.deepcopy(dict(d))) for d in (globalParameters, validParameters, defaultSolution)]
    yield
    for d, snapshot in saved:
        d.clear()
        d.update(snapshot)


def test_unschedulable_candidate_codegen_reports_error(restoreGlobals):
    """End to end: the real MIWaveTile 2x18 DepthU 256 PGR1 MXFP8 kernel is dropped."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Common.Capabilities import makeIsaInfoMap
    from tensilelite.Common.GlobalParameters import assignGlobalParameters
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.SolutionStructs.Solution import Solution
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )
    from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
    from tensilelite.Toolchain.Validators import validateToolchain, ToolchainDefaults
    from tensilelite.create_library.run import (
        generateKernelObjectsFromSolutions,
        processKernelSource,
    )
    from rocisa_test_state import preserve_rocisa_kernel_state
    import rocisa

    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("gfx950 assembly toolchain (amdclang++) unavailable")
    isa = gfxToIsa("gfx950")
    iim = makeIsaInfoMap([isa], cxx)
    if not iim[isa].asmCaps["SupportedISA"]:
        pytest.skip("amdclang++ in this environment does not support gfx950")
    asm = makeAssemblyToolchain(
        cxx, validateToolchain(ToolchainDefaults.OFFLOAD_BUNDLER), "default").assembler
    assignGlobalParameters({}, iim)

    mi = [16, 16, 128, 1, 1, 2, 18, 4, 1]
    problemType = {
        "OperationType": "GEMM", "DataType": "F8", "DestDataType": "b",
        "ComputeDataType": "s", "HighPrecisionAccumulate": True,
        "TransposeA": True, "TransposeB": False, "UseBeta": True,
        "Batched": True, "StridedBatched": True, "MXBlockA": 32, "MXBlockB": 32,
    }
    params = {
        "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 64, "DepthU": 256,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 1, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "TransposeLDS": 1, "DirectToLds": 0, "StreamK": 0, "UseSubtileImpl": True,
    }
    params.update(matrixInstructionToMIParameters(mi, isa, 64, problemType,
                                                  params["WorkGroup"], iim))
    sol = Solution(params, False, False, False, asm, iim)
    assert sol.get("Valid"), "MIWaveTile 2x18 MXFP8 solution did not validate"

    with preserve_rocisa_kernel_state():
        (kernel,) = generateKernelObjectsFromSolutions([sol])
        ri = rocisa.rocIsa.getInstance()
        ri.init(tuple(kernel["ISA"]), shutil.which(cxx))
        ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
        kwa = KernelWriterAssembly(asm, DebugConfig())
        res = processKernelSource(kwa, ri.getData(), ri.getOutputOptions(), False, kernel)
    assert res.err == -2
