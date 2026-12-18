# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A subtile candidate whose VGPR tile allocation never converges is dropped.

The MX multi-DU free-list allocator iterates the unrolled schedule until the
carried tile assignment repeats.  Some partition splits never repeat (2x18 MFMA
tiles split [8, 8, 2] along N).  That used to be an assert, which aborted the
whole build or tuning run; it now raises ScheduleNotConverged, which
getSourceFileString turns into a per-kernel error code, as it does for an
UnschedulableKernelError (a RuntimeError).
"""

import copy
import re
import shutil
from types import SimpleNamespace

import pytest

from tensilelite.Components.Subtile.LogicalScheduler import (
    LogicalScheduler,
    ReadGranularity,
    ScheduleNotConverged,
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


def test_non_converging_allocation_raises_not_converged():
    cfg = _multiDuConfig(9)
    assert cfg._partitionSizesN == [8, 8, 2]
    with pytest.raises(ScheduleNotConverged, match="did not converge after 8 unroll"):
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


def _codegenResult(mi, workGroup, problemTypeExtra, paramsExtra):
    """Run the real codegen of a gfx950 MXFP8 subtile kernel and return its result."""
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

    problemType = {
        "OperationType": "GEMM", "DataType": "F8", "DestDataType": "b",
        "ComputeDataType": "s", "HighPrecisionAccumulate": True,
        "TransposeA": True, "TransposeB": False, "UseBeta": True,
        "Batched": True, "StridedBatched": True, "MXBlockA": 32, "MXBlockB": 32,
    }
    problemType.update(problemTypeExtra)
    params = {
        "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": workGroup, "WavefrontSize": 64, "DepthU": 256,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 1, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "TransposeLDS": 1, "DirectToLds": 0, "StreamK": 0, "UseSubtileImpl": True,
    }
    params.update(paramsExtra)
    params.update(matrixInstructionToMIParameters(mi, isa, 64, problemType,
                                                  params["WorkGroup"], iim))
    sol = Solution(params, False, False, False, asm, iim)
    assert sol.get("Valid"), "mxfp8 subtile solution did not validate"

    with preserve_rocisa_kernel_state():
        (kernel,) = generateKernelObjectsFromSolutions([sol])
        ri = rocisa.rocIsa.getInstance()
        ri.init(tuple(kernel["ISA"]), shutil.which(cxx))
        ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
        kwa = KernelWriterAssembly(asm, DebugConfig())
        return processKernelSource(kwa, ri.getData(), ri.getOutputOptions(), False, kernel)


def test_unschedulable_candidate_codegen_reports_error(restoreGlobals):
    """End to end: the real MIWaveTile 2x18 DepthU 256 PGR1 MXFP8 kernel is dropped."""
    res = _codegenResult([16, 16, 128, 1, 1, 2, 18, 4, 1], [16, 16, 1], {}, {})
    assert res.err == -2


@pytest.mark.parametrize("pgr", [1, 3])
def test_direct_to_vgpr_a_that_does_not_fit_is_dropped(restoreGlobals, monkeypatch, pgr):
    """DirectToVgprA has only the one-partition candidate, so a register overflow drops the kernel.

    The solution validator rejects tiles large enough to overflow for real, so the
    scheduler's register count is inflated instead.
    """
    kwargs = dict(
        mi=[16, 16, 128, 1, 1, 2, 2, 2, 1], workGroup=[32, 4, 1],
        problemTypeExtra={"SwizzleTensorA": True},
        paramsExtra={"DirectToLds": 1, "DirectToVgprA": True, "PrefetchGlobalRead": pgr,
                     "AssertSummationElementMultiple": 256, "AssertFree0ElementMultiple": 16})
    assert _codegenResult(**kwargs).err == 0
    monkeypatch.setattr(LogicalScheduler, "getNumVgpr", lambda *args, **kwargs: 10**6)
    assert _codegenResult(**kwargs).err == -2


def _dtvaKwargs(asem, **paramsExtra):
    return dict(
        mi=[16, 16, 128, 1, 1, 2, 2, 2, 1], workGroup=[32, 4, 1],
        problemTypeExtra={"SwizzleTensorA": True},
        paramsExtra={"DirectToLds": 1, "DirectToVgprA": True,
                     "AssertSummationElementMultiple": asem, "AssertFree0ElementMultiple": 16,
                     **paramsExtra})


def _inflateTailPeaks(monkeypatch):
    """Make only the K-tail layout overflow, by inflating the tile peaks of its flat allocation."""
    real = LogicalScheduler._compute_flat_tail_tile_state

    def inflated(self):
        state, peaks = real(self)
        return state, {tensor: 100 * peak for tensor, peak in peaks.items()}

    monkeypatch.setattr(LogicalScheduler, "_compute_flat_tail_tile_state", inflated)


@pytest.mark.parametrize("pgr", [1, 3])
def test_direct_to_vgpr_a_k_tail_that_does_not_fit_is_dropped(restoreGlobals, monkeypatch, pgr):
    """The tail reuses the main loop's A tiles, so the overflowing layout is its B and scale tiles."""
    assert _codegenResult(**_dtvaKwargs(128, PrefetchGlobalRead=pgr)).err == 0
    _inflateTailPeaks(monkeypatch)
    assert _codegenResult(**_dtvaKwargs(128, PrefetchGlobalRead=pgr)).err == -2


def _deepDepthUKwargs(mi, workGroup, depthU, pgr):
    return dict(
        mi=mi, workGroup=workGroup, problemTypeExtra={"SwizzleTensorA": True},
        paramsExtra={"DirectToLds": 1, "DirectToVgprA": True, "DepthU": depthU, "PrefetchGlobalRead": pgr,
                     "AssertSummationElementMultiple": 128, "AssertFree0ElementMultiple": 16})


_MT64X32 = ([16, 16, 128, 1, 1, 2, 2, 2, 1], [32, 4, 1])
_MT16X32 = ([16, 16, 128, 1, 1, 1, 2, 1, 1], [16, 4, 1])
# Seven A tiles per wave overflow the registers at any late A ring size at these depths.
_MT112X32 = ([16, 16, 128, 1, 1, 7, 1, 1, 2], [32, 2, 1])


@pytest.mark.parametrize("tile, depthU, pgr, reason", [
    pytest.param(_MT112X32, 512, 1, r"direct-to-vgpr A needs \d+ vgprs, \d+ available", id="du512-registers"),
    pytest.param(_MT112X32, 512, 3, r"direct-to-vgpr A needs \d+ vgprs, \d+ available", id="du512-pgr3-registers"),
    pytest.param(_MT16X32, 512, 3, r"MAINLOOP_C0\[\d+\]: a direct-to-vgpr A wait must leave \d+ loads in flight, "
                 r"above the vmcnt limit of 63", id="vmcnt-limit"),
])
def test_direct_to_vgpr_a_combination_that_does_not_fit_is_dropped_with_its_reason(
        restoreGlobals, capsys, tile, depthU, pgr, reason):
    capsys.readouterr()
    assert _codegenResult(**_deepDepthUKwargs(*tile, depthU, pgr)).err == -2
    assert re.search(r"Failed to generate assembly source code for .*: " + reason, capsys.readouterr().out)


@pytest.mark.parametrize("depthU, pgr", [(512, 1), (512, 2), (512, 3), (1024, 1)])
def test_direct_to_vgpr_a_deeper_depthu_that_fits_is_generated(restoreGlobals, depthU, pgr):
    assert _codegenResult(**_deepDepthUKwargs(*_MT64X32, depthU, pgr)).err == 0


@pytest.mark.parametrize("pgr", [1, 2])
def test_direct_to_vgpr_a_small_tile_tail_takes_tiles_of_its_own_instead_of_being_dropped(restoreGlobals, pgr):
    # MIWT 1x2 has 2 MFMAs per window, so the tail's late windows would reload main tiles read too recently.
    assert _codegenResult(**_deepDepthUKwargs(*_MT16X32, 512, pgr)).err == 0


_MT48X32 = ([16, 16, 128, 1, 1, 3, 1, 1, 2], [32, 2, 1])


def test_direct_to_vgpr_a_ring_fused_store_keeps_srda_for_the_loads_left_in_the_nll(restoreGlobals):
    # The late A ring keeps loads of the current DepthU in the NLL; a fused store that took SrdA for its SrdD
    # overwrote it before the last of them read it, which zeroed rows of D under StreamK.
    kwargs = _deepDepthUKwargs(*_MT48X32, 512, 2)
    kwargs["paramsExtra"].update({"StreamK": 3, "GlobalSplitUAlgorithm": "MultipleBuffer",
                                  "PostLoopStoreInNll": True})
    result = _codegenResult(**kwargs)
    assert result.err == 0
    srdA = re.search(r"\.set sgprSrdA, (\d+)", result.src).group(1)
    # The last definition is the post-loop store's, after SrdA is dead.
    srdD = re.findall(r"\.set sgprSrdD, (\d+)", result.src)[:-1]
    assert srdD and srdA not in srdD
