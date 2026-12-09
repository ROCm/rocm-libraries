# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Staging registers of the Stream-K partials store of subtile kernels.

A workgroup that computed only part of a tile's K range writes its accumulators
to the Stream-K workspace: it copies them into staging vgprs and stores those.
The store checks the staging vgprs out of the register pool, so their indices
are absolute.  The block is emitted behind the post-loop code, where the
assembler symbol vgprValuC holds the post-loop ValuC base; an operand written as
"vgprValuC + index" is therefore only the checked-out register while vgprValuC
is 0.  With the base added, the staging window sits that many registers higher:

  * on a D accumulator tile that did not fit the accumulator registers and was
    placed in the vgprs (more than 64 MFMA tiles per wave), which is still
    live: wrong results;
  * past v255 when the staging registers reach the top of the vgprs, which
    does not assemble.

vgprValuC can be 0 for the block where the accumulators are read with absolute
operands (gfx950).  With MIArchVgpr (gfx1250) the accumulators are vgprs named
"vgprValuC + n" from the D-tile base, so the symbol keeps that base and the
block stages and stores one base higher, both sides alike.

These tests generate such kernels and read the registers of the emitted block:
which registers the staging moves read, which they write, and which the
workspace stores read.
"""

import contextlib
import copy
import re
import shutil

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution

pytestmark = pytest.mark.unit

_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))

# MatrixInstruction: MIWaveTile at [5], [6]; MIWaveGroup at [7], [8]
_SPILLS_D = [16, 16, 128, 1, 1, 8, 10, 2, 2]     # MT256x320: 80 tiles per wave, 16 D tiles in the vgprs
_TOP_OF_POOL = [16, 16, 128, 1, 1, 6, 10, 2, 2]  # MT192x320: 60 tiles per wave, staging up to v255
_SMALL = [16, 16, 128, 1, 1, 4, 4, 2, 2]         # MT128x128


# the bf16 Stream-K subtile kernel of Tests/common/persistent/gfx1250/streamk/sk_bf16gemm_tdm_subtile.yaml (MT96x96)
_GFX1250_MI = [16, 16, 32, 1, 1, 3, 3, 2, 2]


@contextlib.contextmanager
def _globals_for(iim):
    """globalParameters, validParameters and defaultSolution set up for one architecture, restored afterwards."""
    from tensilelite.Common.GlobalParameters import globalParameters, assignGlobalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved = [(params, copy.deepcopy(dict(params))) for params in (globalParameters, validParameters, defaultSolution)]
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    try:
        assignGlobalParameters({}, iim)
        yield
    finally:
        for params, snapshot in saved:
            params.clear()
            params.update(snapshot)


def _emit(arch, iim, assembler, problem_type, params):
    """(writer, assembly text) of one Stream-K subtile kernel."""
    import rocisa
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.SolutionStructs.Solution import Solution
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
    from tensilelite.Toolchain.Validators import validateToolchain
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions, processKernelSource

    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("assembly toolchain (amdclang++) unavailable")
    isa = gfxToIsa(arch)
    params = dict(params, ProblemType=problem_type, ISA=isa)
    with _globals_for(iim):
        params.update(matrixInstructionToMIParameters(params["MatrixInstruction"], isa, params["WavefrontSize"], problem_type,
                                                      params["WorkGroup"], iim))
        sol = Solution(params, False, True, False, assembler, iim)
        assert sol["Valid"]
        kernel = next(iter(generateKernelObjectsFromSolutions([sol])))
        ri = rocisa.rocIsa.getInstance()
        ri.init(tuple(kernel["ISA"]), shutil.which(cxx))
        ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
        kernel["BaseName"] = "streamk_partials_probe"
        writer = KernelWriterAssembly(assembler, DebugConfig())
        res = processKernelSource(writer, ri.getData(), ri.getOutputOptions(), False, kernel)
    assert res.err == 0, "kernel generation failed (err=%s)" % res.err
    return writer, (res.src.decode(errors="replace") if isinstance(res.src, (bytes, bytearray)) else res.src)


def _generate(gfx950_iim, assembler, mi, dest, streamK=3, **problemType):
    """(writer, assembly text) of one gfx950 MXFP8 subtile Stream-K kernel (streamK 3: static grid, 5: hybrid)."""
    problem_type = {
        "OperationType": "GEMM", "DataType": "F8", "DestDataType": dest,
        "ComputeDataType": "s", "HighPrecisionAccumulate": True,
        "TransposeA": True, "TransposeB": False, "UseBeta": True,
        "Batched": True, "StridedBatched": True, "MXBlockA": 32, "MXBlockB": 32,
    }
    problem_type.update(problemType)
    params = {
        "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 64, "DepthU": 128,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 0,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "LdsPadA": -1, "LdsPadB": -1, "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1,
        "1LDSBuffer": 0, "VectorWidthA": -1, "VectorWidthB": -1, "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
        "SourceSwap": False, "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer", "DirectToLds": 1, "StreamK": streamK,
        "PrefetchAcrossPersistent": 0, "UseSubtileImpl": True, "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False, "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 4,
    }
    return _emit("gfx950", gfx950_iim, assembler, problem_type, params)


def _generate_gfx1250(gfx1250_iim, assembler, **overrides):
    """(writer, assembly text) of one gfx1250 bf16 subtile Stream-K kernel (MIArchVgpr; static grid unless overridden)."""
    problem_type = {
        "OperationType": "GEMM", "DataType": "B", "DestDataType": "B",
        "ComputeDataType": "s", "HighPrecisionAccumulate": True,
        "TransposeA": True, "TransposeB": False, "UseBeta": True,
        "Batched": True, "Activation": False, "UseBias": 0,
    }
    params = {
        "MatrixInstruction": _GFX1250_MI,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 32, "DepthU": 128,
        "KernelLanguage": "Assembly", "UseSgprForGRO": 0, "ForceDisableShadowInit": True,
        "ClusterLocalRead": 0, "TransposeLDS": -1, "LDSTrInst": True, "TDMInst": 3,
        "PrefetchAcrossPersistent": 0, "PrefetchGlobalRead": 1, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 3, "SourceSwap": True, "StoreRemapVectorWidth": 0, "GlobalSplitU": 0,
        "GlobalReadVectorWidthA": 8, "GlobalReadVectorWidthB": 8, "ExpandPointerSwap": False,
        "VectorWidthA": -1, "VectorWidthB": -1, "LocalReadVectorWidth": -1, "1LDSBuffer": 0,
        "StoreVectorWidth": -1, "TileProcessingStrategy": "StreamK", "WorkAssignment": "StaticGrid",
        "StaggerU": 0, "DirectToVgprA": False, "DirectToVgprB": False, "UseSubtileImpl": True,
        "WorkGroupMapping": 1,
    }
    params.update(overrides)
    return _emit("gfx1250", gfx1250_iim, assembler, problem_type, params)


_SET_VALUC = re.compile(r"^\.set vgprValuC, (\d+)")
# a staging move: destination "vgprValuC + index"; source an accumulator register (acc<n>), a vgpr by number (a D
# tile kept in the vgprs) or, with MIArchVgpr, "vgprValuC + n"
_STAGE = re.compile(r"^v_(?:accvgpr_read|mov)_b32 v\[vgprValuC\+(\d+)\], (?:(acc)(\d+)|v(\d+)|v\[vgprValuC\+(\d+)\])(?!\S)")
_WS_STORE = re.compile(r"^buffer_store_(?:dword(?:x[24])?|b(?:32|64|96|128)) v(?:\[(\d+):(\d+)\]|(\d+)), v\d+, s\[sgprSrdWS:")


def _partials_block(src):
    """(staging vgprs written, their sources, vgprs stored to the workspace, vgprValuC values set from the block on) of the
    partials block.  A source is ("acc", n) for an accumulator register and ("v", n) for a vgpr.

    The block starts at its label (deferred behind the post-loop code for the
    static grid, in place for the dynamic and hybrid strategies) and ends
    at the first label behind its stores; a vgprValuC set there (before any
    other block names a register) is still reported.
    """
    valuc, inside, done, staged, sources, stored, sets = 0, False, False, [], [], [], []
    lines = src.splitlines()
    # (a deferred block leaves a stub with the plain label where it would have been)
    label = next(l for l in ("label_GW_Partials_E0_Deferred:", "label_GW_Partials_E0:") if l in lines)
    for line in lines:
        m = _SET_VALUC.match(line)
        if m:
            valuc = int(m.group(1))
            if inside:
                sets.append(valuc)
                if stored:
                    break
            continue
        if line == label:
            inside = True
            continue
        if not inside:
            continue
        if stored and line.startswith("label_"):
            done = True
        if done:
            continue
        m = _STAGE.match(line)
        if m:
            staged.append(valuc + int(m.group(1)))
            if m.group(2):
                sources.append(("acc", int(m.group(3))))
            elif m.group(4):
                sources.append(("v", int(m.group(4))))
            else:
                sources.append(("v", valuc + int(m.group(5))))
            continue
        m = _WS_STORE.match(line)
        if m:
            lo, hi = (int(m.group(1)), int(m.group(2))) if m.group(1) else (int(m.group(3)),) * 2
            stored.extend(range(lo, hi + 1))
    return staged, sources, stored, sets


# the activation functions of the shipped problem types hold vgprs below the post-loop ValuC base
_ACTIVATION = {"Activation": True, "ActivationType": "hipblaslt_all"}


@pytest.mark.parametrize("mi, dest, streamK, problemType, spilledTiles", [
    (_SPILLS_D, "s", 3, {}, 16), (_TOP_OF_POOL, "s", 3, _ACTIVATION, 0), (_SMALL, "s", 3, {}, 0), (_SMALL, "b", 3, _ACTIVATION, 0),
    (_SMALL, "s", 5, _ACTIVATION, 0), (_SMALL, "b", 5, _ACTIVATION, 0)])
def test_partials_are_staged_in_the_registers_the_store_checked_out(gfx950_iim, assembler, mi, dest, streamK, problemType, spilledTiles):
    writer, src = _generate(gfx950_iim, assembler, mi, dest, streamK=streamK, **problemType)
    spilled = set()
    for lo, hi in writer.states.subtileSpilledDRanges:
        spilled.update(range(lo, hi))
    assert len(writer.states.subtileSpilledDRanges) == spilledTiles
    staged, sources, stored, sets = _partials_block(src)
    assert sets[:1] == [0], "the block names its staging registers from ValuC base 0"
    tiles = mi[5] * mi[6]
    # (the batches of a large tile reuse the staging registers)
    assert len(staged) == 4 * tiles, "one staging register per accumulator register of the wave"
    # every accumulator of the wave is staged once: the accumulator registers, then the D tiles kept in the vgprs
    assert sorted(sources) == sorted([("acc", n) for n in range(min(4 * tiles, 256))] + [("v", r) for r in spilled]), \
        "the staging moves read something other than the accumulators"
    # the staging window is inside the vgprs and off every live D accumulator
    assert max(staged) <= 255, "staging register v%d does not exist" % max(staged)
    assert not spilled.intersection(staged), \
        "staged over D accumulators in the vgprs: %s" % sorted(spilled.intersection(staged))
    # the workspace store reads what was staged (float32 stores every register;
    # the 16-bit destinations convert in place first and store the packed registers)
    assert set(stored) <= set(staged)
    if dest == "s":
        assert sorted(stored) == sorted(staged)
    else:
        assert stored


@pytest.mark.parametrize("streamK", [3, 5])
def test_partials_block_restores_the_valuc_base(gfx950_iim, assembler, streamK):
    """The block names registers from base 0 and gives vgprValuC back to the code emitted behind it."""
    writer, src = _generate(gfx950_iim, assembler, _SMALL, "s", streamK=streamK, **_ACTIVATION)
    lines = src.splitlines()
    begin = max(i for i, l in enumerate(lines) if l in ("label_GW_Partials_E0_Deferred:", "label_GW_Partials_E0:"))
    post = next(int(_SET_VALUC.match(l).group(1)) for l in lines[:begin][::-1] if _SET_VALUC.match(l))
    assert post > 0, "the post-loop ValuC base of this kernel is not 0, so the pin matters"
    assert _partials_block(src)[3] == [0, post]


@pytest.mark.parametrize("overrides", [{}, {"WorkAssignment": "Hybrid"}], ids=["static", "hybrid"])
def test_partials_of_an_arch_vgpr_kernel_read_the_accumulators(gfx1250_iim, assembler, overrides):
    """With MIArchVgpr the accumulators are the D-tile vgprs, named from vgprValuC: the block keeps that base."""
    writer, src = _generate_gfx1250(gfx1250_iim, assembler, **overrides)
    kernel_valuc = writer.states.c.startVgprValu
    accumulators = set(range(kernel_valuc, kernel_valuc + writer.states.c.numVgprValu))
    assert kernel_valuc > 0, "the D-tile base of this kernel is not 0, so a base of 0 for the block would move the sources"
    staged, sources, stored, sets = _partials_block(src)
    assert {kind for kind, _ in sources} == {"v"}
    assert {reg for _, reg in sources} == accumulators, "the staging moves read something other than the D-tile registers"
    assert len(sources) == len(accumulators), "every accumulator register of the wave is staged once"
    assert not accumulators.intersection(staged), "staged over the accumulators"
    assert max(staged) <= 255, "staging register v%d does not exist" % max(staged)
    assert stored and set(stored) <= set(staged), "the workspace store reads registers that were not staged"
    assert 0 not in sets, "vgprValuC must keep the D-tile base inside the block"
