# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
################################################################################
# Codegen regression for LDSSegmentBRotate local-read addresses: LocalReadAddrB+1 is
# set once from +0 plus a per-wave delta held in a temporary SGPR, then every swap,
# reset and init moves it together with +0. No SGPR keeps the delta for the kernel.
# Aligned F8 kernels swap by xor with a constant; tight bf16 kernels swap through
# the per-lane LocalReadSwapAddrB mask, which is built from +0 only.
# CPU-only gfx1250 codegen (stinkytofu); no GPU is touched.
################################################################################

import copy
import re
import shutil

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution, globalParameters
from tensilelite.Common.ValidParameters import validParameters
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def _gp_gfx1250(gfx1250_iim):
    from tensilelite.Common.GlobalParameters import assignGlobalParameters

    saved = (copy.deepcopy(dict(globalParameters)), copy.deepcopy(dict(validParameters)),
             copy.deepcopy(dict(defaultSolution)))
    assignGlobalParameters({}, gfx1250_iim)
    yield
    for target, state in zip((globalParameters, validParameters, defaultSolution), saved):
        target.clear()
        target.update(state)


# Kernels from Tests/common/gemm/gfx12/segment_b_rotate_gfx1250.yaml.
_KERNELS = {
    # F8 MT128x128, aligned layout: power-of-two xor swap.
    "f8_aligned": dict(dtype="F8", dest="s", mi=[16, 16, 128, 1, 1, 4, 4, 2, 2], vwa=-1, vwb=2, pad=-1),
    # bf16 MT128x192, tight paired layout: StoreSwapAddr.
    "bf16_tight": dict(dtype="b", dest="b", mi=[16, 16, 32, 1, 1, 4, 6, 2, 2], vwa=4, vwb=1, pad=0),
}


def _params(iim, kind, tps):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    k = _KERNELS[kind]
    isa = gfxToIsa("gfx1250")
    problem_type = {
        "OperationType": "GEMM", "DataType": k["dtype"], "DestDataType": k["dest"],
        "ComputeDataType": "s", "HighPrecisionAccumulate": True, "TransposeA": True,
        "TransposeB": False, "UseBeta": True, "Batched": True, "SupportUserArgs": True,
    }
    params = {
        "ProblemType": problem_type, "ISA": isa, "MatrixInstruction": k["mi"],
        "WorkGroup": [16, 16, 1], "WavefrontSize": 32, "DepthU": 256,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "TransposeLDS": -1, "LdsPadA": k["pad"], "LdsPadB": k["pad"],
        "LdsBlockSizePerPadA": k["pad"], "LdsBlockSizePerPadB": k["pad"], "1LDSBuffer": 0,
        "VectorWidthA": k["vwa"], "VectorWidthB": k["vwb"], "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
        "SourceSwap": True, "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer", "TDMInst": 3, "HalfPLR": 0,
        "TDMSplit": False, "LDSTrInst": False, "LDSSegmentInterleave": 1,
        "LDSSegmentBRotate": 1, "TileProcessingStrategy": tps,
        "StoreRemapVectorWidth": 0, "WorkGroupMapping": 1, "UseSgprForGRO": 0,
        "ForceDisableShadowInit": True,
    }
    params.update(matrixInstructionToMIParameters(
        k["mi"], isa, params["WavefrontSize"], problem_type, params["WorkGroup"], iim))
    return params


def _emit_asm(iim, assembler, kind, tps):
    import rocisa
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.SolutionStructs.Naming import getKernelFileBase
    from tensilelite.create_library.run import (generateKernelObjectsFromSolutions,
                                                  processKernelSource)
    from rocisa_test_state import preserve_rocisa_kernel_state

    sol = Solution(_params(iim, kind, tps), False, True, False, assembler, iim)
    assert sol.get("Valid"), "solution did not validate"
    with preserve_rocisa_kernel_state():
        kwa = KernelWriterAssembly(assembler, DebugConfig())
        (kernel,) = generateKernelObjectsFromSolutions([sol])
        ri = rocisa.rocIsa.getInstance()
        ri.init(tuple(kernel["ISA"]), shutil.which("amdclang++") or "/usr/bin/amdclang++")
        ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
        kernel.duplicate = False
        kernel["BaseName"] = getKernelFileBase(False, kernel)
        res = processKernelSource(kwa, ri.getData(), ri.getOutputOptions(), False, kernel)
        assert res.err == 0, "kernel codegen failed (err=%s)" % res.err
        src = res.src
        return src.decode(errors="replace") if isinstance(src, (bytes, bytearray)) else src


@pytest.fixture(scope="module")
def asm_cache(_gp_gfx1250, gfx1250_iim, assembler):
    cache = {}

    def get(kind, tps):
        if (kind, tps) not in cache:
            cache[(kind, tps)] = _emit_asm(gfx1250_iim, assembler, kind, tps)
        return cache[(kind, tps)]

    return get


def _writes(asm, reg):
    """(mnemonic, sources, comment) of every instruction writing v[vgprLocalReadAddrB+reg], in order."""
    pat = r"^(v_\w+) v\[vgprLocalReadAddrB%s\],([^/\n]*)//\s*([^<\n]*?)\s*(?:<|$)" % (r"\+1" if reg else r"(?:\+0)?")
    return [(m, s.strip(), c) for m, s, c in re.findall(pat, asm, re.M)]


_UPDATES = ("swap Red Blk", "Set LRA to first buffer offset", "reset Red,Blk -> Red", "remove lro damage")


@pytest.mark.parametrize("tps", ["None", "StreamK"])
@pytest.mark.parametrize("kind", ["f8_aligned", "bf16_tight"])
def test_b_rotate_updates_second_address_without_delta_sgpr(asm_cache, kind, tps):
    asm = asm_cache(kind, tps)
    assert "RotateLRDelta" not in asm
    w1 = _writes(asm, 1)
    # Only setup derives +1 from +0 and a (temporary) scalar delta.
    fromDelta = [w for w in w1 if re.fullmatch(r"s\d+, v\[vgprLocalReadAddrB\+0\]", w[1])]
    assert [w[2] for w in fromDelta] == ["B-rotate: other component"] * \
        asm.count("B-rotate: pair 1 reads the other component first")
    storeSwap = "vgprLocalReadSwapAddrB" in asm
    assert storeSwap == (kind == "bf16_tight")
    if storeSwap:
        # The swap mask is per lane and built from +0, so +1 holds +1 - +0 while +0 moves.
        events = re.findall(r"^v_\w+ v\[vgprLocalReadAddrB(\+[01])?\],[^/\n]*//\s*([^<\n]*?)\s*(?:<|$)", asm, re.M)
        held, maskUpdates = False, 0
        for reg, comment in events:
            if comment == "B-rotate: +1 - +0":
                held = True
            elif comment == "B-rotate: +1 = +0 + delta":
                assert held
                held = False
            elif comment in ("swap Red Blk", "Set LRA to first buffer offset"):
                assert reg != "+1" and held, "LocalReadAddrB+0 moved by its mask outside the delta hold"
                maskUpdates += 1
        assert maskUpdates > 0 and not held
    # Constant updates (xor/and with the buffer block, tail damage) apply to +1 as to +0.
    for comment in _UPDATES:
        if storeSwap and comment in ("swap Red Blk", "Set LRA to first buffer offset"):
            continue
        on0 = {(m, src.replace("B]", "B+1]").replace("B+0]", "B+1]")) for m, src, c in _writes(asm, 0) if c == comment}
        on1 = {(m, src) for m, src, c in w1 if c == comment}
        assert on0 == on1, comment
    assert any(c == "swap Red Blk" for _, _, c in _writes(asm, 0))
