# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
################################################################################
# ISA-level regression for the gradient bias store (Gradient, UseBias, BiasSrc D)
# in front of an in-place conversion to the destination type.
#
# The bias store writes the fp32 accumulators of an element.  With a 16-bit
# destination the conversion that follows packs into the same registers.  The
# gfx940 family, including gfx950, reads the data registers of a dwordx3/x4
# store late, so without wait states the first register of each store holds the
# packed bf16 pair instead of the fp32 value (every fourth bias row is wrong).
# The E store has the same rule (fp16_use_e_wide_store.yaml).
#
# It needs the gfx950 assembly toolchain (amdclang++); it skips otherwise.
################################################################################

import re
import shutil

import pytest

_STORE = re.compile(r"^buffer_store_dwordx[34] v\[vgprValuC\+(\d+):vgprValuC\+\d+\+(\d+)\].*")
_VDST = re.compile(r"^v_\w+ v\[?(?:vgprValuC\+)?(\d+)")


def _emit(dest, subtile):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Common.Capabilities import makeIsaInfoMap
    from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
    from tensilelite.Toolchain.Validators import validateToolchain, ToolchainDefaults
    from tensilelite.Common.GlobalParameters import assignGlobalParameters
    from tensilelite.SolutionStructs.Solution import Solution
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("gfx950 assembly toolchain (amdclang++) unavailable")

    isa = gfxToIsa("gfx950")
    iim = makeIsaInfoMap([isa], cxx)
    bundler = validateToolchain(ToolchainDefaults.OFFLOAD_BUNDLER)
    asm = makeAssemblyToolchain(cxx, bundler, "default").assembler
    assignGlobalParameters({}, iim)

    mi = [16, 16, 32, 1, 1, 4, 4, 2, 2]
    pt = {"OperationType": "GEMM", "DataType": "b", "DestDataType": dest,
          "ComputeDataType": "s", "HighPrecisionAccumulate": True,
          "TransposeA": True, "TransposeB": False, "UseBeta": True,
          "Batched": True, "StridedBatched": True,
          "Gradient": True, "UseBias": 1, "BiasSrc": "D", "ActivationFuncCall": True}
    params = {"ProblemType": pt, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 64, "DepthU": 64,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 1, "PrefetchLocalRead": 0,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "LdsPadA": -1, "LdsPadB": -1, "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1,
        "1LDSBuffer": 0, "VectorWidthA": -1, "VectorWidthB": -1, "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
        "SourceSwap": False, "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer",
        "DirectToLds": 1, "PrefetchAcrossPersistent": 0,
        "UseSubtileImpl": subtile, "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False, "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 4}
    params.update(matrixInstructionToMIParameters(
        mi, isa, 64, pt, params["WorkGroup"], iim))
    sol = Solution(params, False, True, False, asm, iim)
    assert sol.get("Valid"), "solution did not validate"

    from tensilelite.create_library.run import (
        generateKernelObjectsFromSolutions, processKernelSource)
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.Common.Types import DebugConfig
    import rocisa

    kwa = KernelWriterAssembly(asm, DebugConfig())
    for kernel in generateKernelObjectsFromSolutions([sol]):
        ri = rocisa.rocIsa.getInstance()
        ri.init(tuple(kernel["ISA"]), shutil.which(cxx))
        ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
        kernel["BaseName"] = "gradient_bias_wait_probe"
        try:
            kernel.duplicate = False
        except Exception:
            pass
        res = processKernelSource(
            kwa, ri.getData(), ri.getOutputOptions(), False, kernel)
        assert res.err == 0, "kernel codegen failed (err=%s)" % res.err
        src = res.src
        if isinstance(src, (bytes, bytearray)):
            src = src.decode(errors="replace")
        return src
    pytest.skip("no kernel object generated")


def _scan(src):
    """(wide bias stores, [line] of those whose data registers the next instruction writes)."""
    base = int(re.search(r"^\.set vgprValuC, (\d+)", src, re.M)[1])
    code = [(n, l.split("//")[0].strip()) for n, l in enumerate(src.splitlines(), 1)]
    code = [(n, c) for n, c in code if c and not c.startswith(("/*", "label_", "."))]
    stores, bad = 0, []
    for i, (n, c) in enumerate(code):
        m = _STORE.match(c)
        if not m or "store Bias" not in src.splitlines()[n - 1]:
            continue
        stores += 1
        first = base + int(m[1])
        held = range(first, first + int(m[2]) + 1)
        nxt = code[i + 1][1] if i + 1 < len(code) else ""
        w = _VDST.match(nxt)
        if w and not nxt.startswith(("v_cmp", "buffer_")):
            dst = int(w[1]) + (base if "vgprValuC+" in nxt.split(",")[0] else 0)
            if dst in held:
                bad.append(n)
    return stores, bad


@pytest.mark.parametrize("subtile", [False, True])
def test_no_write_of_bias_store_data_in_the_next_instruction(subtile):
    stores, bad = _scan(_emit("b", subtile))
    assert stores, "no wide bias store: the scan no longer matches the kernel"
    assert not bad, "%d of %d bias stores are followed by a write of their data, first at line %d" % (
        len(bad), stores, bad[0])


def test_no_wait_states_without_a_conversion():
    """An fp32 destination is stored from the accumulators as they are: nothing to wait for."""
    src = _emit("s", False)
    lines = [l.split("//")[0].strip() for l in src.splitlines()]
    after = [lines[i + 1] for i, l in enumerate(lines) if l.startswith("buffer_store") and "SrdBias" in l]
    assert after and not any(a.startswith("s_nop") for a in after)
