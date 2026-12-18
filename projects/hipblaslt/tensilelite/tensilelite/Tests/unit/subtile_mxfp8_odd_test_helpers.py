# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Solution template and kernel emission shared by the odd MIWaveTile mxfp8 subtile tests (gfx950)."""

import re
import shutil

import pytest

from tensilelite.SolutionStructs.Solution import Solution

# The two paths of an mxfp8 subtile kernel.  DepthU and PrefetchGlobalRead
# have no default in this template: every test names the path it pins, so a
# test cannot move to the other one unnoticed.
DUAL_PERIOD = dict(depth_u=128, PrefetchGlobalRead=2, PrefetchLocalRead=0)
SINGLE_PERIOD = dict(depth_u=256, PrefetchGlobalRead=1, PrefetchLocalRead=1)
# for a test whose assertions hold on both: @BOTH_PATHS and a `path` argument
BOTH_PATHS = pytest.mark.parametrize("path", [DUAL_PERIOD, SINGLE_PERIOD], ids=["DepthU128", "DepthU256"])


def make_params(gfx950_iim, mi, depth_u, PrefetchGlobalRead=2, **over):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx950")
    problem_type = {
        "OperationType": "GEMM", "DataType": "F8", "DestDataType": "b",
        "ComputeDataType": "s", "HighPrecisionAccumulate": True,
        "TransposeA": True, "TransposeB": False, "UseBeta": True,
        "Batched": True, "StridedBatched": True, "MXBlockA": 32, "MXBlockB": 32,
    }
    params = {
        "ProblemType": problem_type, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 64, "DepthU": depth_u,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": PrefetchGlobalRead, "PrefetchLocalRead": 0,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "LdsPadA": -1, "LdsPadB": -1, "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1,
        "1LDSBuffer": 0, "VectorWidthA": -1, "VectorWidthB": -1, "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
        "SourceSwap": False, "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer", "DirectToLds": 1, "StreamK": 0,
        "PrefetchAcrossPersistent": 0, "UseSubtileImpl": True, "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False, "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 4,
    }
    params.update(over)
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], gfx950_iim))
    return params


def _named_path(depth_u, PrefetchGlobalRead, over):
    """(DepthU, PrefetchGlobalRead, other overrides) of a call.

    A call that names no DepthU takes the single-period path, and one that names
    no PrefetchGlobalRead takes 2; the tests that pin a path pass both.
    """
    if depth_u is None:
        over = dict(SINGLE_PERIOD, **over)
        depth_u = over.pop("depth_u")
        default_pgr = over.pop("PrefetchGlobalRead")
    else:
        default_pgr = 2
    return depth_u, default_pgr if PrefetchGlobalRead is None else PrefetchGlobalRead, over


def solve(gfx950_iim, assembler, mi, depth_u=None, PrefetchGlobalRead=None, **over):
    depth_u, PrefetchGlobalRead, over = _named_path(depth_u, PrefetchGlobalRead, over)
    params = make_params(gfx950_iim, mi, depth_u, PrefetchGlobalRead, **over)
    return Solution(params, False, True, False, assembler, gfx950_iim)


def emit(gfx950_iim, assembler, mi, depth_u=None, PrefetchGlobalRead=None, **over):
    sol = solve(gfx950_iim, assembler, mi, depth_u, PrefetchGlobalRead, **over)
    assert sol.get("Valid"), f"solution rejected: mi={mi} depth_u={sol['DepthU']} PrefetchGlobalRead={sol['PrefetchGlobalRead']}"
    assert bool(sol.get("_DualPeriodMXFP8")) == (sol["DepthU"] == 128)
    return emit_solution(assembler, sol)


def emit_solution(assembler, sol):
    from tensilelite.Toolchain.Validators import validateToolchain
    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("gfx950 assembly toolchain (amdclang++) unavailable")

    from tensilelite.create_library.run import (
        generateKernelObjectsFromSolutions, processKernelSource)
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.Common.Types import DebugConfig
    import rocisa
    from rocisa_test_state import preserve_rocisa_kernel_state

    with preserve_rocisa_kernel_state():
        for kernel in generateKernelObjectsFromSolutions([sol]):
            ri = rocisa.rocIsa.getInstance()
            ri.init(tuple(kernel["ISA"]), shutil.which(cxx))
            ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
            kernel["BaseName"] = "odd_mxfp8_probe"
            try:
                kernel.duplicate = False
            except Exception:
                pass
            kwa = KernelWriterAssembly(assembler, DebugConfig())
            res = processKernelSource(kwa, ri.getData(), ri.getOutputOptions(), False, kernel)
            assert res.err == 0, f"odd mxfp8 codegen failed (err={res.err}) mi={sol['MatrixInstruction']}"
            return res.src.decode(errors="replace") if isinstance(res.src, (bytes, bytearray)) else res.src
    pytest.fail("no kernel object generated")


_REGION_RE = re.compile(r"/\* (\w+) start \*/\n(.*?)/\* \1 end \*/", re.S)


def loop_regions(src):
    """{label: text} of the loop regions of an emitted kernel.

    LogicalScheduler._emitLoop brackets every region it emits with the
    comments "<label> start" and "<label> end"; the assembly text carries no
    other handle on a region, so this is the one place that knows the form.
    """
    return {m.group(1): m.group(2) for m in _REGION_RE.finditer(src)}


def loop_region(src, label):
    """Text of one loop region; fails naming the regions the kernel does have."""
    regions = loop_regions(src)
    assert label in regions, (
        f"no loop region {label} in the emitted kernel: no '/* {label} start */ ... /* {label} end */' "
        f"comment pair (regions found: {sorted(regions) or 'none'})")
    return regions[label]


def code_lines(text):
    """Instructions of assembly text, whitespace-normalized: no comments, labels or blank lines."""
    out = []
    for line in text.splitlines():
        line = " ".join(line.split("//")[0].split())
        if line and not line.startswith("/*") and not line.endswith(":"):
            out.append(line)
    return out
