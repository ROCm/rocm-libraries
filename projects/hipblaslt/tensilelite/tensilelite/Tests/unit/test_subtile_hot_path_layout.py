# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Layout of the gfx950 MXFP8 subtile kernel: the plain-launch path stays contiguous.

Instruction fetch stalls once per 4 KiB page, so the executed path must not hop over
code that only grouped launches or deferred store variants run.  The emitted order is:

  plain argument path -> label_MultiGemmEnd -> main loop -> label_StaticGrid_CloseDone
  -> s_endpgm -> deferred blocks -> label_KernelEnd -> s_endpgm
  -> label_MultiGemm (grouped gemm argument search) -> branch back -> label_ASM_End

for persistent kernels; a non-persistent kernel keeps the search inline.
"""
import re

import pytest

import config_harness

from subtile_mxfp8_odd_test_helpers import DUAL_PERIOD, emit, emit_solution, make_params
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_MI = [16, 16, 128, 1, 1, 8, 8, 2, 2]


def _code(src):
    """Instructions and labels of the assembly text, without comments or blank lines."""
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return [op for line in src.splitlines() if (op := line.split("//", 1)[0].strip())]


def _static_grid_source(gfx950_iim, assembler):
    params = make_params(gfx950_iim, _MI, 128, 2, PrefetchLocalRead=1,
                         TileProcessingStrategy="StreamK", WorkAssignment="StaticGrid")
    params.pop("StreamK")  # Conflicts with the explicit TileProcessingStrategy.
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    assert sol.get("Valid")
    return emit_solution(assembler, sol)


def _amax_source(gfx950_iim, assembler):
    # StreamK conflicts with OutputAmaxD, so the non-bare kernel end is checked on the plain kernel.
    params = make_params(gfx950_iim, _MI, 128, 2, PrefetchLocalRead=1)
    params["ProblemType"].update(OutputAmaxD=True, DataTypeAmaxD="s", UseScaleCD=True)
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    assert sol.get("Valid")
    return emit_solution(assembler, sol)


@pytest.fixture(scope="module")
def sources(gfx950_iim, assembler):
    return {
        "static_grid": _static_grid_source(gfx950_iim, assembler),
        "plain": emit(gfx950_iim, assembler, _MI, **DUAL_PERIOD),
        "amax": _amax_source(gfx950_iim, assembler),
    }


@pytest.fixture
def kernel(sources):
    return sources["static_grid"], _code(sources["static_grid"])


def test_grouped_gemm_search_is_after_the_kernel_end(kernel):
    _, code = kernel
    end = code.index("label_KernelEnd:")
    assert code[end + 1] == "s_endpgm"
    assert code.index("label_MultiGemmEnd:") < end
    assert end + 1 < code.index("label_MultiGemm:") < code.index("label_ASM_End:")


def test_plain_argument_path_falls_through(kernel):
    _, code = kernel
    routed = code.index("label_ArgType3_Routed_To_ArgType0:")
    plain_end = code.index("label_MultiGemmEnd:")
    assert routed < plain_end
    assert "s_branch label_MultiGemmEnd" not in code[routed:plain_end]
    # ArgType 0 and 3 hop over the far jump into the grouped gemm argument search.
    hop = max(i for i in range(routed) if code[i] == "s_cbranch_scc1 label_ArgType3_Routed_To_ArgType0")
    far_jump = code[hop + 1:routed]
    assert far_jump[-1].startswith("s_setpc_b64")
    assert any("label_MultiGemm" in op for op in far_jump)


def test_out_of_line_block_returns_to_the_plain_path(kernel):
    src, code = kernel
    block = code[code.index("label_MultiGemm:"):code.index("label_ASM_End:")]
    assert block[-1].startswith("s_setpc_b64")
    tail = src[:src.index("label_ASM_End:")].rstrip().splitlines()[-1]
    assert tail.endswith("// branch to label_MultiGemmEnd")
    assert "return from out of line grouped gemm" in src


def test_static_grid_close_ends_the_program(sources):
    code = _code(sources["static_grid"])
    assert code[code.index("label_StaticGrid_CloseDone:") + 1] == "s_endpgm"


def test_non_persistent_kernel_keeps_the_inline_search(sources):
    # The epilogue of a non-persistent kernel UNDEFs sgprs the search still names.
    code = _code(sources["plain"])
    assert code.index("label_MultiGemm:") < code.index("label_MultiGemmEnd:") < code.index("label_KernelEnd:")


def test_non_bare_kernel_end_keeps_the_long_branch(sources):
    # The amax reduction runs after label_KernelEnd, so the loop exit must still jump there.
    src = sources["amax"]
    exit_line = next(ln for ln in src.splitlines() if "persistent loop done, skip deferred blocks" in ln)
    assert not exit_line.lstrip().startswith("s_endpgm")
    assert "label_KernelEnd, 4" in src[src.index(exit_line):][:300]


@pytest.mark.parametrize("name", ["static_grid", "plain"])
def test_kernel_assembles(sources, name):
    config_harness.assert_assembles(sources[name], f"hot_path_layout_{name}")
