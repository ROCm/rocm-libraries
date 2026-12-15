# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""DirectToLds is a no-op for gfx950 subtile kernels, so every request must derive the same kernel.

The subtile global reads are hard-wired direct-to-LDS. Without normalisation the DirectToLds request still
reached the kernel name, DirectToLdsA/B and the derived LDS options, minting distinct names for one kernel.
"""

import pytest

from subtile_mxfp8_odd_test_helpers import make_params, solve
from tensilelite.SolutionStructs.Naming import getKernelNameMin, getSolutionNameMin
from tensilelite.SolutionStructs.Solution import Solution
from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

pytestmark = pytest.mark.unit

_MXFP8_MI = [16, 16, 128, 1, 1, 8, 4, 2, 4]
_BF16_MI = [16, 16, 32, 1, 1, 4, 4, 2, 2]
_DERIVED_FIELDS = [
    "DirectToLds", "DirectToLdsA", "DirectToLdsB", "DirectToLdsMXSA", "DtlPlusLdsBuf", "1LDSBuffer",
    "LdsOffsetA", "LdsOffsetB", "LdsNumBytes", "LdsNumElementsAlignedA", "LdsNumElementsAlignedB",
    "NonDTLTailLoopA", "NonDTLTailLoopB", "UsePLRPack",
]


def _bf16(gfx950_iim, assembler, directToLds, subtile, **over):
    params = make_params(gfx950_iim, _BF16_MI, 64, DirectToLds=directToLds, UseSubtileImpl=subtile,
                         PrefetchGlobalRead=2, PrefetchLocalRead=0, **over)
    problemType = {k: v for k, v in params["ProblemType"].items() if not k.startswith("MXBlock")}
    problemType.update(DataType="b", DestDataType="b", ComputeDataType="s")
    params["ProblemType"] = problemType
    params.update(matrixInstructionToMIParameters(
        _BF16_MI, params["ISA"], params["WavefrontSize"], problemType, params["WorkGroup"], gfx950_iim))
    return Solution(params, False, True, False, assembler, gfx950_iim)


def _mxfp8(gfx950_iim, assembler, directToLds):
    return solve(gfx950_iim, assembler, _MXFP8_MI, 128, DirectToLds=directToLds,
                 PrefetchGlobalRead=2, PrefetchLocalRead=0)


def _fingerprint(sol):
    return (getSolutionNameMin(sol, False), getKernelNameMin(sol, False),
            *(sol.get(field) for field in _DERIVED_FIELDS))


@pytest.mark.parametrize("directToLds", [0, 1, 2, 3])
def test_bf16_subtile_derives_the_direct_to_lds_kernel(gfx950_iim, assembler, directToLds):
    sol = _bf16(gfx950_iim, assembler, directToLds, True)
    assert sol["Valid"]
    assert sol["DirectToLds"] == 1
    assert sol["DirectToLdsA"] and sol["DirectToLdsB"]
    assert _fingerprint(sol) == _fingerprint(_bf16(gfx950_iim, assembler, 1, True))


@pytest.mark.parametrize("directToLds", [0, 1, 2, 3])
def test_mxfp8_subtile_derives_the_direct_to_lds_kernel(gfx950_iim, assembler, directToLds):
    sol = _mxfp8(gfx950_iim, assembler, directToLds)
    assert sol["Valid"]
    assert sol["DirectToLds"] == 1
    assert sol["DirectToLdsA"] and sol["DirectToLdsB"]
    assert _fingerprint(sol) == _fingerprint(_mxfp8(gfx950_iim, assembler, 1))


def test_subtile_dtl_plus_lds_buf_is_dropped_whatever_the_direct_to_lds_request(gfx950_iim, assembler):
    sols = [_bf16(gfx950_iim, assembler, dtl, True, DtlPlusLdsBuf=1) for dtl in (0, 1)]
    assert [sol["DtlPlusLdsBuf"] for sol in sols] == [0, 0]
    assert _fingerprint(sols[0]) == _fingerprint(sols[1])


def test_non_subtile_direct_to_lds_request_is_unchanged(gfx950_iim, assembler):
    off = _bf16(gfx950_iim, assembler, 0, False)
    on = _bf16(gfx950_iim, assembler, 1, False)
    assert off["Valid"] and on["Valid"]
    assert (off["DirectToLds"], off["DirectToLdsA"], off["DirectToLdsB"]) == (0, False, False)
    assert (on["DirectToLds"], on["DirectToLdsA"], on["DirectToLdsB"]) == (1, True, True)
    assert getSolutionNameMin(off, False) != getSolutionNameMin(on, False)
