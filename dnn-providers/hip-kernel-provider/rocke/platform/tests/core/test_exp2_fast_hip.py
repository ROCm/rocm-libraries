# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The HIP lowering of ``math.exp2_fast``: one ``__builtin_amdgcn_exp2f`` on the
float types, and a refusal, with one text in both engines, for any other operand.

``_math1`` of the HIP lowerer casts its operand through ``float``, which would
turn an integer operand into a float and the result back into an integer; the
LLVM lowerer refuses a non-f32 operand, and the HIP handler refuses everything
but f16, bf16 and f32.
"""

from __future__ import annotations

import pytest
from rocke.core.ir import BF16, F16, F32, I32, IRBuilder, PtrType
from rocke.tests.engines import (
    assert_both_engines_reject_hip,
    lower_hip_with_both_engines,
)

_ALIGN = {"f32": 4, "i32": 4, "f16": 2, "bf16": 2}


def _kernel(elem):
    """Y[i] = exp2_fast(X[i]), the elements of type ``elem``."""
    b = IRBuilder(f"exp2_fast_{elem.name}")
    b.kernel.attrs["max_workgroup_size"] = 64
    x = b.param("X", PtrType(elem, "global"))
    y = b.param("Y", PtrType(elem, "global"))
    i = b.thread_id_x()
    align = _ALIGN[elem.name]
    b.global_store(
        y, i, b.exp2_fast(b.global_load(x, i, elem, align=align)), align=align
    )
    b.ret()
    return b.kernel


@pytest.mark.parametrize("elem", [F32, F16, BF16], ids=lambda t: t.name)
def test_float_operands_lower_to_the_amdgcn_exp2_builtin_in_both_engines(elem):
    hip = lower_hip_with_both_engines(_kernel(elem), "gfx950")
    assert hip.count("__builtin_amdgcn_exp2f(") == 1, hip


def test_an_integer_operand_is_refused_by_both_engines():
    assert_both_engines_reject_hip(
        _kernel(I32),
        "gfx950",
        NotImplementedError,
        "math.exp2_fast supports f16, bf16 and f32 on HIP, got i32",
    )
