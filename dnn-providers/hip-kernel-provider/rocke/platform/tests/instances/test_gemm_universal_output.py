# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``UniversalGemmSpec.output``: the buffer the kernel writes, and what the host owes it.

The spec declares its output once, and the kernel's output parameter is
emitted from that declaration. These tests pin what the declaration says for
each split-K degree, and that the built kernel's output parameter is the one
declared. They need no GPU.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from rocke.core.ir import PtrType, dtype_to_ir_type
from rocke.dispatch import GemmRequest, dispatch_gemm_bf16, dispatch_gemm_fp16
from rocke.instances.common.gemm_universal import (
    UniversalGemmOutput,
    build_universal_gemm,
)

_DISPATCH = {"fp16": dispatch_gemm_fp16, "bf16": dispatch_gemm_bf16}


def _spec(dtype: str, split_k: int):
    """The dispatcher's gfx950 RCR spec for a square shape, at ``split_k``."""
    request = GemmRequest(M=512, N=512, K=1024, arch="gfx950", dtype=dtype)
    spec = _DISPATCH[dtype](request).spec
    return replace(spec, trait=replace(spec.trait, split_k=split_k))


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_without_split_k_the_kernel_overwrites_c(dtype):
    assert _spec(dtype, 1).output == UniversalGemmOutput(
        param_name="C", dtype=dtype, result_dtype=dtype, accumulates=False
    )


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("split_k", [2, 8])
def test_split_k_adds_into_an_f32_workspace(dtype, split_k):
    assert _spec(dtype, split_k).output == UniversalGemmOutput(
        param_name="Cf32", dtype="fp32", result_dtype=dtype, accumulates=True
    )


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("split_k", [1, 2])
def test_the_kernel_output_parameter_is_the_declared_one(dtype, split_k):
    spec = _spec(dtype, split_k)
    output = spec.output
    kernel = build_universal_gemm(spec, arch="gfx950")
    param = kernel.params[2]
    assert param.name == output.param_name
    assert isinstance(param.type, PtrType)
    assert param.type.pointee == dtype_to_ir_type(output.dtype)
    # An accumulating output is read back by its atomics; only an overwritten
    # one may promise the compiler it is never read.
    assert param.attrs.get("writeonly", False) is not output.accumulates
