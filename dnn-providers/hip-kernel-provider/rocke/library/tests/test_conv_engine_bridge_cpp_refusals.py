# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The C++ conv builders get every field that shapes a kernel.

``kernels.conv.engine_bridge`` turns a spec into the dict the
``rocke_library_engine`` builders read. A field the dict drops makes the C++
backend (the default) build another kernel under the spec's name, so:

* ``ImplicitGemmConvSpec.patch`` is forwarded, and the patch forward lowers
  byte-identically through both engines (its B load reads the filter rows
  through the runtime filter stride, so a filter whose rows are not packed is
  read as laid out).

The dict tests need no engine; the engine tests skip without
``rocke_library_engine``.
"""

from __future__ import annotations

import pytest

from rocke.tests.lanes import BUILD_VARIANT, skip_until

from kernels.common._conv_implicit_gemm_common import ConvProblem
from kernels.common.conv_implicit_gemm import ImplicitGemmConvSpec
from kernels.conv import engine_bridge as eb

_ARCH = "gfx950"


def _engine():
    from rocke.core import BackendError, import_engine

    try:
        return import_engine(eb.ENGINE_MODULE)
    except BackendError as e:
        skip_until(BUILD_VARIANT, reason=f"C++ engine not importable: {e}")


def _patch_spec(**kw) -> ImplicitGemmConvSpec:
    # A 4x4 stride-4 patch embedding folded to X == 1 (the parity emitter's
    # config 109).
    problem = ConvProblem(N=2, Hi=32, Wi=8, C=64, K=64, Y=4, X=1, sH=4, sW=1)
    base = dict(
        problem=problem,
        tile_m=32,
        tile_n=32,
        tile_k=64,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=32,
        wave_size=64,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
        pipeline="mem",
        epilogue="cshuffle",
        patch=True,
    )
    base.update(kw)
    return ImplicitGemmConvSpec(**base)


def test_the_implicit_gemm_dict_carries_patch():
    assert eb.conv_implicit_gemm_spec_to_dict(_patch_spec())["patch"] is True
    assert (
        eb.conv_implicit_gemm_spec_to_dict(_patch_spec(patch=False))["patch"] is False
    )


def test_the_patch_forward_lowers_alike_through_both_engines():
    _engine()
    spec = _patch_spec()
    py = eb.lower_conv_implicit_gemm(spec, arch=_ARCH, backend="python").llvm_text
    cpp = eb.lower_conv_implicit_gemm(spec, arch=_ARCH, backend="cpp").llvm_text
    assert cpp == py
    # The B load reads the runtime filter row stride (a patch spec read
    # without it would ignore a non-packed filter's rows).
    plain = _patch_spec(patch=False)
    assert (
        cpp != eb.lower_conv_implicit_gemm(plain, arch=_ARCH, backend="cpp").llvm_text
    )
    assert any(
        "p_B_stride_y" in line
        for line in py.splitlines()
        if not line.startswith("define")
    )


@pytest.mark.parametrize("knob", ["prefetch_global_regs", "patch"])
@pytest.mark.parametrize("value", [1, 0.5, "false"], ids=["int", "float", "str"])
def test_the_cpp_implicit_gemm_builder_refuses_a_flag_that_is_not_a_bool(knob, value):
    eng = _engine()
    d = eb.conv_implicit_gemm_spec_to_dict(_patch_spec())
    d[knob] = value
    with pytest.raises(ValueError, match=rf"ImplicitGemmConvSpec.*{knob}=.*a bool"):
        eng.conv_implicit_gemm_lower_llvm(d, arch=_ARCH)
