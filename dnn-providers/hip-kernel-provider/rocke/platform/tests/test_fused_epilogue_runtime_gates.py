# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host tests of runtime-gated fused epilogues (CPU only).

* default contract: a compile-time epilogue keeps its kernel name and declares no
  flags word; ``RuntimeScale`` / ``RuntimeClamp`` declare f32 kernel arguments;
* flag names and packing: one bit per op, named by its tag, index-qualified when a
  tag repeats; misuse (ungated pack, a gated ``Cast``, an empty gated chain) refused;
* ABI: the universal and multi-D kernels declare exactly the arguments the
  epilogue reports, the ``runtime_flags`` word last.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PLATFORM_PY = str(Path(__file__).resolve().parents[1] / "python")
if _PLATFORM_PY not in sys.path:
    sys.path.insert(0, _PLATFORM_PY)

from rocke.core.ir import BF16, F16, F32, I32, PtrType
from rocke.helpers.fuse import (
    GELU,
    BiasAdd,
    Cast,
    Clamp,
    FusedEpilogue,
    ReLU,
    ResidualAdd,
    RuntimeClamp,
    RuntimeScale,
    Scale,
)
from rocke.instances.common import gemm_universal as gu
from rocke.instances.common.gemm_multi_d import (
    GemmMultiDSpec,
    build_gemm_multi_d,
    gemm_multi_d_signature,
)


def _base(name: str = "epi_gate") -> gu.UniversalGemmSpec:
    return gu.UniversalGemmSpec(
        name=name,
        tile=gu.TileSpec(128, 128, 32, 4, 4, 1, 16, 16, 32),
        data=gu.DataSpec("bf16", "bf16", "bf16"),
        wave_size=64,
        trait=gu.TraitSpec(
            pipeline="compv4", scheduler="intrawave", epilogue="cshuffle"
        ),
    )


def _with_epilogue(spec, epi: FusedEpilogue):
    import dataclasses

    out = dataclasses.replace(spec)
    object.__setattr__(out, "_fused_epilogue", epi)
    return out


def _union(runtime: bool) -> FusedEpilogue:
    return FusedEpilogue(
        ops=(
            BiasAdd(dtype=BF16),
            ReLU(dtype=BF16),
            GELU(dtype=BF16),
            RuntimeScale(dtype=BF16),
            ResidualAdd(param_name="residual", dtype=BF16),
            RuntimeClamp(dtype=BF16),
        ),
        dtype=BF16,
        runtime_gates=runtime,
    )


# --- default contract -----------------------------------------------------------


def test_compile_time_epilogue_keeps_its_name_and_declares_no_flags_word():
    ep = FusedEpilogue(ops=(BiasAdd(dtype=BF16), ReLU(dtype=BF16)), dtype=BF16)
    assert ep.kernel_name_suffix() == "bias_bf16_relu_bf16"
    assert ep.kernargs() == (("bias", PtrType(BF16, "global")),)


def test_runtime_scale_and_clamp_are_f32_kernel_arguments_not_constants():
    assert RuntimeScale(dtype=BF16).kernargs() == (("scale", F32),)
    assert RuntimeClamp(dtype=BF16).kernargs() == (("clamp_lo", F32), ("clamp_hi", F32))
    # The compile-time ops declare no kernel argument: their constant is in the code.
    assert Clamp(lo=0.0, hi=6.0, dtype=BF16).kernargs() == ()
    assert Scale(0.5, dtype=BF16).kernargs() == ()
    # A runtime op's tag names the op, never a value, so one name serves every value.
    assert RuntimeScale(dtype=BF16).tag() == "rscale_bf16"
    assert RuntimeClamp(dtype=BF16).tag() == "rclamp_bf16"


def test_gated_epilogue_name_is_marked_and_keeps_the_op_tags():
    ep = _union(runtime=True)
    assert ep.kernel_name_suffix() == (
        "rt_bias_bf16_relu_bf16_gelu_bf16_rscale_bf16_resadd_bf16_rclamp_bf16"
    )
    assert ep.with_dtype(F16).runtime_gates is True


# --- flag names and packing ----------------------------------------------------


def test_flag_names_are_tags_and_repeated_tags_are_index_qualified():
    ep = FusedEpilogue(
        ops=(
            ResidualAdd(param_name="D0", dtype=BF16),
            ResidualAdd(param_name="D1", dtype=BF16),
            ReLU(dtype=BF16),
        ),
        dtype=BF16,
        runtime_gates=True,
    )
    assert ep.flag_names() == ("0_resadd_bf16", "1_resadd_bf16", "relu_bf16")


def test_pack_flags_sets_one_bit_per_named_op():
    ep = _union(runtime=True)
    names = ep.flag_names()
    assert ep.pack_flags([]) == 0
    assert ep.pack_flags(["bias_bf16"]) == 1
    assert ep.pack_flags(["relu_bf16", "rscale_bf16"]) == (1 << 1) | (1 << 3)
    assert ep.pack_flags(names) == (1 << len(names)) - 1
    with pytest.raises(KeyError):
        ep.pack_flags(["not_an_op"])


def test_pack_flags_needs_a_gated_epilogue():
    with pytest.raises(ValueError, match="runtime_gates"):
        FusedEpilogue(ops=(ReLU(dtype=BF16),), dtype=BF16).pack_flags(["relu_bf16"])


def test_gated_chain_refuses_a_type_changing_cast_and_an_empty_chain():
    with pytest.raises(ValueError, match="Cast"):
        FusedEpilogue(
            ops=(ReLU(dtype=BF16), Cast(src_dtype=BF16, dst_dtype=F16)),
            dtype=BF16,
            runtime_gates=True,
        )
    with pytest.raises(ValueError, match="at least one"):
        FusedEpilogue(ops=(), dtype=BF16, runtime_gates=True)


# --- ABI of the built kernels ---------------------------------------------------


def test_runtime_union_kernel_declares_exactly_the_reported_arguments():
    kd = gu.build_universal_gemm(
        _with_epilogue(_base("epi_union_abi"), _union(True)), arch="gfx950"
    )
    assert [p.name for p in kd.params[:6]] == ["A", "B", "C", "M", "N", "K"]
    assert [(p.name, p.type) for p in kd.params[6:]] == list(_union(True).kernargs())
    assert kd.params[-1].name == "runtime_flags"
    assert kd.params[-1].type == I32


def test_compile_time_union_kernel_has_no_flags_word():
    kd = gu.build_universal_gemm(
        _with_epilogue(_base("epi_ct_abi"), _union(False)), arch="gfx950"
    )
    assert "runtime_flags" not in [p.name for p in kd.params]
    assert [(p.name, p.type) for p in kd.params[6:]] == list(_union(False).kernargs())


def test_runtime_multi_d_kernel_matches_its_signature_and_names_the_gated_binary():
    spec = GemmMultiDSpec(
        base=_base("epi_md"),
        d_operands=(("D0", "add"), ("D1", "mul")),
        d_dtype="bf16",
        runtime_gates=True,
    )
    kd = build_gemm_multi_d(spec, arch="gfx950")
    assert [p.name for p in kd.params] == [
        s["name"] for s in gemm_multi_d_signature(spec)
    ]
    assert kd.params[-1].name == "runtime_flags"
    assert spec.kernel_name().endswith("_rtgate")


def test_default_multi_d_signature_has_no_flags_word_and_no_gated_name():
    spec = GemmMultiDSpec(
        base=_base("epi_md_default"), d_operands=(("D0", "add"),), d_dtype="bf16"
    )
    assert "runtime_flags" not in [s["name"] for s in gemm_multi_d_signature(spec)]
    assert "rtgate" not in spec.kernel_name()
