# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only checks of the gfx1250 QK-norm + RoPE instance (no GPU, no C++ engine).

The C++ twin is held to the same reasons by the parity driver
parity/qwen3_qk_norm_rope_emit.{py,c} (configs 24..36 are refused on both sides
and their messages compared byte for byte; config 17 builds on both) and by
test_qwen3_qk_norm_rope_cpp_bridge.py. These tests pin the Python reasons and
behaviour that comparison relies on; they are not a bridge test.
"""

from __future__ import annotations

import pytest

from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.instances.gfx1250.qwen3_qk_norm_rope import (
    Qwen3QkNormRopeSpec,
    build_qwen3_qk_norm_rope,
    qwen3_qk_norm_rope_grid,
    qwen3_qk_norm_rope_signature,
)


@pytest.mark.parametrize(
    "spec, arch",
    [
        (Qwen3QkNormRopeSpec(num_heads=32), "gfx1250"),
        (Qwen3QkNormRopeSpec(num_heads=4, head_dim=128, dtype="fp16"), "gfx1250"),
        (
            Qwen3QkNormRopeSpec(
                num_heads=1, head_dim=2, dtype="f16", rope_layout="interleaved"
            ),
            "gfx1250",
        ),
        (Qwen3QkNormRopeSpec(num_heads=32, block_size=1), "gfx1250"),
        (Qwen3QkNormRopeSpec(num_heads=32), "gfx950"),
        (Qwen3QkNormRopeSpec(num_heads=4), "gfx942"),
    ],
)
def test_valid_spec_builds_clean(spec, arch):
    kernel = build_qwen3_qk_norm_rope(spec, arch=arch)
    assert kernel.name == spec.kernel_name()
    assert kernel.attrs["max_workgroup_size"] == spec.block_size
    assert verify(kernel) == []


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        (dict(dtype="f32"), "dtype must be fp16/bf16"),
        (dict(dtype="fp16\n"), "dtype must be fp16/bf16"),
        (dict(dtype=""), "dtype must be fp16/bf16"),
        (dict(dtype="BF16"), "dtype must be fp16/bf16"),
        (dict(head_dim=0), "head_dim must be positive and even"),
        (dict(head_dim=-64), "head_dim must be positive and even"),
        (dict(head_dim=63), "head_dim must be positive and even"),
        (dict(num_heads=0), "num_heads must be positive"),
        (dict(num_heads=-4), "num_heads must be positive"),
        (dict(rope_layout="neox"), "rope_layout must be 'half' or 'interleaved'"),
        (dict(rope_layout="half\n"), "rope_layout must be 'half' or 'interleaved'"),
        # The checks run dtype, head_dim, num_heads, rope_layout.
        (dict(dtype="f32", head_dim=63, num_heads=0), "dtype must be fp16/bf16"),
        (
            dict(head_dim=63, num_heads=0, rope_layout="x"),
            "head_dim must be positive and even",
        ),
        (
            dict(num_heads=0, rope_layout="x"),
            "num_heads must be positive",
        ),
    ],
)
def test_spec_refusal_reason(kwargs, reason):
    kwargs.setdefault("num_heads", 32)
    with pytest.raises(ValueError) as exc:
        Qwen3QkNormRopeSpec(**kwargs)
    assert str(exc.value) == reason


def test_unknown_arch_reason_is_the_key_error_text():
    with pytest.raises(NotImplementedError) as exc:
        build_qwen3_qk_norm_rope(Qwen3QkNormRopeSpec(num_heads=32), arch="gfx000")
    assert str(exc.value).startswith("\"unknown gfx target 'gfx000'; known: [")
    # The reason is longer than the C builder's 255-char error record: the C++
    # twin carries it in a caller-owned buffer instead.
    assert len(str(exc.value)) > 255
    with pytest.raises(NotImplementedError):
        build_qwen3_qk_norm_rope(Qwen3QkNormRopeSpec(num_heads=4), arch="")


def test_control_character_name_builds_with_the_newline_in_the_symbol():
    # Valid in Python: kernel_name_join keeps the newline in the kernel name
    # and the emitted symbol carries it, so the `define` line ends at it. The
    # twin must build the same kernel, not refuse it.
    spec = Qwen3QkNormRopeSpec(num_heads=32, name="rocke_qk\nx")
    kernel = build_qwen3_qk_norm_rope(spec)
    assert kernel.name == "rocke_qk\nx_h32_d64_bf16_half"
    ll = lower_kernel_to_llvm(kernel, arch="gfx1250", backend="python")
    assert "define amdgpu_kernel void @rocke_qk\nx_h32_d64_bf16_half(" in ll


def test_block_size_is_not_validated():
    # No block_size check exists: zero and negative values build.
    for bs in (0, -1):
        kernel = build_qwen3_qk_norm_rope(
            Qwen3QkNormRopeSpec(num_heads=4, block_size=bs)
        )
        assert kernel.attrs["max_workgroup_size"] == bs


def test_kernel_name_drops_an_empty_or_none_prefix():
    assert Qwen3QkNormRopeSpec(num_heads=4, name="").kernel_name() == "h4_d64_bf16_half"
    assert (
        Qwen3QkNormRopeSpec(num_heads=4, name=None).kernel_name() == "h4_d64_bf16_half"
    )


def test_dtype_alias_names_and_signature():
    spec = Qwen3QkNormRopeSpec(num_heads=4, dtype="f16", rope_layout="interleaved")
    assert spec.kernel_name().endswith("_h4_d64_f16_interleaved")
    sig = qwen3_qk_norm_rope_signature(spec)
    assert [p["type"] for p in sig] == [
        "ptr<f16, global>",
        "ptr<f32, global>",
        "ptr<f32, global>",
        "ptr<f32, global>",
        "ptr<i32, global>",
        "ptr<f16, global>",
        "i32",
    ]


def test_rope_pairs():
    half = Qwen3QkNormRopeSpec(num_heads=1, head_dim=8)
    assert [half._pair(i) for i in range(4)] == [(0, 4), (1, 5), (2, 6), (3, 7)]
    inter = Qwen3QkNormRopeSpec(num_heads=1, head_dim=8, rope_layout="interleaved")
    assert [inter._pair(i) for i in range(4)] == [(0, 1), (2, 3), (4, 5), (6, 7)]


def test_grid_is_ceil_of_rows_over_block():
    spec = Qwen3QkNormRopeSpec(num_heads=32, block_size=64)
    assert qwen3_qk_norm_rope_grid(4, spec) == (2, 1, 1)
    assert qwen3_qk_norm_rope_grid(1, spec) == (1, 1, 1)
    assert qwen3_qk_norm_rope_grid(0, spec) == (0, 1, 1)
    assert qwen3_qk_norm_rope_grid(3, Qwen3QkNormRopeSpec(num_heads=1)) == (1, 1, 1)


def test_ir_serialization_is_deterministic():
    spec = Qwen3QkNormRopeSpec(num_heads=4)
    assert serialize(build_qwen3_qk_norm_rope(spec)) == serialize(
        build_qwen3_qk_norm_rope(spec)
    )
