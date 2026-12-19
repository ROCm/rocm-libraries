# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only checks of the gfx1250 Qwen3 KV-cache instance (no GPU, no C++
engine): the dequant smoke kernel and the append + RoPE kernel.

It pins the Python reasons and behaviours the C++ twin must reproduce (the
validators' texts, the arch refusals, the kernel names, what a control
character or a custom name does) and is NOT a bridge test: the C++ twin is
checked by ``test_qwen3_kv_cache_cpp_bridge.py`` and the byte-identity gate.
"""

from __future__ import annotations

import pytest

from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.instances.gfx1250.qwen3_kv_cache import (
    Qwen3KvAppendRopeSpec,
    Qwen3KvDequantSpec,
    build_qwen3_kv_append_rope,
    build_qwen3_kv_dequant_smoke,
)

_APPEND_NAME = "rocke_gfx1250_qwen3_kv_append_rope"
_DEQUANT_NAME = "rocke_gfx1250_qwen3_kv_dequant"


@pytest.mark.parametrize(
    "spec",
    [
        Qwen3KvDequantSpec("fp8e4m3"),
        Qwen3KvDequantSpec("fp8e4m3", output_dtype="fp16"),
        Qwen3KvDequantSpec("bf8e5m2"),
        Qwen3KvDequantSpec("bf8e5m2", output_dtype="fp16", name="custom"),
    ],
)
def test_dequant_builds_clean(spec):
    kernel = build_qwen3_kv_dequant_smoke(spec)
    assert kernel.name == spec.kernel_name()
    assert kernel.attrs["max_workgroup_size"] == 32
    assert verify(kernel) == []
    ll = lower_kernel_to_llvm(kernel, arch="gfx1250", backend="python")
    assert f"@{spec.kernel_name()}(" in ll


@pytest.mark.parametrize("input_dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("storage", ["bf16", "fp8e4m3", "bf8e5m2"])
@pytest.mark.parametrize("use_rope", [True, False])
def test_append_builds_clean(input_dtype, storage, use_rope):
    spec = Qwen3KvAppendRopeSpec(
        input_dtype=input_dtype, kv_storage_dtype=storage, use_rope=use_rope
    )
    kernel = build_qwen3_kv_append_rope(spec)
    assert kernel.name == spec.kernel_name()
    assert kernel.attrs["max_workgroup_size"] == 1
    assert verify(kernel) == []
    ll = lower_kernel_to_llvm(kernel, arch="gfx1250", backend="python")
    assert f"@{spec.kernel_name()}(" in ll


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        (
            dict(kv_storage_dtype="fp16"),
            "kv_storage_dtype must be 'fp8e4m3' or 'bf8e5m2'",
        ),
        (
            dict(kv_storage_dtype="fp8e4m3\n"),
            "kv_storage_dtype must be 'fp8e4m3' or 'bf8e5m2'",
        ),
        (
            dict(kv_storage_dtype="bf16"),
            "kv_storage_dtype must be 'fp8e4m3' or 'bf8e5m2'",
        ),
        (
            dict(kv_storage_dtype="fp8e4m3", output_dtype="f32"),
            "output_dtype must be 'fp16' or 'bf16'",
        ),
        (
            dict(kv_storage_dtype="fp8e4m3", output_dtype="bf16\n"),
            "output_dtype must be 'fp16' or 'bf16'",
        ),
        (
            dict(kv_storage_dtype="fp8e4m3", head_dim=32),
            "Qwen3-30B-A3B head_dim must be 64",
        ),
        (
            dict(kv_storage_dtype="fp8e4m3", head_dim=128),
            "Qwen3-30B-A3B head_dim must be 64",
        ),
        # The validator reports the first failing check.
        (
            dict(kv_storage_dtype="x", output_dtype="y", head_dim=1),
            "kv_storage_dtype must be 'fp8e4m3' or 'bf8e5m2'",
        ),
        (
            dict(kv_storage_dtype="fp8e4m3", output_dtype="y", head_dim=1),
            "output_dtype must be 'fp16' or 'bf16'",
        ),
    ],
)
def test_dequant_spec_refusal_reason(kwargs, reason):
    with pytest.raises(ValueError) as exc:
        Qwen3KvDequantSpec(**kwargs)
    assert str(exc.value) == reason


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        (dict(input_dtype="fp32"), "input_dtype must be 'fp16' or 'bf16'"),
        (dict(input_dtype="fp16\n"), "input_dtype must be 'fp16' or 'bf16'"),
        (dict(input_dtype="f16"), "input_dtype must be 'fp16' or 'bf16'"),
        (
            dict(kv_storage_dtype="fp16"),
            "kv_storage_dtype must be bf16/fp8e4m3/bf8e5m2",
        ),
        (
            dict(kv_storage_dtype="fp8e4m3\n"),
            "kv_storage_dtype must be bf16/fp8e4m3/bf8e5m2",
        ),
        (
            dict(head_dim=128),
            "Qwen3-30B-A3B KV scaffold is fixed at d64 block16",
        ),
        (
            dict(block_size=32),
            "Qwen3-30B-A3B KV scaffold is fixed at d64 block16",
        ),
        (
            dict(head_dim=0, block_size=0),
            "Qwen3-30B-A3B KV scaffold is fixed at d64 block16",
        ),
        # The validator reports the first failing check.
        (
            dict(input_dtype="x", kv_storage_dtype="y", head_dim=1),
            "input_dtype must be 'fp16' or 'bf16'",
        ),
        (
            dict(kv_storage_dtype="y", head_dim=1),
            "kv_storage_dtype must be bf16/fp8e4m3/bf8e5m2",
        ),
    ],
)
def test_append_spec_refusal_reason(kwargs, reason):
    with pytest.raises(ValueError) as exc:
        Qwen3KvAppendRopeSpec(**kwargs)
    assert str(exc.value) == reason


def test_num_kv_heads_and_use_rope_are_not_validated():
    # Neither field has a check: any value reaches the build.
    spec = Qwen3KvAppendRopeSpec(num_kv_heads=0, use_rope=0)
    assert spec.kernel_name().endswith("_d64_b16_kvh0_bf16_kvbf16")
    kernel = build_qwen3_kv_append_rope(spec)
    assert verify(kernel) == []
    big = build_qwen3_kv_append_rope(Qwen3KvAppendRopeSpec(num_kv_heads=-3))
    assert verify(big) == []


@pytest.mark.parametrize(
    "arch, reason",
    [
        (
            "gfx950",
            "Qwen3 gfx1250 KV kernels require arch='gfx1250', got 'gfx950'",
        ),
        (
            "gfx1151",
            "Qwen3 gfx1250 KV kernels require arch='gfx1250', got 'gfx1151'",
        ),
        (
            "gfx942",
            "Qwen3 gfx1250 KV kernels require arch='gfx1250', got 'gfx942'",
        ),
    ],
)
def test_foreign_known_arch_is_refused_by_both_builders(arch, reason):
    for build, spec in (
        (build_qwen3_kv_dequant_smoke, Qwen3KvDequantSpec("fp8e4m3")),
        (build_qwen3_kv_append_rope, Qwen3KvAppendRopeSpec()),
    ):
        with pytest.raises(NotImplementedError) as exc:
            build(spec, arch=arch)
        assert str(exc.value) == reason


def test_unknown_arch_reason_is_the_key_error_text():
    for build, spec in (
        (build_qwen3_kv_dequant_smoke, Qwen3KvDequantSpec("fp8e4m3")),
        (build_qwen3_kv_append_rope, Qwen3KvAppendRopeSpec()),
    ):
        with pytest.raises(NotImplementedError) as exc:
            build(spec, arch="gfx000")
        text = str(exc.value)
        assert text.startswith("\"unknown gfx target 'gfx000'; known: [")
        assert text.endswith('Add a row to arch_specs.json."')
        assert len(text) > 255  # longer than the C builder's error record
        with pytest.raises(NotImplementedError):
            build(spec, arch="")


def test_kernel_names():
    assert Qwen3KvDequantSpec("fp8e4m3").kernel_name() == (
        f"{_DEQUANT_NAME}_d64_fp8e4m3_bf16"
    )
    assert Qwen3KvDequantSpec("bf8e5m2", "fp16", name="c").kernel_name() == (
        "c_d64_bf8e5m2_fp16"
    )
    assert Qwen3KvAppendRopeSpec().kernel_name() == (
        f"{_APPEND_NAME}_d64_b16_kvh4_bf16_kvbf16_rope"
    )
    assert Qwen3KvAppendRopeSpec(
        input_dtype="fp16", kv_storage_dtype="fp8e4m3", use_rope=False
    ).kernel_name() == (f"{_APPEND_NAME}_d64_b16_kvh4_fp16_kvfp8e4m3")


def test_kernel_name_drops_an_empty_or_none_prefix_and_maps_slashes():
    assert Qwen3KvDequantSpec("fp8e4m3", name="").kernel_name() == "d64_fp8e4m3_bf16"
    assert (
        Qwen3KvAppendRopeSpec(name=None).kernel_name()
        == "d64_b16_kvh4_bf16_kvbf16_rope"
    )
    assert Qwen3KvDequantSpec("fp8e4m3", name="a/b").kernel_name().startswith("a_b_d64")


def test_control_character_name_builds_with_the_newline_in_the_symbol():
    # Valid in Python: kernel_name_join keeps the newline in the kernel name
    # and the emitted symbol carries it. The twin must build the same kernel,
    # not refuse it.
    spec = Qwen3KvAppendRopeSpec(name="rocke_kv\nx")
    kernel = build_qwen3_kv_append_rope(spec)
    assert kernel.name == "rocke_kv\nx_d64_b16_kvh4_bf16_kvbf16_rope"
    assert verify(kernel) == []
    ll = lower_kernel_to_llvm(kernel, arch="gfx1250", backend="python")
    assert "define amdgpu_kernel void @rocke_kv\nx_d64_b16_kvh4_bf16_kvbf16_rope(" in ll
    dq = build_qwen3_kv_dequant_smoke(Qwen3KvDequantSpec("fp8e4m3", name="q\ty"))
    assert dq.name == "q\ty_d64_fp8e4m3_bf16"


def test_a_long_name_builds():
    name = "n" * 4000
    assert build_qwen3_kv_append_rope(Qwen3KvAppendRopeSpec(name=name)).name.startswith(
        name
    )
    assert build_qwen3_kv_dequant_smoke(
        Qwen3KvDequantSpec("bf8e5m2", name=name)
    ).name.startswith(name)


def test_append_stores_are_typed_by_the_storage_dtype():
    ir = serialize(
        build_qwen3_kv_append_rope(Qwen3KvAppendRopeSpec(kv_storage_dtype="fp8e4m3"))
    )
    assert "global_store_typed ( %k_cache" in ir and 'elem_type = s:"fp8e4m3"' in ir
    ir = serialize(build_qwen3_kv_append_rope(Qwen3KvAppendRopeSpec()))
    assert 'elem_type = s:"bf16"' in ir and "fp8e4m3" not in ir


def test_ir_serialization_is_deterministic():
    for build, spec in (
        (build_qwen3_kv_dequant_smoke, Qwen3KvDequantSpec("fp8e4m3")),
        (build_qwen3_kv_append_rope, Qwen3KvAppendRopeSpec(kv_storage_dtype="bf8e5m2")),
    ):
        assert serialize(build(spec)) == serialize(build(spec))
