# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only checks of the gfx1250 token-embedding instance (no GPU, no C++ engine).

The C++ twin is held to the same reasons by the parity driver
parity/qwen3_token_embedding_emit.{py,c} (configs 23..29 are refused on both
sides and their messages compared byte for byte; config 30 builds on both) and
by test_qwen3_token_embedding_cpp_bridge.py. These tests pin the Python reasons
and behaviour that comparison relies on; they are not a bridge test.
"""

from __future__ import annotations

import pytest

from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.instances.gfx1250.qwen3_token_embedding import (
    Qwen3TokenEmbeddingSpec,
    build_qwen3_token_embedding,
    qwen3_token_embedding_grid,
    qwen3_token_embedding_signature,
)


@pytest.mark.parametrize(
    "spec, arch",
    [
        (Qwen3TokenEmbeddingSpec(), "gfx1250"),
        (Qwen3TokenEmbeddingSpec(dtype="fp16", vec=4, hidden=4096), "gfx1250"),
        (Qwen3TokenEmbeddingSpec(dtype="f16", vec=2, block_size=64), "gfx1250"),
        (Qwen3TokenEmbeddingSpec(), "gfx1151"),
        (Qwen3TokenEmbeddingSpec(), "gfx950"),
    ],
)
def test_valid_spec_builds_clean(spec, arch):
    kernel = build_qwen3_token_embedding(spec, arch=arch)
    assert kernel.name == spec.kernel_name()
    assert kernel.attrs["max_workgroup_size"] == spec.block_size
    assert verify(kernel) == []


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        (dict(dtype="fp8"), "dtype must be fp16/bf16"),
        (dict(dtype="fp16\n"), "dtype must be fp16/bf16"),
        (dict(vec=3), "vec must be 1/2/4/8"),
        (dict(vec=0), "vec must be 1/2/4/8"),
        (dict(hidden=100), "hidden must be a positive multiple of vec"),
        (dict(hidden=0), "hidden must be a positive multiple of vec"),
        (dict(hidden=-8), "hidden must be a positive multiple of vec"),
        # The same message with a hidden that IS a multiple of the rejected vec.
        (dict(hidden=102, vec=3), "vec must be 1/2/4/8"),
        # dtype is checked before vec, vec before hidden.
        (dict(dtype="fp8", vec=3, hidden=1), "dtype must be fp16/bf16"),
        (dict(vec=3, hidden=100), "vec must be 1/2/4/8"),
    ],
)
def test_spec_refusal_reason(kwargs, reason):
    with pytest.raises(ValueError) as exc:
        Qwen3TokenEmbeddingSpec(**kwargs)
    assert str(exc.value) == reason


def test_vec_1_passes_the_spec_and_fails_in_the_builder():
    # The validator admits vec=1; the builder's global_load_vN refuses it.
    spec = Qwen3TokenEmbeddingSpec(vec=1)
    with pytest.raises(ValueError) as exc:
        build_qwen3_token_embedding(spec)
    assert str(exc.value) == "unsupported vector width for global_load_vN: 1"


def test_unknown_arch_reason_is_the_key_error_text():
    with pytest.raises(NotImplementedError) as exc:
        build_qwen3_token_embedding(Qwen3TokenEmbeddingSpec(), arch="gfx000")
    assert str(exc.value).startswith("\"unknown gfx target 'gfx000'; known: [")
    # The reason is longer than the C builder's 255-char error record: the C++
    # twin carries it in a caller-owned buffer instead.
    assert len(str(exc.value)) > 255


def test_control_character_name_builds_with_the_newline_in_the_symbol():
    # Valid in Python: kernel_name_join keeps the newline in the kernel name
    # and the emitted symbol carries it, so the `define` line ends at it. The
    # twin must build the same kernel, not refuse it.
    spec = Qwen3TokenEmbeddingSpec(name="rocke_qwen3_embed\nx")
    kernel = build_qwen3_token_embedding(spec)
    assert kernel.name == "rocke_qwen3_embed\nx_h2048_bf16_v8"
    ll = lower_kernel_to_llvm(kernel, arch="gfx1250", backend="python")
    assert "define amdgpu_kernel void @rocke_qwen3_embed\nx_h2048_bf16_v8(" in ll


def test_kernel_name_drops_an_empty_or_none_prefix():
    assert Qwen3TokenEmbeddingSpec(name="").kernel_name() == "h2048_bf16_v8"
    assert Qwen3TokenEmbeddingSpec(name=None).kernel_name() == "h2048_bf16_v8"


def test_dtype_alias_names_and_signature():
    assert Qwen3TokenEmbeddingSpec(dtype="f16").kernel_name().endswith("_h2048_f16_v8")
    sig = qwen3_token_embedding_signature(Qwen3TokenEmbeddingSpec(dtype="f16"))
    assert [p["type"] for p in sig] == [
        "ptr<i32, global>",
        "ptr<f16, global>",
        "ptr<f16, global>",
        "i32",
    ]


def test_grid_is_ceil_of_vectors_over_block():
    spec = Qwen3TokenEmbeddingSpec(hidden=2048, vec=8)
    assert qwen3_token_embedding_grid(4, spec) == (4, 1, 1)
    assert qwen3_token_embedding_grid(1, spec) == (1, 1, 1)
    assert qwen3_token_embedding_grid(0, spec) == (0, 1, 1)
    assert qwen3_token_embedding_grid(3, Qwen3TokenEmbeddingSpec(hidden=8)) == (1, 1, 1)


def test_ir_serialization_is_deterministic():
    spec = Qwen3TokenEmbeddingSpec()
    assert serialize(build_qwen3_token_embedding(spec)) == serialize(
        build_qwen3_token_embedding(spec)
    )
