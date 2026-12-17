# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only checks of the gfx1250 greedy sampler instance (no GPU, no C++ engine).

The C++ twin is held to the same refusals by the parity driver
parity/qwen3_sampler_emit.{py,c}, whose rejected configs print the reason on both
sides, and by test_qwen3_sampler_cpp_bridge.py; these tests pin the Python
reasons and the Python-only behaviours that comparison relies on.

This module has no ``is_valid_spec``: a bad spec raises from
``Qwen3GreedySamplerSpec.__post_init__`` (so no spec object exists), and an
unknown arch raises from ``build_qwen3_greedy_sampler``.
"""

from __future__ import annotations

import pytest

from rocke.core.verify import verify
from rocke.instances.gfx1250.qwen3_sampler import (
    Qwen3GreedySamplerSpec,
    build_qwen3_greedy_sampler,
    qwen3_greedy_sampler_grid,
    qwen3_greedy_sampler_spec_to_dict,
)


@pytest.mark.parametrize(
    "spec, arch",
    [
        (Qwen3GreedySamplerSpec(), "gfx1250"),
        (Qwen3GreedySamplerSpec(logits_dtype="fp32"), "gfx1250"),
        (Qwen3GreedySamplerSpec(logits_dtype="f16", block_size=64), "gfx1250"),
        (Qwen3GreedySamplerSpec(logits_dtype="bf16", block_size=1024), "gfx950"),
        (Qwen3GreedySamplerSpec(block_size=1), "gfx942"),
        (Qwen3GreedySamplerSpec(name="rocke_sampler\nx"), "gfx1250"),
    ],
)
def test_valid_spec_builds_clean(spec, arch):
    kernel = build_qwen3_greedy_sampler(spec, arch=arch)
    assert kernel.name == spec.kernel_name()
    assert verify(kernel) == []


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"logits_dtype": "f64"}, "logits_dtype must be f32/bf16/fp16"),
        ({"logits_dtype": "fp16\n"}, "logits_dtype must be f32/bf16/fp16"),
        ({"logits_dtype": "f32\0"}, "logits_dtype must be f32/bf16/fp16"),
        ({"logits_dtype": None}, "logits_dtype must be f32/bf16/fp16"),
        ({"block_size": 3}, "block_size must be a power of two"),
        ({"block_size": -8}, "block_size must be a power of two"),
        ({"block_size": -(2**31)}, "block_size must be a power of two"),
        ({"block_size": 2**31 - 1}, "block_size must be a power of two"),
        # The dtype is checked before the block size.
        (
            {"logits_dtype": "f64", "block_size": 3},
            "logits_dtype must be f32/bf16/fp16",
        ),
    ],
)
def test_spec_reject_reason(kwargs, reason):
    with pytest.raises(ValueError) as exc:
        Qwen3GreedySamplerSpec(**kwargs)
    assert str(exc.value) == reason


def test_zero_block_size_passes_the_power_of_two_mask():
    """0 & -1 == 0: the spec accepts it and the builder emits an empty-LDS kernel."""
    spec = Qwen3GreedySamplerSpec(block_size=0)
    kernel = build_qwen3_greedy_sampler(spec, arch="gfx1250")
    assert kernel.name.endswith("_bs0")


@pytest.mark.parametrize(
    "spec, expected",
    [
        (Qwen3GreedySamplerSpec(), "rocke_gfx1250_qwen3_greedy_sampler_f32_bs256"),
        (
            Qwen3GreedySamplerSpec(logits_dtype="f16", block_size=64, name="a/b"),
            "a_b_f16_bs64",
        ),
        (Qwen3GreedySamplerSpec(name=""), "f32_bs256"),
        (Qwen3GreedySamplerSpec(name=None), "f32_bs256"),
    ],
)
def test_kernel_name(spec, expected):
    assert spec.kernel_name() == expected


def test_unknown_arch_reason_is_key_error_text():
    with pytest.raises(NotImplementedError) as exc:
        build_qwen3_greedy_sampler(Qwen3GreedySamplerSpec(), arch="gfx000")
    assert str(exc.value).startswith("\"unknown gfx target 'gfx000'; known: [")
    assert len(str(exc.value)) > 255  # longer than the builder's error record


def test_grid_is_one_workgroup_per_token():
    assert qwen3_greedy_sampler_grid(7, Qwen3GreedySamplerSpec()) == (7, 1, 1)


def test_spec_to_dict_names_every_field():
    spec = Qwen3GreedySamplerSpec(logits_dtype="bf16", block_size=128, name="x")
    assert qwen3_greedy_sampler_spec_to_dict(spec) == {
        "logits_dtype": "bf16",
        "block_size": 128,
        "name": "x",
    }
