# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""On-GPU checks of the gfx950 tiled 2D ``use_exp2_fast`` knob.

``test_exp2_fast_contract`` pins what the knob relies on, on the compiler and
device the test runs with: ``exp2_fast`` equals the guarded ``exp2`` bit for bit
for every argument at or above -126 and returns zero below it, and arguments up
to the positive-argument margin are legal.

The kernel tests launch the production tiled 2D spec of each case twice, once with
the knob off and once with it on (the factory spec with only that field changed),
torch-free on ``rocke.runtime`` device arrays, against the FP64 numpy paged
reference. On inputs whose exponent arguments stay at or above -126 the two
outputs are bitwise equal; on a stress input that drives arguments far below it
(ALiBi over a long range, wide logits, a window that leaves whole tiles masked)
they stay within one ULP of the output dtype. Every arm also meets the repo
attention tolerance, so a knob-on run that is merely equal to a broken
knob-off run cannot pass.
"""

from __future__ import annotations

import dataclasses

import kernels.common.attention_unified as au
import pytest
from builders.gfx950.attention.prefill.unified_attention_cases import Scenario
from rocke.helpers import compile as compile_helpers
from rocke.tests.compiler_tools import require_hip_compiler
from rocke.tests.gpu import current_device_arch_in

from . import _attention_paged_cases as paged_cases
from ._attention_paged_cases import case_problem, make_inputs
from ._exp2fast_numeric import (
    V_AT_BF16_MAX,
    V_BOUND,
    check_exp2_fast_contract,
    check_large_v_within_bound,
    check_on_equals_off,
    check_within_ulp_floor,
)

pytestmark = pytest.mark.gpu

_ARCH = "gfx950"


@pytest.fixture(autouse=True)
def _gfx950():
    current_device_arch_in(("gfx950",), "the gfx950 tiled 2D exp2_fast knob")


# ---------------------------------------------------------------------------
# The exp2_fast contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ["llvm", "hip"])
def test_exp2_fast_contract(route):
    """The contract on both compile routes: the default-on head size 64
    multi-sequence kernels compile through ``amdclang++``, where the guarded
    ``exp2f`` and ``__builtin_amdgcn_exp2f`` take different lowering paths than in
    the LLVM lowering. The ``hip`` case compiles with the system ``amdclang++``,
    not the COMGR the other cases load; it skips where that is absent."""
    if route == "hip":
        require_hip_compiler()
    check_exp2_fast_contract(_ARCH, route)


# ---------------------------------------------------------------------------
# Knob on versus off through the production factory spec
# ---------------------------------------------------------------------------


def _scenario(name, *, hq=32, hkv=8, d=128, bs=16, dtype="bf16", seq_lens, **kw):
    pages = sum(-(-kv // bs) for _, kv in seq_lens)
    return Scenario(
        name=name,
        seq_lens=seq_lens,
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=d,
        block_size=bs,
        dtype=dtype,
        num_blocks=pages + 8,
        **kw,
    )


def _cases():
    out = []
    for dtype in ("bf16", "fp16"):
        out += [
            _scenario(f"d128-gqa-{dtype}", seq_lens=[(1024, 1024)], dtype=dtype),
            _scenario(
                f"d128-mha-{dtype}", hq=8, hkv=8, seq_lens=[(512, 512)], dtype=dtype
            ),
            _scenario(
                f"d128-ragged-{dtype}",
                seq_lens=[(37, 37), (300, 812), (1, 900)],
                dtype=dtype,
            ),
            _scenario(
                f"d64-combo-{dtype}",
                hq=64,
                d=64,
                bs=32,
                seq_lens=[(512, 512)] * 4,
                dtype=dtype,
            ),
            _scenario(
                f"d64-window-sinks-{dtype}",
                hq=64,
                d=64,
                bs=64,
                seq_lens=[(1024, 1024)],
                sliding_window=128,
                use_sinks=True,
                dtype=dtype,
            ),
            _scenario(
                f"d128-softcap-{dtype}",
                seq_lens=[(512, 512)],
                softcap=30.0,
                dtype=dtype,
            ),
            _scenario(
                f"d128-alibi-{dtype}",
                seq_lens=[(512, 512)],
                use_alibi=True,
                dtype=dtype,
            ),
            _scenario(
                f"d128-qq-bias-{dtype}",
                seq_lens=[(256, 256)],
                use_qq_bias=True,
                qq_bias_stride_0=256,
                dtype=dtype,
            ),
            # Rows with no visible key (bottom-right causal, q_len > kv_len).
            _scenario(
                f"d128-keyless-rows-{dtype}",
                seq_lens=[(5, 3), (64, 64)],
                dtype=dtype,
            ),
        ]
    # Register-P decode, one token per sequence, at each head size.
    out += [
        _scenario(
            "decode-d64-bf16",
            hq=64,
            d=64,
            bs=16,
            seq_lens=[(1, 256)] * 64,
        ),
        _scenario("decode-d128-bf16", bs=64, seq_lens=[(1, 256)] * 64),
        _scenario(
            "decode-d256-bf16", hq=16, hkv=2, d=256, bs=64, seq_lens=[(1, 256)] * 64
        ),
    ]
    return out


@pytest.mark.parametrize("scenario", _cases(), ids=lambda s: s.name)
def test_knob_on_matches_knob_off(monkeypatch, scenario):
    check_on_equals_off(monkeypatch, scenario, _ARCH)


def test_knob_on_matches_knob_off_through_hipcc(monkeypatch):
    """The head size 64 combo with many sequences is compiled through hipcc in
    production: the knob-on kernel is the HIP lowering of ``exp2_fast``, so its
    equality with knob-off is checked on that route too. The test skips where
    amdclang++ is absent, asserts the case is one the runner sends to hipcc and
    that both arms really compiled through ``compile_kernel_via_hip``."""
    require_hip_compiler()
    scenario = _scenario(
        "d64-combo-hipcc",
        hq=64,
        d=64,
        bs=32,
        seq_lens=[(1024, 1024)] * 16,
    )
    problem = dataclasses.replace(
        case_problem(scenario, make_inputs(scenario)), compile_backend=None
    )
    assert au._select_2d_compile_backend(problem, _ARCH) == "hipcc"

    monkeypatch.setattr(paged_cases, "_COMPILE_BACKEND", "hipcc")
    compiled = []
    real = compile_helpers.compile_kernel_via_hip

    def via_hip(kernel, **kwargs):
        compiled.append(kernel.name)
        return real(kernel, **kwargs)

    monkeypatch.setattr(compile_helpers, "compile_kernel_via_hip", via_hip)
    check_on_equals_off(monkeypatch, scenario, _ARCH)
    assert len(compiled) == 2, "an arm did not compile through compile_kernel_via_hip"
    assert sum("e2f" in name.split("_") for name in compiled) == 1


# Exponent arguments far below -126: ALiBi over a long range, logits scaled by a
# power of two so softmax rows are close to one-hot, and a window that leaves
# whole leading tiles masked.
def _stress_cases():
    out = []
    for dtype in ("bf16", "fp16"):
        out += [
            (
                _scenario(
                    f"alibi-long-{dtype}",
                    seq_lens=[(2048, 2048)],
                    use_alibi=True,
                    dtype=dtype,
                ),
                1.0,
            ),
            (
                _scenario(f"wide-logits-{dtype}", seq_lens=[(512, 512)], dtype=dtype),
                32.0,
            ),
            (
                _scenario(
                    f"wide-logits-softcap-{dtype}",
                    seq_lens=[(512, 512)],
                    softcap=50.0,
                    dtype=dtype,
                ),
                32.0,
            ),
            (
                _scenario(
                    f"window-masked-tiles-{dtype}",
                    hq=64,
                    d=64,
                    bs=64,
                    seq_lens=[(1024, 1024)],
                    sliding_window=64,
                    use_sinks=True,
                    dtype=dtype,
                ),
                8.0,
            ),
        ]
    return out


@pytest.mark.parametrize(
    "scenario, query_scale", _stress_cases(), ids=lambda v: getattr(v, "name", None)
)
def test_knob_on_stress_within_one_ulp(monkeypatch, scenario, query_scale):
    check_within_ulp_floor(monkeypatch, scenario, query_scale, _ARCH)


# ---------------------------------------------------------------------------
# bf16 V of large magnitude: what the flush drops, and the bound it keeps
# ---------------------------------------------------------------------------


def _large_v_scenarios():
    return [
        # head size 64 transposed combo (block size 32, more than 256 query rows)
        _scenario("d64-combo", hq=64, hkv=8, d=64, bs=32, seq_lens=[(512, 512)]),
        # head size 128 softmax-MFMA interleave body
        _scenario("d128-interleave", hq=32, hkv=8, d=128, bs=16, seq_lens=[(512, 512)]),
        # register-resident P, one-token decode
        _scenario("d64-decode", hq=64, hkv=8, d=64, bs=16, seq_lens=[(1, 256)]),
    ]


@pytest.mark.parametrize("v_big", [V_BOUND, V_AT_BF16_MAX], ids=["2^64", "2^127"])
@pytest.mark.parametrize("site", ["alpha", "p"])
@pytest.mark.parametrize("scenario", _large_v_scenarios(), ids=lambda s: s.name)
def test_knob_on_large_bf16_v_stays_within_the_dropped_mass_bound(
    monkeypatch, scenario, site, v_big
):
    check_large_v_within_bound(monkeypatch, scenario, v_big, site, _ARCH)
