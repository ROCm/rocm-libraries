# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""On-GPU checks of the gfx942 tiled 2D ``use_exp2_fast`` knob.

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
knob-off run cannot pass. The 2D spec of gfx942 stores K and V in the Q dtype,
so there are no fp8 cases.
"""

from __future__ import annotations

import numpy as np
import pytest
from builders.gfx950.attention.prefill.unified_attention_cases import Scenario
from rocke.tests.compiler_tools import require_hip_compiler
from rocke.tests.gpu import current_device_arch_in

from ._exp2fast_numeric import (
    V_AT_BF16_MAX,
    V_BOUND,
    check_exp2_fast_contract,
    check_large_v_within_bound,
    check_on_equals_off,
    check_within_ulp_floor,
    contract_inputs,
    run_exp_pair,
)

pytestmark = pytest.mark.gpu

_ARCH = "gfx942"


@pytest.fixture(autouse=True)
def _gfx942():
    current_device_arch_in(("gfx942",), "the gfx942 tiled 2D exp2_fast knob")


# ---------------------------------------------------------------------------
# The exp2_fast contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ["llvm", "hip"])
def test_exp2_fast_contract(route):
    """The contract on both compile routes. gfx942 compiles the knob-on bodies
    through the LLVM lowering; the ``hip`` case runs the same assertions through the
    HIP lowering (system ``amdclang++``, not the COMGR the other cases load) and
    skips where that is absent."""
    if route == "hip":
        require_hip_compiler()
    check_exp2_fast_contract(_ARCH, route)


def test_the_contract_launch_copies_any_view_of_its_input():
    """The launch copies the input to the device byte for byte, so a strided view or
    an f64 array must reach it as the contiguous f32 values it holds."""
    values = contract_inputs()
    want = run_exp_pair(values, _ARCH)
    interleaved = np.zeros(2 * values.size, np.float32)
    interleaved[::2] = values
    for variant in (interleaved[::2], values.astype(np.float64)):
        for got_one, want_one in zip(run_exp_pair(variant, _ARCH), want):
            np.testing.assert_array_equal(
                got_one.view(np.uint32), want_one.view(np.uint32)
            )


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
            # Flash: the wide transposed body (K/V ring on fp16) at head size 128.
            _scenario(
                f"d128-gqa-flash-{dtype}",
                bs=64,
                seq_lens=[(1024, 1024)],
                dtype=dtype,
            ),
            # Short prefill: the narrow register-P body in bf16; in fp16 the same
            # shape resolves the K/V ring (wide transposed) body.
            _scenario(
                f"d128-mha-narrow-{dtype}",
                hq=8,
                hkv=8,
                seq_lens=[(512, 512)],
                dtype=dtype,
            ),
            _scenario(
                f"d128-ragged-{dtype}",
                seq_lens=[(37, 37), (300, 812), (1, 900)],
                dtype=dtype,
            ),
            # Head size 64 flash (K/V ring), and the narrow num_warps=4 window body.
            _scenario(
                f"d64-flash-{dtype}",
                hq=64,
                d=64,
                bs=32,
                seq_lens=[(1024, 1024)] * 4,
                dtype=dtype,
            ),
            _scenario(
                f"d64-window-sinks-{dtype}",
                hq=64,
                d=64,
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
            # One-token decode served by the 2D kernel at block size 64.
            _scenario(
                f"decode-d64-{dtype}",
                hq=64,
                d=64,
                bs=64,
                seq_lens=[(1, 256)] * 64,
                dtype=dtype,
            ),
            _scenario(
                f"decode-d128-{dtype}",
                bs=64,
                seq_lens=[(1, 256)] * 64,
                dtype=dtype,
            ),
        ]
    out += [
        # fp16 head size 128 at block size 64 on the K/V ring (group size 5).
        _scenario(
            "d128-flash-ring-fp16",
            hq=40,
            bs=64,
            seq_lens=[(1024, 1024)],
            dtype="fp16",
        ),
        # fp16 head size 256, the narrow one-wave body.
        _scenario(
            "d256-narrow-fp16",
            hq=16,
            hkv=2,
            d=256,
            seq_lens=[(2048, 2048)],
            dtype="fp16",
        ),
    ]
    return out


@pytest.mark.parametrize("scenario", _cases(), ids=lambda s: s.name)
def test_knob_on_matches_knob_off(monkeypatch, scenario):
    check_on_equals_off(monkeypatch, scenario, _ARCH)


# Exponent arguments far below -126: ALiBi over a long range, and logits scaled by
# a power of two so softmax rows are close to one-hot. The sinks-plus-window case
# needs the same scale: masked tiles contribute -inf, which both forms map to
# zero, so only the unmasked scores of the window can drive an argument below -126.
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
            # Logits wide enough to drive arguments below -126 through the K/V
            # ring at head size 64, whose P and alpha run through the 32x32 layout.
            (
                _scenario(
                    f"wide-logits-ring-d64-{dtype}",
                    hq=64,
                    d=64,
                    bs=32,
                    seq_lens=[(1024, 1024)],
                    dtype=dtype,
                ),
                32.0,
            ),
            (
                _scenario(
                    f"window-masked-tiles-{dtype}",
                    hq=64,
                    d=64,
                    seq_lens=[(1024, 1024)],
                    sliding_window=64,
                    use_sinks=True,
                    dtype=dtype,
                ),
                32.0,
            ),
        ]
    # The same through the fp16 head size 128 ring (group size 5).
    out.append(
        (
            _scenario(
                "wide-logits-ring-d128-fp16",
                hq=40,
                bs=64,
                seq_lens=[(1024, 1024)],
                dtype="fp16",
            ),
            32.0,
        )
    )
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
        # head size 64 flash body (block size 32)
        _scenario("d64-flash", hq=64, d=64, bs=32, seq_lens=[(512, 512)]),
        # head size 128 GQA body
        _scenario("d128-gqa", seq_lens=[(512, 512)]),
        # register-resident P, one-token decode at block size 64
        _scenario("d64-decode", hq=64, d=64, bs=64, seq_lens=[(1, 256)]),
    ]


@pytest.mark.parametrize("v_big", [V_BOUND, V_AT_BF16_MAX], ids=["2^64", "2^127"])
@pytest.mark.parametrize("site", ["alpha", "p"])
@pytest.mark.parametrize("scenario", _large_v_scenarios(), ids=lambda s: s.name)
def test_knob_on_large_bf16_v_stays_within_the_dropped_mass_bound(
    monkeypatch, scenario, site, v_big
):
    check_large_v_within_bound(monkeypatch, scenario, v_big, site, _ARCH)
