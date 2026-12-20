# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""gfx950 dense attention at sequence lengths off the tile, on the GPU.

Every body that serves a partial last query block and KV tile (grid, persistent,
wide DMA, KV segments, additive bias, sliding window) runs through
``run_attention_dense_torch`` against a float64 reference, with LSE where the case asks:
q_len above and below kv_len, keyless rows under a window (O = 0, LSE = -inf, SEM-010),
NaN in the next batch's first K/V rows (a key past seqlen_kv must read 0, never the
neighbour's rows: P @ V cannot clear a NaN), and one compiled kernel serving two lengths.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from rocke.numeric.compare import assert_within_tolerance
from rocke.numeric.sdpa_reference import sdpa_reference
from rocke.runtime.device_array import DeviceArray
from rocke.tests.gpu import current_device_arch_in

from kernels.gfx950.attention_dense import (
    Gfx950AttentionDenseSpec,
    run_attention_dense_torch,
    supports_attention_dense,
)

from ._attention_tolerance import LSE_TOLERANCE, attention_tolerance
from ._dense_numeric_gpu import filled, upload, values


@pytest.fixture
def _gfx950_gpu():
    """Skip unless the current GPU is gfx950 (the ISA target, not a board name)."""
    current_device_arch_in(("gfx950",), subject="the gfx950 dense kernel")


requires_gfx950_gpu = pytest.mark.usefixtures("_gfx950_gpu")

_BATCH, _HQ, _HKV = 2, 4, 2
_WINDOW = 128
_RIGHT_BOUND = 64
_PERSIST = dict(persistent=True)
_BODIES = {
    "grid": {},
    "persist": _PERSIST,
    "wide": dict(**_PERSIST, wide_lds_dma=True),
    "kvs": dict(kv_segments=2),
    "bias": dict(use_additive_bias=True),
}

# (id, body, seqlen_q, seqlen_kv, head_size, mask, dtype, lse, window). Masks: none,
# causal (top-left), br (bottom-right), rb (causal with a right bound). Lengths sit
# below, at and past one tile edge, and one past a long multiple.
_CASES = [
    ("grid_1x1_none", "grid", 1, 1, 64, "none", "fp16", True, 0),
    ("grid_7x7_causal", "grid", 7, 7, 128, "causal", "bf16", False, 0),
    ("grid_63x65_none", "grid", 63, 65, 128, "none", "bf16", True, 0),
    ("grid_65x63_causal", "grid", 65, 63, 64, "causal", "fp16", True, 0),
    ("grid_255x257_br", "grid", 255, 257, 128, "br", "bf16", True, 0),
    ("grid_257x255_rb", "grid", 257, 255, 64, "rb", "bf16", False, 0),
    ("grid_1000x1000_causal", "grid", 1000, 1000, 128, "causal", "fp16", True, 0),
    # Cross-length bottom-right bakes its lengths: the baked body's tail.
    ("grid_255x4097_br_baked", "grid", 255, 4097, 128, "br", "bf16", False, 0),
    # q_len > kv_len: the last KV tile is partial for every query block.
    ("grid_4097x1000_none", "grid", 4097, 1000, 64, "none", "bf16", False, 0),
    ("grid_1000x257_causal", "grid", 1000, 257, 128, "causal", "bf16", True, 0),
    ("persist_1000x1000_none", "persist", 1000, 1000, 128, "none", "bf16", True, 0),
    ("persist_257x4097_causal", "persist", 257, 4097, 64, "causal", "fp16", False, 0),
    ("wide_1000x1000_causal", "wide", 1000, 1000, 128, "causal", "bf16", False, 0),
    ("wide_65x257_none", "wide", 65, 257, 128, "none", "bf16", True, 0),
    ("kvs_1000x1000_none", "kvs", 1000, 1000, 128, "none", "bf16", False, 0),
    ("kvs_63x4097_causal", "kvs", 63, 4097, 64, "causal", "fp16", False, 0),
    ("kvs_255x4097_br", "kvs", 255, 4097, 128, "br", "bf16", False, 0),
    ("bias_1000x1000_none", "bias", 1000, 1000, 128, "none", "bf16", False, 0),
    ("bias_257x63_causal", "bias", 257, 63, 128, "causal", "bf16", False, 0),
    ("bias_65x257_none_lse", "bias", 65, 257, 64, "none", "fp16", True, 0),
    ("bias_1000x1000_window", "bias", 1000, 1000, 128, "causal", "bf16", False, 128),
    ("grid_1000x1000_window", "grid", 1000, 1000, 128, "causal", "bf16", True, 128),
    ("grid_257x1000_window_nc", "grid", 257, 1000, 64, "none", "fp16", False, 128),
    (
        "persist_1000x1000_window",
        "persist",
        1000,
        1000,
        128,
        "causal",
        "bf16",
        True,
        128,
    ),
]

# Windows past the keys: rows i >= seqlen_kv + window - 1 see no key, under the causal
# window and the left-only band alike.
_KEYLESS = [
    ("grid_1000x257_window", "grid", 1000, 257, 128, "causal", "bf16", True, 128),
    ("persist_1000x257_window", "persist", 1000, 257, 128, "causal", "bf16", True, 128),
    ("grid_1000x65_window_nc", "grid", 1000, 65, 64, "none", "bf16", True, 128),
]

# Batch 1's first K/V rows are NaN; batch 0's partial last KV tile must not read them.
_NEIGHBOUR_NAN = [
    ("grid_none", "grid", 1000, 1000, 128, "none", "bf16", False, 0),
    ("bias_none", "bias", 1000, 1000, 128, "none", "bf16", False, 0),
    ("persist_causal", "persist", 1000, 1000, 128, "causal", "bf16", False, 0),
    ("wide_none", "wide", 1000, 1000, 128, "none", "bf16", False, 0),
    ("kvs_none", "kvs", 1000, 1000, 128, "none", "bf16", False, 0),
]


def _spec(body, sq, sk, d, mask, dtype, lse, window):
    kw = dict(
        batch=_BATCH,
        seqlen_q=sq,
        seqlen_kv=sk,
        num_query_heads=_HQ,
        num_kv_heads=_HKV,
        head_size=d,
        dtype=dtype,
        emit_lse=lse,
        causal=mask != "none",
        sliding_window=window,
        **_BODIES[body],
    )
    if mask == "br":
        kw["causal_bottom_right"] = True
    if mask == "rb":
        kw["right_bound"] = _RIGHT_BOUND
    return Gfx950AttentionDenseSpec(**kw)


def _reference(q, k, v, mask, scale, *, bias=None, window=0):
    """Float64 ``(O [B, Sq, Hq, D], LSE [B, Hq, Sq])`` of float64 ``[B, S, H, D]``
    operands; a keyless row has O = 0 and LSE = -inf."""
    rep = q.shape[2] // k.shape[2]

    def bhsd(x, copies=1):
        return x.repeat(copies, axis=2).transpose(0, 2, 1, 3)

    band = {
        "causal": {"right_bound": 0},
        "br": {"right_bound": 0, "top_left": False},
        "rb": {"right_bound": _RIGHT_BOUND},
        "none": {},
    }[mask]
    if window:
        band = {"right_bound": None, **band, "left_bound": window - 1}
    o, lse = sdpa_reference(
        bhsd(q), bhsd(k, rep), bhsd(v, rep), scale=scale, bias=bias, **band
    )
    return o.transpose(0, 2, 1, 3), lse


def _run(case, *, neighbour_nan=False, seed=0):
    """Launch ``case``; return ``(out, lse, ref_out, ref_lse)`` as float64 arrays.
    Outputs start NaN so a row the kernel never writes fails the comparison."""
    _, sq, sk, d, mask, dtype, lse_on, window = case
    spec = _spec(*case)
    rng = np.random.default_rng(seed + sq * 7 + sk)
    q = upload(rng.standard_normal((_BATCH, sq, _HQ, d)), dtype)
    k_host = values(upload(rng.standard_normal((_BATCH, sk, _HKV, d)), dtype))
    v_host = values(upload(rng.standard_normal((_BATCH, sk, _HKV, d)), dtype))
    k_ref, v_ref = k_host, v_host
    if neighbour_nan:
        k_host, v_host = k_host.copy(), v_host.copy()
        k_host[1, :64] = np.nan
        v_host[1, :64] = np.nan
        # Batch 1 is not compared; the oracle only needs finite inputs.
        k_ref, v_ref = np.nan_to_num(k_host), np.nan_to_num(v_host)
    k, v = upload(k_host, dtype), upload(v_host, dtype)
    bias_host = None
    bias = None
    if spec.use_additive_bias:
        bias_host = rng.standard_normal((_BATCH, _HQ, sq, sk)).astype(np.float32)
        bias = DeviceArray(bias_host)
    out = filled(q.shape, dtype)
    lse = filled((_BATCH, _HQ, sq, 1), "fp32") if lse_on else None
    scale = 1.0 / math.sqrt(d)
    run_attention_dense_torch(
        spec=spec, q=q, k=k, v=v, out=out, scale=scale, lse=lse, additive_bias=bias
    )
    ref, ref_lse = _reference(
        values(q), k_ref, v_ref, mask, scale, bias=bias_host, window=window
    )
    return values(out), None if lse is None else values(lse)[..., 0], ref, ref_lse


def _check(out, lse, ref, ref_lse, dtype, batches=slice(None)):
    assert_within_tolerance(
        out[batches], ref[batches], attention_tolerance(dtype), context="O"
    )
    if lse is None:
        return
    got, want = lse[batches], ref_lse[batches]
    keyless = np.isneginf(want)
    assert np.array_equal(np.isneginf(got), keyless), "LSE -inf rows differ"
    assert_within_tolerance(got[~keyless], want[~keyless], LSE_TOLERANCE, context="LSE")


@pytest.mark.parametrize(
    "case", [pytest.param(c[1:], id=c[0]) for c in _CASES + _KEYLESS + _NEIGHBOUR_NAN]
)
def test_every_case_builds_a_supported_spec(case):
    spec = _spec(*case)
    ok, why = supports_attention_dense(spec, arch="gfx950")
    assert ok, why
    assert spec.seqlen_q % spec.block_m or spec.seqlen_kv % spec.block_n


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("case", [pytest.param(c[1:], id=c[0]) for c in _CASES])
def test_off_tile_lengths_match_the_reference(case):
    out, lse, ref, ref_lse = _run(case)
    _check(out, lse, ref, ref_lse, case[5])


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("case", [pytest.param(c[1:], id=c[0]) for c in _KEYLESS])
def test_keyless_rows_under_a_window(case):
    out, lse, ref, ref_lse = _run(case)
    keyless = np.isneginf(ref_lse)  # [B, Hq, Sq]
    assert keyless.any(), "the case has no keyless row; it tests nothing"
    rows = keyless.transpose(0, 2, 1)  # [B, Sq, Hq], O's layout
    assert np.all(out[rows] == 0.0), "keyless O != 0"
    _check(out, lse, ref, ref_lse, case[5])


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("case", [pytest.param(c[1:], id=c[0]) for c in _NEIGHBOUR_NAN])
def test_keys_past_seqlen_kv_never_read_the_next_batch(case):
    out, lse, ref, ref_lse = _run(case, neighbour_nan=True)
    _check(out, lse, ref, ref_lse, case[5], batches=slice(0, 1))


@requires_gfx950_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("body", ["grid", "persist"])
def test_one_binary_serves_two_off_tile_lengths(body):
    """Both lengths share one cache key and one launcher, and both are right."""
    from kernels.common.attention_dense_spec import attention_dense_cache_key
    from kernels.gfx950.attention_dense import _DENSE_LAUNCHER_CACHE

    cases = [
        (body, 1000, 1000, 128, "causal", "bf16", True, 0),
        (body, 63, 257, 128, "causal", "bf16", True, 0),
    ]
    specs = [_spec(*c) for c in cases]
    assert all(s.runtime_shape for s in specs)
    keys = [attention_dense_cache_key(s, arch="gfx950") for s in specs]
    assert keys[0] == keys[1], "the two lengths did not share a cache key"
    _DENSE_LAUNCHER_CACHE.pop(keys[0], None)
    before = set(_DENSE_LAUNCHER_CACHE)
    launchers = []
    for case in cases:
        out, lse, ref, ref_lse = _run(case)
        _check(out, lse, ref, ref_lse, case[5])
        launchers.append(_DENSE_LAUNCHER_CACHE.get(keys[0]))
    assert launchers[0] is not None and launchers[0] is launchers[1]
    assert set(_DENSE_LAUNCHER_CACHE) - before == {keys[0]}
