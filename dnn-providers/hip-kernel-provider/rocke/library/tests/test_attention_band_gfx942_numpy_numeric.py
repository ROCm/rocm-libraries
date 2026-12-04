# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""gfx942 attention band numerics without torch.

The band is the cuDNN ``(left = sliding_window, right = right_bound)`` mask
around the diagonal ``d = p + context``, with ``context = 0`` for top-left and
``kv_len - q_len`` for bottom-right. Key ``k`` is visible to query row ``p`` iff
``k < kv_len``, ``window == 0 or d - k < window`` and ``right < 0 or
k <= d + right``. A row with no visible key must be exactly 0.

The CI GPU lanes install no torch, so this file is the gfx942 band's numeric
suite. It launches the gfx942 tiled 2D, split-KV 3D and dense kernels on ``rocke.runtime``
device buffers (the shared ``DeviceArray``) and checks them against the
torch-free float64 oracle ``rocke.numeric.sdpa_reference``, after rounding the
inputs to fp16 / bf16 with the shared ``rocke.numeric.bf16`` codec. Sinks,
softcap, ALiBi and QQ bias, which that oracle lacks, are checked against
``_score_reference`` here, itself cross-checked against ``sdpa_reference``. It
never imports torch, and skips only off a gfx942 device.

Each body-specific row pins the body it means to test (the cohort predicate and
the kernel-name tags of the spec the launcher builds), so a routing change
fails the row instead of silently testing another kernel: the flash prefill
bodies (Sq > 768, no window: mask-limit, sliced-K ring, direct-Q; and the
windowed non-ring fallback), the causal-mask phase split, the D256 lean and
decode bodies, and the score-feature bodies. Dense rows run the spec
``dispatch_attention`` ships for the request, or the hipDNN ingestor's grid.

Run standalone:

    HIP_VISIBLE_DEVICES=0 python -m pytest tests/test_attention_band_gfx942_numpy_numeric.py
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from kernels.common import attention_unified as au
from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16
from rocke.numeric.sdpa_reference import hipdnn_left_to_window, sdpa_reference
from rocke.runtime.hip_module import get_device_arch
from rocke.tests.arch_marks import arch_specific

from ._attention_device_array import DeviceArray

_ARCH = get_device_arch()
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(_ARCH != "gfx942", reason=f"needs a gfx942 GPU, found {_ARCH}"),
]

# Element-wise bound |got - want| <= tol * (1 + |want|).
_TOL = {"fp16": 2e-2, "bf16": 4e-2}
_GFX942_ONLY = arch_specific(
    ("gfx942",), reason="the gfx942 attention band bodies (tiled, 4-warp, dense)"
)
# Wild block index after the last block-table row: a read past the row faults.
_WILD_BLOCK = 100_000_000


@pytest.fixture(scope="module")
def rt():
    from rocke.runtime.hip_module import Runtime

    return Runtime()


# ---------------------------------------------------------------------------
# Host encoding and the reference
# ---------------------------------------------------------------------------


def _encode(x, dtype):
    """fp32 values as the kernel's fp16 or bf16 (raw uint16) host array."""
    x = np.asarray(x, dtype=np.float32)
    return x.astype(np.float16) if dtype == "fp16" else f32_to_bf16(x)


def _decode(bits, dtype):
    return bits.astype(np.float32) if dtype == "fp16" else bf16_to_f32(bits)


def _rounded(x, dtype):
    """``x`` as ``dtype``: (device bits, the fp32 values they hold)."""
    bits = _encode(x, dtype)
    return bits, _decode(bits, dtype)


def _reference(q, k, v, *, top_left, window, right, with_lse=False, **layout):
    """``sdpa_reference`` for the band; returns (O, rows that see no key).

    ``window`` is the cuDNN left bound (keys ``d - window < k``), which the
    oracle takes as ``window - 1``. ``layout`` is the oracle's ragged offsets."""
    out, lse = sdpa_reference(
        q,
        k,
        v,
        scale=1.0 / math.sqrt(q.shape[-1]),
        left_bound=hipdnn_left_to_window(window if window > 0 else -1),
        right_bound=right,
        top_left=top_left,
        **layout,
    )
    if with_lse:
        return out, lse, np.isneginf(lse)
    return out, np.isneginf(lse)


def _check(got, want, empty, dtype, label):
    """``empty`` flags the rows (first axis of ``got``) that see no key."""
    assert not np.isnan(got).any(), f"{label}: unwritten (NaN) output"
    err = np.abs(got - want)
    bound = _TOL[dtype] * (1.0 + np.abs(want))
    bad = err > bound
    if bad.any():
        at = np.unravel_index(
            int(np.argmax(np.where(bad, err - bound, -np.inf))), err.shape
        )
        raise AssertionError(
            f"{label}: {int(bad.sum())} element(s) out of bound; worst at {at}: "
            f"got {got[at]:.5f} want {want[at]:.5f} (bound {bound[at]:.3e})"
        )
    if empty.any():
        worst = float(np.abs(got[empty]).max())
        assert worst == 0.0, f"{label}: {int(empty.sum())} empty rows not 0: {worst}"


# ---------------------------------------------------------------------------
# Unified paged attention: tiled 2D and split-KV 3D
# ---------------------------------------------------------------------------

_HQ, _HKV, _D, _BS = 16, 2, 128, 16

# (id, [(q_len, kv_len)], top_left, window, right, bf16 too). right: -1 unbounded,
# 0 causal, R > 0 lookahead.
_UNIFIED_CASES = [
    ("tl_q_lt_kv", [(96, 300), (64, 200)], True, 0, 0, True),
    ("tl_q_gt_kv", [(300, 96), (200, 64)], True, 0, 0, False),
    ("no_mask", [(96, 300), (200, 64)], False, 0, -1, False),
    ("left_only_w64", [(128, 300), (300, 128)], False, 64, -1, False),
    ("tl_two_sided_w64_r16", [(128, 300), (300, 128)], True, 64, 16, True),
    # Bottom-right with q > kv: the first q - kv rows of sequence 0 see no key.
    ("br_empty_rows", [(200, 64), (40, 100)], False, 0, 0, False),
    # Top-left decode: the single query sees key 0 only, so its output is V[0].
    ("tl_decode", [(1, 300), (1, 77), (1, 16)], True, 0, 0, False),
    ("tl_varlen", [(1, 300), (64, 64), (200, 120), (17, 513)], True, 0, 0, True),
    # Bottom-right lookahead, and an unbounded right side with a window on the
    # bottom-right diagonal.
    ("br_rb16", [(96, 300), (200, 64)], False, 0, 16, True),
    ("br_left_only_w64", [(96, 300), (300, 128)], False, 64, -1, False),
    # Top-left window past the keys: rows from kv_len + window - 1 see none.
    ("tl_w32_empty_rows", [(200, 64), (40, 100)], True, 32, 0, False),
]

_UNIFIED_ROWS = [
    pytest.param(seqs, tl, w, r, dtype, path, id=f"{name}-{dtype}-{path}")
    for name, seqs, tl, w, r, bf16 in _UNIFIED_CASES
    for dtype in (("fp16", "bf16") if bf16 else ("fp16",))
    for path in ("2d", "3d")
]


def _problem(seqs, dtype, **kw):
    q_lens = [q for q, _ in seqs]
    kv_lens = [k for _, k in seqs]
    return au.UnifiedAttentionProblem(
        total_q=sum(q_lens),
        num_seqs=len(seqs),
        num_query_heads=kw.pop("heads", _HQ),
        num_kv_heads=kw.pop("kv_heads", _HKV),
        head_size=kw.pop("head_size", _D),
        block_size=kw.pop("block_size", _BS),
        max_seqlen_q=max(q_lens),
        max_seqlen_k=max(kv_lens),
        dtype=dtype,
        **kw,
    )


def _paged_inputs(problem, seqs, *, seed=0, wild_tail=False):
    """Random paged inputs for ``problem``: device bits and the fp32 values they hold.

    Blocks are shuffled; slots past a sequence's blocks hold a poison block of
    large values, so reading past a sequence corrupts the output. With
    ``wild_tail`` the table is followed by wild block indices, so a read past
    the last row faults instead."""
    rng = np.random.default_rng(seed)
    hq, hkv, dtype = problem.num_query_heads, problem.num_kv_heads, problem.dtype
    D, bs = problem.head_size, problem.block_size
    q_lens = [q for q, _ in seqs]
    kv_lens = [k for _, k in seqs]
    needed = [math.ceil(n / bs) for n in kv_lens]
    width = max(needed)
    num_blocks = sum(needed) + 1
    poison = num_blocks - 1
    order = iter(rng.permutation(num_blocks - 1))
    table = np.full((len(seqs) + 1, width), poison, dtype=np.int32)
    for s, n in enumerate(needed):
        table[s, :n] = [next(order) for _ in range(n)]
    table[-1] = _WILD_BLOCK if wild_tail else poison

    q_bits, q = _rounded(rng.standard_normal((sum(q_lens), hq, D)), dtype)
    kv_shape = (num_blocks, bs, hkv, D)
    k_raw = rng.standard_normal(kv_shape)
    v_raw = rng.standard_normal(kv_shape)
    k_raw[poison] = v_raw[poison] = 64.0
    k_bits, k = _rounded(k_raw, dtype)
    v_bits, v = _rounded(v_raw, dtype)

    # Each sequence's keys in order, packed for the oracle's ragged layout.
    def packed(cache):
        return np.concatenate(
            [
                cache[table[s, : needed[s]]].reshape(-1, hkv, D)[:kv_len]
                for s, kv_len in enumerate(kv_lens)
            ]
        )

    return {
        "rng": rng,
        "q_lens": q_lens,
        "kv_lens": kv_lens,
        "table": table,
        "bits": (q_bits, k_bits, v_bits),
        "q": q,
        "k": packed(k),
        "v": packed(v),
    }


def _launch_unified(rt, problem, inp, path, *, tuning_spec=None, **features):
    """Launch ``problem`` on ``_paged_inputs``; returns the output as fp32.

    ``features`` are the launcher's optional score inputs (``softcap``,
    ``sinks``, ``alibi_slopes``, ``qq_bias``, ``qq_bias_stride_0``) as host
    arrays; ``tuning_spec`` pins the 2D kernel spec."""
    q_bits, k_bits, v_bits = inp["bits"]
    table, kv_lens = inp["table"], inp["kv_lens"]
    seqs = len(kv_lens)
    for name in ("sinks", "alibi_slopes", "qq_bias"):
        if features.get(name) is not None:
            features[name] = DeviceArray(rt, features[name])
    features.setdefault("softcap", 0.0)
    out = DeviceArray(rt, _encode(np.full(inp["q"].shape, np.nan), problem.dtype))
    au.run_unified_attention_torch(
        problem=problem,
        q=DeviceArray(rt, q_bits),
        k=DeviceArray(rt, k_bits),
        v=DeviceArray(rt, v_bits),
        out=out,
        cu_seqlens_q=DeviceArray(
            rt, np.array([0, *itertools.accumulate(inp["q_lens"])], dtype=np.int32)
        ),
        seqused_k=DeviceArray(rt, np.array(kv_lens, dtype=np.int32)),
        softmax_scale=1.0 / math.sqrt(problem.head_size),
        block_table=DeviceArray(rt, table, shape=(seqs, table.shape[1])),
        backend="tiled" if path == "2d" else "3d",
        tuning_spec=tuning_spec,
        **features,
    )
    return _decode(out.read(), problem.dtype)


def _run_unified(rt, problem, seqs, path, *, seed=0, wild_tail=False, tuning_spec=None):
    """Launch ``problem`` on random paged inputs; returns (got, want, empty)."""
    inp = _paged_inputs(problem, seqs, seed=seed, wild_tail=wild_tail)
    got = _launch_unified(rt, problem, inp, path, tuning_spec=tuning_spec)
    want, empty = _reference(
        inp["q"],
        inp["k"],
        inp["v"],
        top_left=problem.causal_top_left,
        window=problem.sliding_window,
        right=problem.right_bound,
        q_offsets=[0, *itertools.accumulate(inp["q_lens"])],
        kv_offsets=[0, *itertools.accumulate(inp["kv_lens"])],
    )
    return got, want, empty.all(axis=1)


@_GFX942_ONLY
@pytest.mark.parametrize("seqs,top_left,window,right,dtype,path", _UNIFIED_ROWS)
def test_unified_band_matches_numpy(rt, seqs, top_left, window, right, dtype, path):
    problem = _problem(
        seqs,
        dtype,
        sliding_window=window,
        causal_top_left=top_left,
        right_bound=right,
    )
    supports = (
        au.supports_native_unified_attention_tiled
        if path == "2d"
        else au.supports_native_unified_attention_3d_tiled
    )
    ok, why = supports(problem, "gfx942")
    assert ok, f"{path} rejected the band: {why}"
    got, want, empty = _run_unified(rt, problem, seqs, path)
    _check(got, want, empty, dtype, f"{path}/{dtype}")


@_GFX942_ONLY
def test_d128_swa_4warp_top_left_reads_only_its_blocks(rt):
    """The 4-warp D128 sliding-window body, top-left. ``kv_len = 100`` is not a
    multiple of its 32-key tile, and ``q_len > kv_len`` rows reach the last tile,
    whose tail keys map to block-table entry 7 of a 7-entry row unless the page
    index is clamped. The row after the table holds wild indices, so an
    unclamped read faults."""
    seqs = [(40, 100), (128, 100)]
    problem = _problem(
        seqs,
        "fp16",
        heads=2,
        kv_heads=1,
        sliding_window=16,
        causal_top_left=True,
        right_bound=0,
    )
    assert au._d128_gfx942_swa_fast(problem, "gfx942"), "left the 4-warp SWA body"
    got, want, empty = _run_unified(rt, problem, seqs, "2d", wild_tail=True)
    _check(got, want, empty, "fp16", "d128_swa_4warp")


# (id, [(q_len, kv_len)], head_size, dtype, window, cohort gate). The 4-warp GQA
# bodies implement top-left (no right bound): the lean D256 body and the D128
# sliding-window body. A top-left row past kv_len + window - 1 sees no key.
_FOUR_WARP_CASES = [
    ("d256_lean_tl", [(96, 300), (300, 96)], 256, "bf16", 0, "_d256_gfx942_fast"),
    (
        "d128_swa_tl_empty",
        [(200, 64), (40, 100)],
        128,
        "fp16",
        16,
        "_d128_gfx942_swa_fast",
    ),
]


@_GFX942_ONLY
@pytest.mark.parametrize(
    "seqs,head_size,dtype,window,gate",
    [pytest.param(*c[1:], id=c[0]) for c in _FOUR_WARP_CASES],
)
def test_four_warp_top_left_matches_numpy(rt, seqs, head_size, dtype, window, gate):
    problem = _problem(
        seqs,
        dtype,
        heads=8,
        kv_heads=1,
        head_size=head_size,
        sliding_window=window,
        causal_top_left=True,
        right_bound=0,
    )
    assert getattr(au, gate)(problem, "gfx942"), f"left the 4-warp body ({gate})"
    got, want, empty = _run_unified(rt, problem, seqs, "2d")
    if window:
        assert empty.any(), "case meant to have empty rows has none"
    _check(got, want, empty, dtype, gate)


# ---------------------------------------------------------------------------
# The bodies long prefill, D256 and score features take
# ---------------------------------------------------------------------------


def _mask_tag(top_left, right):
    """The band's kernel-name tag: ``_tl``, then ``_rbu`` / ``_rb<R>``."""
    tag = "_tl" if top_left else ""
    if right < 0:
        tag += "_rbu"
    elif right > 0:
        tag += f"_rb{right}"
    return tag + "_"


def _assert_route(problem, path, gate, tags):
    """Pin the body ``problem`` takes: the cohort predicate ``gate`` (``!`` =
    must be off it) and the tags of the kernel name, ``!`` = must be absent.
    The name is the one the launcher builds, so a routing change that moves the
    row off its body fails here rather than testing some other kernel."""
    if gate:
        fn = getattr(au, gate.lstrip("!"))
        args = (problem,) if gate.endswith("_decode_cohort") else (problem, "gfx942")
        assert fn(*args) != gate.startswith("!"), f"problem routed against {gate}"
    spec = (
        au._tiled_spec_from_problem if path == "2d" else au._tiled_3d_spec_from_problem
    )(problem, "gfx942")
    name = spec.kernel_name() + "_"
    wrong = [t for t in tags if (t.lstrip("!") in name) == t.startswith("!")]
    assert not wrong, f"{name[:-1]}: tags {wrong} do not hold; routing moved"
    return spec


# Sq > 768 and no window: the transposed-x8 flash prefill bodies, past the small-Q
# narrow carve-out. q > kv in the second sequence reaches the top-left in-prefix
# bound past the last KV tile.
_LONG = [(1024, 2048), (1024, 512)]
_RING_D128 = ("mlim", "kvcpall", "cfvst", "ksring", "rd2")
_K1BUF_D128 = ("mlim", "kvcpall", "k1buf", "!ksring")
_RING_D64 = ("mlim", "qdir", "kvcpall", "cfvst", "ksring", "ks16")
# A D128 window with a right side other than causal is off the 4-warp SWA body:
# the non-ring wide flash fallback, which applies the window per element.
_SW_D128 = ("_sw_", "k1buf", "!mlim", "!ksring")

# (id, dtype, heads, kv_heads, head_size, window, top_left, right, gate, tags)
_FLASH_CASES = [
    *(
        (f"fp16_d128_gqa{_mask_tag(tl, r)[:-1]}", "fp16", 16, 2, 128, 0, tl, r)
        + ("_enable_gfx942_fp16_flash", _RING_D128)
        for tl, r in ((True, 0), (False, -1), (False, 16), (True, 16))
    ),
    *(
        (f"bf16_d128_gqa{_mask_tag(tl, r)[:-1]}", "bf16", 16, 2, 128, 0, tl, r)
        + ("_enable_gfx942_bf16_flash", _K1BUF_D128)
        for tl, r in ((True, 0), (False, -1), (False, 16))
    ),
    *(
        (f"fp16_d64_mha{_mask_tag(tl, r)[:-1]}", "fp16", 8, 8, 64, 0, tl, r)
        + ("_enable_gfx942_fp16_flash", _RING_D64)
        for tl, r in ((True, 0), (False, -1), (False, 16))
    ),
    *(
        (f"bf16_d64_mha{_mask_tag(tl, r)[:-1]}", "bf16", 8, 8, 64, 0, tl, r)
        + ("_enable_gfx942_bf16_flash", _RING_D64)
        for tl, r in ((True, 0), (False, -1), (False, 16), (True, 16))
    ),
    ("fp16_d128_sw96_rbu", "fp16", 16, 2, 128, 96, False, -1)
    + ("_enable_gfx942_fp16_flash", _SW_D128),
    ("fp16_d128_sw96_tl_rb32", "fp16", 16, 2, 128, 96, True, 32)
    + ("_enable_gfx942_fp16_flash", _SW_D128),
    ("bf16_d128_sw96_rb32", "bf16", 16, 2, 128, 96, False, 32)
    + ("_enable_gfx942_bf16_flash", _SW_D128),
]


@_GFX942_ONLY
@pytest.mark.parametrize(
    "dtype,heads,kv_heads,head_size,window,top_left,right,gate,tags",
    [pytest.param(*c[1:], id=c[0]) for c in _FLASH_CASES],
)
def test_flash_prefill_band_matches_numpy(
    rt, dtype, heads, kv_heads, head_size, window, top_left, right, gate, tags
):
    problem = _problem(
        _LONG,
        dtype,
        heads=heads,
        kv_heads=kv_heads,
        head_size=head_size,
        sliding_window=window,
        causal_top_left=top_left,
        right_bound=right,
    )
    spec = _assert_route(problem, "2d", gate, (*tags, _mask_tag(top_left, right)))
    got, want, empty = _run_unified(rt, problem, _LONG, "2d")
    _check(got, want, empty, dtype, spec.kernel_name())


# The causal-mask phase split on the fp16 D128 flash body: the lever splits the
# KV loop at the bound it derives from ``context_len``. (window, top_left, right)
_PHASE_SPLIT_MASKS = {
    "tl": (0, True, 0),
    "rbu": (0, False, -1),
    "rb16": (0, False, 16),
    "tl_rb16": (0, True, 16),
    "sw96_rbu": (96, False, -1),
    "sw96_tl_rb32": (96, True, 32),
}


@_GFX942_ONLY
@pytest.mark.parametrize(
    "window,top_left,right",
    [pytest.param(*m, id=k) for k, m in _PHASE_SPLIT_MASKS.items()],
)
def test_flash_causal_mask_phase_split_matches_numpy(rt, window, top_left, right):
    from dataclasses import replace

    from dispatch.attention.common import AttentionTuningSpec

    problem = _problem(
        _LONG,
        "fp16",
        sliding_window=window,
        causal_top_left=top_left,
        right_bound=right,
    )
    tags = _SW_D128 if window else _RING_D128
    base = _assert_route(
        problem,
        "2d",
        "_enable_gfx942_fp16_flash",
        (*tags, "!cmps", _mask_tag(top_left, right)),
    )
    spec = replace(base, use_causal_mask_phase_split=True)
    assert "_cmps" in spec.kernel_name()
    pinned = AttentionTuningSpec(
        path="2d",
        arch="gfx942",
        builder_kind="tiled_2d",
        compile_backend=au._select_2d_compile_backend(problem, "gfx942"),
        candidate_name="band_phase_split",
        tuning_id="band_phase_split",
        kernel_spec=spec,
    )
    got, want, empty = _run_unified(rt, problem, _LONG, "2d", tuning_spec=pinned)
    _check(got, want, empty, "fp16", spec.kernel_name())


_D256_PREFILL = [(256, 1024), (1024, 384)]
_D256_DECODE = [(1, 1024), (1, 513), (1, 64), (1, 2048)]
# (id, seqs, block_size, top_left, right, path, gate, tags). The lean 4-warp body
# implements right_bound 0 only: a lookahead or unbounded band must route off it.
_D256_CASES = [
    ("lean_bs16_tl", _D256_PREFILL, 16, True, 0, "2d")
    + ("_d256_gfx942_fast", ("d256_b16", "regpv")),
    ("lean_bs32_tl", _D256_PREFILL[::-1], 32, True, 0, "2d")
    + ("_d256_gfx942_fast", ("d256_b32", "regpv")),
    ("bs16_rbu", _D256_PREFILL, 16, False, -1, "2d")
    + ("!_d256_gfx942_fast", ("d256_b16",)),
    ("bs16_rb16", _D256_PREFILL, 16, False, 16, "2d")
    + ("!_d256_gfx942_fast", ("d256_b16",)),
    ("decode_tl", _D256_DECODE, 16, True, 0, "3d")
    + ("_d256_decode_cohort", ("d256", "dg_kvswz_wpid")),
    ("decode_rbu", _D256_DECODE, 16, False, -1, "3d")
    + ("_d256_decode_cohort", ("d256", "dg_kvswz_wpid")),
    ("decode_rb16", _D256_DECODE, 16, False, 16, "3d")
    + ("_d256_decode_cohort", ("d256", "dg_kvswz_wpid")),
]


@_GFX942_ONLY
@pytest.mark.parametrize(
    "seqs,block_size,top_left,right,path,gate,tags",
    [pytest.param(*c[1:], id=c[0]) for c in _D256_CASES],
)
def test_d256_band_matches_numpy(
    rt, seqs, block_size, top_left, right, path, gate, tags
):
    problem = _problem(
        seqs,
        "bf16",
        head_size=256,
        block_size=block_size,
        causal_top_left=top_left,
        right_bound=right,
    )
    spec = _assert_route(problem, path, gate, (*tags, _mask_tag(top_left, right)))
    got, want, empty = _run_unified(rt, problem, seqs, path)
    _check(got, want, empty, "bf16", spec.kernel_name())


def _score_reference(
    q,
    k,
    v,
    q_lens,
    kv_lens,
    *,
    top_left,
    window,
    right,
    softcap=0.0,
    sinks=None,
    alibi_slopes=None,
    qq_bias=None,
    qq_bottom_right=False,
):
    """Float64 ragged reference for the score features ``sdpa_reference`` lacks.

    AITER Triton semantics, as the unified kernels implement them: ``S = scale *
    q.k``, then ``softcap * tanh(S / softcap)``, then ALiBi ``slope[h] * (k -
    context)`` and ``qq_bias[p, k - context]`` (0 outside the bias), the band,
    and a softmax whose denominator carries the sink logit ``sinks[h]``. Rows that
    see no key are 0. ``qq_bottom_right`` indexes the QQ bias from the
    bottom-right context whatever the band: the wrong answer a kernel gives if
    top-left moved only its mask. Returns (O, rows that see no key)."""
    hq, d = q.shape[1:]
    group = hq // k.shape[1]
    out, empty = np.zeros(q.shape), np.zeros(q.shape[0], dtype=bool)
    q0 = k0 = 0
    for ql, kl in zip(q_lens, kv_lens):
        context = 0 if top_left else kl - ql
        row = np.arange(ql)[:, None]
        key = np.arange(kl)[None, :]
        diag = row + context
        seen = np.ones((ql, kl), dtype=bool)
        if window > 0:
            seen &= diag - key < window
        if right >= 0:
            seen &= key <= diag + right
        kk = np.repeat(k[k0 : k0 + kl].astype(np.float64), group, axis=1)
        vv = np.repeat(v[k0 : k0 + kl].astype(np.float64), group, axis=1)
        s = np.einsum("phd,khd->hpk", q[q0 : q0 + ql].astype(np.float64), kk)
        s /= math.sqrt(d)
        if softcap > 0:
            s = softcap * np.tanh(s / softcap)
        if alibi_slopes is not None:
            s += alibi_slopes.astype(np.float64)[:, None, None] * (key - context)
        if qq_bias is not None:
            rel = key - ((kl - ql) if qq_bottom_right else context) + 0 * row
            rows = row + 0 * key
            n0, n1 = qq_bias.shape
            inside = (rel >= 0) & (rel < n1) & (rows < n0)
            s += np.where(
                inside, qq_bias[np.minimum(rows, n0 - 1), np.clip(rel, 0, n1 - 1)], 0.0
            )
        s = np.where(seen, s, -np.inf)
        top = s.max(axis=-1, keepdims=True)
        if sinks is not None:
            top = np.maximum(top, sinks.astype(np.float64)[:, None, None])
        top = np.where(np.isfinite(top), top, 0.0)
        p = np.exp(s - top)
        denom = p.sum(axis=-1, keepdims=True)
        if sinks is not None:
            denom += np.exp(sinks.astype(np.float64)[:, None, None] - top)
        o = np.einsum("hpk,khd->phd", p / np.where(denom > 0, denom, 1.0), vv)
        keyless = ~seen.any(axis=1)
        o[keyless] = 0.0
        out[q0 : q0 + ql], empty[q0 : q0 + ql] = o, keyless
        q0, k0 = q0 + ql, k0 + kl
    return out, empty


def test_score_reference_agrees_with_sdpa_reference():
    """The score oracle above, cross-checked against ``sdpa_reference``: the band
    alone, and ALiBi plus QQ bias passed to it as an additive bias."""
    rng = np.random.default_rng(3)
    q_lens, kv_lens = [5, 9], [11, 4]
    q = rng.standard_normal((sum(q_lens), 4, 8))
    k = rng.standard_normal((sum(kv_lens), 2, 8))
    v = rng.standard_normal((sum(kv_lens), 2, 8))
    slopes = -np.linspace(0.05, 0.5, 4)
    qq = rng.standard_normal((9, 16))
    offsets = {
        "q_offsets": [0, *itertools.accumulate(q_lens)],
        "kv_offsets": [0, *itertools.accumulate(kv_lens)],
    }
    for top_left, window, right in ((True, 0, 0), (False, 3, -1), (True, 4, 2)):
        band = dict(top_left=top_left, window=window, right=right)
        got, _ = _score_reference(q, k, v, q_lens, kv_lens, **band)
        want, _ = _reference(q, k, v, **band, **offsets)
        np.testing.assert_allclose(got, want, atol=1e-12)
    bias = np.zeros((2, 4, max(q_lens), max(kv_lens)))
    for b, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        context = 0  # top-left
        key = np.arange(kl)
        bias[b, :, :ql, :kl] = slopes[:, None, None] * (key - context)
        bias[b, :, :ql, :kl] += qq[:ql, key - context][None]
    got, _ = _score_reference(
        q,
        k,
        v,
        q_lens,
        kv_lens,
        top_left=True,
        window=0,
        right=0,
        alibi_slopes=slopes,
        qq_bias=qq,
    )
    want, _ = sdpa_reference(
        q,
        k,
        v,
        scale=1 / math.sqrt(8),
        bias=bias,
        left_bound=-1,
        right_bound=0,
        top_left=True,
        **offsets,
    )
    np.testing.assert_allclose(got, want, atol=1e-12)


_SCORE_SEQS = [(200, 700), (300, 128)]
# (id, seqs, dtype, heads, kv_heads, head_size, top_left, right, path, features,
#  gate, tags). Score features keep a row off the flash cohorts; each row pins the
# body it reaches instead. Top-left moves the ALiBi and QQ-bias offsets with the
# mask (``k - context``, ``context = 0``).
_SCORE_CASES = [
    ("sinks_tl_fp16_d128", _LONG, "fp16", 16, 2, 128, True, 0, "2d", ("sinks",))
    + ("!_enable_gfx942_fp16_flash", ("_sinks_tl_",)),
    # The tuned single-sequence bf16 D64 sink prefill (register PV).
    ("sinks_rb16_bf16_d64", _LONG[:1], "bf16", 8, 1, 64, False, 16, "2d", ("sinks",))
    + ("_enable_gfx942_sink_prefill_tuned", ("_sinks_rb16_", "regpv")),
    ("softcap_tl_fp16_d128", _SCORE_SEQS, "fp16", 16, 2, 128, True, 0, "2d")
    + (("softcap",), "", ("softcap",)),
    *(
        (f"alibi_tl_fp16_d128-{path}", _SCORE_SEQS, "fp16", 16, 2, 128, True, 0)
        + (path, ("alibi",), "", ("alibi",))
        for path in ("2d", "3d")
    ),
    *(
        (f"qq_bias_tl_fp16_d128-{path}", _SCORE_SEQS, "fp16", 16, 2, 128, True, 0)
        + (path, ("qq_bias",), "", ("qqb",))
        for path in ("2d", "3d")
    ),
]


@_GFX942_ONLY
@pytest.mark.parametrize(
    "seqs,dtype,heads,kv_heads,head_size,top_left,right,path,features,gate,tags",
    [pytest.param(*c[1:], id=c[0]) for c in _SCORE_CASES],
)
def test_score_features_band_matches_numpy(
    rt,
    seqs,
    dtype,
    heads,
    kv_heads,
    head_size,
    top_left,
    right,
    path,
    features,
    gate,
    tags,
):
    q_lens = [q for q, _ in seqs]
    qq_stride = 1024
    problem = _problem(
        seqs,
        dtype,
        heads=heads,
        kv_heads=kv_heads,
        head_size=head_size,
        causal_top_left=top_left,
        right_bound=right,
        softcap=30.0 if "softcap" in features else 0.0,
        use_sinks="sinks" in features,
        use_alibi="alibi" in features,
        use_qq_bias="qq_bias" in features,
    )
    spec = _assert_route(problem, path, gate, (*tags, _mask_tag(top_left, right)))
    inp = _paged_inputs(problem, seqs)
    rng = inp["rng"]
    host, launch = {}, {}
    if "softcap" in features:
        host["softcap"] = launch["softcap"] = 30.0
    if "sinks" in features:
        bits, host["sinks"] = _rounded(rng.standard_normal(heads), dtype)
        launch["sinks"] = bits
    if "alibi" in features:
        slopes = -np.linspace(0.05, 0.5, heads, dtype=np.float32)
        host["alibi_slopes"] = launch["alibi_slopes"] = slopes
    if "qq_bias" in features:
        # An O(1) bias, so indexing it from the wrong context is a clear miss.
        qq = rng.standard_normal((max(max(q_lens), qq_stride), qq_stride))
        host["qq_bias"] = launch["qq_bias"] = qq.astype(np.float32)
        launch["qq_bias_stride_0"] = qq_stride
    got = _launch_unified(rt, problem, inp, path, **launch)
    band = dict(top_left=top_left, window=0, right=right)
    args = (inp["q"], inp["k"], inp["v"], q_lens, inp["kv_lens"])
    want, empty = _score_reference(*args, **band, **host)
    _check(got, want, empty, dtype, spec.kernel_name())
    if "qq_bias" in features:
        wrong, _ = _score_reference(*args, **band, **host, qq_bottom_right=True)
        bound = 10 * _TOL[dtype]
        assert np.abs(want - wrong).max() > bound, "QQ-bias discriminator too weak"
        assert np.abs(got - wrong).max() > bound, "QQ bias kept the bottom-right offset"


# ---------------------------------------------------------------------------
# Dense attention: the top-left band, and the plain bottom-right causal mask
# ---------------------------------------------------------------------------

_DENSE_HQ, _DENSE_HKV, _DENSE_BATCH = 4, 1, 2
# Pinned so the geometry dispatch picks does not follow the host's CU count.
_DENSE_NUM_CUS = 304


def _dense(name, sq, skv, window, right, top_left, tags, **kw):
    """One dense row: ``kw`` sets ``dtype`` (bf16), ``head_size`` (128),
    ``emit_lse`` (False) and ``grid``. ``grid="dispatch"`` runs the spec
    ``dispatch_attention(layout="dense")`` ships for the request; ``"ingestor"``
    the default 256-row tile on the non-persistent ``qb_minor`` grid the hipDNN
    kernel ingestor launches, which ``dispatch_attention`` never picks for these
    requests (it takes the 128-row tile, the persistent grid or the
    narrow-window geometry). ``tags`` pin the kernel name (``!`` = absent)."""
    row = dict(dtype="bf16", head_size=128, emit_lse=False, grid="dispatch")
    row.update(kw)
    return pytest.param(sq, skv, window, right, top_left, tags, *row.values(), id=name)


_P, _NP = "persist304", "!persist"
# (Hq, Hkv, B) = (4, 1, 2). The comments name what dispatch picks: under-filled
# requests take the 128-row tile, D128 the persistent grid, two-sided narrow
# windows the narrow-window geometry, and bottom-right chunked prefill whose
# work fills the device poorly splits the KV range.
_DENSE_ROWS = [
    _dense("tl_causal_256x512", 256, 512, 0, 0, True, ("bm128", "_causal_", _P)),
    _dense("tl_causal_512x256", 512, 256, 0, 0, True, ("bm128", "_causal_", _P)),
    _dense("full_512x1024", 512, 1024, 0, -1, True, ("bm128", "_full_", _P)),
    # Sq != Sk and neither a tile multiple: the ragged q- and k-tile tails.
    _dense("full_ragged_197x400", 197, 400, 0, -1, True, ("bm128", "full_ragged", _P)),
    _dense("tl_ragged_400x197", 400, 197, 0, 0, True, ("bm128", "causal_ragged", _P)),
    # q > skv + window: the last rows see no key, in both batches.
    _dense(
        "left_only_w128_1024x512_empty", 1024, 512, 128, -1, True, ("full_swa128", _P)
    ),
    _dense("left_only_w128_512x1024", 512, 1024, 128, -1, True, ("full_swa128", _P)),
    _dense("lookahead_r7_512x1024", 512, 1024, 0, 7, True, ("bm128", "causal_rb7", _P)),
    _dense(
        "lookahead_r64_512x512", 512, 512, 0, 64, True, ("bm128", "causal_rb64", _P)
    ),
    # Two-sided narrow window: the narrow-window tile with window_wave_skip, whose
    # skip test reads the right bound.
    *(
        _dense(
            f"tl_two_sided_w128_r64_512x1024-{dt}",
            512,
            1024,
            128,
            64,
            True,
            ("bn32", "bm128", "causal_rb64_swa128", "wskip", _NP),
            dtype=dt,
        )
        for dt in ("bf16", "fp16")
    ),
    _dense(
        "d64_two_sided_w64_r4_512x576",
        512,
        576,
        64,
        4,
        True,
        ("bm64", "kpad8", "causal_rb4_swa64", _NP),
        head_size=64,
    ),
    _dense(
        "d64_full_256x1024",
        256,
        1024,
        0,
        -1,
        True,
        ("bm128", "kpad8_full", _NP),
        head_size=64,
    ),
    # Ragged bottom-right causal (chunked prefill), the route unpinned dense
    # dispatch takes by default. Batch 0's padded key tail reads batch 1's K/V
    # unless the kernel masks it.
    *(
        _dense(
            f"br_ragged_{sq}x{skv}-{dt}_d{d}",
            sq,
            skv,
            0,
            0,
            False,
            ("causal_br_ragged", _P if d == 128 else _NP),
            dtype=dt,
            head_size=d,
        )
        for dt, d in (("bf16", 128), ("fp16", 128), ("bf16", 64))
        for sq, skv in ((200, 1000), (197, 400))
    ),
    # Tile-multiple bottom-right causal prefill: the KV split and its combine.
    _dense("br_split_512x2048", 512, 2048, 0, 0, False, ("causal_br", "dsplit_kvs8")),
    _dense(
        "d64_br_split_256x2048",
        256,
        2048,
        0,
        0,
        False,
        ("causal_br", "dsplit_kvs8"),
        head_size=64,
    ),
    # Bottom-right causal at seqlen_q > seqlen_kv: the first seqlen_q - seqlen_kv rows
    # see no key, so O is 0 there and, with LSE, the LSE is -inf. 512x448 runs the
    # runtime-shape body (its shifted diagonal is not a block_m multiple, so a query
    # block starts inside the keyless rows; KV split without LSE), 400x197 the
    # ragged one.
    *(
        _dense(
            f"br_keyless_{sq}x{skv}-{dt}_d{d}{'_lse' if lse else ''}",
            sq,
            skv,
            0,
            0,
            False,
            (
                *(("causal_br_ragged",) if sq % 64 else ("causal_br_lazyrs", "dsplit")),
                "_lse" if lse else "!_lse",
            ),
            dtype=dt,
            head_size=d,
            emit_lse=lse,
        )
        for dt, d in (("bf16", 128), ("fp16", 128), ("bf16", 64))
        for sq, skv in ((512, 448), (400, 197))
        for lse in (False, True)
    ),
    # The LSE path zeroes keyless rows through row_has_key and writes -inf there.
    _dense(
        "lse_left_only_w128_1024x512_empty",
        1024,
        512,
        128,
        -1,
        True,
        ("full_swa128", _P, "_lse"),
        emit_lse=True,
    ),
    _dense(
        "lse_lookahead_r7_512x1024",
        512,
        1024,
        0,
        7,
        True,
        ("bm128", "causal_rb7", _P, "_lse"),
        emit_lse=True,
    ),
    # The ingestor's grid: the default tile, which dispatch never selects here.
    *(
        _dense(
            f"ingestor_{name}",
            sq,
            skv,
            w,
            r,
            tl,
            (*tags, "!bm128", _NP),
            grid="ingestor",
            **kw,
        )
        for name, sq, skv, w, r, tl, tags, kw in (
            ("tl_causal_256x512", 256, 512, 0, 0, True, ("_causal_",), {}),
            ("lookahead_r7_512x1024", 512, 1024, 0, 7, True, ("causal_rb7",), {}),
            ("br_ragged_200x1000", 200, 1000, 0, 0, False, ("causal_br_ragged",), {}),
            ("br_keyless_512x448", 512, 448, 0, 0, False, ("causal_br_lazyrs",), {}),
            (
                "br_keyless_512x448_lse",
                512,
                448,
                0,
                0,
                False,
                ("causal_br_lazyrs", "_lse"),
                {"emit_lse": True},
            ),
            (
                "two_sided_w128_r64_512x1024",
                512,
                1024,
                128,
                64,
                True,
                ("causal_rb64_swa128", "!wskip"),
                {"dtype": "fp16"},
            ),
        )
    ),
]


def _dense_request(sq, skv, window, right, top_left, dtype, head_size, emit_lse):
    """The dense ``AttentionRequest`` for the band, in hipDNN's vocabulary: the
    causal kinds for a plain causal mask, else the right bound and alignment."""
    from dispatch.attention.common import AttentionMaskType, AttentionRequest

    band = {}
    if window == 0 and right == 0:
        kind = "TOP_LEFT_CAUSAL" if top_left else "BOTTOM_RIGHT_CAUSAL"
    else:
        kind = "SLIDING_WINDOW" if window else "NO_MASK"
        band = dict(right_bound=right, diagonal_alignment=0 if top_left else 1)
    return AttentionRequest(
        batch=_DENSE_BATCH,
        nhead_q=_DENSE_HQ,
        nhead_k=_DENSE_HKV,
        seqlen_q=sq,
        seqlen_k=skv,
        hdim_q=head_size,
        hdim_v=head_size,
        arch="gfx942",
        dtype=dtype,
        layout="dense",
        num_cus=_DENSE_NUM_CUS,
        mask_type=getattr(AttentionMaskType, kind),
        sliding_window=window,
        emit_lse=emit_lse,
        **band,
    )


@_GFX942_ONLY
@pytest.mark.parametrize(
    "sq,skv,window,right,top_left,tags,dtype,head_size,emit_lse,grid", _DENSE_ROWS
)
def test_dense_band_matches_numpy(
    rt, sq, skv, window, right, top_left, tags, dtype, head_size, emit_lse, grid
):
    from dispatch.attention import dispatch_attention
    from dispatch.attention.gfx942_dense import ingestor_base_spec
    from kernels.gfx942.attention_dense import run_attention_dense_torch

    req = _dense_request(sq, skv, window, right, top_left, dtype, head_size, emit_lse)
    if grid == "dispatch":
        result = dispatch_attention(req)
        assert result.spec.path == "dense", f"dispatch left dense: {result.spec}"
        spec = result.spec.kernel_spec
    else:
        spec = ingestor_base_spec(req, persistent=False, nonpersist_decode="qb_minor")
    name = spec.kernel_name() + "_"
    wrong = [t for t in tags if (t.lstrip("!") in name) == t.startswith("!")]
    assert not wrong, f"{name[:-1]}: tags {wrong} do not hold; dense routing moved"
    D = head_size
    rng = np.random.default_rng(1)
    b = _DENSE_BATCH
    q_bits, q = _rounded(rng.standard_normal((b, sq, _DENSE_HQ, D)), dtype)
    k_bits, k = _rounded(rng.standard_normal((b, skv, _DENSE_HKV, D)), dtype)
    v_bits, v = _rounded(rng.standard_normal((b, skv, _DENSE_HKV, D)), dtype)
    out = DeviceArray(rt, _encode(np.full(q.shape, np.nan), dtype))
    lse_host = np.full((b, _DENSE_HQ, sq, 1), np.nan, dtype=np.float32)
    lse = DeviceArray(rt, lse_host) if emit_lse else None
    run_attention_dense_torch(
        spec=spec,
        q=DeviceArray(rt, q_bits),
        k=DeviceArray(rt, k_bits),
        v=DeviceArray(rt, v_bits),
        out=out,
        scale=1.0 / math.sqrt(D),
        lse=lse,
        workspace_allocator=lambda shape: DeviceArray(rt, np.zeros(shape, np.float32)),
    )
    got = _decode(out.read(), dtype)
    # The oracle's dense layout is [B, H, S, D]; the kernel's is [B, S, H, D].
    bhsd = (0, 2, 1, 3)
    want, want_lse, empty = _reference(
        q.transpose(bhsd),
        k.transpose(bhsd),
        v.transpose(bhsd),
        top_left=top_left,
        window=window,
        right=right,
        with_lse=True,
    )
    want, empty = want.transpose(bhsd), empty.all(axis=1)
    if (window and sq > skv + window) or (not top_left and sq > skv):
        assert empty.any(), "case meant to have empty rows has none"
    for i in range(b):
        _check(got[i], want[i], empty[i], dtype, f"{spec.kernel_name()} batch {i}")
    if emit_lse:
        got_lse = lse.read()[..., 0]
        keyless = np.isneginf(want_lse)
        assert np.array_equal(np.isneginf(got_lse), keyless), "LSE -inf rows differ"
        live = ~keyless
        err = np.abs(got_lse[live] - want_lse[live])
        assert (
            err <= 1e-2 * (1.0 + np.abs(want_lse[live]))
        ).all(), f"LSE out of bound: worst {float(err.max()):.3e}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
