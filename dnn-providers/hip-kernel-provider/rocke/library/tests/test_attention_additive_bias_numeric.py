# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU numeric lane for additive attention bias on gfx942 and gfx950.

Drives ``run_unified_attention_torch`` on ``rocke.runtime`` device arrays with an
fp32 additive bias on both the 2D tiled (``backend="tiled"``) and 3D split-KV
(``backend="3d"``) paths and checks each output element, within the attention
numeric tests' bounds (``_attention_tolerance``), against the FP64 numpy paged
reference of
``softmax(softcap(Q @ K^T * scale) + bias, causal/window) @ V`` -- the bias is
added after the softcap, as for ALiBi/QQ bias. The 2D lane covers both score
paths: short prefill (16x16) and long prefill (max_seqlen_q > 256, multi- and
single-batch), which selects the transposed 32x32 path, plus a multi-batch
group past max_seqlen_q=512 that compiles through the HIP backend. Softcap and
sliding-window groups run on 2D and 3D, and a d64 / block 32 GQA-8 bf16 group
covers the transposed 32x32 combo stack. Every 2D group asserts its score path
and compile backend so the coverage cannot silently drift. The hipcc group
skips its launch where amdclang++ is not on PATH, as waiting for a test environment
that has it (``rocke.tests.compiler_tools.require_hip_compiler``); its route is still
asserted there.

The bias is also combined with the other features the routed kernels declare,
on 2D and 3D: the top-left causal and no-mask alignments, attention sinks, an
fp8 K/V cache (plus the fp8 single-batch transposed 32x32 combo) and the LSE
output. A -inf bias group masks whole key columns, one whole query row (output
0, LSE -inf) and, on 3D, one whole split-KV segment, which the reduce must drop
without emptying a row. A dispatcher group binds an
``AttentionRequest(use_attn_bias=True)`` to a tuning candidate of the device's arch
with ``tensors["attn_bias"]`` and launches it through the candidate's binding.

The groups run on whichever of gfx942 / gfx950 the device is. gfx942 serves
every 2D bias problem on its narrow 16x16 path; the combo cohorts, the top-left
and no-mask alignments and an fp8 K/V cache on 2D are gfx950-only, and gfx942
runs its fp8 K/V group on 3D with an fnuz cache.

Bias addressing (element strides; Sk stride is always 1):
``bias[seq_idx*batch_stride + q_head*head_stride + q_local*sq_stride + k_abs]``.
A stride of 0 broadcasts that dimension. ``q_head`` is the *query* head, so
the GQA cases check that a per-query-head bias is not collapsed onto KV heads.

The numeric tests are marked ``gpu`` and skip off a gfx942 or gfx950 device (the
gfx950-only groups skip off a gfx950 device). The
argument-validation tests at the bottom run on host-only array stand-ins, so they
need neither a GPU nor torch, except the offset-view storage bound, which needs a
real device view: it is marked ``gpu`` and runs on any GPU. Run standalone:

    HIP_VISIBLE_DEVICES=0 python -m pytest tests/test_attention_additive_bias_numeric.py
"""

from __future__ import annotations

import itertools
import re
from dataclasses import replace

import numpy as np
import pytest
from dispatch.attention import (
    UNIFIED_2D_ALGORITHM,
    UNIFIED_3D_ALGORITHM,
    AttentionRequest,
    attention_execution_candidates,
    attention_problem,
    dispatch_attention,
)
from dispatch.attention.common import AttentionMaskType
from kernels import UnifiedAttentionProblem, run_unified_attention_torch
from kernels.common.attention_unified import select_auto_path
from rocke.numeric import storage
from rocke.numeric.compare import assert_within_tolerance, tolerance_excess
from rocke.numeric.fp8 import fp8e4m3fnuz_decode_table, fp8e4m3fnuz_round
from rocke.runtime.device_array import DeviceArray
from rocke.tests.compiler_tools import require_hip_compiler
from rocke.tests.gpu import current_device_arch, current_device_arch_in
from rocke.tests.host_arrays import HostArray

from ._attention_paged_reference import (
    decode_half,
    encode_half,
    paged_attention_reference_with_lse,
    round_to_half,
)
from ._attention_tiled_launch import launch_unified
from ._attention_tolerance import LSE_TOLERANCE, attention_tolerance
from ._attention_unified_support import random_half


@pytest.fixture
def gfx950():
    current_device_arch_in(("gfx950",), "the gfx950 additive-bias lane")


@pytest.fixture
def bias_arch():
    return current_device_arch_in(("gfx942", "gfx950"), "the additive-bias lane")


_HEAD_SIZE = 128
_BLOCK_SIZE = 16

# case -> (backend, [(query_len, kv_len) per sequence]). ``tiled`` is short
# mixed prefill with a context prefix (16x16 score path). ``tiled_long``
# (multi-batch) and ``tiled_long_1seq`` (single-batch) have max_seqlen_q > 256,
# which routes the 2D kernel onto the transposed 32x32 score path; the test
# asserts that routing. ``3d`` covers decode-style split-KV with a tail block.
_CASES = {
    "tiled": ("tiled", [(37, 101), (64, 64), (5, 130)]),
    "tiled_long": ("tiled", [(300, 420), (512, 512)]),
    "tiled_long_1seq": ("tiled", [(384, 640)]),
    "3d": ("3d", [(1, 300), (3, 517), (1, 64)]),
}

# Extra paths: case -> (backend, seq_lens, features). ``tiled_long_hipcc`` is
# multi-batch prefill past max_seqlen_q=512, which compiles through the HIP
# backend instead of LLVM-direct. The softcap and sliding-window groups pin the score
# order and the masked bias load under a window, on 2D and 3D; the single-seq
# fp16 window case lands on the transposed 32x32 path. The softcap is small
# enough that ``softcap(QK*scale) + bias`` and ``softcap(QK*scale + bias)``
# differ. Each group runs on two bias layouts (a padded full layout and a
# broadcast one) to bound the lane's runtime; _CASES covers all seven layouts.
_EXTRA_CASES = {
    "tiled_long_hipcc": ("tiled", [(640, 640), (768, 900)], {}),
    "tiled_softcap": ("tiled", [(300, 420), (512, 512)], {"softcap": 2.0}),
    "tiled_window": ("tiled", [(300, 420), (512, 512)], {"sliding_window": 64}),
    "tiled_window_1seq": ("tiled", [(384, 640)], {"sliding_window": 64}),
    "3d_softcap": ("3d", [(1, 300), (3, 517), (1, 64)], {"softcap": 2.0}),
    "3d_window": ("3d", [(1, 300), (3, 517), (1, 64)], {"sliding_window": 64}),
}
_EXTRA_BIAS_MODES = ("full_padded_sq", "bcast_hsq")

# The d64 / block 32 / GQA-8 bf16 prefill cohort takes the transposed 32x32 combo
# stack (scalar softmax state, skipped legacy Q gather; 64/8 heads also use the
# fast paged-KV descriptor). With bias its mask-once / mask-limit opts stay off.
_COMBO_SEQ_LENS = [(512, 512), (300, 420)]
_COMBO_HEADS = {"gqa8_h32": (32, 4), "gqa8_h64": (64, 8)}
_COMBO_KNOBS = {
    "use_transposed_scalar_state": True,
    "use_mfma32_skip_legacy_qreg": True,
    "use_transposed_mask_once": False,
}

# Pinned 2D routing so coverage cannot silently drift:
# case -> {dtype: (score path, compile backend)}.
_ROUTES = {
    "tiled": {"fp16": ("16x16", "llvm"), "bf16": ("16x16", "llvm")},
    "tiled_long": {"fp16": ("transposed32", "llvm"), "bf16": ("transposed32", "llvm")},
    "tiled_long_1seq": {
        "fp16": ("transposed32", "llvm"),
        "bf16": ("transposed32", "llvm"),
    },
    "tiled_long_hipcc": {
        "fp16": ("transposed32", "hipcc"),
        "bf16": ("transposed32", "hipcc"),
    },
    "tiled_softcap": {"fp16": ("16x16", "llvm"), "bf16": ("16x16", "llvm")},
    "tiled_window": {"fp16": ("16x16", "llvm"), "bf16": ("16x16", "llvm")},
    "tiled_window_1seq": {"fp16": ("transposed32", "llvm"), "bf16": ("16x16", "llvm")},
    "tiled_combo": {"bf16": ("transposed32", "llvm")},
    "ragged_tiled_1seq": {"fp16": ("16x16", "llvm"), "bf16": ("16x16", "llvm")},
    "ragged_tiled_last_longest": {
        "fp16": ("16x16", "llvm"),
        "bf16": ("16x16", "llvm"),
    },
    "ragged_tiled_long_1seq": {
        "fp16": ("transposed32", "llvm"),
        "bf16": ("transposed32", "llvm"),
    },
}

# bias layouts: name -> (broadcast batch, broadcast head, broadcast Sq,
# extra Sk padding). ``bcast_hsq`` is the [B, 1, 1, Sk] key-padding shape.
_BIAS_MODES = {
    "full": (False, False, False, 0),
    "full_padded_sq": (False, False, False, 7),
    "bcast_b": (True, False, False, 0),
    "bcast_h": (False, True, False, 0),
    "bcast_bh": (True, True, False, 0),
    "bcast_sq": (False, False, True, 0),
    "bcast_hsq": (False, True, True, 0),
}

_HEADS = {"mha": (8, 8), "gqa": (8, 2)}


def _make_inputs(
    seq_lens, hq, hkv, dtype, seed=0, head_size=_HEAD_SIZE, block_size=_BLOCK_SIZE
):
    """Q and a paged K/V cache (float32 values exact in ``dtype``) and the block
    table: disjoint shuffled pages, so every sequence reads distinct KV."""
    rng = np.random.default_rng(seed)
    query_lens = [s[0] for s in seq_lens]
    kv_lens = [s[1] for s in seq_lens]
    max_blocks = (max(kv_lens) + block_size - 1) // block_size
    num_blocks = len(seq_lens) * max_blocks
    q = random_half(rng, (sum(query_lens), hq, head_size), dtype)
    k = random_half(rng, (num_blocks, block_size, hkv, head_size), dtype)
    v = random_half(rng, (num_blocks, block_size, hkv, head_size), dtype)
    block_table = (
        rng.permutation(num_blocks).astype(np.int32).reshape(len(seq_lens), max_blocks)
    )
    return q, k, v, block_table, rng


def _make_bias(rng, mode, num_seqs, hq, max_q, max_k):
    """Return (bias_storage, batch_stride, head_stride, sq_stride, full_view).

    ``full_view`` is the logical ``[num_seqs, hq, max_q, max_k]`` bias the
    reference adds; ``bias_storage`` is the compact array the kernel reads.
    """
    bcast_b, bcast_h, bcast_sq, pad = _BIAS_MODES[mode]
    rows = 1 if bcast_sq else max_q
    row_pitch = max_k + pad
    shape = (1 if bcast_b else num_seqs, 1 if bcast_h else hq, rows, row_pitch)
    bias_storage = rng.standard_normal(shape, dtype=np.float32)
    sq_stride = 0 if bcast_sq else row_pitch
    head_stride = 0 if bcast_h else rows * row_pitch
    batch_stride = 0 if bcast_b else (1 if bcast_h else hq) * rows * row_pitch
    full_view = np.broadcast_to(bias_storage[..., :max_k], (num_seqs, hq, max_q, max_k))
    return bias_storage, batch_stride, head_stride, sq_stride, full_view


def _reference_with_lse(q, k, v, block_table, seq_lens, scale, bias_full, **features):
    """FP64 paged attention of every sequence in the kernels' order:
    ``softcap(QK*scale) + bias``, then the mask (bottom-right causal unless
    ``features`` say otherwise), then the softmax with any ``sinks``.

    Returns O ``[total_q, hq, head_size]`` and the natural-log LSE
    ``[total_q, hq]`` (``-inf`` for a row that sees no key, whose O is 0).
    ``features`` are :func:`paged_attention_reference_with_lse`'s keywords."""
    outs, lses = [], []
    starts = itertools.accumulate([0, *(q_len for q_len, _ in seq_lens)])
    for i, ((q_len, kv_len), start) in enumerate(zip(seq_lens, starts)):
        out, lse = paged_attention_reference_with_lse(
            q[start : start + q_len],
            k,
            v,
            kv_len,
            block_table[i],
            scale,
            score_bias=(
                None if bias_full is None else bias_full[i, :, :q_len, :kv_len]
            ),
            **features,
        )
        outs.append(out)
        lses.append(lse)
    return np.concatenate(outs), np.concatenate(lses)


def _reference(q, k, v, block_table, seq_lens, scale, bias_full, **features):
    """The output of :func:`_reference_with_lse` alone."""
    out, _ = _reference_with_lse(
        q, k, v, block_table, seq_lens, scale, bias_full, **features
    )
    return out


def _bias_inside_softcap_reference(
    q, k, v, block_table, seq_lens, scale, bias_full, softcap, sliding_window
):
    """FP64 paged attention in the other order, ``softcap(QK*scale + bias)``.

    The shared reference only computes the kernels' order, so this one exists to
    show a softcap case can tell the two apart; it never judges a kernel output.
    """
    hq, hkv = q.shape[1], k.shape[2]
    block_size, head_size = k.shape[1], k.shape[3]
    outs = []
    starts = itertools.accumulate([0, *(q_len for q_len, _ in seq_lens)])
    for i, ((q_len, kv_len), start) in enumerate(zip(seq_lens, starts)):
        blocks = block_table[i, : -(-kv_len // block_size)]
        keys = np.repeat(
            k[blocks].reshape(-1, hkv, head_size)[:kv_len], hq // hkv, axis=1
        ).astype(np.float64)
        values = np.repeat(
            v[blocks].reshape(-1, hkv, head_size)[:kv_len], hq // hkv, axis=1
        ).astype(np.float64)
        scores = np.einsum("qhd,khd->hqk", q[start : start + q_len], keys) * scale
        scores = scores + bias_full[i, :, :q_len, :kv_len]
        scores = softcap * np.tanh(scores / softcap)
        q_abs = np.arange(q_len)[:, None] + (kv_len - q_len)
        k_pos = np.arange(kv_len)[None, :]
        hidden = k_pos > q_abs
        if sliding_window > 0:
            hidden |= (q_abs - k_pos) >= sliding_window
        scores = np.where(hidden, -np.inf, scores)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        outs.append(np.einsum("hqk,khd->qhd", probs, values))
    return np.concatenate(outs)


def _2d_route(problem, arch="gfx950"):
    from kernels.common.attention_unified import (
        _select_2d_compile_backend,
        _tiled_spec_from_problem,
    )

    spec = _tiled_spec_from_problem(problem, arch)
    assert spec.use_additive_bias
    if arch == "gfx942":
        # gfx942 serves every 2D bias problem on its narrow 16x16 path.
        assert not spec.use_mfma_32x32x8 and not spec.use_register_pv
        path = "16x16"
    elif spec.use_mfma_32x32 and spec.use_transposed_qk_32x32:
        assert spec.block_m_per_warp == 32
        path = "transposed32"
    elif spec.use_mfma_32x32:
        path = "32x32"
    else:
        path = "16x16"
    return path, _select_2d_compile_backend(problem, arch), spec


def _check_case(
    case,
    backend,
    seq_lens,
    features,
    dtype,
    bias_mode,
    heads,
    head_size=_HEAD_SIZE,
    block_size=_BLOCK_SIZE,
    spec_knobs=None,
    arch="gfx950",
):
    hq, hkv = {**_HEADS, **_COMBO_HEADS}[heads]
    softcap = float(features.get("softcap", 0.0))
    sliding_window = int(features.get("sliding_window", 0))
    q, k, v, block_table, rng = _make_inputs(
        seq_lens, hq, hkv, dtype, head_size=head_size, block_size=block_size
    )
    max_q = max(s[0] for s in seq_lens)
    max_k = max(s[1] for s in seq_lens)
    scale = head_size**-0.5
    bias_storage, b_stride, h_stride, sq_stride, bias_full = _make_bias(
        rng, bias_mode, len(seq_lens), hq, max_q, max_k
    )

    problem = UnifiedAttentionProblem(
        total_q=q.shape[0],
        num_seqs=len(seq_lens),
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=head_size,
        block_size=block_size,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        dtype=dtype,
        sliding_window=sliding_window,
        softcap=softcap,
        use_additive_bias=True,
        num_kv_blocks=int(k.shape[0]),
    )
    if backend == "tiled":
        *route, spec = _2d_route(problem, arch)
        route = tuple(route)
        for knob, want in (spec_knobs or {}).items():
            assert getattr(spec, knob) == want, f"{case}/{dtype}/{heads}: {knob}"
        if arch == "gfx950":
            assert route == _ROUTES[case][dtype], (
                f"{case}/{dtype}/{heads}: expected (path, compile backend) "
                f"{_ROUTES[case][dtype]}, got {route}"
            )
        if route[1] == "hipcc":
            require_hip_compiler()
    out = launch_unified(
        problem,
        q,
        k,
        v,
        block_table,
        scale,
        q_lens=[s[0] for s in seq_lens],
        kv_lens=[s[1] for s in seq_lens],
        backend=backend,
        softcap=softcap,
        additive_bias=DeviceArray(bias_storage),
        additive_bias_batch_stride=b_stride,
        additive_bias_head_stride=h_stride,
        additive_bias_sq_stride=sq_stride,
    )

    ref_args = (q, k, v, block_table, seq_lens, scale)
    feats = {"softcap": softcap, "sliding_window": sliding_window}
    ref = _reference(*ref_args, bias_full, **feats)
    ref_nobias = _reference(*ref_args, None, **feats)
    tol = attention_tolerance(dtype)
    assert_within_tolerance(
        out, ref, tol, context=f"{case}/{dtype}/{bias_mode}/{heads}"
    )
    # Guard against a silently ignored bias: the bias must move the output.
    shift = tolerance_excess(ref_nobias, ref, tol)
    assert shift > 10, f"bias too weak to be observable (shift={shift:.3g} bounds)"
    if softcap > 0:
        # Guard the order: a kernel that put the bias inside the softcap would be
        # off by about ``gap``, so the gap must clear the tolerance with margin
        # for this case to catch the other order.
        wrong = _bias_inside_softcap_reference(*ref_args, bias_full, **feats)
        gap = tolerance_excess(wrong, ref, tol)
        assert gap > 3, f"softcap too weak to pin the order (gap={gap:.3g} bounds)"


@pytest.mark.gpu
@pytest.mark.parametrize("heads", sorted(_HEADS))
@pytest.mark.parametrize("bias_mode", list(_BIAS_MODES))
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("case", list(_CASES))
def test_additive_bias_matches_reference(bias_arch, case, dtype, bias_mode, heads):
    backend, seq_lens = _CASES[case]
    _check_case(case, backend, seq_lens, {}, dtype, bias_mode, heads, arch=bias_arch)


@pytest.mark.gpu
@pytest.mark.parametrize("heads", sorted(_HEADS))
@pytest.mark.parametrize("bias_mode", _EXTRA_BIAS_MODES)
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("case", list(_EXTRA_CASES))
def test_additive_bias_with_features_matches_reference(
    bias_arch, case, dtype, bias_mode, heads
):
    backend, seq_lens, features = _EXTRA_CASES[case]
    _check_case(
        case, backend, seq_lens, features, dtype, bias_mode, heads, arch=bias_arch
    )


# Ragged shapes against an exactly sized bias (no Sq or Sk padding): the sequence
# with the largest query and key lengths is last, and none of the lengths is a
# multiple of a query-row or KV tile, so the padded rows of the last CTA and the
# tail columns of the last KV tile index past the bias storage unless the load
# is predicated. A single sequence leaves no longer sequence to hide them.
_RAGGED_CASES = {
    "ragged_tiled_1seq": ("tiled", [(37, 101)]),
    "ragged_tiled_last_longest": ("tiled", [(5, 130), (21, 77), (37, 101)]),
    "ragged_tiled_long_1seq": ("tiled", [(300, 421)]),
    "ragged_3d_1seq": ("3d", [(1, 301)]),
    "ragged_3d_last_longest": ("3d", [(1, 77), (2, 301), (3, 517)]),
}


@pytest.mark.gpu
@pytest.mark.parametrize("heads", sorted(_HEADS))
@pytest.mark.parametrize("bias_mode", ("full", "bcast_b"))
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("case", list(_RAGGED_CASES))
def test_additive_bias_ragged_exact_bias_matches_reference(
    bias_arch, case, dtype, bias_mode, heads
):
    backend, seq_lens = _RAGGED_CASES[case]
    _check_case(case, backend, seq_lens, {}, dtype, bias_mode, heads, arch=bias_arch)


@pytest.mark.gpu
@pytest.mark.parametrize("bias_mode", _EXTRA_BIAS_MODES)
@pytest.mark.parametrize("heads", sorted(_COMBO_HEADS))
def test_additive_bias_combo_cohort_matches_reference(gfx950, heads, bias_mode):
    _check_case(
        "tiled_combo",
        "tiled",
        _COMBO_SEQ_LENS,
        {},
        "bf16",
        bias_mode,
        heads,
        head_size=64,
        block_size=32,
        spec_knobs=_COMBO_KNOBS,
    )


# Bias combined with the other features the routed candidates declare: the
# top-left causal and no-mask alignments, attention sinks, an fp8 K/V cache (OCP
# on gfx950, fnuz on gfx942) and the LSE output (2D and split-KV).
# feature -> (problem fields, {arch: paths}). gfx942's tiled kernels have no
# top-left or unbounded mask, and its 2D kernel no fp8 K/V cache.
_BOTH = ("2d", "3d")
_FEATURES = {
    "top_left": ({"causal_top_left": True, "right_bound": 0}, {"gfx950": _BOTH}),
    "no_mask": ({"right_bound": -1}, {"gfx950": _BOTH}),
    "sinks": ({"use_sinks": True}, {"gfx942": _BOTH, "gfx950": _BOTH}),
    "fp8_kv": ({"use_fp8": True}, {"gfx950": _BOTH}),
    "fp8_kv_fnuz": ({"use_fp8": True, "fp8_fnuz": True}, {"gfx942": ("3d",)}),
    "lse": ({"emit_lse": True}, {"gfx942": _BOTH, "gfx950": _BOTH}),
}
_FEATURE_PATHS = {
    "2d": ("tiled", [(37, 101), (64, 64), (5, 130)]),
    "3d": ("3d", [(4, 300), (16, 517), (1, 64)]),
}
_FEATURE_CASES = [
    (feature, path)
    for feature, (_, arch_paths) in _FEATURES.items()
    for path in sorted(set().union(*arch_paths.values()))
]
_FP8_K_SCALE, _FP8_V_SCALE = 0.5, 0.25
_FP8_KV_DTYPE = "fp8e4m3"  # OCP e4m3: gfx950 reads no fnuz cache
_FP8_KV_DTYPE_FNUZ = "fp8e4m3fnuz"  # gfx942 reads fnuz only


def _fp8_cache(cache, scale, kv_dtype=_FP8_KV_DTYPE):
    """``cache / scale`` quantised to fp8: the device array the kernel reads and
    the float32 values it dequantises them to (codes * ``scale``)."""
    if kv_dtype == _FP8_KV_DTYPE_FNUZ:
        # The shared storage codec has no fnuz type.
        codes = np.asarray(fp8e4m3fnuz_round(cache / scale), np.uint8)
        values = np.asarray(fp8e4m3fnuz_decode_table())[codes].astype(np.float32)
    else:
        codes = storage.encode(cache / scale, kv_dtype)
        values = storage.decode(codes, kv_dtype)
    # fnuz is a spec flag: the bytes are an fp8e4m3 device array either way.
    return DeviceArray(codes, _FP8_KV_DTYPE), values * scale


def _nan_lse(total_q, hq):
    """A caller-owned LSE output ``[total_q, hq, 1]`` that starts as NaN, so a
    row the kernel does not write fails the comparison."""
    return DeviceArray(np.full((total_q, hq, 1), np.nan, np.float32))


def _check_lse(label, lse, ref_lse):
    """The kernel's LSE ``[total_q, hq, 1]`` against the reference's
    ``[total_q, hq]``: no NaN, ``-inf`` on exactly the rows that see no key,
    and within ``LSE_TOLERANCE`` everywhere else."""
    lse = lse[..., 0]
    assert not np.isnan(lse).any(), f"{label}: NaN in the LSE"
    empty = np.isneginf(ref_lse)
    assert np.array_equal(np.isneginf(lse), empty), f"{label}: -inf LSE rows differ"
    assert_within_tolerance(
        lse[~empty], ref_lse[~empty], LSE_TOLERANCE, context=f"{label}: LSE"
    )


def _check_feature_case(
    feature,
    path,
    dtype,
    bias_mode,
    heads,
    *,
    seq_lens=None,
    head_size=_HEAD_SIZE,
    block_size=_BLOCK_SIZE,
):
    fields, _ = _FEATURES[feature]
    backend, default_lens = _FEATURE_PATHS[path]
    seq_lens = seq_lens or default_lens
    hq, hkv = {**_HEADS, **_COMBO_HEADS}[heads]
    q, k, v, block_table, rng = _make_inputs(
        seq_lens, hq, hkv, dtype, head_size=head_size, block_size=block_size
    )
    k_scale = v_scale = 1.0
    k_dev, v_dev = k, v
    if fields.get("use_fp8"):
        # Quantise the cache; the reference reads the same dequantised values.
        k_scale, v_scale = _FP8_K_SCALE, _FP8_V_SCALE
        kv_dtype = _FP8_KV_DTYPE_FNUZ if fields.get("fp8_fnuz") else _FP8_KV_DTYPE
        k_dev, k = _fp8_cache(k, k_scale, kv_dtype)
        v_dev, v = _fp8_cache(v, v_scale, kv_dtype)
    max_q = max(s[0] for s in seq_lens)
    max_k = max(s[1] for s in seq_lens)
    scale = head_size**-0.5
    bias_storage, b_stride, h_stride, sq_stride, bias_full = _make_bias(
        rng, bias_mode, len(seq_lens), hq, max_q, max_k
    )
    # The kernels read one sink logit per query head in the Q dtype.
    sinks = (
        round_to_half(rng.standard_normal(hq, dtype=np.float32) + 2.0, dtype)
        if fields.get("use_sinks")
        else None
    )
    problem = UnifiedAttentionProblem(
        total_q=q.shape[0],
        num_seqs=len(seq_lens),
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=head_size,
        block_size=block_size,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        dtype=dtype,
        use_additive_bias=True,
        num_kv_blocks=int(k.shape[0]),
        **fields,
    )
    lse = _nan_lse(q.shape[0], hq) if fields.get("emit_lse") else None
    out = launch_unified(
        problem,
        q,
        k_dev,
        v_dev,
        block_table,
        scale,
        q_lens=[s[0] for s in seq_lens],
        kv_lens=[s[1] for s in seq_lens],
        backend=backend,
        sinks=sinks,
        additive_bias=DeviceArray(bias_storage),
        additive_bias_batch_stride=b_stride,
        additive_bias_head_stride=h_stride,
        additive_bias_sq_stride=sq_stride,
        k_scale=k_scale,
        v_scale=v_scale,
        lse=lse,
    )

    feats = {
        "top_left": bool(fields.get("causal_top_left", False)),
        "right_bound": int(fields.get("right_bound", 0)),
        "sinks": sinks,
    }
    ref_args = (q, k, v, block_table, seq_lens, scale)
    ref, ref_lse = _reference_with_lse(*ref_args, bias_full, **feats)
    ref_nobias = _reference(*ref_args, None, **feats)
    tol = attention_tolerance(dtype)
    label = f"{feature}/{path}/{dtype}/{bias_mode}/{heads}"
    assert_within_tolerance(out, ref, tol, context=label)
    shift = tolerance_excess(ref_nobias, ref, tol)
    assert shift > 10, f"{label}: bias too weak to observe (shift={shift:.3g} bounds)"
    if lse is not None:
        _check_lse(label, lse.read(), ref_lse)


@pytest.mark.gpu
@pytest.mark.parametrize("heads", sorted(_HEADS))
@pytest.mark.parametrize("bias_mode", _EXTRA_BIAS_MODES)
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize(("feature", "path"), _FEATURE_CASES)
def test_additive_bias_with_more_features_matches_reference(
    bias_arch, feature, path, dtype, bias_mode, heads
):
    if path not in _FEATURES[feature][1].get(bias_arch, ()):
        pytest.skip(f"{feature} on {path} with bias is not served on {bias_arch}")
    _check_feature_case(feature, path, dtype, bias_mode, heads)


# finfo(float32).min entries (HF's padding) at the same places as the -inf ones.
# They are finite, so unlike -inf a row of them is live: the reference gives it
# the uniform softmax over its visible keys, which the bias floor keeps (without
# it finfo.min * log2 e overflows to -inf and the row reads as dead).
_FINFO_MIN_CASES = {
    "2d": ("tiled", [(37, 101), (64, 64), (5, 130)]),
    "3d": ("3d", [(1, 300), (3, 517), (1, 64)]),
}


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("case", list(_FINFO_MIN_CASES))
def test_finfo_min_bias_keeps_rows_live(bias_arch, case, dtype):
    backend, seq_lens = _FINFO_MIN_CASES[case]
    hq, hkv = _HEADS["gqa"]
    q, k, v, block_table, rng = _make_inputs(seq_lens, hq, hkv, dtype)
    max_q = max(s[0] for s in seq_lens)
    max_k = max(s[1] for s in seq_lens)
    scale = _HEAD_SIZE**-0.5
    problem = UnifiedAttentionProblem(
        total_q=q.shape[0],
        num_seqs=len(seq_lens),
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=_HEAD_SIZE,
        block_size=_BLOCK_SIZE,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        dtype=dtype,
        use_additive_bias=True,
        num_kv_blocks=int(k.shape[0]),
    )
    finfo_min = float(np.finfo(np.float32).min)
    bias, _ = _neg_inf_bias(
        rng,
        problem,
        backend,
        seq_lens,
        hq,
        max_q,
        max_k,
        arch=bias_arch,
        value=finfo_min,
    )
    out = launch_unified(
        problem,
        q,
        k,
        v,
        block_table,
        scale,
        q_lens=[s[0] for s in seq_lens],
        kv_lens=[s[1] for s in seq_lens],
        backend=backend,
        additive_bias=DeviceArray(bias),
        additive_bias_batch_stride=hq * max_q * max_k,
        additive_bias_head_stride=max_q * max_k,
        additive_bias_sq_stride=max_k,
    )

    ref, ref_lse = _reference_with_lse(q, k, v, block_table, seq_lens, scale, bias)
    label = f"{case}/{dtype}"
    assert not np.isneginf(ref_lse).any(), f"{label}: reference has a dead row"
    assert not np.isnan(out).any(), f"{label}: NaN in the output"
    assert_within_tolerance(out, ref, attention_tolerance(dtype), context=label)


@pytest.mark.gpu
@pytest.mark.parametrize("head_size", [64, 128])
def test_additive_bias_fp8_single_batch_combo_matches_reference(gfx950, head_size):
    # The fp8 K/V single-batch cohort (d64/d128, block 64, 64/8 heads) takes the
    # transposed 32x32 combo; bias must turn its mask-once/mask-limit opts off.
    _check_feature_case(
        "fp8_kv",
        "2d",
        "bf16",
        "full_padded_sq",
        "gqa8_h64",
        seq_lens=[(384, 640)],
        head_size=head_size,
        block_size=64,
    )


# -inf bias entries: whole key columns, one fully masked query row, and on 3D
# one whole split-KV segment. case -> (backend, seq_lens, emit_lse). On gfx942
# "2d_transposed32" runs on the narrow 16x16 path like the other 2D cases.
_NEG_INF_CASES = {
    "2d": ("tiled", [(37, 101), (64, 64), (5, 130)], False),
    "2d_transposed32": ("tiled", [(300, 420), (512, 512)], False),
    "2d_lse": ("tiled", [(37, 101), (64, 64), (5, 130)], True),
    "3d": ("3d", [(1, 300), (3, 517), (1, 64)], False),
    "3d_lse": ("3d", [(1, 300), (3, 517), (1, 64)], True),
}


def _neg_inf_bias(
    rng, problem, backend, seq_lens, hq, max_q, max_k, arch="gfx950", value=-np.inf
):
    """A full-layout ``[num_seqs, hq, max_q, max_k]`` bias with ``value`` (default
    -inf) entries; returns (bias, masked segment).

    The segment is ``(seq, first key, end key)`` of split-KV segment 1 of the
    longest sequence on 3D (segments cover ``cdiv(kv_len, num_segments * T)``
    tiles of ``T`` keys), else None."""
    bias = rng.standard_normal((len(seq_lens), hq, max_q, max_k), dtype=np.float32)
    bias[:, :, :, [0, 7]] = value
    bias[0, :, 0, :] = value
    if backend != "3d":
        return bias, None
    from kernels.common.attention_unified import _tiled_3d_spec_from_problem

    spec = _tiled_3d_spec_from_problem(problem, arch)
    seq = max(range(len(seq_lens)), key=lambda i: seq_lens[i][1])
    kv_len = seq_lens[seq][1]
    seg_keys = -(-kv_len // (spec.num_segments * spec.tile_size)) * spec.tile_size
    assert 2 * seg_keys <= kv_len, (seg_keys, kv_len)
    bias[seq, :, :, seg_keys : 2 * seg_keys] = value
    return bias, (seq, seg_keys, 2 * seg_keys)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("case", list(_NEG_INF_CASES))
def test_neg_inf_bias_masks_rows_and_segments(bias_arch, case, dtype):
    backend, seq_lens, emit_lse = _NEG_INF_CASES[case]
    hq, hkv = _HEADS["gqa"]
    q, k, v, block_table, rng = _make_inputs(seq_lens, hq, hkv, dtype)
    max_q = max(s[0] for s in seq_lens)
    max_k = max(s[1] for s in seq_lens)
    scale = _HEAD_SIZE**-0.5
    problem = UnifiedAttentionProblem(
        total_q=q.shape[0],
        num_seqs=len(seq_lens),
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=_HEAD_SIZE,
        block_size=_BLOCK_SIZE,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        dtype=dtype,
        use_additive_bias=True,
        num_kv_blocks=int(k.shape[0]),
        emit_lse=emit_lse,
    )
    bias, segment = _neg_inf_bias(
        rng, problem, backend, seq_lens, hq, max_q, max_k, arch=bias_arch
    )
    lse = _nan_lse(q.shape[0], hq) if emit_lse else None
    out = launch_unified(
        problem,
        q,
        k,
        v,
        block_table,
        scale,
        q_lens=[s[0] for s in seq_lens],
        kv_lens=[s[1] for s in seq_lens],
        backend=backend,
        additive_bias=DeviceArray(bias),
        additive_bias_batch_stride=hq * max_q * max_k,
        additive_bias_head_stride=max_q * max_k,
        additive_bias_sq_stride=max_k,
        lse=lse,
    )

    ref, ref_lse = _reference_with_lse(q, k, v, block_table, seq_lens, scale, bias)
    empty = np.isneginf(ref_lse)
    label = f"{case}/{dtype}"
    assert empty.any(), f"{label}: no fully masked row"
    assert not np.isnan(out).any(), f"{label}: NaN in the output"
    assert np.array_equal(out[empty], np.zeros_like(out[empty])), label
    assert_within_tolerance(
        out[~empty], ref[~empty], attention_tolerance(dtype), context=label
    )
    if segment is not None:
        # The masked segment is a whole one, yet the sequence's rows still see
        # keys elsewhere, so the reduce must drop that segment, not the rows.
        seq, _, _ = segment
        start = sum(s[0] for s in seq_lens[:seq])
        rows = slice(start, start + seq_lens[seq][0])
        assert not empty[rows].any(), f"{label}: masked segment emptied a row"
    if lse is not None:
        _check_lse(label, lse.read(), ref_lse)


# Dispatcher lane: an AttentionRequest(use_attn_bias=True) pinned to a tuning
# geometry of the device's arch, bound with tensors["attn_bias"] and launched
# through the candidate's binding. One geometry per score path (gfx942: one and
# two M atoms per warp on its single 2D path).
_DISPATCH_GEOMETRIES = (
    "attention_gfx950_u2d_narrow_nw2_mw16_t4xb_llvm",
    "attention_gfx950_u2d_transposed32_nw2_mw32_t2xb_llvm",
    "attention_gfx950_u3d_splitkv_seg8_t1xb",
    "attention_gfx942_u2d_narrow_nw2_mw16_t4xb_llvm",
    "attention_gfx942_u2d_narrow_nw2_mw32_t1xb_llvm",
    "attention_gfx942_u3d_splitkv_seg8_t1xb",
)


@pytest.mark.gpu
@pytest.mark.parametrize("bias_shape", ["full", "key_padding"])
@pytest.mark.parametrize("geometry", _DISPATCH_GEOMETRIES)
def test_dispatched_attn_bias_matches_reference(bias_arch, geometry, bias_shape):
    if not geometry.startswith(f"attention_{bias_arch}_"):
        pytest.skip(f"{geometry} is not a {bias_arch} geometry")
    batch, seqlen_q, seqlen_k, hq, hkv, dtype = 2, 96, 200, 8, 2, "bf16"
    seq_lens = [(seqlen_q, seqlen_k)] * batch
    q, k, v, block_table, rng = _make_inputs(seq_lens, hq, hkv, dtype)
    shape = (batch, hq, seqlen_q, seqlen_k)
    if bias_shape == "key_padding":
        shape = (batch, 1, 1, seqlen_k)
    bias = rng.standard_normal(shape, dtype=np.float32)

    candidate = next(
        c for c in attention_execution_candidates() if c.name.startswith(geometry)
    )
    request = AttentionRequest(
        batch=batch,
        nhead_q=hq,
        nhead_k=hkv,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        hdim_q=_HEAD_SIZE,
        hdim_v=_HEAD_SIZE,
        kv_block_size=_BLOCK_SIZE,
        arch=bias_arch,
        dtype=dtype,
        mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
        use_attn_bias=True,
        algorithm=candidate.algorithm,
        spec_id=candidate.spec_id,
    )
    ok, why = candidate.admits(request)
    assert ok, why
    spec = candidate.select_spec(request)
    assert spec.kernel_spec.use_additive_bias
    # Every output byte starts as NaN, so an element the kernel skips fails.
    out = DeviceArray(encode_half(np.full(q.shape, np.nan, np.float32), dtype), dtype)
    tensors = {
        "q": DeviceArray(encode_half(q, dtype), dtype),
        "k": DeviceArray(encode_half(k, dtype), dtype),
        "v": DeviceArray(encode_half(v, dtype), dtype),
        "out": out,
        "cu_seqlens_q": DeviceArray(
            np.array([0, *itertools.accumulate(s[0] for s in seq_lens)], np.int32)
        ),
        "seqused_k": DeviceArray(np.array([s[1] for s in seq_lens], np.int32)),
        "block_table": DeviceArray(block_table),
        "attn_bias": DeviceArray(bias),
    }
    candidate.bound_torch(request, spec, tensors).launch()

    scale = _HEAD_SIZE**-0.5
    bias_full = np.broadcast_to(bias, (batch, hq, seqlen_q, seqlen_k))
    ref_args = (q, k, v, block_table, seq_lens, scale)
    ref = _reference(*ref_args, bias_full)
    got = decode_half(out.read(), dtype)
    tol = attention_tolerance(dtype)
    assert_within_tolerance(got, ref, tol, context=f"{geometry}/{bias_shape}")
    shift = tolerance_excess(_reference(*ref_args, None), ref, tol)
    assert shift > 10, f"bias too weak to be observable (shift={shift:.3g} bounds)"


# Unpinned dispatcher lane: an AttentionRequest(use_attn_bias=True) with no
# algorithm pinned goes to the generic unified 2D / 3D candidate, whose spec
# names only the path; the kernel behind it is the one the runner builds from
# the dispatcher's own problem on that path. case -> ((batch, seqlen_q,
# seqlen_k), dispatched path, 2D score path or None).
_UNPINNED_CASES = {
    "2d_16x16": ((2, 96, 200), "2d", "16x16"),
    "2d_transposed32": ((2, 320, 420), "2d", "transposed32"),
    "3d_decode": ((2, 1, 2048), "3d", None),
}


@pytest.mark.gpu
@pytest.mark.parametrize("bias_mode", ["full", "bcast_hsq"])
@pytest.mark.parametrize("case", list(_UNPINNED_CASES))
def test_unpinned_attn_bias_runs_on_the_dispatched_path(gfx950, case, bias_mode):
    (batch, seqlen_q, seqlen_k), path, score_path = _UNPINNED_CASES[case]
    hq, hkv = _HEADS["gqa"]
    dtype = "bf16"
    request = AttentionRequest(
        batch=batch,
        nhead_q=hq,
        nhead_k=hkv,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        hdim_q=_HEAD_SIZE,
        hdim_v=_HEAD_SIZE,
        kv_block_size=_BLOCK_SIZE,
        arch="gfx950",
        dtype=dtype,
        mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
        use_attn_bias=True,
        # Pinned so the route does not depend on the device's CU count.
        num_cus=256,
    )
    result = dispatch_attention(request)
    algorithm = {"2d": UNIFIED_2D_ALGORITHM, "3d": UNIFIED_3D_ALGORITHM}[path]
    assert result.candidate.algorithm == algorithm
    assert result.spec.path == path
    assert result.spec.use_additive_bias

    seq_lens = [(seqlen_q, seqlen_k)] * batch
    q, k, v, block_table, rng = _make_inputs(seq_lens, hq, hkv, dtype)
    problem = attention_problem(request)
    assert problem.use_additive_bias
    problem = replace(problem, num_kv_blocks=int(k.shape[0]))
    # The runner, left to choose (``backend="auto"``, as the SDPA binding
    # launches), takes the path dispatch picked.
    assert select_auto_path(problem, "gfx950") == path
    if score_path is not None:
        assert _2d_route(problem)[0] == score_path
    bias_storage, b_stride, h_stride, sq_stride, bias_full = _make_bias(
        rng, bias_mode, batch, hq, seqlen_q, seqlen_k
    )
    scale = _HEAD_SIZE**-0.5
    out = launch_unified(
        problem,
        q,
        k,
        v,
        block_table,
        scale,
        q_lens=[s[0] for s in seq_lens],
        kv_lens=[s[1] for s in seq_lens],
        backend="tiled" if path == "2d" else path,
        additive_bias=DeviceArray(bias_storage),
        additive_bias_batch_stride=b_stride,
        additive_bias_head_stride=h_stride,
        additive_bias_sq_stride=sq_stride,
    )

    ref_args = (q, k, v, block_table, seq_lens, scale)
    ref = _reference(*ref_args, bias_full)
    tol = attention_tolerance(dtype)
    assert_within_tolerance(out, ref, tol, context=f"{case}/{bias_mode}")
    shift = tolerance_excess(_reference(*ref_args, None), ref, tol)
    assert shift > 10, f"bias too weak to be observable (shift={shift:.3g} bounds)"


# Host-side argument validation. These raise before any compile or launch, so
# they run on host-only array stand-ins and need no GPU.


def _bias_problem(use_additive_bias=True):
    return UnifiedAttentionProblem(
        total_q=4,
        num_seqs=1,
        num_query_heads=8,
        num_kv_heads=8,
        head_size=_HEAD_SIZE,
        block_size=_BLOCK_SIZE,
        max_seqlen_q=4,
        max_seqlen_k=64,
        dtype="bf16",
        use_additive_bias=use_additive_bias,
    )


def _launch_with_bias(problem, additive_bias, **kwargs):
    """Call the public entry with placeholder tensors; validation fires first."""
    run_unified_attention_torch(
        problem=problem,
        q=None,
        k=None,
        v=None,
        out=None,
        cu_seqlens_q=None,
        seqused_k=None,
        softmax_scale=1.0,
        block_table=None,
        softcap=0.0,
        additive_bias=additive_bias,
        **kwargs,
    )


@pytest.mark.parametrize(
    "use_bias, make_bias, sq_stride, match",
    [
        (True, lambda: None, 64, "requires an additive_bias tensor"),
        (False, lambda: HostArray((4, 64), "fp32"), 64, "use_additive_bias is False"),
        (True, lambda: HostArray((4, 64), "fp16"), 64, "float32"),
        (
            True,
            lambda: HostArray((4, 64), "fp32", strides=(1, 4)),
            64,
            "contiguous along Sk",
        ),
        (True, lambda: HostArray((4, 64), "fp32"), None, "requires additive_bias_sq"),
        (True, lambda: HostArray((4, 64), "fp32"), 32, "or >= max_seqlen_k=64"),
    ],
    ids=["missing", "flag_off", "fp16", "sk_strided", "no_sq_stride", "short_sq"],
)
def test_additive_bias_bad_args_rejected(use_bias, make_bias, sq_stride, match):
    with pytest.raises(ValueError, match=match):
        _launch_with_bias(
            _bias_problem(use_bias),
            make_bias(),
            additive_bias_sq_stride=sq_stride,
        )


@pytest.mark.parametrize("sq_stride", [0, 64, 71])
def test_additive_bias_sq_stride_accepted(sq_stride):
    from kernels.common.attention_unified import _validate_additive_bias

    bias = HostArray((4, 71), "fp32")
    assert (
        _validate_additive_bias(_bias_problem(), bias, 0, 0, sq_stride, bias.device)
        == sq_stride
    )


def test_additive_bias_off_needs_no_sq_stride():
    from kernels.common.attention_unified import _validate_additive_bias

    assert _validate_additive_bias(_bias_problem(False), None, 0, 0, None, None) == 0


def test_additive_bias_device_mismatch_rejected():
    from kernels.common.attention_unified import _validate_additive_bias

    bias = HostArray((4, 64), "fp32", device=None)  # host memory
    with pytest.raises(ValueError, match="same device as q"):
        _validate_additive_bias(_bias_problem(), bias, 0, 0, 64, 0)


# i32 boundary shape: H=16, Sq=Sk=8192 -> a full [B,H,Sq,Sk] bias is 2**30
# elements per sequence, so B=2 tops out at index 2**31 - 1 and B=3 wraps i32.
_LONG = 8192
_LONG_HEAD = _LONG * _LONG
_LONG_BATCH = 16 * _LONG_HEAD


def _long_bias_problem(num_seqs):
    return UnifiedAttentionProblem(
        total_q=num_seqs * _LONG,
        num_seqs=num_seqs,
        num_query_heads=16,
        num_kv_heads=16,
        head_size=_HEAD_SIZE,
        block_size=_BLOCK_SIZE,
        max_seqlen_q=_LONG,
        max_seqlen_k=_LONG,
        dtype="bf16",
        use_additive_bias=True,
    )


def _validate_long(num_seqs, batch_stride, numel=1):
    from kernels.common.attention_unified import _validate_additive_bias

    # A host-only stand-in describes its size without allocating it.
    return _validate_additive_bias(
        _long_bias_problem(num_seqs),
        HostArray((numel,), "fp32"),
        batch_stride,
        _LONG_HEAD,
        _LONG,
        0,
    )


def test_additive_bias_i32_index_overflow_rejected():
    with pytest.raises(NotImplementedError, match="i32 bias addressing"):
        _validate_long(3, _LONG_BATCH)


@pytest.mark.parametrize(
    "num_seqs, batch_stride, numel",
    [(2, _LONG_BATCH, 2 * _LONG_BATCH), (3, 0, _LONG_BATCH)],
    ids=["max_index_fits", "batch_broadcast"],
)
def test_additive_bias_i32_index_limit_accepted(num_seqs, batch_stride, numel):
    assert _validate_long(num_seqs, batch_stride, numel) == _LONG


@pytest.mark.parametrize(
    "name, strides",
    [
        ("batch", (-1, 0, 64)),
        ("batch", (2**31, 0, 64)),
        ("head", (0, -1, 64)),
        ("head", (0, 2**31, 64)),
        ("sq", (0, 0, -1)),
        ("sq", (0, 0, -64)),
        ("sq", (0, 0, 2**31)),
    ],
    ids=[
        "batch_negative",
        "batch_over_i32",
        "head_negative",
        "head_over_i32",
        "sq_negative",
        "sq_negative_row_pitch",
        "sq_over_i32",
    ],
)
def test_additive_bias_stride_range_rejected(name, strides):
    from kernels.common.attention_unified import _validate_additive_bias

    bias = HostArray((4, 64), "fp32")
    with pytest.raises(ValueError, match=f"additive_bias_{name}_stride"):
        _validate_additive_bias(_bias_problem(), bias, *strides, bias.device)


# _bias_problem reads index 3*sq_stride + 63 at most, so sq_stride=64 needs 256
# backed elements from the array's start: counted from a view's own start in
# test_additive_bias_offset_view_storage_bounds below. (How a torch view's
# storage offset counts against its storage is torch_array_info's, tested with
# the runtime.)
@pytest.mark.parametrize(
    "backed, ok", [(256, True), (255, False)], ids=["exact", "short"]
)
def test_additive_bias_storage_bounds(backed, ok):
    from kernels.common.attention_unified import _validate_additive_bias

    bias = HostArray((backed,), "fp32")
    args = (_bias_problem(), bias, 0, 0, 64, bias.device)
    if ok:
        assert _validate_additive_bias(*args) == 64
    else:
        with pytest.raises(ValueError, match="only backs"):
            _validate_additive_bias(*args)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "offset, ok", [(64, True), (65, False)], ids=["offset_exact", "offset_short"]
)
def test_additive_bias_offset_view_storage_bounds(offset, ok):
    """A bias that is a view starting ``offset`` elements into a 320-element
    device buffer backs only the elements from its own start: 256 from element
    64, which is just enough, and 255 from element 65, which is refused."""
    from kernels.common.attention_unified import _validate_additive_bias

    current_device_arch()
    buffer = DeviceArray(np.zeros(320, np.float32))
    bias = buffer.view((320 - offset,), offset=offset)
    args = (_bias_problem(), bias, 0, 0, 64, bias.device)
    if ok:
        assert _validate_additive_bias(*args) == 64
    else:
        message = (
            "additive_bias strides reach element 255 but the array only backs "
            "255 elements from its start"
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            _validate_additive_bias(*args)


def test_additive_bias_attn_values_rejects_null_ptr():
    """Direct ``_attn_values`` callers (benchmarks, parity builders) bypass the
    entry-point check; the packer must still refuse a null bias pointer."""
    from kernels.common.attention_unified import _attn_values

    with pytest.raises(ValueError, match="requires an additive_bias tensor"):
        _attn_values(
            problem=_bias_problem(),
            q=None,
            k=None,
            v=None,
            out=None,
            cu_seqlens_q=None,
            seqused_k=None,
            softmax_scale=1.0,
            block_table=None,
            softcap=0.0,
            sinks=None,
            bt_stride=0,
            include_bt_stride=True,
            additive_bias=None,
            include_additive_bias_strides=True,
            kv_addr_limit=None,
        )
