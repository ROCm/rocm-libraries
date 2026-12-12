# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU numeric lane for additive attention bias on gfx950.

Drives ``run_unified_attention_torch`` on ``rocke.runtime`` device arrays with an
fp32 additive bias on both the 2D tiled (``backend="tiled"``) and 3D split-KV
(``backend="3d"``) paths and checks max_abs against the FP64 numpy paged reference
of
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

Bias addressing (element strides; Sk stride is always 1):
``bias[seq_idx*batch_stride + q_head*head_stride + q_local*sq_stride + k_abs]``.
A stride of 0 broadcasts that dimension. ``q_head`` is the *query* head, so
the GQA cases check that a per-query-head bias is not collapsed onto KV heads.

The numeric tests are marked ``gpu`` and skip off a gfx950 device. The
argument-validation tests at the bottom run on host-only array stand-ins, so they
need neither a GPU nor torch, except the offset-view storage bound, which needs a
real device view: it is marked ``gpu`` and runs on any GPU. Run standalone:

    HIP_VISIBLE_DEVICES=0 python -m pytest tests/test_attention_additive_bias_gfx950_numeric.py
"""

from __future__ import annotations

import itertools
import re

import numpy as np
import pytest
from kernels import UnifiedAttentionProblem, run_unified_attention_torch
from rocke.runtime.device_array import DeviceArray
from rocke.tests.compiler_tools import require_hip_compiler
from rocke.tests.gpu import current_device_arch, current_device_arch_in
from rocke.tests.host_arrays import HostArray

from ._attention_paged_reference import paged_attention_reference
from ._attention_tiled_launch import launch_unified
from ._attention_unified_support import random_half


@pytest.fixture
def gfx950():
    current_device_arch_in(("gfx950",), "the gfx950 additive-bias lane")


_TOL = {"fp16": 2e-2, "bf16": 4e-2}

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
    """Return (storage, batch_stride, head_stride, sq_stride, full_view).

    ``full_view`` is the logical ``[num_seqs, hq, max_q, max_k]`` bias the
    reference adds; ``storage`` is the compact array the kernel reads.
    """
    bcast_b, bcast_h, bcast_sq, pad = _BIAS_MODES[mode]
    rows = 1 if bcast_sq else max_q
    row_pitch = max_k + pad
    shape = (1 if bcast_b else num_seqs, 1 if bcast_h else hq, rows, row_pitch)
    storage = rng.standard_normal(shape, dtype=np.float32)
    sq_stride = 0 if bcast_sq else row_pitch
    head_stride = 0 if bcast_h else rows * row_pitch
    batch_stride = 0 if bcast_b else (1 if bcast_h else hq) * rows * row_pitch
    full_view = np.broadcast_to(storage[..., :max_k], (num_seqs, hq, max_q, max_k))
    return storage, batch_stride, head_stride, sq_stride, full_view


def _reference(q, k, v, block_table, seq_lens, scale, bias_full, **features):
    """FP64 paged attention (bottom-right causal) in the kernels' order:
    ``softcap(QK*scale) + bias``, then the causal and sliding-window masks."""
    outs = []
    starts = itertools.accumulate([0, *(q_len for q_len, _ in seq_lens)])
    for i, ((q_len, kv_len), start) in enumerate(zip(seq_lens, starts)):
        outs.append(
            paged_attention_reference(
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
        )
    return np.concatenate(outs)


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


def _2d_route(problem):
    from kernels.common.attention_unified import (
        _select_2d_compile_backend,
        _tiled_spec_from_problem,
    )

    spec = _tiled_spec_from_problem(problem, "gfx950")
    assert spec.use_additive_bias
    if spec.use_mfma_32x32 and spec.use_transposed_qk_32x32:
        assert spec.block_m_per_warp == 32
        path = "transposed32"
    elif spec.use_mfma_32x32:
        path = "32x32"
    else:
        path = "16x16"
    return path, _select_2d_compile_backend(problem, "gfx950"), spec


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
    storage, b_stride, h_stride, sq_stride, bias_full = _make_bias(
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
        *route, spec = _2d_route(problem)
        route = tuple(route)
        for knob, want in (spec_knobs or {}).items():
            assert getattr(spec, knob) == want, f"{case}/{dtype}/{heads}: {knob}"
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
        additive_bias=DeviceArray(storage),
        additive_bias_batch_stride=b_stride,
        additive_bias_head_stride=h_stride,
        additive_bias_sq_stride=sq_stride,
    )

    ref_args = (q, k, v, block_table, seq_lens, scale)
    feats = {"softcap": softcap, "sliding_window": sliding_window}
    ref = _reference(*ref_args, bias_full, **feats)
    ref_nobias = _reference(*ref_args, None, **feats)
    tol = _TOL[dtype]
    max_abs = float(np.abs(ref - out).max())
    assert (
        max_abs < tol
    ), f"{case}/{dtype}/{bias_mode}/{heads}: max_abs={max_abs:.3e} >= {tol}"
    # Guard against a silently ignored bias: the bias must move the output.
    shift = float(np.abs(ref - ref_nobias).max())
    assert shift > 10 * tol, f"bias too weak to be observable (shift={shift:.3e})"
    if softcap > 0:
        # Guard the order: a kernel that put the bias inside the softcap would be
        # off by about ``gap``, so the gap must clear the tolerance with margin
        # for this case to catch the other order.
        wrong = _bias_inside_softcap_reference(*ref_args, bias_full, **feats)
        gap = float(np.abs(ref - wrong).max())
        assert gap > 3 * tol, f"softcap too weak to pin the order (gap={gap:.3e})"


@pytest.mark.gpu
@pytest.mark.parametrize("heads", sorted(_HEADS))
@pytest.mark.parametrize("bias_mode", list(_BIAS_MODES))
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("case", list(_CASES))
def test_additive_bias_matches_reference(gfx950, case, dtype, bias_mode, heads):
    backend, seq_lens = _CASES[case]
    _check_case(case, backend, seq_lens, {}, dtype, bias_mode, heads)


@pytest.mark.gpu
@pytest.mark.parametrize("heads", sorted(_HEADS))
@pytest.mark.parametrize("bias_mode", _EXTRA_BIAS_MODES)
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("case", list(_EXTRA_CASES))
def test_additive_bias_with_features_matches_reference(
    gfx950, case, dtype, bias_mode, heads
):
    backend, seq_lens, features = _EXTRA_CASES[case]
    _check_case(case, backend, seq_lens, features, dtype, bias_mode, heads)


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


@pytest.mark.parametrize("batch_stride", [-1, 2**31], ids=["negative", "over_i32"])
def test_additive_bias_stride_range_rejected(batch_stride):
    from kernels.common.attention_unified import _validate_additive_bias

    bias = HostArray((4, 64), "fp32")
    with pytest.raises(ValueError, match="additive_bias_batch_stride"):
        _validate_additive_bias(_bias_problem(), bias, batch_stride, 0, 64, bias.device)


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
