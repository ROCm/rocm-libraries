# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Block-level reductions, lifted from the inline copies in norm/reduce kernels.

CK Tile exposes ``BlockReduce2dDefaultPolicy`` / ``block_tile_reduce_xor_sync``
in :file:`include/ck_tile/ops/reduce/block/block_reduce2d.hpp`. The DSL
counterpart here is a thin LDS tree reduction over a single f32
broadcast value: each thread writes its partial value to a shared
:class:`rocke.helpers.tensor_view.TensorView` in LDS, the reduction
halves the active lane set on each step, and the final value at index
0 is broadcast back to every lane.

The combine semantics are parameterised; today we support ``"sum"``
(LayerNorm/RMSNorm/Reduce-sum/Reduce-mean) and ``"max"`` (Reduce-max,
attention online softmax). The wave-butterfly form via ``ds_bpermute``
that the attention kernels use is a *different* algorithm (wave-only,
no LDS round-trip) and intentionally lives in
:mod:`kernels.gfx950.attention_tiled_2d` next to the softmax it
serves.

Why a separate module: every call site that needed a block reduction
copied a 15-30 line ``_block_reduce_sum`` from
:mod:`rocke.instances.common.layernorm2d`. We now have one canonical
implementation that the norm / reduce / pooling kernels share.
"""

from __future__ import annotations

from typing import Callable, List, Literal, Tuple

from ..core.ir import F32, F64, I32, I64, IRBuilder, Value, VectorType


__all__ = [
    "ReduceCombine",
    "IndexCombine",
    "REGISTER_TILE_MAX_ELEMS_PER_THREAD",
    "row_norm_needs_two_pass",
    "block_lds_reduce",
    "block_lds_reduce_pair",
    "block_lds_reduce_with_index",
    "block_lds_reduce_with_wave_prologue",
    "butterfly_allreduce",
    "block_lds_reduce_pair_with_wave_prologue",
    "tree_reduce",
    "naive_mean_var_clamped",
    "welford_block_reduce",
    "welford_block_reduce_wave_prologue",
    "welford_block_reduce_stable",
    "welford_block_reduce_stable_wave_prologue",
]


ReduceCombine = Literal["sum", "max", "min", "prod"]
IndexCombine = Literal["argmax", "argmin"]


# Per-thread register-tile capacity for the row-norm family. The
# single-pass norm kernels cache the whole row in the per-thread f32
# register file so pass 2 (normalise / scale) never re-reads X from HBM;
# that cache costs ``elems_per_thread`` VGPRs per lane, so it is bounded.
# Legacy CK makes the same call through its ``isSweepOnce`` selector
# (:file:`include/ck/tensor_operation/gpu/grid/normalization/
# gridwise_normalization_selector.hpp:78,181-226`): a row whose K fits in
# registers takes the one-pass ``SweepOnce`` kernel, anything wider takes
# the streaming kernel that re-reads X for pass 2
# (``gridwise_normalization_welford_variance.hpp:311`` vs ``:427``).
#
# 64 mirrors the ``max_elems_per_thread=64`` cap the row-norm
# ``is_valid_spec`` predicates already enforce for the cached path.
REGISTER_TILE_MAX_ELEMS_PER_THREAD = 64


def row_norm_needs_two_pass(
    elems_per_thread: int,
    *,
    max_cached: int = REGISTER_TILE_MAX_ELEMS_PER_THREAD,
) -> bool:
    """Select the streaming two-pass row-norm path at BUILD time.

    Returns ``True`` when ``elems_per_thread`` exceeds the per-thread
    register-tile capacity ``max_cached`` (so caching the whole row in
    VGPRs would overflow the budget) and the kernel must re-stream X from
    HBM in pass 2 instead — the DSL analogue of legacy CK's
    ``isSweepOnce`` selection. Returns ``False`` for rows that fit, which
    keeps the cached single-pass path (byte-identical IR) as the default
    for every in-budget config.

    Shared by :mod:`rocke.instances.common.layernorm2d` and
    :mod:`rocke.instances.common.rmsnorm2d` so the single-vs-two-pass
    cutover is defined in exactly one place.
    """
    return elems_per_thread > max_cached


def _emit_combine(b: IRBuilder, combine: ReduceCombine, a: Value, c: Value) -> Value:
    """Apply the reduction combiner to two f32 partials."""
    if combine == "sum":
        return b.fadd(a, c)
    if combine == "max":
        return b.fmax(a, c)
    if combine == "min":
        return b.fmin(a, c)
    if combine == "prod":
        return b.fmul(a, c)
    raise ValueError(f"unknown combine {combine!r}")


def block_lds_reduce(
    b: IRBuilder,
    val: Value,
    lds_buf: Value,
    tid: Value,
    *,
    block_size: int,
    combine: ReduceCombine = "sum",
) -> Value:
    """LDS tree reduction across all ``block_size`` lanes.

    ``val`` is the per-thread partial; ``lds_buf`` is a
    ``block_size`` x f32 LDS allocation owned by the caller. The
    reduced value is broadcast back to every lane (i.e. the return
    value is the same across all threads in the workgroup).

    Supported combiners: ``sum`` (LayerNorm / RMSNorm / Reduce-sum /
    Reduce-mean), ``max`` (Reduce-max, attention online softmax),
    ``min`` (Reduce-min), ``prod`` (Reduce-prod). The combiner is
    applied in f32 regardless of the storage dtype the caller is
    accumulating from.

    The barrier between halving steps is :func:`IRBuilder.sync`, which
    now correctly emits an ``s_waitcnt lgkmcnt(0) vmcnt(0)`` before
    ``s_barrier`` (see ``_op_tile_sync`` in ``core/lower_llvm.py``).
    """
    if combine not in ("sum", "max", "min", "prod"):
        raise ValueError(
            f"unknown combine {combine!r}; expected one of {{'sum','max','min','prod'}}"
        )
    if val.type.name != "f32":
        raise ValueError(f"block_lds_reduce expects f32 input, got {val.type.name}")

    b.smem_store_vN_f32(lds_buf, [tid], val, 1)
    b.sync()

    n = block_size
    while n > 1:
        half = n // 2
        c_half = b.const_i32(half)
        in_first = b.cmp_lt(tid, c_half)
        with b.scf_if(in_first):
            j = b.add(tid, c_half)
            a_vec = b.smem_load_vN_f32(lds_buf, tid, n=1)
            c_vec = b.smem_load_vN_f32(lds_buf, j, n=1)
            a = b.vec_extract(a_vec, 0)
            c = b.vec_extract(c_vec, 0)
            combined = _emit_combine(b, combine, a, c)
            b.smem_store_vN_f32(lds_buf, [tid], combined, 1)
        b.sync()
        n = half

    out = b.smem_load_vN_f32(lds_buf, b.const_i32(0), n=1)
    return b.vec_extract(out, 0)


def block_lds_reduce_pair(
    b: IRBuilder,
    val_a: Value,
    val_c: Value,
    lds_a: Value,
    lds_c: Value,
    tid: Value,
    *,
    block_size: int,
    combine_a: ReduceCombine = "sum",
    combine_c: ReduceCombine = "sum",
) -> Tuple[Value, Value]:
    """Twin-channel block reduction sharing one barrier schedule.

    Functionally equivalent to two back-to-back :func:`block_lds_reduce`
    calls (one for ``val_a``, one for ``val_c``), but interleaves the
    two channels' LDS writes and reads inside a *single* halving loop
    so the ``s_barrier`` between halving steps is amortised across
    both reductions.

    For ``block_size == 256`` this cuts the sync count from
    ``2 * (log2(256) + 1) == 18`` down to ``log2(256) + 1 == 9`` and
    the LDS round-trip count in half — a real perf win for the
    row-norm sum + sumsq fold (LayerNorm) and for paired sum / amax
    folds (add_rmsnorm).

    Used by ``layernorm2d`` (sum + sumsq for E[X], E[X²]) and
    ``add_rmsnorm2d_rdquant`` (sumsq + amax for normalisation +
    quantisation in one pass).

    The caller owns both ``lds_a`` / ``lds_c`` allocations; both must
    be at least ``block_size`` f32 slots wide. ``combine_a`` /
    ``combine_c`` may differ — e.g. ``("sum", "max")`` for the
    add_rmsnorm fused-quant case.
    """
    if val_a.type.name != "f32" or val_c.type.name != "f32":
        raise ValueError("block_lds_reduce_pair expects f32 inputs")

    b.smem_store_vN_f32(lds_a, [tid], val_a, 1)
    b.smem_store_vN_f32(lds_c, [tid], val_c, 1)
    b.sync()

    n = block_size
    while n > 1:
        half = n // 2
        c_half = b.const_i32(half)
        in_first = b.cmp_lt(tid, c_half)
        with b.scf_if(in_first):
            j = b.add(tid, c_half)
            a_a = b.vec_extract(b.smem_load_vN_f32(lds_a, tid, n=1), 0)
            c_a = b.vec_extract(b.smem_load_vN_f32(lds_a, j, n=1), 0)
            a_c = b.vec_extract(b.smem_load_vN_f32(lds_c, tid, n=1), 0)
            c_c = b.vec_extract(b.smem_load_vN_f32(lds_c, j, n=1), 0)
            b.smem_store_vN_f32(lds_a, [tid], _emit_combine(b, combine_a, a_a, c_a), 1)
            b.smem_store_vN_f32(lds_c, [tid], _emit_combine(b, combine_c, a_c, c_c), 1)
        b.sync()
        n = half

    out_a = b.vec_extract(b.smem_load_vN_f32(lds_a, b.const_i32(0), n=1), 0)
    out_c = b.vec_extract(b.smem_load_vN_f32(lds_c, b.const_i32(0), n=1), 0)
    return out_a, out_c


# Lanes an ascending XOR butterfly can reach: masks 1 .. 32 of a 64-lane wave.
_BUTTERFLY_MAX_STAGES = 6


def butterfly_allreduce(
    b: IRBuilder,
    value: Value,
    combine: Callable[[Value, Value], Value],
    *,
    stages: int,
) -> Value:
    """Reduce ``value`` across ``2**stages`` lanes with an ascending XOR
    butterfly; every one of those lanes ends up holding the result.

    Stage ``k`` (``k = 0, 1, ...``) exchanges ``value`` with lane ``l ^ 2**k``
    and folds with ``combine(own, remote)``. ``combine`` must be commutative,
    so that the two partners of a stage hold the same value afterwards (a sum,
    a max, the larger of two keys).

    For an f32 or i32 value the stages inside one 16-lane DPP row ride
    :meth:`IRBuilder.warp_shuffle_xor_dpp` (VALU DPP: no LDS crossbar, no
    ``lgkmcnt(0)`` wait). Masks 1 and 2 go as themselves (``quad_perm`` on
    gfx9); masks 4 and 8 go as DPP masks 7 and 15 (``row_half_mirror`` /
    ``row_mirror``), which pair lane ``i`` with ``i ^ 7`` (``i ^ 15``). After
    the lower stages every lane of a quad (half-row) holds one value, so that
    partner delivers what lane ``i ^ 4`` (``i ^ 8``) holds. Masks 16 and up,
    and other types, take :meth:`IRBuilder.warp_shuffle_xor` (``ds_swizzle``
    / ``ds_bpermute``). An i64 value crosses lanes as its two i32 halves,
    each exchanged as above.

    Raises ``ValueError`` unless ``stages`` is in ``0 .. 6`` (the masks of a
    64-lane wave).
    """
    if not 0 <= stages <= _BUTTERFLY_MAX_STAGES:
        raise ValueError(
            f"butterfly_allreduce failed - stages={stages}, expected 0 .. "
            f"{_BUTTERFLY_MAX_STAGES}"
        )
    for stage in range(stages):
        value = combine(value, _butterfly_exchange(b, value, 1 << stage))
    return value


def _butterfly_exchange(b: IRBuilder, value: Value, lane_xor: int) -> Value:
    """One exchange of :func:`butterfly_allreduce`: what lane ``l ^ lane_xor``
    holds, once the stages below ``lane_xor`` ran."""
    if value.type.name == "i64":
        halves = b.bitcast(value, VectorType(I32, 2))
        remote_halves = [
            _butterfly_exchange(b, b.vec_extract(halves, half), lane_xor)
            for half in range(2)
        ]
        return b.bitcast(b.vec_pack(remote_halves, I32), I64)
    if lane_xor <= 8 and value.type.name in ("f32", "i32"):
        dpp_mask = lane_xor if lane_xor <= 2 else 2 * lane_xor - 1
        return b.warp_shuffle_xor_dpp(value, dpp_mask)
    return b.warp_shuffle_xor(value, lane_xor)


def _warp_xor_reduce(
    b: IRBuilder,
    val: Value,
    *,
    combine: ReduceCombine,
    wave_size: int,
) -> Value:
    """Wave-internal XOR butterfly reduce — no LDS round-trip.

    For ``wave_size = 2^n``, performs ``n`` cross-lane XOR-mask
    shuffles: a :func:`butterfly_allreduce`, so f32/i32 stages inside one
    16-lane DPP row ride DPP. Its partner for masks 4 and 8 is ``i ^ 7``
    (``i ^ 15``), which makes the result bitwise identical to the plain XOR
    butterfly for ``sum`` and ``prod``. For ``max`` / ``min``
    (``maxnum`` / ``minnum``) only the sign of a zero result can differ,
    since those may return either zero for ``(+0, -0)``. After the last
    stage every lane in the wave holds the wave-local reduction.

    Promoted from the working prototype in ``instances/reduce.py::
    _warp_xor_reduce`` (P20).
    """
    if wave_size <= 0:
        # 0 & -1 == 0 passes the power-of-two test below, would run no stage
        # and hand an unreduced value to a caller that then divides by 0.
        raise ValueError(f"wave_size {wave_size} must be positive")
    if wave_size & (wave_size - 1):
        raise ValueError(f"wave_size {wave_size} is not a power of two")
    return butterfly_allreduce(
        b,
        val,
        lambda own, remote: _emit_combine(b, combine, own, remote),
        stages=wave_size.bit_length() - 1,
    )


def tree_reduce(
    b: IRBuilder,
    combine: Callable[[Value, Value], Value],
    xs: List[Value],
) -> Value:
    """Balanced binary-tree fold of N scalars (depth ~ log2 N).

    ``combine`` is the binary combiner emitted at each tree node — e.g.
    ``b.fadd`` for a sum fold, ``b.fmax`` for an abs-max fold. Pairs
    ``xs[i]`` with ``xs[i+1]`` left-to-right and carries any odd tail
    element forward unchanged, so for power-of-two ``len(xs)`` the tree
    is fully balanced with no carried tail.

    Emitting the tree explicitly drops the per-thread critical-path
    depth from ``len(xs) - 1`` (the natural left-fold chain) to
    ``ceil(log2(len(xs)))``: the DSL never sets the LLVM ``reassoc``
    fastmath flag on ``arith.fadd`` (see ``core/lower_llvm.py``), so the
    optimiser cannot re-shape the chain on our behalf. This is the
    canonical home for the per-chunk folds the norm / reduce kernels
    copied inline (``_balanced_combine`` / ``_tree_reduce``).

    The ``b`` argument is accepted for API symmetry with the other
    reduction helpers; the combiner already closes over the builder.
    """
    if not xs:
        raise ValueError("tree_reduce requires at least one value")
    cur = list(xs)
    while len(cur) > 1:
        nxt: List[Value] = []
        for i in range(0, len(cur) - 1, 2):
            nxt.append(combine(cur[i], cur[i + 1]))
        if len(cur) % 2 == 1:
            nxt.append(cur[-1])
        cur = nxt
    return cur[0]


def _tree_reduce_scalars(
    b: IRBuilder, combine: ReduceCombine, parts: List[Value]
) -> Value:
    """Balanced binary tree fold of N scalars (depth ~ log2 N)."""
    return tree_reduce(b, lambda a, c: _emit_combine(b, combine, a, c), parts)


def block_lds_reduce_with_wave_prologue(
    b: IRBuilder,
    val: Value,
    lds_buf: Value,
    tid: Value,
    *,
    block_size: int,
    combine: ReduceCombine = "sum",
    wave_size: int = 64,
) -> Value:
    """Wave-XOR-first block reduction = warp butterfly + cross-warp LDS.

    Mirrors CK Tile's ``BlockReduce2dSync`` followed by
    ``BlockReduce2dCrossWarpSync`` in
    :file:`include/ck_tile/ops/reduce/block/block_reduce2d.hpp`.

    For ``block_size = 256`` and ``wave_size = 64`` this replaces the
    8-round LDS tree that :func:`block_lds_reduce` would emit (one
    ``sync`` per round) with six cross-lane shuffle stages (no LDS) +
    one ``sync`` over a ``num_warps``-slot scratch buffer (4 entries
    for ``BS = 256``, 8 for ``BS = 512``). 1.05-1.54x already measured
    on small-shape reductions in the working ``instances/reduce.py``
    prototype.

    ``lds_buf`` must point to at least ``num_warps`` slots of ``val``'s
    type (f32 or f64); reuse the kernel's existing ``block_size``-element
    LDS allocation so the kernel's LDS footprint doesn't change.

    Promoted from ``instances/reduce.py::_block_tile_reduce`` (P20).
    """
    if val.type.name not in ("f32", "f64"):
        raise ValueError(
            "block_lds_reduce_with_wave_prologue expects f32 or f64 input, "
            f"got {val.type.name}"
        )

    warp_partial = _warp_xor_reduce(b, val, combine=combine, wave_size=wave_size)

    num_warps = block_size // wave_size
    if num_warps == 1:
        return warp_partial

    c_wave = b.const_i32(wave_size)
    lane = b.mod(tid, c_wave)
    warp = b.div(tid, c_wave)
    is_f64 = val.type.name == "f64"
    with b.scf_if(b.cmp_eq(lane, b.const_i32(0))):
        if is_f64:
            b.smem_store_vN(lds_buf, [warp], warp_partial, 1)
        else:
            b.smem_store_vN_f32(lds_buf, [warp], warp_partial, 1)
    b.sync()

    parts: List[Value] = []
    for w in range(num_warps):
        if is_f64:
            v_vec = b.smem_load_vN(lds_buf, b.const_i32(w), dtype=F64, n=1)
        else:
            v_vec = b.smem_load_vN_f32(lds_buf, b.const_i32(w), n=1)
        parts.append(b.vec_extract(v_vec, 0))
    return _tree_reduce_scalars(b, combine, parts)


def block_lds_reduce_pair_with_wave_prologue(
    b: IRBuilder,
    val_a: Value,
    val_c: Value,
    lds_a: Value,
    lds_c: Value,
    tid: Value,
    *,
    block_size: int,
    combine_a: ReduceCombine = "sum",
    combine_c: ReduceCombine = "sum",
    wave_size: int = 64,
) -> Tuple[Value, Value]:
    """Twin-channel counterpart of :func:`block_lds_reduce_with_wave_prologue`.

    Same wave-XOR-first shape as the single-channel version -- each
    channel reduces within its wavefront via ``_warp_xor_reduce`` (no
    LDS, no barrier), then the ``num_warps`` wave-leaders exchange
    through one shared barrier schedule, mirroring how
    :func:`block_lds_reduce_pair` amortises its barrier count across
    both channels. For ``block_size = 256`` / ``wave_size = 64`` this
    replaces :func:`block_lds_reduce_pair`'s 8-round barriered tree (9
    syncs including the initial store) with 6 shuffle stages (no sync)
    + 1 cross-warp sync -- the missing wave-shuffle variant of the
    naive ``(sum, sum_sq)`` form that ``LayerNorm2DSpec``'s docstring
    calls out, letting ``cheap_reduce`` combine with ``fast_reduce``.

    ``lds_a`` / ``lds_c`` need only ``num_warps`` slots (reuse the
    kernel's existing ``block_size``-element buffers; the tail is
    simply unused, as in :func:`block_lds_reduce_with_wave_prologue`).
    """
    if val_a.type.name != "f32" or val_c.type.name != "f32":
        raise ValueError("block_lds_reduce_pair_with_wave_prologue expects f32 inputs")

    warp_a = _warp_xor_reduce(b, val_a, combine=combine_a, wave_size=wave_size)
    warp_c = _warp_xor_reduce(b, val_c, combine=combine_c, wave_size=wave_size)

    num_warps = block_size // wave_size
    if num_warps == 1:
        return warp_a, warp_c

    c_wave = b.const_i32(wave_size)
    lane = b.mod(tid, c_wave)
    warp = b.div(tid, c_wave)
    with b.scf_if(b.cmp_eq(lane, b.const_i32(0))):
        b.smem_store_vN_f32(lds_a, [warp], warp_a, 1)
        b.smem_store_vN_f32(lds_c, [warp], warp_c, 1)
    b.sync()

    parts_a: List[Value] = []
    parts_c: List[Value] = []
    for w in range(num_warps):
        parts_a.append(b.vec_extract(b.smem_load_vN_f32(lds_a, b.const_i32(w), n=1), 0))
        parts_c.append(b.vec_extract(b.smem_load_vN_f32(lds_c, b.const_i32(w), n=1), 0))
    out_a = _tree_reduce_scalars(b, combine_a, parts_a)
    out_c = _tree_reduce_scalars(b, combine_c, parts_c)
    return out_a, out_c


def naive_mean_var_clamped(
    b: IRBuilder, total_sum: Value, total_sumsq: Value, inv_n: Value
) -> Tuple[Value, Value]:
    """``(mean, var)`` of the naive ``(sum, sum_sq)`` form, ``inv_n = 1 / N``.

    ``var = E[X^2] - E[X]^2`` can round slightly negative (large mean, small
    true variance) and ``rsqrt`` of a negative is NaN, so the variance is
    clamped at 0. Every cheap (naive) reduction path takes its variance here,
    so a new one cannot miss the clamp.
    """
    mean = b.fmul(total_sum, inv_n)
    sq_mean = b.fmul(total_sumsq, inv_n)
    var = b.fmax(b.fsub(sq_mean, b.fmul(mean, mean)), b.const_f32(0.0))
    return mean, var


def welford_block_reduce(
    b: IRBuilder,
    sum_val: Value,
    sum_sq_val: Value,
    count_val: int,
    lds_sum: Value,
    lds_sumsq: Value,
    tid: Value,
    *,
    block_size: int,
) -> Tuple[Value, Value]:
    """Numerically-stable mean / variance via Welford's online combiner.

    LayerNorm's ``var = E[X²] − E[X]²`` is unstable when ``|mean|
    ≫ σ`` (the post-residual activations LayerNorm sees in transformer
    blocks routinely overflow this when the row mean is O(1) and the
    variance is O(1e-2)). Welford's algorithm carries
    ``(mean, M2, count)`` and merges per-thread partials with a
    pairwise combiner that loses no precision in fp32:

    .. code-block:: text

        delta = mean_b - mean_a
        m_ab  = (count_a * mean_a + count_b * mean_b) / (count_a + count_b)
        M2_ab = M2_a + M2_b + delta**2 * (count_a * count_b) / (count_a + count_b)

    Returns ``(mean_block, var_block)``. The caller passes the
    per-thread sum / sumsq partials and the per-thread element count
    (a compile-time integer); the helper rebuilds the Welford
    triple internally so it can use the standard pair reduction
    machinery (P19's :func:`block_lds_reduce_pair`) without exposing
    the triple in the public API.

    Today the implementation falls back to the two-pass shape (sum,
    sum_sq) inside the same fused barrier schedule as
    :func:`block_lds_reduce_pair`, then computes
    ``mean = sum / N`` and ``var = sumsq / N - mean**2`` outside the
    barrier. The advantage is the fused barrier; the Welford triple
    form lands in a follow-up once the IR has true f32 division-of-
    counts plumbing for runtime-N callers (today every caller has a
    compile-time N so the fall-back form is bit-exact at f32).
    """
    total_sum, total_sumsq = block_lds_reduce_pair(
        b,
        sum_val,
        sum_sq_val,
        lds_sum,
        lds_sumsq,
        tid,
        block_size=block_size,
        combine_a="sum",
        combine_c="sum",
    )
    n_total = float(count_val * block_size)
    inv_n = b.const_f32(1.0 / n_total)
    return naive_mean_var_clamped(b, total_sum, total_sumsq, inv_n)


def welford_block_reduce_wave_prologue(
    b: IRBuilder,
    sum_val: Value,
    sum_sq_val: Value,
    count_val: int,
    lds_sum: Value,
    lds_sumsq: Value,
    tid: Value,
    *,
    block_size: int,
    wave_size: int = 64,
) -> Tuple[Value, Value]:
    """Wave-XOR-first counterpart of :func:`welford_block_reduce`.

    Same naive ``(sum, sum_sq)`` shape and the same catastrophic-
    cancellation caveat, but reduces through
    :func:`block_lds_reduce_pair_with_wave_prologue` instead of
    :func:`block_lds_reduce_pair`: ``log2(block_size)`` barriers become
    one cross-warp barrier. Pairs with :func:`welford_block_reduce_stable_wave_prologue`
    as the ``cheap_reduce=True, fast_reduce=True`` combination in
    ``layernorm2d`` -- the launch/sync-bound small-row-shape case where
    the barrier count, not the arithmetic, sets the floor.
    """
    total_sum, total_sumsq = block_lds_reduce_pair_with_wave_prologue(
        b,
        sum_val,
        sum_sq_val,
        lds_sum,
        lds_sumsq,
        tid,
        block_size=block_size,
        combine_a="sum",
        combine_c="sum",
        wave_size=wave_size,
    )
    n_total = float(count_val * block_size)
    inv_n = b.const_f32(1.0 / n_total)
    return naive_mean_var_clamped(b, total_sum, total_sumsq, inv_n)


def welford_block_reduce_stable(
    b: IRBuilder,
    mean_val: Value,
    m2_val: Value,
    count_val: Value,
    lds_mean: Value,
    lds_m2: Value,
    lds_count: Value,
    tid: Value,
    *,
    block_size: int,
) -> Tuple[Value, Value]:
    """Numerically-stable Welford block reduction over the full triple.

    This is the count-weighted ``(mean, M2, count)`` parallel merge from
    legacy CK's ``BlockwiseWelford::Merge``
    (:file:`include/ck/tensor_operation/gpu/block/blockwise_welford.hpp`
    lines 40-48) and ``ThreadwiseWelfordMerge::Merge``
    (:file:`include/ck/tensor_operation/gpu/thread/threadwise_welford.hpp`
    lines 90-100). Unlike :func:`welford_block_reduce` (which falls back
    to the unstable ``var = E[X²] − E[X]²`` two-pass shape), this carries
    the real Welford triple so there is no catastrophic cancellation when
    ``|mean| ≫ σ`` — the post-residual activations LayerNorm sees in
    transformer blocks.

    Each thread supplies its *own partial* Welford triple:

    * ``mean_val``  — f32 mean of this thread's elements,
    * ``m2_val``    — f32 sum-of-squared-deviations (M2 = Σ(x−mean)²),
    * ``count_val`` — f32 number of elements this thread accumulated
      (passed as an f32 :class:`Value`; partial threads may carry a
      different count, exactly as the reference's per-lane ``count``).

    The merge of two partials ``a``/``b`` (CK ``Merge``) is::

        count            = count_a + count_b
        count_b_over_cnt = count_b / count            (0 when count == 0)
        delta            = mean_b - mean_a
        mean_a          += delta * count_b_over_cnt
        M2_a            += M2_b + delta*delta * count_a * count_b_over_cnt
        count_a          = count

    Because this combiner is *not* a plain associative add, it cannot
    ride the generic ``combine=`` path of :func:`block_lds_reduce`; it
    needs a dedicated three-channel (mean / M2 / count) LDS tree, which
    is what this helper emits. The tree mirrors the halving schedule of
    :func:`block_lds_reduce` (``block_size`` → 1) so the barrier count is
    identical to the value-only reduction.

    Returns ``(mean_block, var_block)`` broadcast to every lane, where
    ``var_block = M2_total / count_total`` — the ``GetActualVariance``
    divide at ``blockwise_welford.hpp:104-107``. The caller can use a
    biased (population) variance directly or rescale to the unbiased
    form; the reference returns the biased ``M2 / count``.

    The caller owns ``lds_mean`` / ``lds_m2`` / ``lds_count`` — three
    ``block_size``-wide f32 LDS allocations (``count`` is stored in f32,
    matching the reference's ``T count_b_over_count`` f32 divide).
    """
    if mean_val.type.name != "f32":
        raise ValueError("welford_block_reduce_stable expects f32 mean_val")
    if m2_val.type.name != "f32":
        raise ValueError("welford_block_reduce_stable expects f32 m2_val")
    if count_val.type.name != "f32":
        raise ValueError("welford_block_reduce_stable expects f32 count_val")

    b.smem_store_vN_f32(lds_mean, [tid], mean_val, 1)
    b.smem_store_vN_f32(lds_m2, [tid], m2_val, 1)
    b.smem_store_vN_f32(lds_count, [tid], count_val, 1)
    b.sync()

    n = block_size
    while n > 1:
        half = n // 2
        c_half = b.const_i32(half)
        in_first = b.cmp_lt(tid, c_half)
        with b.scf_if(in_first):
            j = b.add(tid, c_half)
            mean_a = b.vec_extract(b.smem_load_vN_f32(lds_mean, tid, n=1), 0)
            m2_a = b.vec_extract(b.smem_load_vN_f32(lds_m2, tid, n=1), 0)
            cnt_a = b.vec_extract(b.smem_load_vN_f32(lds_count, tid, n=1), 0)
            mean_b = b.vec_extract(b.smem_load_vN_f32(lds_mean, j, n=1), 0)
            m2_b = b.vec_extract(b.smem_load_vN_f32(lds_m2, j, n=1), 0)
            cnt_b = b.vec_extract(b.smem_load_vN_f32(lds_count, j, n=1), 0)

            new_mean, new_m2, count = _welford_merge_pair(
                b, mean_a, m2_a, cnt_a, mean_b, m2_b, cnt_b
            )

            b.smem_store_vN_f32(lds_mean, [tid], new_mean, 1)
            b.smem_store_vN_f32(lds_m2, [tid], new_m2, 1)
            b.smem_store_vN_f32(lds_count, [tid], count, 1)
        b.sync()
        n = half

    mean_out = b.vec_extract(b.smem_load_vN_f32(lds_mean, b.const_i32(0), n=1), 0)
    m2_out = b.vec_extract(b.smem_load_vN_f32(lds_m2, b.const_i32(0), n=1), 0)
    count_out = b.vec_extract(b.smem_load_vN_f32(lds_count, b.const_i32(0), n=1), 0)
    var_out = b.fmul(m2_out, b.rcp(count_out))
    return mean_out, var_out


def _welford_merge_pair(
    b: IRBuilder,
    mean_a: Value,
    m2_a: Value,
    cnt_a: Value,
    mean_b: Value,
    m2_b: Value,
    cnt_b: Value,
) -> Tuple[Value, Value, Value]:
    """One Welford pairwise merge of two ``(mean, M2, count)`` triples.

    The scalar form of the merge step inside :func:`welford_block_reduce_stable`'s
    halving loop, factored out so the wave-butterfly prologue below can call it
    once per shuffle stage without duplicating the formula.
    """
    zero = b.const_f32(0.0)
    count = b.fadd(cnt_a, cnt_b)
    is_empty = b.fcmp("oeq", count, zero)
    ratio = b.fmul(cnt_b, b.rcp(count))
    count_b_over_count = b.select(is_empty, zero, ratio)
    delta = b.fsub(mean_b, mean_a)
    new_mean = b.fadd(mean_a, b.fmul(delta, count_b_over_count))
    dd = b.fmul(delta, delta)
    cross = b.fmul(b.fmul(dd, cnt_a), count_b_over_count)
    new_m2 = b.fadd(m2_a, b.fadd(m2_b, cross))
    return new_mean, new_m2, count


def _check_wave_prologue_geometry(block_size: int, wave_size: int) -> None:
    """Refuse a ``(block_size, wave_size)`` the wave prologue cannot reduce.

    ``wave_size`` must be a positive power of two (the butterfly runs
    ``log2(wave_size)`` stages, and ``0 & -1 == 0`` would pass the power-of-two
    test alone), and ``block_size`` a whole number of waves, at least one:
    ``num_warps = block_size // wave_size`` would otherwise drop the partial
    wave's lanes (``block_size % wave_size != 0``) or be 0 and leave the fold
    with no operand (``block_size < wave_size``). The C++ twin
    (``rocke_welford_block_reduce_stable_wave_prologue``) refuses the same
    geometries with the same texts.
    """
    if wave_size <= 0:
        raise ValueError(f"wave_size {wave_size} must be positive")
    if wave_size & (wave_size - 1):
        raise ValueError(f"wave_size {wave_size} is not a power of two")
    if block_size < wave_size:
        raise ValueError(
            f"block_size {block_size} is smaller than wave_size {wave_size}"
        )
    if block_size % wave_size != 0:
        raise ValueError(
            f"block_size {block_size} is not a multiple of wave_size {wave_size}"
        )


def welford_block_reduce_stable_wave_prologue(
    b: IRBuilder,
    mean_val: Value,
    m2_val: Value,
    count_val: Value,
    lds_mean: Value,
    lds_m2: Value,
    lds_count: Value,
    tid: Value,
    *,
    block_size: int,
    wave_size: int = 64,
) -> Tuple[Value, Value]:
    """Wave-shuffle-first Welford block reduction = warp butterfly + small cross-warp LDS tree.

    Same contract as :func:`welford_block_reduce_stable` (each lane supplies
    its own partial ``(mean, M2, count)`` triple; returns ``(mean_block,
    var_block)`` broadcast to every lane), but mirrors
    :func:`block_lds_reduce_with_wave_prologue`'s two-stage shape instead of
    :func:`welford_block_reduce_stable`'s flat ``block_size``-wide LDS tree:

    1. **Wave stage** -- ``log2(wave_size)`` butterfly-shuffle merges
       (``warp_shuffle_xor_dpp`` for masks <= 8, ``warp_shuffle_xor`` above
       that, matching :func:`_warp_xor_reduce`'s DPP-row trick), each stage
       applying :func:`_welford_merge_pair` to the local triple and its
       shuffled partner -- no LDS, no ``sync`` at all. After this every lane
       in the wave holds the full wave-local Welford triple.
    2. **Cross-warp stage** -- only when ``block_size > wave_size``: lane 0 of
       each wave writes its triple into a ``num_warps``-wide slice of the
       three LDS buffers (the caller's ``block_size``-wide allocations are
       reused; only the first ``num_warps`` slots are touched), one
       ``sync``, then every lane reads all ``num_warps`` slots and folds
       them in registers with :func:`_welford_merge_pair`.

    For ``block_size=256``, ``wave_size=64`` this is 6 shuffle stages (no
    barrier) + 1 barrier + a 4-slot register fold, versus the flat tree's 9
    barriers -- mirroring MIOpen's
    ``shfl_interleaved_reduction_welford`` + ``lds_reduce2_welford`` spatial-
    batchnorm reduction shape. Numerically identical merge formula to
    :func:`welford_block_reduce_stable` (same associative/commutative
    count-weighted combiner), applied in a different (but still
    deterministic) pairing order.

    Caller contract (reuse of the LDS buffers): the fold reads the
    ``num_warps`` slots after the helper's only ``sync`` and no barrier
    follows it, so the helper leaves those slots *being read*. A caller that
    runs it again over the same three buffers in one CTA (batchnorm2d's
    ``channels_per_block > 1`` loop) must put a ``sync`` between the calls,
    or a fast wave's lane 0 could overwrite a slot a slow wave has not read
    yet. batchnorm2d's builders (both engines) emit that ``sync`` at the top
    of every channel after the first; a trailing barrier here would only
    double it. :func:`welford_block_reduce_stable` has the same contract
    (its final slot-0 read follows its last ``sync``).

    Raises ``ValueError`` unless ``wave_size`` is a positive power of two and
    ``block_size`` a whole number (at least one) of waves; see
    :func:`_check_wave_prologue_geometry`.
    """
    if mean_val.type.name != "f32":
        raise ValueError(
            "welford_block_reduce_stable_wave_prologue expects f32 mean_val"
        )
    if m2_val.type.name != "f32":
        raise ValueError("welford_block_reduce_stable_wave_prologue expects f32 m2_val")
    if count_val.type.name != "f32":
        raise ValueError(
            "welford_block_reduce_stable_wave_prologue expects f32 count_val"
        )
    _check_wave_prologue_geometry(block_size, wave_size)

    mean_w, m2_w, cnt_w = mean_val, m2_val, count_val
    stages = wave_size.bit_length() - 1
    for k in range(stages):
        mask = 1 << k
        dpp_mask = mask if mask <= 2 else 2 * mask - 1
        if mask <= 8:
            mean_r = b.warp_shuffle_xor_dpp(mean_w, dpp_mask)
            m2_r = b.warp_shuffle_xor_dpp(m2_w, dpp_mask)
            cnt_r = b.warp_shuffle_xor_dpp(cnt_w, dpp_mask)
        else:
            mean_r = b.warp_shuffle_xor(mean_w, mask)
            m2_r = b.warp_shuffle_xor(m2_w, mask)
            cnt_r = b.warp_shuffle_xor(cnt_w, mask)
        mean_w, m2_w, cnt_w = _welford_merge_pair(
            b, mean_w, m2_w, cnt_w, mean_r, m2_r, cnt_r
        )

    num_warps = block_size // wave_size
    if num_warps == 1:
        var_w = b.fmul(m2_w, b.rcp(cnt_w))
        return mean_w, var_w

    c_wave = b.const_i32(wave_size)
    lane = b.mod(tid, c_wave)
    warp = b.div(tid, c_wave)
    with b.scf_if(b.cmp_eq(lane, b.const_i32(0))):
        b.smem_store_vN_f32(lds_mean, [warp], mean_w, 1)
        b.smem_store_vN_f32(lds_m2, [warp], m2_w, 1)
        b.smem_store_vN_f32(lds_count, [warp], cnt_w, 1)
    b.sync()

    # Every lane (not just a subset gated by `tid`) redundantly reads all
    # `num_warps` slots and folds them in registers -- avoids indexing the
    # small per-warp LDS slice by raw `tid` (which is NOT the warp id: many
    # lanes share one warp slot), matching
    # :func:`block_lds_reduce_with_wave_prologue`'s same redundant-read shape.
    mean_out = m2_out = cnt_out = None
    for w in range(num_warps):
        c_w = b.const_i32(w)
        mean_p = b.vec_extract(b.smem_load_vN_f32(lds_mean, c_w, n=1), 0)
        m2_p = b.vec_extract(b.smem_load_vN_f32(lds_m2, c_w, n=1), 0)
        cnt_p = b.vec_extract(b.smem_load_vN_f32(lds_count, c_w, n=1), 0)
        if w == 0:
            mean_out, m2_out, cnt_out = mean_p, m2_p, cnt_p
        else:
            mean_out, m2_out, cnt_out = _welford_merge_pair(
                b, mean_out, m2_out, cnt_out, mean_p, m2_p, cnt_p
            )

    var_out = b.fmul(m2_out, b.rcp(cnt_out))
    return mean_out, var_out


def block_lds_reduce_with_index(
    b: IRBuilder,
    val: Value,
    idx: Value,
    lds_val: Value,
    lds_idx: Value,
    tid: Value,
    *,
    block_size: int,
    combine: IndexCombine = "argmax",
) -> Tuple[Value, Value]:
    """LDS tree reduction carrying both value and index (argmax / argmin).

    Mirrors legacy CK's
    ``PartitionedBlockwiseReductionWithIndex::Reduce``
    (:file:`include/ck/tensor_operation/gpu/block/reduction_functions_blockwise.hpp`
    lines 164-242) with the ``AccumulateWithIndexAndNanCheck<false, …>``
    combiner
    (:file:`include/ck/utility/reduction_functions_accumulate.hpp`
    lines 67-84): the index is overwritten **only on a strict
    improvement** (the ``changed`` flag of the indexable Max/Min
    operator, ``reduction_operator.hpp:233-245``). That makes the
    tie-break deterministic — on equal values the *lower* index wins,
    because the accumulator is always the lower-offset slot and the
    higher-offset value only displaces it when strictly better.

    Each thread supplies its per-thread partial ``val`` (f32) and the
    candidate ``idx`` (i32, e.g. the column the partial came from). The
    reduced ``(value, index)`` pair is broadcast back to every lane.

    The twin LDS transfer stores the i32 index into an f32-typed LDS
    buffer via :meth:`IRBuilder.bitcast` (i32 → f32 is a no-op
    reinterpret of the 32 bits), matching the reference's parallel
    ``work_val_buffer`` / ``work_idx_buffer`` pair. The caller owns both
    ``lds_val`` / ``lds_idx`` (``block_size``-wide f32 LDS each).

    NaN policy is the non-propagating ``false`` arm (no NaN check); a NaN
    candidate never sets ``changed`` so it is effectively ignored, which
    is the legacy default for the no-NaN-check selector.
    """
    if combine not in ("argmax", "argmin"):
        raise ValueError(
            f"unknown index combine {combine!r}; expected 'argmax' or 'argmin'"
        )
    if val.type.name != "f32":
        raise ValueError("block_lds_reduce_with_index expects f32 val")
    if idx.type.name != "i32":
        raise ValueError("block_lds_reduce_with_index expects i32 idx")

    if block_size & (block_size - 1):
        raise ValueError(
            f"block_lds_reduce_with_index needs power-of-two block_size, got {block_size}"
        )

    b.smem_store_vN_f32(lds_val, [tid], val, 1)
    b.smem_store_vN_f32(lds_idx, [tid], b.bitcast(idx, F32), 1)
    b.sync()

    # CK doubling tree (reduction_functions_blockwise.hpp:215-235):
    # ``indOffset = 1 << I`` and only lanes with
    # ``tid % (indOffset*2) == 0`` merge slot ``tid`` (accumulator, the
    # lower offset) with slot ``tid + indOffset`` (candidate). This is
    # deliberately NOT the power-of-two halving the value-only tree uses
    # (block_lds_reduce): the accumulator always sits at the lower
    # original index, so the strict-improvement tie-break resolves ties
    # to the LOWEST index, matching numpy.argmax / numpy.argmin. A naive
    # halving tree gives a non-deterministic argmax under ties.
    cluster_len_shift = block_size.bit_length() - 1
    for shift in range(cluster_len_shift):
        ind_offset = 1 << shift
        c_off = b.const_i32(ind_offset)
        c_mod = b.const_i32(ind_offset * 2)
        participates = b.cmp_eq(b.mod(tid, c_mod), b.const_i32(0))
        with b.scf_if(participates):
            j = b.add(tid, c_off)
            v_a = b.vec_extract(b.smem_load_vN_f32(lds_val, tid, n=1), 0)
            v_b = b.vec_extract(b.smem_load_vN_f32(lds_val, j, n=1), 0)
            i_a = b.bitcast(
                b.vec_extract(b.smem_load_vN_f32(lds_idx, tid, n=1), 0), I32
            )
            i_b = b.bitcast(b.vec_extract(b.smem_load_vN_f32(lds_idx, j, n=1), 0), I32)

            # strict-improvement test (the `changed` flag of the
            # indexable Max/Min operator, reduction_operator.hpp:233-245).
            # argmax: changed when a < b; argmin: changed when a > b.
            # Ties never change -> the lower-offset accumulator (lower
            # original index) is retained.
            if combine == "argmax":
                changed = b.fcmp("olt", v_a, v_b)
            else:
                changed = b.fcmp("ogt", v_a, v_b)

            new_val = b.select(changed, v_b, v_a)
            new_idx = b.select(changed, i_b, i_a)

            b.smem_store_vN_f32(lds_val, [tid], new_val, 1)
            b.smem_store_vN_f32(lds_idx, [tid], b.bitcast(new_idx, F32), 1)
        b.sync()

    out_val = b.vec_extract(b.smem_load_vN_f32(lds_val, b.const_i32(0), n=1), 0)
    out_idx = b.bitcast(
        b.vec_extract(b.smem_load_vN_f32(lds_idx, b.const_i32(0), n=1), 0), I32
    )
    return out_val, out_idx
