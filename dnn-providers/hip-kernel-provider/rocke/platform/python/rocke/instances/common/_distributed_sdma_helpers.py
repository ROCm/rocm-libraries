# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Reusable SSA helpers for distributed SDMA producer/consumer kernels.

These helpers emit typed rocKE SSA IR for:
  - Chunk-major rank-rotated workgroup tile scheduling across remote peers.
  - Lock-free monotonic chunk completion voting with per-peer ticket locks and
    winning-leader SDMA puts (``comm.put``).
  - Bitwise-exact ordered BF16 reduction with calibrated NaN payload selection.
  - Attaching a distributed SDMA epilogue and write-through store ordering
    (``ordering="monotonic"``) to a base GEMM ``KernelDef``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ...core.ir import (
    BF16,
    I16,
    I32,
    I64,
    IRBuilder,
    PtrType,
    Type,
    Value,
    VectorType,
    type_bytes,
)


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def emit_chunk_major_schedule(
    b: IRBuilder,
    bid_y: Value,
    rank_val: Value,
    *,
    ranks: int,
    rows_per_owner: int,
    chunks_per_owner: int,
    m_tiles: int,
) -> tuple[Value, Value, Value]:
    """Map hardware ``block_id_y`` to ``(owner, chunk_id, logical_m_tile)``.

    When ``chunks_per_owner > 1``, remote chunks are interleaved round-robin
    across all ``ranks - 1`` peers (chunk 0 of every remote peer, then chunk 1,
    ...) and the local self-shard runs last so peer transfers overlap local
    compute. When ``chunks_per_owner == 1``, owner bands are rank-rotated so
    every rank targets a distinct peer at each step.
    """
    if not _is_pow2(ranks) or ranks < 2:
        raise ValueError(f"ranks must be a power of two >= 2, got {ranks}")
    if not _is_pow2(chunks_per_owner):
        raise ValueError(
            f"chunks_per_owner must be a power of two >= 1, got {chunks_per_owner}"
        )
    if m_tiles != ranks * rows_per_owner or rows_per_owner % chunks_per_owner != 0:
        raise ValueError(
            f"m_tiles={m_tiles} must equal ranks*rows_per_owner and "
            f"rows_per_owner={rows_per_owner} must be divisible by "
            f"chunks_per_owner={chunks_per_owner}"
        )
    if chunks_per_owner == 1 and not _is_pow2(m_tiles):
        raise ValueError(
            f"m_tiles must be a power of two when chunks_per_owner == 1, got {m_tiles}"
        )
    c = b.const_i32
    if chunks_per_owner > 1:
        rows_per_chunk = rows_per_owner // chunks_per_owner
        remote_rows = (ranks - 1) * rows_per_owner
        band_rows = (ranks - 1) * rows_per_chunk
        is_self = b.cmp_ge(bid_y, c(remote_rows))

        c_id_rem = b.div(bid_y, c(band_rows))
        rem = b.mod(bid_y, c(band_rows))
        peer_step = b.div(rem, c(rows_per_chunk))
        local_r_rem = b.mod(rem, c(rows_per_chunk))
        owner_rem = b.land(b.add(b.add(rank_val, c(1)), peer_step), c(ranks - 1))

        self_r = b.sub(bid_y, c(remote_rows))
        c_id_self = b.div(self_r, c(rows_per_chunk))
        local_r_self = b.mod(self_r, c(rows_per_chunk))

        owner = b.select(is_self, rank_val, owner_rem)
        chunk_id = b.select(is_self, c_id_self, c_id_rem)
        local_r = b.select(is_self, local_r_self, local_r_rem)
        m_tile = b.add(
            b.mul(owner, c(rows_per_owner)),
            b.add(b.mul(chunk_id, c(rows_per_chunk)), local_r),
        )
        return owner, chunk_id, m_tile

    owner = b.land(
        b.add(b.div(bid_y, c(rows_per_owner)), b.add(rank_val, c(1))),
        c(ranks - 1),
    )
    shift = b.mul(b.add(rank_val, c(1)), c(rows_per_owner))
    m_tile = b.land(b.add(bid_y, shift), c(m_tiles - 1))
    return owner, c(0), m_tile


def emit_sdma_completion_epilogue(
    b: IRBuilder,
    *,
    dev_comm: Value,
    window: Value,
    counts: Value,
    rank_val: Value,
    enabled: Value,
    ranks: int,
    rows_per_owner: int,
    chunks_per_owner: int,
    tiles_per_chunk: int,
    m_tiles: int,
    input_off: int,
    recv_off: int,
    slice_bytes: int,
    counter_stride: int = 32,
    enable_put: bool = True,
    remote_signal: bool = False,
) -> None:
    """Emit workgroup completion voting and winning-leader SDMA chunk put.

    Drains workgroup stores with a workgroup-scope sync (no per-workgroup L2
    flush when paired with write-through output stores), atomically increments
    the chunk completion counter from lane 0, and on the last completing
    workgroup for a remote owner issues one system-release fence and posts the
    chunk through ``comm.put``. Multi-chunk schedules serialize
    concurrent puts per peer onto queue 0 with an agent-scope ticket lock.
    """
    if not _is_pow2(ranks) or ranks < 2 or not _is_pow2(chunks_per_owner):
        raise ValueError(
            f"ranks={ranks} and chunks_per_owner={chunks_per_owner} must be powers of two"
        )
    if not _is_pow2(tiles_per_chunk):
        raise ValueError(
            f"tiles_per_chunk must be a power of two >= 1, got {tiles_per_chunk}"
        )
    c = b.const_i32
    chunk_bytes = slice_bytes // chunks_per_owner

    if enable_put and remote_signal and chunks_per_owner > 1 and counter_stride < 2:
        raise ValueError(
            f"remote_signal with chunks_per_owner={chunks_per_owner} requires "
            f"counter_stride >= 2, got {counter_stride}"
        )
    b.sync(fence="workgroup")
    lane0 = b.cmp_eq(b.thread_id_x(), c(0))
    vote_gate = b.land(lane0, b.cmp_ne(enabled, c(0))) if enable_put else lane0
    with b.scf_if(vote_gate):
        owner, chunk_id, _ = emit_chunk_major_schedule(
            b,
            b.block_id_y(),
            rank_val,
            ranks=ranks,
            rows_per_owner=rows_per_owner,
            chunks_per_owner=chunks_per_owner,
            m_tiles=m_tiles,
        )
        slot = (
            b.add(b.mul(owner, c(chunks_per_owner)), chunk_id)
            if chunks_per_owner > 1
            else owner
        )
        b.fence(scope="agent", ordering="release")
        prev = b.global_atomic_add(
            counts, b.mul(slot, c(counter_stride)), c(1), ordering="monotonic"
        )
        is_last = b.cmp_eq(b.land(prev, c(tiles_per_chunk - 1)), c(tiles_per_chunk - 1))
        if enable_put:
            cond = b.land(is_last, b.cmp_ne(rank_val, owner))
            with b.scf_if(cond):
                b.fence(scope="agent", ordering="acquire")
                b.fence(scope="system", ordering="release")
                c64 = b.const_i64
                rank64 = b.zext(rank_val, I64)
                owner64 = b.zext(owner, I64)
                dst_base = b.add(c64(recv_off), b.mul(rank64, c64(slice_bytes)))
                src_base = b.add(c64(input_off), b.mul(owner64, c64(slice_bytes)))
                if chunks_per_owner > 1:
                    if remote_signal:
                        # Wait-free lock-free ordered drainer: publishes chunk readiness
                        # at word +1 of the chunk slot and claims the per-owner drainer
                        # role without spinning on unscheduled chunks. Guarantees strict
                        # ascending 0..chunks-1 SDMA remote-signal order under arbitrary
                        # GPU workgroup scheduling.
                        ready_off = b.add(b.mul(slot, c(counter_stride)), c(1))
                        b.global_store(
                            counts, ready_off, c(1), align=4, ordering="release"
                        )
                        serve_slot = b.mul(
                            b.add(c(ranks * chunks_per_owner), owner),
                            c(counter_stride),
                        )
                        claim_slot = b.mul(
                            b.add(c(ranks * chunks_per_owner + ranks), owner),
                            c(counter_stride),
                        )
                        was_claimed = b.global_atomic_add(
                            counts, claim_slot, c(1), ordering="acq_rel"
                        )
                        with (
                            b.scf_if(b.cmp_eq(was_claimed, c(0))),
                            b.scf_for_iter(
                                c(0),
                                c(chunks_per_owner),
                                c(1),
                                [("sdma_act", c(1)), ("sdma_seen", c(1))],
                                iv_name="sdma_drain_o",
                            ) as (_oi, o_args),
                        ):
                            o_act, o_seen = o_args
                            outer_br = b.scf_if_else(
                                b.cmp_ne(o_act, c(0)), result_types=[I32, I32]
                            )
                            with outer_br as (o_then, o_else):
                                with o_then:
                                    cur0 = b.global_atomic_add(
                                        counts,
                                        serve_slot,
                                        c(0),
                                        ordering="monotonic",
                                    )
                                    with b.scf_for_iter(
                                        c(0),
                                        c(chunks_per_owner),
                                        c(1),
                                        [("sdma_iact", c(1)), ("sdma_cur", cur0)],
                                        iv_name="sdma_drain_i",
                                    ) as (_ii, i_args):
                                        i_act, i_cur = i_args
                                        in_br = b.scf_if_else(
                                            b.cmp_ne(i_act, c(0)),
                                            result_types=[I32, I32],
                                        )
                                        with in_br as (i_then, i_else):
                                            with i_then:
                                                r_slot = b.add(
                                                    b.mul(owner, c(chunks_per_owner)),
                                                    i_cur,
                                                )
                                                r_idx = b.add(
                                                    b.mul(r_slot, c(counter_stride)),
                                                    c(1),
                                                )
                                                r_val = b.global_atomic_add(
                                                    counts,
                                                    r_idx,
                                                    c(0),
                                                    ordering="acquire",
                                                )
                                                rd_br = b.scf_if_else(
                                                    b.cmp_ne(r_val, c(0)),
                                                    result_types=[I32, I32],
                                                )
                                                with rd_br as (rd_then, rd_else):
                                                    with rd_then:
                                                        b.global_store(
                                                            counts,
                                                            r_idx,
                                                            c(0),
                                                            align=4,
                                                            ordering="monotonic",
                                                        )
                                                        c_off = b.mul(
                                                            b.zext(i_cur, I64),
                                                            c64(chunk_bytes),
                                                        )
                                                        b.comm_put(
                                                            dev_comm,
                                                            owner,
                                                            window,
                                                            b.add(dst_base, c_off),
                                                            window,
                                                            b.add(src_base, c_off),
                                                            c64(chunk_bytes),
                                                            c(0),
                                                            remote_signal=True,
                                                        )
                                                        nxt_cur = b.land(
                                                            b.add(i_cur, c(1)),
                                                            c(chunks_per_owner - 1),
                                                        )
                                                        b.global_store(
                                                            counts,
                                                            serve_slot,
                                                            nxt_cur,
                                                            align=4,
                                                            ordering="monotonic",
                                                        )
                                                        b.scf_yield(c(1), nxt_cur)
                                                    with rd_else:
                                                        b.scf_yield(c(0), i_cur)
                                                b.scf_yield(*rd_br.results)
                                            with i_else:
                                                b.scf_yield(c(0), i_cur)
                                        b.scf_yield(*in_br.results)
                                    old_claim = b.global_atomic_add(
                                        counts,
                                        claim_slot,
                                        b.sub(c(0), o_seen),
                                        ordering="acq_rel",
                                    )
                                    rem = b.sub(old_claim, o_seen)
                                    still = b.select(b.cmp_ne(rem, c(0)), c(1), c(0))
                                    b.scf_yield(still, rem)
                                with o_else:
                                    b.scf_yield(c(0), o_seen)
                            b.scf_yield(*outer_br.results)
                    else:
                        chunk_off = b.mul(b.zext(chunk_id, I64), c64(chunk_bytes))
                        dst_off = b.add(dst_base, chunk_off)
                        src_off = b.add(src_base, chunk_off)
                        next_slot = b.mul(
                            b.add(c(ranks * chunks_per_owner), owner),
                            c(counter_stride),
                        )
                        serve_slot = b.mul(
                            b.add(c(ranks * chunks_per_owner + ranks), owner),
                            c(counter_stride),
                        )
                        ticket = b.global_atomic_add(
                            counts, next_slot, c(1), ordering="monotonic"
                        )
                        b.global_flag_wait_eq(counts, serve_slot, ticket, scope="agent")
                        b.comm_put(
                            dev_comm,
                            owner,
                            window,
                            dst_off,
                            window,
                            src_off,
                            b.const_i64(chunk_bytes),
                            c(0),
                        )
                        next_ticket = b.trunc(b.add(b.zext(ticket, I64), c64(1)), I32)
                        b.global_flag_store(
                            counts,
                            serve_slot,
                            next_ticket,
                            scope="agent",
                            ordering="release",
                        )
                else:
                    b.comm_put(
                        dev_comm,
                        owner,
                        window,
                        dst_base,
                        window,
                        src_base,
                        b.const_i64(chunk_bytes),
                        c(0),
                        remote_signal=remote_signal,
                    )
    b.sync(fence="workgroup")


def emit_ordered_fold_word(
    b: IRBuilder,
    load: Callable[[int], Value],
    out: Value,
    idx: Value,
    *,
    ranks: int = 8,
    packed: Value | None = None,
    replicas: Sequence[Value] = (),
    post_op: Callable[[Value], Value] | None = None,
) -> None:
    """Emit an exact ordered BF16 left-fold with optional NaN payload priority and post-op."""

    def store(word: Value) -> None:
        if post_op is not None:
            word = post_op(word)
        out_align = type_bytes(word.type)
        for dest in (out, *replicas):
            b.global_store(dest, idx, word, align=out_align)

    acc = load(0)
    leaves = [acc]
    sums = []
    for position in range(1, ranks):
        new = load(position)
        acc = b.trunc_f32_to_bf16(b.fadd(b.cast_to_f32(new), b.cast_to_f32(acc)))
        leaves.append(new)
        sums.append(acc)

    if packed is None:
        store(acc)
        return

    def bits(value: Value) -> Value:
        return b.zext(b.bitcast(value, I16), I32)

    def is_nan(word: Value) -> Value:
        return b.cmp_ult(b.const_i32(0x7F80), b.land(word, b.const_i32(0x7FFF)))

    def is_signaling(word: Value) -> Value:
        return b.cmp_eq(b.land(word, b.const_i32(0x40)), b.const_i32(0))

    with b.scf_if_else(is_nan(bits(acc))) as (exceptional, ordinary):
        with exceptional:
            mask = b.trunc(b.lshr(packed, b.const_i64(24)), I32)
            prior = bits(leaves[0])
            for j, (leaf, total) in enumerate(zip(leaves[1:], sums), 1):
                incoming = bits(leaf)
                sig = is_signaling(incoming)
                bit = b.select(sig, b.const_i32(j + 6), b.const_i32(j - 1))
                if j == 1:
                    first_signals = b.select(sig, b.const_i32(15), b.const_i32(14))
                    bit = b.select(is_signaling(prior), first_signals, bit)
                take_new = b.cmp_ne(
                    b.land(b.lshr(mask, bit), b.const_i32(1)), b.const_i32(0)
                )
                old_nan = is_nan(prior)
                choose = b.land(is_nan(incoming), b.lor(b.lnot(old_nan), take_new))
                prior = b.select(
                    choose,
                    b.lor(incoming, b.const_i32(0x40)),
                    b.select(old_nan, b.lor(prior, b.const_i32(0x40)), bits(total)),
                )
            store(b.bitcast(b.trunc(prior, I16), BF16))
        with ordinary:
            store(acc)


def _bf16_nan_priority_select(
    b: IRBuilder,
    leaves: Sequence[Value],
    sums: Sequence[Value],
    packed: Value,
) -> Value:
    """Resolve BF16 NaN payload priority for one lane given its ordered leaves and packed rule."""
    c = b.const_i32

    def _is_nan(word: Value) -> Value:
        return b.cmp_ult(c(0x7F80), b.land(word, c(0x7FFF)))

    def _is_sig(word: Value) -> Value:
        return b.cmp_eq(b.land(word, c(0x40)), c(0))

    mask = b.trunc(b.lshr(packed, b.const_i64(24)), I32)
    prior = b.zext(b.bitcast(leaves[0], I16), I32)
    for j, (leaf, total) in enumerate(zip(leaves[1:], sums), 1):
        inc = b.zext(b.bitcast(leaf, I16), I32)
        sig = _is_sig(inc)
        bit = b.select(sig, c(j + 6), c(j - 1))
        if j == 1:
            bit = b.select(_is_sig(prior), b.select(sig, c(15), c(14)), bit)
        take = b.cmp_ne(b.land(b.lshr(mask, bit), c(1)), c(0))
        old_nan = _is_nan(prior)
        choose = b.land(_is_nan(inc), b.lor(b.lnot(old_nan), take))
        prior = b.select(
            choose,
            b.lor(inc, c(0x40)),
            b.select(
                old_nan,
                b.lor(prior, c(0x40)),
                b.zext(b.bitcast(total, I16), I32),
            ),
        )
    return b.bitcast(b.trunc(prior, I16), BF16)


def _bf16_reduce_vec_with_rule(
    b: IRBuilder,
    vecs: Sequence[Value],
    packed: Value,
    *,
    vec: int,
    ranks: int,
) -> Value:
    """Reduce ``vec`` BF16 lanes in descriptor order with a single shared NaN priority rule."""
    c = b.const_i32

    def _is_nan(word: Value) -> Value:
        return b.cmp_ult(c(0x7F80), b.land(word, c(0x7FFF)))

    lane_accs = []
    lane_leaves = []
    lane_sums = []
    any_nan = None
    for lane in range(vec):
        acc = b.vec_extract(vecs[0], lane)
        leaves = [acc]
        sums = []
        for pos in range(1, ranks):
            nxt = b.vec_extract(vecs[pos], lane)
            acc = b.trunc_f32_to_bf16(b.fadd(b.cast_to_f32(nxt), b.cast_to_f32(acc)))
            leaves.append(nxt)
            sums.append(acc)
        lane_accs.append(acc)
        lane_leaves.append(leaves)
        lane_sums.append(sums)
        ln = _is_nan(b.zext(b.bitcast(acc, I16), I32))
        any_nan = ln if any_nan is None else b.lor(any_nan, ln)

    vec_ty = VectorType(BF16, vec)
    branch = b.scf_if_else(any_nan, result_types=[vec_ty])
    with branch as (exceptional, ordinary):
        with exceptional:
            exc_words = [
                _bf16_nan_priority_select(b, lane_leaves[lane], lane_sums[lane], packed)
                for lane in range(vec)
            ]
            b.scf_yield(b.vec_pack(exc_words, BF16))
        with ordinary:
            b.scf_yield(b.vec_pack(lane_accs, BF16))
    return branch.results[0]


def emit_ordered_reduce_vec(
    b: IRBuilder,
    base_ptr: Value,
    orders_ptr: Value,
    owner: Value,
    group_shift: Value,
    elem_base: Value,
    *,
    ranks: int,
    vec: int,
    ir_ty: Type,
    elem_bytes: int,
    input_off: int,
    recv_off: int,
    shard_elems: int,
) -> Value:
    """Emit a ``vec``-wide ordered reduction that honors every lane's descriptor.

    When ``group_shift >= log2(vec)`` all ``vec`` aligned lanes share one
    descriptor entry and execute the fast single-lookup vectorized path. When
    ``group_shift < log2(vec)`` each lane loads its own descriptor entry and
    reorders the already-loaded sender vectors in registers, preserving exact
    element-wise reduction order and BF16 NaN payload priority.
    """
    c = b.const_i32
    vec_shift = int(math.log2(vec))
    vec_ty = VectorType(ir_ty, vec)
    in_elems = input_off // elem_bytes
    recv_elems = recv_off // elem_bytes
    is_bf16 = ir_ty == BF16

    branch = b.scf_if_else(b.cmp_ge(group_shift, c(vec_shift)), result_types=[vec_ty])
    with branch as (fast_uniform, per_lane):
        with fast_uniform:
            rule = b.global_load_i64(orders_ptr, b.lshr(elem_base, group_shift))
            order = b.trunc(rule, I32)
            vecs = []
            for pos in range(ranks):
                sender = b.land(b.lshr(order, c(3 * pos)), c(ranks - 1))
                off = b.select(b.cmp_eq(sender, owner), c(in_elems), c(recv_elems))
                idx = b.add(b.add(off, b.mul(sender, c(shard_elems))), elem_base)
                vecs.append(
                    b.global_load_vN(base_ptr, idx, ir_ty, vec, align=elem_bytes * vec)
                )
            if is_bf16:
                b.scf_yield(
                    _bf16_reduce_vec_with_rule(b, vecs, rule, vec=vec, ranks=ranks)
                )
            else:
                lane_accs = []
                for lane in range(vec):
                    acc = b.vec_extract(vecs[0], lane)
                    for pos in range(1, ranks):
                        acc = b.fadd(acc, b.vec_extract(vecs[pos], lane))
                    lane_accs.append(acc)
                b.scf_yield(b.vec_pack(lane_accs, ir_ty))

        with per_lane:
            sender_vecs = []
            for snd in range(ranks):
                off = b.select(b.cmp_eq(c(snd), owner), c(in_elems), c(recv_elems))
                idx = b.add(b.add(off, c(snd * shard_elems)), elem_base)
                sender_vecs.append(
                    b.global_load_vN(base_ptr, idx, ir_ty, vec, align=elem_bytes * vec)
                )
            out_lanes = []
            for lane in range(vec):
                lane_idx = elem_base if lane == 0 else b.add(elem_base, c(lane))
                lane_rule = b.global_load_i64(orders_ptr, b.lshr(lane_idx, group_shift))
                lane_order = b.trunc(lane_rule, I32)
                raw_vals = [
                    b.vec_extract(sender_vecs[snd], lane) for snd in range(ranks)
                ]

                def _pick(pos: int, _ord=lane_order, _vals=raw_vals) -> Value:
                    snd_id = b.land(b.lshr(_ord, c(3 * pos)), c(ranks - 1))
                    val = _vals[0]
                    for snd in range(1, ranks):
                        val = b.select(b.cmp_eq(snd_id, c(snd)), _vals[snd], val)
                    return val

                if is_bf16:
                    acc = _pick(0)
                    leaves = [acc]
                    sums = []
                    for pos in range(1, ranks):
                        nxt = _pick(pos)
                        acc = b.trunc_f32_to_bf16(
                            b.fadd(b.cast_to_f32(nxt), b.cast_to_f32(acc))
                        )
                        leaves.append(nxt)
                        sums.append(acc)
                    is_nan = b.cmp_ult(
                        c(0x7F80),
                        b.land(b.zext(b.bitcast(acc, I16), I32), c(0x7FFF)),
                    )
                    lane_br = b.scf_if_else(is_nan, result_types=[BF16])
                    with lane_br as (exc, norm):
                        with exc:
                            b.scf_yield(
                                _bf16_nan_priority_select(b, leaves, sums, lane_rule)
                            )
                        with norm:
                            b.scf_yield(acc)
                    out_lanes.append(lane_br.results[0])
                else:
                    acc = _pick(0)
                    for pos in range(1, ranks):
                        acc = b.fadd(acc, _pick(pos))
                    out_lanes.append(acc)
            b.scf_yield(b.vec_pack(out_lanes, ir_ty))

    return branch.results[0]


@dataclass(frozen=True)
class _SdmaProducerParams:
    dev_comm: Value
    window: Value
    counts: Value
    rank: Value
    enabled: Value


@dataclass(frozen=True)
class SdmaProducerHook:
    """Build-time compute+communication producer hook for GEMM builders.

    Attached via the ``_comm_hook`` side-channel (matching ``_fused_epilogue``)
    so GEMM builders emit chunk-major M-tile rotation, write-through stores,
    and per-chunk SDMA completion natively in one pass with zero post-build IR
    rewriting.
    """

    ranks: int
    rows_per_owner: int
    chunks_per_owner: int
    tiles_per_chunk: int
    m_tiles: int
    input_off: int
    recv_off: int
    slice_bytes: int
    counter_stride: int = 32
    write_through: bool = True
    enable_put: bool = True
    remote_signal: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.remote_signal, bool):
            raise TypeError(
                f"SdmaProducerHook.remote_signal must be bool, got {type(self.remote_signal).__name__}"
            )
        if self.enable_put and not self.write_through:
            raise ValueError(
                "SdmaProducerHook requires write_through=True when enable_put=True "
                "so producer stores are visible to SDMA before in-kernel puts"
            )

    @property
    def store_ordering(self) -> str | None:
        return "monotonic" if self.write_through else None

    def declare_params(self, b: IRBuilder) -> _SdmaProducerParams:
        return _SdmaProducerParams(
            dev_comm=b.param("dev_comm", I64),
            window=b.param("window", I64),
            counts=b.param("counts", PtrType(I32, "global")),
            rank=b.param("rank", I32),
            enabled=b.param("enabled", I32),
        )

    def emit_m_tile(
        self, b: IRBuilder, bid_y: Value, params: _SdmaProducerParams
    ) -> Value:
        _, _, rotated = emit_chunk_major_schedule(
            b,
            bid_y,
            params.rank,
            ranks=self.ranks,
            rows_per_owner=self.rows_per_owner,
            chunks_per_owner=self.chunks_per_owner,
            m_tiles=self.m_tiles,
        )
        return rotated

    def emit_completion(self, b: IRBuilder, params: _SdmaProducerParams) -> None:
        emit_sdma_completion_epilogue(
            b,
            dev_comm=params.dev_comm,
            window=params.window,
            counts=params.counts,
            rank_val=params.rank,
            enabled=params.enabled,
            ranks=self.ranks,
            rows_per_owner=self.rows_per_owner,
            chunks_per_owner=self.chunks_per_owner,
            tiles_per_chunk=self.tiles_per_chunk,
            m_tiles=self.m_tiles,
            input_off=self.input_off,
            recv_off=self.recv_off,
            slice_bytes=self.slice_bytes,
            counter_stride=self.counter_stride,
            enable_put=self.enable_put,
            remote_signal=self.remote_signal,
        )


@dataclass(frozen=True)
class _AllGatherConsumerParams:
    dev_comm: Value
    window: Value
    rank: Value


@dataclass(frozen=True)
class AllGatherConsumerHook:
    """Build-time self-first chunk-pipelined AllGather consumer hook for GEMM.

    Maps ``block_id_y`` so the local panel (``owner == rank``) executes first
    with zero wait while SDMA delivers remote panels in the background; remote
    tiles wait on ``comm.wait_signal`` for their ``(owner, chunk)`` and track
    per-owner workgroup completion to publish a receiver-completed epoch
    acknowledgement back to each remote sender before that panel slot can be
    reused on the next iteration.
    """

    ranks: int
    rows_per_owner: int
    chunks_per_owner: int
    tiles_per_owner: int = 0
    gen_off: int = 2048
    ack_off: int = 1536
    done_off: int = 2304
    sig_off: int = 2560
    queue_id: int = 0

    def __post_init__(self) -> None:
        if (
            isinstance(self.queue_id, bool)
            or not isinstance(self.queue_id, int)
            or self.queue_id < 0
        ):
            raise ValueError(
                f"AllGatherConsumerHook queue_id must be a non-negative int, got {self.queue_id!r}"
            )
        if (
            not _is_pow2(self.ranks)
            or self.ranks < 2
            or not _is_pow2(self.chunks_per_owner)
        ):
            raise ValueError(
                f"AllGatherConsumerHook requires power-of-two ranks={self.ranks} "
                f"and chunks_per_owner={self.chunks_per_owner}"
            )
        if self.rows_per_owner <= 0 or self.rows_per_owner % self.chunks_per_owner != 0:
            raise ValueError(
                f"AllGatherConsumerHook requires positive rows_per_owner={self.rows_per_owner} "
                f"divisible by chunks_per_owner={self.chunks_per_owner}"
            )
        if self.tiles_per_owner <= 0:
            raise ValueError(
                f"AllGatherConsumerHook requires tiles_per_owner > 0, got {self.tiles_per_owner}"
            )
        regions = [
            ("gen_off", self.gen_off, 8, 8),
            ("ack_off", self.ack_off, 8 * self.ranks, 8),
            ("done_off", self.done_off, 4 * self.ranks, 4),
            ("sig_off", self.sig_off, 16, 8),
        ]
        intervals: list[tuple[int, int, str]] = []
        for fname, start, size, align in regions:
            if start < 0 or start % align != 0:
                raise ValueError(
                    f"AllGatherConsumerHook {fname}={start} must be non-negative and {align}-byte aligned"
                )
            intervals.append((start, start + size, fname))
        intervals.sort()
        for i in range(len(intervals) - 1):
            s0, e0, n0 = intervals[i]
            s1, e1, n1 = intervals[i + 1]
            if e0 > s1:
                raise ValueError(
                    f"AllGatherConsumerHook {n0} [{s0}, {e0}) overlaps {n1} [{s1}, {e1})"
                )

    @property
    def store_ordering(self) -> str | None:
        return None

    def declare_params(self, b: IRBuilder) -> _AllGatherConsumerParams:
        return _AllGatherConsumerParams(
            dev_comm=b.param("dev_comm", I64),
            window=b.param("window", I64),
            rank=b.param("rank", I32),
        )

    def _decode_owner_chunk_mtile(
        self, b: IRBuilder, bid_y: Value, rank_val: Value
    ) -> tuple[Value, Value, Value]:
        c = b.const_i32
        if self.chunks_per_owner > 1:
            rows_per_chunk = self.rows_per_owner // self.chunks_per_owner
            is_self = b.cmp_lt(bid_y, c(self.rows_per_owner))
            rem_by = b.sub(bid_y, c(self.rows_per_owner))
            band_rows = (self.ranks - 1) * rows_per_chunk
            c_id_rem = b.div(rem_by, c(band_rows))
            rem = b.mod(rem_by, c(band_rows))
            peer_step = b.div(rem, c(rows_per_chunk))
            local_r_rem = b.mod(rem, c(rows_per_chunk))
            owner_rem = b.land(
                b.add(b.add(rank_val, c(1)), peer_step), c(self.ranks - 1)
            )

            self_c_id = b.div(bid_y, c(rows_per_chunk))
            self_local_r = b.mod(bid_y, c(rows_per_chunk))

            owner = b.select(is_self, rank_val, owner_rem)
            chunk_id = b.select(is_self, self_c_id, c_id_rem)
            local_r = b.select(is_self, self_local_r, local_r_rem)
            m_tile = b.add(
                b.mul(owner, c(self.rows_per_owner)),
                b.add(b.mul(chunk_id, c(rows_per_chunk)), local_r),
            )
            return owner, chunk_id, m_tile
        step = b.div(bid_y, c(self.rows_per_owner))
        local_r = b.mod(bid_y, c(self.rows_per_owner))
        owner = b.land(b.add(rank_val, step), c(self.ranks - 1))
        chunk_id = c(0)
        m_tile = b.add(b.mul(owner, c(self.rows_per_owner)), local_r)
        return owner, chunk_id, m_tile

    def emit_m_tile(
        self, b: IRBuilder, bid_y: Value, params: _AllGatherConsumerParams
    ) -> Value:
        if (
            not _is_pow2(self.ranks)
            or self.ranks < 2
            or not _is_pow2(self.chunks_per_owner)
        ):
            raise ValueError(
                f"AllGatherConsumerHook requires power-of-two ranks={self.ranks} "
                f"and chunks_per_owner={self.chunks_per_owner}"
            )
        if self.tiles_per_owner <= 0:
            raise ValueError(
                f"AllGatherConsumerHook requires tiles_per_owner > 0, got {self.tiles_per_owner}"
            )
        c, c64 = b.const_i32, b.const_i64
        rank_val = params.rank
        owner, chunk_id, m_tile = self._decode_owner_chunk_mtile(b, bid_y, rank_val)

        with b.scf_if(b.cmp_ne(owner, rank_val)):
            with b.scf_if(b.cmp_eq(b.thread_id_x(), c(0))):
                sig_ptr = b.comm_local_ptr(params.window, c64(self.sig_off), I64)
                sig_base = b.global_load_i64(sig_ptr, c(0), align=8)
                if self.chunks_per_owner > 1:
                    expected = b.add_nuw(
                        sig_base,
                        b.add_nuw(b.zext(chunk_id, I64), c64(1)),
                    )
                else:
                    expected = b.add_nuw(sig_base, c64(1))
                b.comm_wait_signal(params.dev_comm, owner, c(self.queue_id), expected)
            b.sync(fence="workgroup")
        return m_tile

    def emit_completion(self, b: IRBuilder, params: _AllGatherConsumerParams) -> None:
        c, c64 = b.const_i32, b.const_i64
        b.sync(fence="workgroup")
        owner, _, _ = self._decode_owner_chunk_mtile(b, b.block_id_y(), params.rank)
        is_remote_lane0 = b.land(
            b.cmp_ne(owner, params.rank), b.cmp_eq(b.thread_id_x(), c(0))
        )
        with b.scf_if(is_remote_lane0):
            b.fence(scope="agent", ordering="release")
            done_ptr = b.comm_local_ptr(params.window, c64(self.done_off), I32)
            prev = b.global_atomic_add(done_ptr, owner, c(1), ordering="monotonic")
            with b.scf_if(b.cmp_eq(prev, c(self.tiles_per_owner - 1))):
                b.fence(scope="agent", ordering="acquire")
                b.global_store(done_ptr, owner, c(0), align=4, ordering="monotonic")
                gen_ptr = b.comm_local_ptr(params.window, c64(self.gen_off), I64)
                cur_gen = b.global_load_i64(gen_ptr, c(0), align=8)
                ack_peer_ptr = b.comm_peer_ptr(
                    params.window, owner, c64(self.ack_off), I64
                )
                b.global_store(
                    ack_peer_ptr,
                    params.rank,
                    cur_gen,
                    align=8,
                    ordering="release",
                )
        b.sync(fence="workgroup")
