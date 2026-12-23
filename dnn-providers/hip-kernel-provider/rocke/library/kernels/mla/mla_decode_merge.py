# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Merge kernel of the MLA decode family (arch neutral: gfx942 and gfx950).

Combines the per-split partials of :mod:`kernels.mla._mla_decode_common` into the
final output. For one (batch row, head) it reads the row's partial slots
(``part_o`` ``[slots, H, 512]`` in f32 or, with ``partial_dtype="bf16"``, bf16, each
``O`` normalised by its own ``l``; ``part_lse`` f32 ``[slots, H]``, natural log,
``sm_scale`` applied) and writes::

    M   = max_i lse_i
    w_i = exp(lse_i - M)                  (0 for a slot with lse == -inf)
    out = sum_i w_i * O_i / sum_i w_i      -> bf16
    lse = M + ln(sum_i w_i)                (-inf when every slot is empty)

A slot with ``lse == -inf`` is an empty split: its ``part_o`` was never written
and is not used (it may hold NaN bits). A batch row with no mass at all gives
``out = 0``, ``lse = -inf``.

**Routes.** Route split: the row's slots are ``batch * S + i``, ``i < S``
(``num_splits`` = ``S``). Route streamk (``num_splits`` = ``P``, ``block_n`` is a
build parameter): the kernel recomputes the row's tile prefix from ``kv_indptr``
(one scalar pass over the rows, as the main kernel does), finds the owners
``pf`` / ``pl`` of its first and last tile
(:func:`kernels.mla._mla_decode_common.stream_owner`) and merges the slots
``{2 * pf + 1} U {2 * p : pf < p <= pl, tile range of p non-empty}``. A row that
one workgroup covered whole (``pf == pl``, or a row of length 0) was written by
the main kernel directly: the merge workgroups of such rows exit without a store.

**Launch.** Grid ``(H, B, 2)``: one workgroup per (head, batch row, half of the
512 dims), ``slot_waves`` waves (default 4) per workgroup. Within a workgroup

* every wave computes the row's ``M`` and ``sum w`` itself (slots spread over the
  64 lanes, two wave reductions; the ``lse`` reads hit the cache), so no
  workgroup-wide exchange is needed before the main loop;
* the waves take disjoint slots (wave ``k`` slots ``k, k + W, k + 2W, ...``); a
  lane owns 4 consecutive dims (one 16 B load per slot, 1 KiB per wave), the loop
  is unrolled four slots deep so the loads overlap, and the weights are the
  normalised ``w_i / sum w``;
* the per-wave accumulators are summed through LDS and stored as bf16.

So the slot loop is parallel across waves and pipelined within a wave, and
``2 * H * B`` workgroups fill the GPU at ``B = 1``. The kernel is launched only
when some batch is split (``S > 1`` / ``P > 1``).

``part_o`` is indexed with 32-bit element offsets: :func:`merge_index_extent_ok`
tells the host when ``slots * H * 512`` would overflow.
"""

from __future__ import annotations

from collections.abc import Callable

from rocke.core.ir import BF16, F32, IRBuilder, KernelDef, Value
from rocke.helpers.spec import SignatureBuilder

from kernels.mla._mla_decode_common import (
    ARCHS,
    LOG2E,
    PARTIAL_DTYPES,
    ROUTES,
    V_DIM,
    DecodeArg,
    declare_args,
)

__all__ = [
    "MLA_DECODE_MERGE_ARGS",
    "mla_decode_merge_args",
    "DIM_SPLITS",
    "DEFAULT_SLOT_WAVES",
    "mla_decode_merge_signature",
    "mla_decode_merge_name",
    "supports_mla_decode_merge",
    "build_mla_decode_merge",
    "mla_decode_merge_grid",
    "mla_decode_merge_block",
    "merge_index_extent_ok",
]

WAVE_SIZE = 64
# Dims per lane: one dwordx4 load per slot.
LANE_DIMS = 4
# Each workgroup covers one half of the 512 dims: WAVE_SIZE * LANE_DIMS = 256.
HALF_DIMS = WAVE_SIZE * LANE_DIMS
DIM_SPLITS = V_DIM // HALF_DIMS
DEFAULT_SLOT_WAVES = 4
# Slots a wave loads before it accumulates (independent 16 B loads in flight).
UNROLL = 4
_LN2 = 0.6931471805599453
_INT32_MAX = (1 << 31) - 1


def mla_decode_merge_args(partial_dtype: str = "f32") -> tuple[DecodeArg, ...]:
    """ABI of the merge kernel; ``part_o`` has the dtype ``partial_dtype``."""
    if partial_dtype not in PARTIAL_DTYPES:
        raise ValueError(
            f"partial_dtype={partial_dtype!r}, expected one of {PARTIAL_DTYPES}"
        )
    return (
        DecodeArg("part_o", partial_dtype, "in"),
        DecodeArg("part_lse", "f32", "in"),
        DecodeArg("kv_indptr", "i32", "index"),
        DecodeArg("out", "bf16", "out"),
        DecodeArg("lse", "f32", "out"),
        DecodeArg("num_batches", "i32", "scalar"),
        DecodeArg("num_splits", "i32", "scalar"),
    )


#: The ABI of the merge kernel with f32 partials (the default).
MLA_DECODE_MERGE_ARGS: tuple[DecodeArg, ...] = mla_decode_merge_args("f32")


def mla_decode_merge_signature(partial_dtype: str = "f32") -> list[dict]:
    """Host launch signature (kernarg packing) of the merge kernel."""
    sig = SignatureBuilder()
    for a in mla_decode_merge_args(partial_dtype):
        if a.role == "scalar":
            sig.scalar(a.name, a.dtype)
        else:
            sig.ptr(a.name, a.dtype)
    return sig.build()


def mla_decode_merge_name(
    arch: str,
    num_heads: int,
    route: str = "split",
    slot_waves: int = DEFAULT_SLOT_WAVES,
    block_n: int | None = None,
    partial_dtype: str = "f32",
) -> str:
    """Stable kernel symbol; encodes ``slot_waves`` (when not the default), a non-f32 ``partial_dtype``
    and, for streamk, ``block_n``."""
    name = f"mla_decode_merge_{route}_{arch}_h{num_heads}"
    if route == "streamk":
        name += f"_bn{block_n}"
    if partial_dtype != "f32":
        name += f"_p{partial_dtype}"
    return name if slot_waves == DEFAULT_SLOT_WAVES else f"{name}_sw{slot_waves}"


def supports_mla_decode_merge(
    arch: str,
    num_heads: int,
    route: str = "split",
    slot_waves: int = DEFAULT_SLOT_WAVES,
    block_n: int | None = None,
    partial_dtype: str = "f32",
) -> tuple[bool, str]:
    """Admission of a merge configuration with a reason."""
    if arch not in ARCHS:
        return False, f"arch {arch!r} is not one of {ARCHS}"
    if partial_dtype not in PARTIAL_DTYPES:
        return False, f"partial_dtype {partial_dtype!r} is not one of {PARTIAL_DTYPES}"
    if route not in ROUTES:
        return False, f"route {route!r} is not one of {ROUTES}"
    if route == "streamk" and (block_n is None or block_n <= 0 or block_n % 16):
        return (
            False,
            f"route streamk needs block_n, a positive multiple of 16 (got {block_n})",
        )
    if num_heads <= 0 or num_heads % 16:
        return False, f"num_heads={num_heads} must be a positive multiple of 16"
    if slot_waves not in (1, 2, 4, 8):
        return False, f"slot_waves={slot_waves} must be 1, 2, 4 or 8"
    return True, "supported"


def merge_index_extent_ok(num_heads: int, slots: int) -> bool:
    """True when ``slots * num_heads * 512`` partial elements fit 32-bit offsets."""
    return slots * num_heads * V_DIM <= _INT32_MAX


def _streamk_slots(
    b: IRBuilder, p: dict[str, Value], batch: Value, bn: int, lane: Value
) -> tuple[Value, Callable[[Value], tuple[Value, Value]], Value]:
    """Route-streamk slot walk: ``(needs_merge, slot_of, n)``.

    ``slot_of(i)`` -> ``(slot, live)`` for ``i < n``; ``live`` is false for a
    workgroup with an empty tile range, whose slot holds nothing.

    The row prefix (``tb``: tiles of the rows before ``batch``; ``total``: tiles of all rows) is
    summed 64 rows at a time: lane ``l`` of chunk ``c`` takes row ``64 c + l`` and two integer wave
    reductions add the lanes up, so the scan is ``ceil(B / 64)`` steps, not ``B`` dependent scalar loads.
    """
    c0, one, two = b.const_i32(0), b.const_i32(1), b.const_i32(2)
    bn_c = b.const_i32(bn)
    P = p["num_splits"]
    nb = p["num_batches"]
    wave_c = b.const_i32(WAVE_SIZE)
    chunks = b.div(b.add(nb, b.const_i32(WAVE_SIZE - 1)), wave_c)
    scan = b.scf_for_iter(
        c0, chunks, one, [("mg_t", c0), ("mg_tb", c0)], iv_name="mg_c"
    )
    with scan as (c, (t_run, tb_run)):
        row = b.add(b.mul(c, wave_c), lane)
        valid = b.cmp_lt(row, nb)
        r_ld = b.select(valid, row, c0)
        lo = b.global_load_i32(p["kv_indptr"], r_ld)
        hi = b.global_load_i32(p["kv_indptr"], b.add(r_ld, one))
        tiles = b.select(valid, b.div(b.sub(b.add(b.sub(hi, lo), bn_c), one), bn_c), c0)
        before = b.select(b.cmp_lt(row, batch), tiles, c0)
        b.scf_yield(
            b.add(t_run, b.wave_reduce(tiles, "add")),
            b.add(tb_run, b.wave_reduce(before, "add")),
        )
    total, tb = scan.results
    row_lo = b.global_load_i32(p["kv_indptr"], batch)
    row_hi = b.global_load_i32(p["kv_indptr"], b.add(batch, one))
    nt = b.div(b.sub(b.add(b.sub(row_hi, row_lo), bn_c), one), bn_c)
    has_tiles = b.cmp_gt(nt, c0)
    total_safe = b.select(b.cmp_gt(total, c0), total, one)

    def owner(x: Value) -> Value:
        num = b.add(b.mul(b.add(x, one), P), b.sub(total_safe, one))
        return b.sub(b.div(num, total_safe), one)

    last = b.select(has_tiles, b.sub(b.add(tb, nt), one), c0)
    pf = owner(tb)
    pl = owner(last)
    needs = b.land(has_tiles, b.cmp_ne(pf, pl))
    n = b.add(b.sub(pl, pf), one)

    def slot_of(i: Value) -> tuple[Value, Value]:
        wg = b.add(pf, i)
        first = b.cmp_eq(i, c0)
        nonempty = b.cmp_gt(
            b.div(b.mul(b.add(wg, one), total_safe), P),
            b.div(b.mul(wg, total_safe), P),
        )
        slot = b.add(b.mul(wg, two), b.select(first, one, c0))
        return slot, b.lor(first, nonempty)

    return needs, slot_of, n


def build_mla_decode_merge(
    arch: str,
    num_heads: int,
    route: str = "split",
    *,
    slot_waves: int = DEFAULT_SLOT_WAVES,
    block_n: int | None = None,
    partial_dtype: str = "f32",
) -> KernelDef:
    """Build the merge kernel (see the module docstring for the contract)."""
    ok, why = supports_mla_decode_merge(
        arch, num_heads, route, slot_waves, block_n, partial_dtype
    )
    if not ok:
        raise ValueError(why)
    H = num_heads
    W = slot_waves
    threads = WAVE_SIZE * W
    o_bf16 = partial_dtype == "bf16"

    b = IRBuilder(
        mla_decode_merge_name(arch, num_heads, route, W, block_n, partial_dtype)
    )
    b.kernel.attrs["max_workgroup_size"] = threads
    p = declare_args(b, mla_decode_merge_args(partial_dtype), index_noalias=True)

    head = b.block_id_x()
    batch = b.block_id_y()
    half = b.block_id_z()
    tid = b.thread_id_x()
    wave = b.div(tid, b.const_i32(WAVE_SIZE)) if W > 1 else b.const_i32(0)
    lane = b.mod(tid, b.const_i32(WAVE_SIZE)) if W > 1 else tid

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    cH = b.const_i32(H)
    neg_inf = b.const_f32(float("-inf"))
    zero_f = b.const_f32(0.0)
    log2e = b.const_f32(LOG2E)
    dim0 = b.add(
        b.mul(half, b.const_i32(HALF_DIMS)), b.mul(lane, b.const_i32(LANE_DIMS))
    )
    o_slot_stride = b.const_i32(H * V_DIM)
    o_row0 = b.add(b.mul(head, b.const_i32(V_DIM)), dim0)

    def combine(
        slot_of: Callable[[Value], tuple[Value, Value | None]], n: Value
    ) -> None:
        """Wave-level stats, slot-parallel accumulation, LDS reduction, bf16 / lse stores."""

        def lse_at(i: Value) -> tuple[Value, Value]:
            slot, live = slot_of(i)
            lse_i = b.global_load_f32(p["part_lse"], b.add(b.mul(slot, cH), head))
            if live is not None:
                lse_i = b.select(live, lse_i, neg_inf)
            return slot, lse_i

        def lane_slot(c: Value) -> tuple[Value, Value, Value]:
            """Slot ordinal ``c * 64 + lane``, clamped in range, and its validity."""
            i = b.add(b.mul(c, b.const_i32(WAVE_SIZE)), lane)
            valid = b.cmp_lt(i, n)
            return b.select(valid, i, c0), valid, i

        chunks = b.div(b.add(n, b.const_i32(WAVE_SIZE - 1)), b.const_i32(WAVE_SIZE))

        group = b.const_i32(UNROLL * W)
        iters = b.div(b.add(n, b.const_i32(UNROLL * W - 1)), group)

        def load_group(g: Value) -> list[tuple[Value, Value, Value]]:
            """Issue the loads of the UNROLL slots wave ``wave`` takes in group ``g``:
            ``(valid, lse_i, o_i)`` per slot. None depends on the row statistics."""
            items = []
            for u in range(UNROLL):
                i = b.add(b.add(b.mul(g, group), b.const_i32(u * W)), wave)
                valid = b.cmp_lt(i, n)
                slot, lse_i = lse_at(b.select(valid, i, c0))
                o_idx = b.add(o_row0, b.mul(slot, o_slot_stride))
                if o_bf16:
                    raw = b.global_load_vN(p["part_o"], o_idx, BF16, LANE_DIMS, align=8)
                    o_i = b.vec_pack(
                        [
                            b.cast_to_f32(b.vec_extract(raw, k))
                            for k in range(LANE_DIMS)
                        ],
                        F32,
                    )
                else:
                    o_i = b.global_load_vN(p["part_o"], o_idx, F32, LANE_DIMS, align=16)
                items.append((valid, lse_i, o_i))
            return items

        def accumulate(items, acc, m_safe: Value, inv_l: Value) -> Value:
            """``acc += w_i * O_i`` over a loaded group (an empty slot adds nothing)."""
            for valid, lse_i, o_i in items:
                wt = b.fmul(b.exp2_fast(b.fmul(b.fsub(lse_i, m_safe), log2e)), inv_l)
                wt = b.select(valid, wt, zero_f)
                new = b.vector_fma(o_i, b.vector_splat(wt, LANE_DIMS), acc)
                acc = b.select(b.fcmp("ogt", wt, zero_f), new, acc)
            return acc

        # Group 0 of the slot loop is issued before the row statistics: its loads do not
        # depend on them, so the lse and part_o reads share one memory round trip.
        first = load_group(c0)

        # ---- row statistics, one pass: M = max over the slots (-inf slots do not count)
        # and l = sum w_i, kept relative to the running max (rescaled when it grows) ----
        stat_loop = b.scf_for_iter(
            c0, chunks, c1, [("m_run", neg_inf), ("l_run", zero_f)], iv_name="c_stat"
        )
        with stat_loop as (c, (m_run, l_run)):
            ic, valid, _i = lane_slot(c)
            _slot, lse_i = lse_at(ic)
            lse_v = b.select(valid, lse_i, neg_inf)
            m_new = b.fmax(m_run, b.wave_reduce(lse_v, "fmax"))
            # A row of empty slots has M = -inf; shift by 0 so exp2(-inf) = 0 stays defined.
            m_sh = b.select(b.fcmp("ogt", m_new, neg_inf), m_new, zero_f)
            w = b.exp2_fast(b.fmul(b.fsub(lse_v, m_sh), log2e))
            keep = b.exp2_fast(b.fmul(b.fsub(m_run, m_sh), log2e))
            b.scf_yield(m_new, b.fadd(b.fmul(l_run, keep), b.wave_reduce(w, "fadd")))
        m_max, l_sum = stat_loop.results
        m_safe = b.select(b.fcmp("ogt", m_max, neg_inf), m_max, zero_f)
        has_mass = b.fcmp("ogt", l_sum, zero_f)
        inv_l = b.select(has_mass, b.rcp(l_sum), zero_f)

        # ---- slot loop: wave k takes slots k, k + W, ...; UNROLL slots per group ----
        acc = accumulate(first, b.zero_vec_f32(LANE_DIMS), m_safe, inv_l)
        acc_loop = b.scf_for_iter(c1, iters, c1, [("acc_run", acc)], iv_name="g")
        with acc_loop as (g, (acc_run,)):
            b.scf_yield(accumulate(load_group(g), acc_run, m_safe, inv_l))
        acc = acc_loop.results[0]

        # ---- cross-wave reduction through LDS, bf16 store ----
        lds = b.smem_alloc_f32([W * HALF_DIMS], name_hint="mrg_acc")
        b.smem_store_vN_f32(
            lds,
            [
                b.add(
                    b.mul(wave, b.const_i32(HALF_DIMS)),
                    b.mul(lane, b.const_i32(LANE_DIMS)),
                )
            ],
            acc,
            LANE_DIMS,
        )
        b.sync()
        out_row = b.mul(b.add(b.mul(batch, cH), head), b.const_i32(V_DIM))
        for r in range((HALF_DIMS + threads - 1) // threads):
            d = b.add(tid, b.const_i32(r * threads))

            def store_dim(d=d) -> None:
                total = None
                for k in range(W):
                    v = b.vec_extract(
                        b.smem_load_vN_f32(
                            lds, b.add(d, b.const_i32(k * HALF_DIMS)), n=1
                        ),
                        0,
                    )
                    total = v if total is None else b.fadd(total, v)
                idx = b.add(out_row, b.add(b.mul(half, b.const_i32(HALF_DIMS)), d))
                b.global_store(p["out"], idx, b.cast_f32_to(total, BF16), align=2)

            if (r + 1) * threads <= HALF_DIMS:
                store_dim()
            else:
                with b.scf_if(b.cmp_lt(d, b.const_i32(HALF_DIMS))):
                    store_dim()

        # lse is identical in every workgroup of the row; half 0 writes it, from one thread.
        lse_val = b.select(
            has_mass,
            b.fadd(
                m_safe,
                b.fmul(
                    b.log2(b.select(has_mass, l_sum, b.const_f32(1.0))),
                    b.const_f32(_LN2),
                ),
            ),
            neg_inf,
        )
        with b.scf_if(b.land(b.cmp_eq(half, c0), b.cmp_eq(tid, c0))):
            b.global_store(p["lse"], b.add(b.mul(batch, cH), head), lse_val, align=4)

    if route == "split":
        S = p["num_splits"]
        slot0 = b.mul(batch, S)
        combine(lambda i: (b.add(slot0, i), None), S)
    else:
        needs, slot_of, n = _streamk_slots(b, p, batch, block_n, lane)
        with b.scf_if(needs):
            combine(slot_of, n)
    return b.kernel


def mla_decode_merge_grid(num_heads: int, num_batches: int) -> tuple[int, int, int]:
    """Grid of the merge kernel: ``(H, B, 2)``."""
    return (num_heads, num_batches, DIM_SPLITS)


def mla_decode_merge_block(
    slot_waves: int = DEFAULT_SLOT_WAVES,
) -> tuple[int, int, int]:
    """Workgroup size of the merge kernel: ``(64 * slot_waves, 1, 1)``."""
    return (WAVE_SIZE * slot_waves, 1, 1)
