# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`atom_attn_fwd_gfx950`: the gfx950 attention-forward kernel from atoms (AICK-3607, F8 steps 6 and 7).

Re-expresses `build_attention_dense` of `library/kernels/gfx950/attention_dense.py` (grid body) for one
configuration: fp16, head size 128, `block_n` 64, `block_m` 256 (8 waves), one CTA per work item, shape as
kernel parameters, causal or not, no sliding window, no sinks, no LSE. The control stays unchanged.

The control has two levels of placement knobs:

| Level | Control spec                                                                               |
|-------|--------------------------------------------------------------------------------------------|
| A     | `lazy_rescale=False`, `pv_sched_group_template=False`, `pv_sched_fence=False`, `pv_priority=0`, `causal_diag_split=False` |
| B     | the defaults (lazy rescale, scheduling hints, PV priority, diagonal split)                |

This module builds level A. The frame is the gfx950 lag ring: QK of tile `j`, the softmax, and the PV of
tile `j - 1` with the `exp2` of tile `j` in the shadow of the PV MFMA.

| Part                       | Atom                                                              |
|----------------------------|-------------------------------------------------------------------|
| grid decode                | `HeadTileMap`                                                     |
| K tile, V tile in LDS      | `LdsTile` with row pad 8 and 32; `lds_tile_buffer` with 2 slots   |
| K and V global to LDS      | `AsyncLdsRowCopy` (one row per DMA op, ring slot offset)           |
| ring, waits, barriers      | `LagRing`, `SyncLedger.wait_keeping`                              |
| Q to registers             | `G2R.emit_global`                                                 |
| QK and PV MFMA 32x32x16    | `MmaAtom`                                                         |
| V as the PV operand        | `MmaOperandTrReader32` (two `ds_read_b64_tr_b16`)                 |
| P as the PV operand        | `AccToOperand` with the K order `k_swap23`                         |
| mask, loop end             | `CausalMask`                                                      |
| max, exp, sum, rescale     | `OnlineSoftmax` (`scale_at="max"`: the scale folds into the exp)  |
| exp in the PV MFMA shadow  | `MmaStream`                                                       |
| O store                    | `GroupStore`                                                      |

Tuning facts of the control, copied here: `waves_per_eu` 2; K row pad 8, V row pad 32; `LOOP_KEEP` 2 (the
loop top leaves 2 DMA operations in flight); `exp2_fast`; PV loop with the dim tile outermost; 2 `exp2` per
PV MFMA.
"""

from __future__ import annotations

from rocke.tiling.budget import checked_budget
from rocke.tiling.copy import (
    G2R,
    AsyncLdsRowCopy,
    MmaOperandTrReader32,
    _k_swap23_int,
)
from rocke.tiling.epilogue import AccLayout, GroupStore
from rocke.tiling.grid import HeadTileMap
from rocke.tiling.lds_tile import lds_addresses, lds_tile_buffer, make_lds_tile
from rocke.tiling.mma_atom import AccToOperand, MmaAtom
from rocke.tiling.pipeline import KLoop, LagRing, MmaStream
from rocke.tiling.predicate import CausalMask
from rocke.tiling.softmax import OnlineSoftmax
from rocke.tiling.sync import SyncLedger

D = 128  # head size
BN = 64  # keys per KV tile
BLOCK_M = 256  # queries per CTA
WAVES = BLOCK_M // 32
LOG2E = 1.4426950408889634
K_ROW_PAD = 8  # elements; K tile pitch 136
V_ROW_PAD = 32  # elements; V tile pitch 160
SLOTS = 2
LOOP_KEEP = 2  # DMA operations left in flight at the top of a trip
MASK_FILL = -(2.0**99)  # gfx950 masks the raw scores, before the scale


def _head_map(B: int, Sq: int, Hq: int, Hkv: int, causal: bool) -> HeadTileMap:
    return HeadTileMap(
        "bt_hkv_minor" if causal else "qb_minor",
        blocks=Sq // BLOCK_M,
        heads_q=Hq,
        heads_kv=Hkv,
        batch=B,
        reverse=causal,
    )


def attn_grid(B: int, Sq: int, Hq: int, Hkv: int, causal: bool):
    """The launch grid; the block is `(512, 1, 1)`."""
    return _head_map(B, Sq, Hq, Hkv, causal).grid()


@checked_budget
def build_atom_attn_fwd_gfx950(
    B: int,
    Sq: int,
    Skv: int,
    Hq: int,
    Hkv: int,
    *,
    arch: str = "gfx950",
    causal: bool = False,
    waves_per_eu: int = 2,
    block_align: int = 0,
):
    """Build the level A kernel. Returns `(kernel, grid)`. Parameters as `build_atom_attn_fwd`.

    **block_align**: start every basic block (so the hot loop) at this byte alignment (`-align-all-blocks`;
    0: the compiler default, as the control). The loop start address changes the throughput by about 1 %.
    """
    from rocke.core.ir import F16, F32, I32, IRBuilder, PtrType

    if arch != "gfx950":
        raise NotImplementedError("atom_attn_fwd_gfx950 is the gfx950 kernel")
    if Sq % BLOCK_M or Skv % BN:
        raise ValueError(f"Sq must be a multiple of {BLOCK_M} and Skv of {BN}")
    if Hkv <= 0 or Hq % Hkv:
        raise ValueError(f"{Hq} query heads are not a multiple of {Hkv}")
    dtype = F16
    n_threads = WAVES * 64

    mma = MmaAtom(arch, F16, F16, F32, (32, 32, 16), (32, 32))
    acc = AccLayout.for_atom(mma)
    d_tiles, n_sub = D // 32, BN // 32
    k_steps, kk_steps = D // 16, BN // 16
    softmax = OnlineSoftmax(acc, scale_at="max", exp="fast", scale_positive=True)
    p_feed = AccToOperand(acc, mma, tiles=n_sub, k_perm=_k_swap23_int)
    mask = CausalMask(acc, BN)
    head_map = _head_map(B, Sq, Hq, Hkv, causal)

    k_tile = make_lds_tile(BN, D, dtype, pad=K_ROW_PAD)
    v_tile = make_lds_tile(BN, D, dtype, pad=V_ROW_PAD)
    k_copy = AsyncLdsRowCopy(k_tile, WAVES, arch)
    v_copy = AsyncLdsRowCopy(v_tile, WAVES, arch)
    v_reader = MmaOperandTrReader32(v_tile, arch)
    store = GroupStore(acc, dtype)

    b = IRBuilder(
        f"atom_attn_fwd_d128_bn64_fp16_{'causal' if causal else 'full'}_levelA_{arch}"
    )
    b.kernel.attrs["max_workgroup_size"] = n_threads
    b.kernel.attrs["waves_per_eu"] = waves_per_eu
    if block_align:
        b.kernel.attrs["block_align"] = block_align
    q = b.param(
        "q_ptr", PtrType(dtype, "global"), noalias=True, readonly=True, align=16
    )
    k = b.param(
        "k_ptr", PtrType(dtype, "global"), noalias=True, readonly=True, align=16
    )
    v = b.param(
        "v_ptr", PtrType(dtype, "global"), noalias=True, readonly=True, align=16
    )
    o = b.param(
        "o_ptr", PtrType(dtype, "global"), noalias=True, writeonly=True, align=16
    )
    scale = b.param("scale", F32)
    batch_p, seqlen_q_p, seqlen_kv_p, hq_p, hkv_p = (
        b.param(name, I32)
        for name in (
            "batch",
            "seqlen_q",
            "seqlen_kv",
            "num_query_heads",
            "num_kv_heads",
        )
    )
    c = b.const_i32
    gqa_p = b.div(hq_p, hkv_p)
    stride_q = b.mul(hq_p, c(D))
    stride_k = b.mul(hkv_p, c(D))
    qk_scale = b.fmul(scale, b.const_f32(LOG2E))

    tid = b.thread_id_x()
    wave = b.div(tid, c(64))
    lane = b.mod(tid, c(64))
    lane_m = b.mod(lane, c(32))
    lane_h = b.div(lane, c(32))
    d_base = b.mul(lane_h, c(8))  # K = 16: the lane half picks columns 0 or 8 of a step
    neg_inf = b.const_f32(MASK_FILL)

    runtime = dict(heads_kv=hkv_p, gqa=gqa_p)
    if causal:  # the longest-first order needs the block count
        runtime["blocks"] = b.div(b.add(seqlen_q_p, c(BLOCK_M - 1)), c(BLOCK_M))
    qb, hq, bt = head_map.emit(b, runtime)
    hkv = head_map.kv_head(b, hq, gqa_p)
    q_tok0 = b.add(b.mul(qb, c(BLOCK_M)), b.mul(wave, c(32)))
    q_base = b.add(b.mul(b.mul(bt, seqlen_q_p), stride_q), b.mul(hq, c(D)))
    k_base = b.add(b.mul(b.mul(bt, seqlen_kv_p), stride_k), b.mul(hkv, c(D)))

    k_lds = lds_tile_buffer(b, k_tile, SLOTS, "Klds")
    v_lds = lds_tile_buffer(b, v_tile, SLOTS, "Vlds")
    q_tok = b.add(q_tok0, lane_m)
    q_packs = []
    for ks in range(k_steps):
        col = b.add(c(ks * 16), d_base)
        addr = b.add(b.add(q_base, b.mul(q_tok, stride_q)), col)
        q_packs.append(G2R(16).emit_global(b, q, addr, dtype, align=16))

    zero_soff = c(0)
    (k_lds_addr,) = lds_addresses(b, k_lds)
    (v_lds_addr,) = lds_addresses(b, v_lds)
    kv_bytes = b.mul(b.mul(batch_p, seqlen_kv_p), b.mul(stride_k, c(2)))
    k_rsrc = b.buffer_rsrc(k, kv_bytes)
    v_rsrc = b.buffer_rsrc(v, kv_bytes)
    n_tiles = b.div(seqlen_kv_p, c(BN))
    n_up = mask.last_tile(b, qb, BLOCK_M, n_tiles) if causal else n_tiles

    def parts():
        """The lane terms of the accumulator coordinates, emitted where they are used."""
        return acc.lane_parts(b, lane)

    ledger = SyncLedger(arch)
    ring = LagRing(
        ledger,
        (("K", k_copy.rows_per_wave), ("V", v_copy.rows_per_wave)),
        need="K",
        slots=SLOTS,
        keep=LOOP_KEEP,
    )

    def load(slot, tile):
        """K, then V of `tile` into ring slot `slot` (LDS-DMA)."""
        key0 = b.mul(tile, c(BN))
        k_copy.emit(
            b,
            k_rsrc,
            k_lds_addr,
            wave,
            lane,
            key0,
            k_base,
            stride_k,
            zero_soff,
            k_copy.slot_offset(b, slot),
        )
        v_copy.emit(
            b,
            v_rsrc,
            v_lds_addr,
            wave,
            lane,
            key0,
            k_base,
            stride_k,
            zero_soff,
            v_copy.slot_offset(b, slot),
        )

    def scores(kslot):
        """`S^T` of one KV tile, raw: `[tile][register]`."""
        out = []
        for nsub in range(n_sub):
            a = mma.zero(b)
            krow = b.add(c(nsub * 32), lane_m)
            for ks in range(k_steps):
                col = b.add(c(ks * 16), d_base)
                a = mma(b, k_tile.load(b, k_lds, kslot, krow, col, 8), q_packs[ks], a)
            out.append([b.vec_extract(a, i) for i in range(acc.regs)])
        return out

    def row_sum(values):
        """The in-lane sum of `values` in order, then the cross-lane exchange."""
        total = b.const_f32(0.0)
        for v_ in values:
            total = softmax.sum_reduce.fold(b, total, v_)
        return softmax.sum_reduce.across(b, total)

    def pv(o_acc, p_prev, vslot, between=None):
        """`O^T += V^T P`: the dim tile outermost. `between` is the side work of the MFMA stream."""
        out = list(o_acc)

        def step(dt, kk):
            def run():
                out[dt] = mma(
                    b,
                    v_reader.read(b, v_lds, vslot, lane_h, lane_m, dt, kk),
                    p_prev[kk],
                    out[dt],
                )

            return run

        steps = [step(dt, kk) for dt in range(d_tiles) for kk in range(kk_steps)]
        if between is None:
            for run in steps:
                run()
        else:
            MmaStream(MmaStream.per_step_for(len(steps), len(between))).run(
                steps, between
            )
        return out

    # ---- prologue: tile 0 ----
    first = c(0)
    kslot0 = ring.prologue(b, first, load)
    s0 = scores(kslot0)
    if causal:
        mask.apply(b, s0, parts(), first, q_tok0, neg_inf)
    m0, _alpha0, _skip0 = softmax.step(b, s0, neg_inf, neg_inf, qk_scale)
    neg_m0 = softmax.neg_max(b, m0)
    p0 = [
        [
            softmax.prob(b, s0[t][r], scale=qk_scale, neg_m=neg_m0)
            for r in range(acc.regs)
        ]
        for t in range(n_sub)
    ]
    l0 = row_sum([p0[t][r] for t in range(n_sub) for r in range(acc.regs)])
    o0 = [b.zero_vec_f32(acc.regs) for _ in range(d_tiles)]
    pk0 = p_feed(b, p0, dtype)

    # ---- loop: QK of tile j, PV of tile j - 1 ----
    init = (
        [("m", m0), ("l", l0)]
        + [(f"o{dt}", o0[dt]) for dt in range(d_tiles)]
        + [(f"pk{kk}", pk0[kk]) for kk in range(kk_steps)]
    )
    loop = KLoop.tiles(b, 1, n_up, init, iv_name="nkt", keep_last_barrier=False)
    with loop as (j, carry):
        with ring.loop():
            m_i, l_i = carry[0], carry[1]
            o_acc = list(carry[2 : 2 + d_tiles])
            p_prev = list(carry[2 + d_tiles : 2 + d_tiles + kk_steps])
            kslot, vslot, nslot = ring.slots_of(b, j)
            ring.top(b)
            s = scores(kslot)
            if causal:
                mask.apply(b, s, parts(), j, q_tok0, neg_inf)
            m_new, alpha, _skip = softmax.step(b, s, m_i, neg_inf, qk_scale)
            neg_m = softmax.neg_max(b, m_new)
            p_vals = [[None] * acc.regs for _ in range(n_sub)]

            def exp_of(t, r):
                def run():
                    p_vals[t][r] = softmax.prob(b, s[t][r], scale=qk_scale, neg_m=neg_m)

                return run

            side = [exp_of(t, r) for t in range(n_sub) for r in range(acc.regs)]
            o_acc = pv(o_acc, p_prev, vslot, between=side)
            l_tile = row_sum(
                [p_vals[t][r] for t in range(n_sub) for r in range(acc.regs)]
            )
            l_new = softmax.update_l(b, l_i, alpha, l_tile)
            o_acc = softmax.rescale(b, o_acc, alpha)
            p_packs = p_feed(b, p_vals, dtype)
            ring.bottom(b, j, nslot, load)
        b.scf_yield(m_new, l_new, *o_acc, *p_packs)

    res = loop.results
    l_i = res[1]
    o_acc = list(res[2 : 2 + d_tiles])
    p_prev = list(res[2 + d_tiles : 2 + d_tiles + kk_steps])
    last_vslot = ring.finish(b, n_up)
    o_acc = pv(o_acc, p_prev, last_vslot)

    rcp_l = softmax.finish(b, l_i)
    o_base = b.add(b.mul(b.mul(bt, seqlen_q_p), stride_q), b.mul(hq, c(D)))
    epi_parts = parts()
    qtok = b.add(q_tok0, acc.coords(b, epi_parts, 0)[1])
    row = b.add(o_base, b.mul(qtok, stride_q))
    store.emit(b, o, row, epi_parts, o_acc, rcp_l)
    b.ret()
    return b.kernel, head_map.grid()


_LAUNCHERS: dict = {}


def run_atom_attn_fwd_gfx950_torch(
    *,
    q,
    k,
    v,
    out,
    scale: float,
    causal: bool,
    stream: int = 0,
    arch: str = "gfx950",
    block_align: int = 0,
):
    """Compile (cached) and launch the kernel on torch tensors: `q` and `out` are `[B, Sq, Hq, 128]`,
    `k` and `v` are `[B, Skv, Hkv, 128]`, f16, contiguous. Returns `out`. Host code."""
    from rocke.helpers.compile import compile_kernel
    from rocke.helpers.spec import SignatureBuilder
    from rocke.runtime import KernelLauncher, LaunchConfig

    B, Sq, Hq, _ = q.shape
    Skv, Hkv = k.shape[1], k.shape[2]
    key = (arch, causal) if not block_align else (arch, causal, block_align)
    launcher = _LAUNCHERS.get(key)
    if launcher is None:
        kernel, _grid = build_atom_attn_fwd_gfx950(
            B, Sq, Skv, Hq, Hkv, arch=arch, causal=causal, block_align=block_align
        )
        art = compile_kernel(kernel, arch=arch, backend="python", capture_ir_text=False)
        sig = (
            SignatureBuilder()
            .ptr("q_ptr", "f16")
            .ptr("k_ptr", "f16")
            .ptr("v_ptr", "f16")
            .ptr("o_ptr", "f16")
            .scalar("scale", "f32")
        )
        for name in (
            "batch",
            "seqlen_q",
            "seqlen_kv",
            "num_query_heads",
            "num_kv_heads",
        ):
            sig = sig.scalar(name, "i32")
        launcher = KernelLauncher(
            hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig.build()
        )
        _LAUNCHERS[key] = launcher
    launcher(
        dict(
            q_ptr=q,
            k_ptr=k,
            v_ptr=v,
            o_ptr=out,
            scale=float(scale),
            batch=B,
            seqlen_q=Sq,
            seqlen_kv=Skv,
            num_query_heads=Hq,
            num_kv_heads=Hkv,
        ),
        config=LaunchConfig(
            grid=attn_grid(B, Sq, Hq, Hkv, causal),
            block=(WAVES * 64, 1, 1),
            stream=int(stream),
        ),
    )
    return out
