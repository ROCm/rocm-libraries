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

`AttnPlacement` holds these knobs: `LEVEL_A` and `LEVEL_B` are the two levels. The frame is the gfx950 lag
ring: QK of tile `j`, the softmax, and the PV of tile `j - 1` with the `exp2` of tile `j` in the shadow of the PV
MFMA. Level B adds the lazy rescale (the O and l rescale runs only when a row moves its max by more than a
threshold), the `sched_group_barrier` template of each PV step, the scheduling fence, the PV priority, and for
causal masking the split of the KV loop at the diagonal.

| Part                       | Atom                                                              |
|----------------------------|-------------------------------------------------------------------|
| grid decode                | `HeadTileMap`                                                     |
| K tile, V tile in LDS      | `LdsTile` with row pad 8 and 32; `lds_tile_buffer` with 2 slots   |
| K and V global to LDS      | `AsyncLdsRowCopy` (one row per DMA op, ring slot offset)           |
| ring, waits, barriers      | `LagRing`, `SyncLedger.wait_keeping`                              |
| thread ids, tensor offsets | `WaveLanes`, `HeadMatrix`, `HeadTileMap.query_origin`             |
| Q to registers             | `MmaOperandLoad` (`G2R.emit_global`)                              |
| QK and PV MFMA 32x32x16    | `MmaAtom`; `QkProduct` (the scores of a tile)                     |
| V as the PV operand        | `MmaOperandTrReader32` (two `ds_read_b64_tr_b16`)                 |
| P as the PV operand        | `AccToOperand` with the K order `k_swap23`                         |
| mask, loop end             | `CausalMask`                                                      |
| max, exp, sum, rescale     | `OnlineSoftmax` (`scale_at="max"`: the scale folds into the exp)  |
| exp in the PV MFMA shadow  | `MmaStream`                                                       |
| O store                    | `GroupStore`                                                      |

Tuning facts of the control, copied here: `waves_per_eu` 2; K row pad 8, V row pad 32; `LOOP_KEEP` 2 (the
loop top leaves 2 DMA operations in flight); `exp2_fast`; PV loop with the dim tile outermost; 2 `exp2` per
PV MFMA; `LAZY_THRESHOLD` 8 and `GROUP_DS_READ` 2 (level B).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rocke.tiling.budget import checked_budget
from rocke.tiling.copy import (
    AsyncLdsRowCopy,
    MmaOperandLoad,
    MmaOperandTrReader32,
    _k_swap23_int,
)
from rocke.tiling.epilogue import AccLayout, GroupStore
from rocke.tiling.grid import HeadTileMap, WaveLanes
from rocke.tiling.lds_tile import lds_addresses, lds_tile_buffer, make_lds_tile
from rocke.tiling.mma_atom import AccToOperand, MmaAtom, QkProduct
from rocke.tiling.pipeline import KLoop, LagRing, MmaStream
from rocke.tiling.predicate import CausalMask
from rocke.tiling.scheduling import InstrClass
from rocke.tiling.softmax import OnlineSoftmax
from rocke.tiling.sync import SyncLedger
from rocke.tiling.tensors import HeadMatrix

D = 128  # head size
BN = 64  # keys per KV tile
BLOCK_M = 256  # queries per CTA
WAVES = BLOCK_M // 32
K_ROW_PAD = 8  # elements; K tile pitch 136
V_ROW_PAD = 32  # elements; V tile pitch 160
SLOTS = 2
LOOP_KEEP = 2  # DMA operations left in flight at the top of a trip
MASK_FILL = -(2.0**99)  # gfx950 masks the raw scores, before the scale
LAZY_THRESHOLD = (
    8.0  # level B: a row keeps its max while the tile max is at most this far above it
)
GROUP_DS_READ = (
    2  # level B: DS reads named in the `sched_group_barrier` template of a PV step
)


@dataclass(frozen=True)
class AttnPlacement:
    """The placement decisions of the control (`Gfx950AttentionDenseSpec`), in one value.

    **lazy** is the lazy rescale threshold (`None`: rescale every trip). **sched_groups** names the
    instruction population of each PV step to the scheduler (`sched_group_barrier`). **fence** puts a
    scheduling fence before the PV. **priority** is the wave priority during the PV. **diag_split** (causal
    only) runs the KV tiles below the diagonal in a loop without the mask.
    """

    lazy: Optional[float] = None
    sched_groups: bool = False
    fence: bool = False
    priority: int = 0
    diag_split: bool = False


LEVEL_A = AttnPlacement()
LEVEL_B = AttnPlacement(
    lazy=LAZY_THRESHOLD, sched_groups=True, fence=True, priority=1, diag_split=True
)


SCALE_MIN, SCALE_MAX = (
    2.0**-64,
    16.0,
)  # the range of the control runner; `scale_at="max"` and the mask fill need it


def check_scale(scale: float) -> None:
    """The softmax scale must be in `[2^-64, 16]` (as the control): the fold of the scale into the max and
    the mask fill are valid only for a positive scale of this size."""
    if not SCALE_MIN <= scale <= SCALE_MAX:
        raise ValueError(f"scale must be in [2^-64, 16], got {scale}")


def check_offsets(B: int, Sq: int, Skv: int, Hq: int, Hkv: int) -> None:
    """The kernel uses 32-bit offsets (as the control): K and V must be smaller than 2 GiB in bytes, Q and O
    must have fewer than 2^31 elements."""
    if B * Skv * Hkv * D * 2 >= 2**31:
        raise ValueError(
            f"K and V of {B * Skv * Hkv * D * 2} bytes exceed the 32-bit offsets (2 GiB)"
        )
    if B * Sq * Hq * D >= 2**31:
        raise ValueError(
            f"Q and O of {B * Sq * Hq * D} elements exceed the 32-bit offsets"
        )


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
    placement: AttnPlacement = LEVEL_A,
    waves_per_eu: int = 2,
    block_align: int = 0,
):
    """Build the kernel. Returns `(kernel, grid)`. Parameters as `build_atom_attn_fwd`; **placement** is
    `LEVEL_A` (the control with its placement knobs off) or `LEVEL_B` (the control defaults). The atoms
    refuse a target that lacks an instruction the kernel needs (the transpose read, the LDS-DMA).

    **block_align**: start every basic block (so the hot loop) at this byte alignment (`-align-all-blocks`;
    0: the compiler default, as the control). The loop start address changes the throughput by about 1 %.
    """
    from rocke.core.ir import F16, F32, I32, IRBuilder, PtrType

    if Sq <= 0 or Skv <= 0 or Sq % BLOCK_M or Skv % BN:
        raise ValueError(f"Sq must be a positive multiple of {BLOCK_M} and Skv of {BN}")
    if Hkv <= 0 or Hq % Hkv:
        raise ValueError(f"{Hq} query heads are not a multiple of {Hkv}")
    check_offsets(B, Sq, Skv, Hq, Hkv)
    dtype = F16
    n_threads = WAVES * 64

    mma = MmaAtom(arch, F16, F16, F32, (32, 32, 16), (32, 32))
    acc = AccLayout.for_atom(mma)
    d_tiles, n_sub = D // 32, BN // 32
    k_steps, kk_steps = D // 16, BN // 16
    softmax = OnlineSoftmax(
        acc, scale_at="max", exp="fast", lazy=placement.lazy, scale_positive=True
    )
    p_feed = AccToOperand(acc, mma, tiles=n_sub, k_perm=_k_swap23_int)
    mask = CausalMask(acc, BN)
    head_map = _head_map(B, Sq, Hq, Hkv, causal)
    lanes_of = WaveLanes(half_cols=8)
    tensor = HeadMatrix(D, dtype)

    k_tile = make_lds_tile(BN, D, dtype, pad=K_ROW_PAD)
    v_tile = make_lds_tile(BN, D, dtype, pad=V_ROW_PAD)
    k_copy = AsyncLdsRowCopy(k_tile, WAVES, arch)
    v_copy = AsyncLdsRowCopy(v_tile, WAVES, arch)
    v_reader = MmaOperandTrReader32(v_tile, arch)
    qk = QkProduct(mma, k_tile, n_sub, k_steps, step_elems=16, width=8)
    q_load = MmaOperandLoad(k_steps, step_elems=16, lane_bytes=16, dtype=dtype)
    store = GroupStore(acc, dtype)

    level = (
        "levelB"
        if placement == LEVEL_B
        else "levelA" if placement == LEVEL_A else "custom"
    )
    b = IRBuilder(
        f"atom_attn_fwd_d128_bn64_fp16_{'causal' if causal else 'full'}_{level}_{arch}"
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
    gqa_p = head_map.ratio(b, hq_p, hkv_p)
    stride_q = tensor.token_stride(b, hq_p)
    stride_k = tensor.token_stride(b, hkv_p)
    qk_scale = softmax.log2_scale(b, scale)

    lanes = lanes_of.emit(b, b.thread_id_x())
    neg_inf = b.const_f32(MASK_FILL)

    runtime = dict(heads_kv=hkv_p, gqa=gqa_p)
    if causal:  # the longest-first order needs the block count
        runtime["blocks"] = head_map.block_count(b, seqlen_q_p, BLOCK_M)
    qb, hq, bt = head_map.emit(b, runtime)
    hkv = head_map.kv_head(b, hq, gqa_p)
    q_tok0 = head_map.query_origin(b, qb, lanes.wave, BLOCK_M, 32)
    q_base = tensor.head_base(b, bt, seqlen_q_p, hq, stride_q)
    k_base = tensor.head_base(b, bt, seqlen_kv_p, hkv, stride_k)

    k_lds = lds_tile_buffer(b, k_tile, SLOTS, "Klds")
    v_lds = lds_tile_buffer(b, v_tile, SLOTS, "Vlds")
    q_row = tensor.row(b, q_base, lanes.token(b, q_tok0), stride_q)
    q_packs = q_load.load(b, q, q_row, lanes.d_base)

    zero_soff = c(0)
    (k_lds_addr,) = lds_addresses(b, k_lds)
    (v_lds_addr,) = lds_addresses(b, v_lds)
    kv_bytes = tensor.nbytes(b, batch_p, seqlen_kv_p, token_stride=stride_k)
    k_rsrc = tensor.resource(b, k, kv_bytes)
    v_rsrc = tensor.resource(b, v, kv_bytes)
    n_tiles = KLoop.count(b, seqlen_kv_p, BN)
    n_up = mask.last_tile(b, qb, BLOCK_M, n_tiles) if causal else n_tiles

    def parts():
        """The lane terms of the accumulator coordinates, emitted where they are used."""
        return acc.lane_parts(b, lanes.lane)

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
        key0 = KLoop.first(b, tile, BN)
        for copy, rsrc, lds in (
            (k_copy, k_rsrc, k_lds_addr),
            (v_copy, v_rsrc, v_lds_addr),
        ):
            copy.emit(
                b,
                rsrc,
                lds,
                lanes.wave,
                lanes.lane,
                key0,
                k_base,
                stride_k,
                zero_soff,
                copy.slot_offset(b, slot),
            )

    def scores(kslot):
        """`S^T` of one KV tile, raw: `[tile][register]`."""
        return qk.scores(b, k_lds, kslot, lanes.lane_m, lanes.d_base, q_packs)

    def row_sum(values):
        """The in-lane sum of `values` in order, then the cross-lane exchange."""
        total = b.const_f32(0.0)
        for value in values:
            total = softmax.sum_reduce.fold(b, total, value)
        return softmax.sum_reduce.across(b, total)

    def pv(o_acc, p_prev, vslot, stream=None, between=(), setup=None):
        """`O^T += V^T P`: the dim tile outermost. With a `stream`, `between` is the side work that runs
        in the shadow of the MFMA steps."""
        out = list(o_acc)

        def step(dt, kk):
            def run():
                v_pack = v_reader.read(
                    b, v_lds, vslot, lanes.lane_h, lanes.lane_m, dt, kk
                )
                out[dt] = mma(b, v_pack, p_prev[kk], out[dt])

            return run

        steps = [step(dt, kk) for dt in range(d_tiles) for kk in range(kk_steps)]
        if stream is None:
            for run in steps:
                run()
        else:
            stream.run(b, steps, between, setup)
        return out

    def mma_stream():
        """The stream of the PV steps: 2 `exp2` per MFMA, and the placement of the control."""
        groups = None
        if placement.sched_groups:
            groups = (
                (InstrClass.DS_READ, GROUP_DS_READ),
                (InstrClass.MFMA, 1),
                (InstrClass.VALU, None),
                (InstrClass.TRANS, None),
            )
        return MmaStream(
            MmaStream.per_step_for(d_tiles * kk_steps, n_sub * acc.regs),
            groups,
            placement.fence,
            placement.priority,
        )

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
    o0 = [mma.zero(b) for _ in range(d_tiles)]
    pk0 = p_feed(b, p0, dtype)

    # ---- loop: QK of tile j, PV of tile j - 1 ----
    init = (
        [("m", m0), ("l", l0)]
        + [(f"o{dt}", o0[dt]) for dt in range(d_tiles)]
        + [(f"pk{kk}", pk0[kk]) for kk in range(kk_steps)]
    )
    rescales = [0]

    def trip(j, carry, masked):
        with ring.loop():
            m_i, l_i = carry[0], carry[1]
            o_acc = list(carry[2 : 2 + d_tiles])
            p_prev = list(carry[2 + d_tiles : 2 + d_tiles + kk_steps])
            kslot, vslot, nslot = ring.slots_of(b, j)
            ring.top(b)
            s = scores(kslot)
            if masked:
                mask.apply(b, s, parts(), j, q_tok0, neg_inf)
            m_new, alpha, skip = softmax.step(b, s, m_i, neg_inf, qk_scale)
            p_vals = [[None] * acc.regs for _ in range(n_sub)]
            neg_m = []

            def exp_of(t, r):
                def run():
                    p_vals[t][r] = softmax.prob(
                        b, s[t][r], scale=qk_scale, neg_m=neg_m[0]
                    )

                return run

            side = [exp_of(t, r) for t in range(n_sub) for r in range(acc.regs)]
            stream = mma_stream()
            o_acc = pv(
                o_acc,
                p_prev,
                vslot,
                stream,
                side,
                lambda: neg_m.append(softmax.neg_max(b, m_new)),
            )
            l_tile = row_sum(
                [p_vals[t][r] for t in range(n_sub) for r in range(acc.regs)]
            )
            stream.finish(b)
            if placement.lazy is None:
                l_new = softmax.update_l(b, l_i, alpha, l_tile)
                o_acc = softmax.rescale(b, o_acc, alpha)
            else:
                rescales[0] += 1
                o_acc, l_rescaled = softmax.rescale_lazy(
                    b, o_acc, l_i, alpha, skip, str(rescales[0])
                )
                l_new = softmax.add_sum(b, l_rescaled, l_tile)
            p_packs = p_feed(b, p_vals, dtype)
            ring.bottom(b, j, nslot, load)
        KLoop.next_trip(b, m_new, l_new, *o_acc, *p_packs)

    if causal and placement.diag_split:
        # Tiles below the diagonal need no mask: a loop without it, then the loop that masks.
        diag = mask.diag_start(b, qb, BLOCK_M)
        body = KLoop.tiles(
            b,
            1,
            mask.body_end(b, diag, n_up),
            init,
            iv_name="nb",
            keep_last_barrier=False,
        )
        with body as (j, carry):
            trip(j, carry, masked=False)
        tail_init = [(name + "_t", val) for (name, _), val in zip(init, body.results)]
        loop = KLoop.tiles(
            b,
            mask.tail_start(b, diag),
            n_up,
            tail_init,
            iv_name="nt",
            keep_last_barrier=False,
        )
        with loop as (j, carry):
            trip(j, carry, masked=True)
    else:
        loop = KLoop.tiles(b, 1, n_up, init, iv_name="nkt", keep_last_barrier=False)
        with loop as (j, carry):
            trip(j, carry, masked=causal)

    res = loop.results
    l_i = res[1]
    o_acc = list(res[2 : 2 + d_tiles])
    p_prev = list(res[2 + d_tiles : 2 + d_tiles + kk_steps])
    last_vslot = ring.finish(b, n_up)
    o_acc = pv(o_acc, p_prev, last_vslot)

    rcp_l = softmax.finish(b, l_i)
    o_base = tensor.head_base(b, bt, seqlen_q_p, hq, stride_q)
    epi_parts = parts()
    row = tensor.row(b, o_base, acc.col_token(b, epi_parts, q_tok0), stride_q)
    store.emit(b, o, row, epi_parts, o_acc, rcp_l)
    b.ret()
    return b.kernel, head_map.grid()


_LAUNCHERS: dict = {}


def launcher_key(
    arch: str, causal: bool, placement: AttnPlacement = LEVEL_A, block_align: int = 0
):
    """The key of `_LAUNCHERS`: one compiled kernel per mask, placement and alignment (the shape is a
    kernel parameter)."""
    return (arch, causal, placement, block_align)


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
    placement: AttnPlacement = LEVEL_A,
    block_align: int = 0,
):
    """Compile (cached) and launch the kernel on torch tensors: `q` and `out` are `[B, Sq, Hq, 128]`,
    `k` and `v` are `[B, Skv, Hkv, 128]`, f16, contiguous. Returns `out`. Host code."""
    check_scale(scale)
    from rocke.helpers.compile import compile_kernel
    from rocke.helpers.spec import SignatureBuilder
    from rocke.runtime import KernelLauncher, LaunchConfig

    B, Sq, Hq, _ = q.shape
    Skv, Hkv = k.shape[1], k.shape[2]
    key = launcher_key(arch, causal, placement, block_align)
    launcher = _LAUNCHERS.get(key)
    if launcher is None:
        kernel, _grid = build_atom_attn_fwd_gfx950(
            B,
            Sq,
            Skv,
            Hq,
            Hkv,
            arch=arch,
            causal=causal,
            placement=placement,
            block_align=block_align,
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
