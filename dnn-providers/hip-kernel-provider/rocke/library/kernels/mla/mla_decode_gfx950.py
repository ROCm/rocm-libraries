# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""gfx950 bf16 weight-absorbed MLA decode main kernel, routes split and streamk.

One latent KV head of 576 columns (512 nope + 64 rope) is shared by every query
head; the value is the first 512 columns of the same row. A workgroup owns
``waves * heads_per_wave`` heads of one batch row and a token range
``[t0, t1)`` (``kernels.mla._mla_decode_common``). It writes the final bf16
output and the natural-log LSE when the range is the whole row (``direct``), or
a normalized partial (fp32 or bf16) and its LSE for the merge kernel. Route streamk runs the
same body once per segment of a persistent workgroup (``enter_route_work`` /
``leave_route_work``); every segment ends with no DMA, store or LDS access in flight.

Dataflow, per wave (``HPW`` heads = ``HPW / 16`` head tiles ``ht``)::

    Q[ht]      <- global, 18 B-operand fragments (16 heads x 32 cols), registers
    for tile in range(n_tiles):                      -- BN = 32 tokens
        wait for this tile's LDS DMA, one workgroup barrier
        issue the DMA of tile + P into the slot the previous step read
        S^T[ht][tb] = K[tb] . Q[ht]^T      mfma 16x16x32, K frag = ds_read_b128
        online softmax per lane (one head per lane, 4 lanes per head)
        O^T[ht][n] += V^T[n] . P[ht]       V^T frag = ds_read_b64_tr_b16 of the
                                           same tile, P = v_cvt_pk_bf16 of S^T

KV tile in LDS (37,888 B per ring slot): the nope part is 32 rows of 1024 B at a
row stride of 1056 B (32 B of pad), the rope part 32 rows x 128 B behind it. A row's
nope DMA is one wave instruction of 1024 contiguous bytes (one token id per
instruction, scalar base) landing its chunks in order; the 32 rope rows take one
instruction per wave with a per-lane base. The 32 B pad makes the K
``ds_read_b128`` and the V ``ds_read_b64_tr_b16`` reads of the nope part
bank-conflict free with no swizzle, so every nope read address is a per-lane base
plus an immediate (checked with the LDS predictor, see the test). The rope rows,
which cannot be padded, keep an XOR swizzle: the lane that lands 16-byte chunk
``p`` of rope row ``r`` fetches chunk ``p ^ h(r)``.

The DMA is inline asm: the compiler does not track it, so it inserts no
``vmcnt`` wait before the ``ds_read`` of another ring slot. The waits are
explicit and counted here (``_Pipe``); an under-count only waits longer, an
over-count would be a race.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass

from kernels.common._read_ahead import read_ahead
from kernels.mla._mla_body import NEG_INF, rescale_if_any, run_k_loops, scale_frag
from kernels.mla._mla_decode_common import (
    LOG2E,
    QK_DIM,
    V_DIM,
    IrIndex,
    MlaDecodeSpec,
    enter_route_work,
    leave_route_work,
    open_decode_kernel,
    pinned_lane,
)
from rocke.core.ir import BF16, F32, I32, I64, KernelDef, Value, VectorType
from rocke.helpers.attention import mfma_16x16x32_for_dtype as _mfma_16x16x32
from rocke.helpers.attention_fwd_ext import natural_lse_from_log2_stats

__all__ = [
    "supports_mla_decode_gfx950",
    "build_mla_decode_fwd_gfx950",
    "lds_bytes",
]

BN = 32  # tokens per step
WAVES_ALLOWED = (4, 8)
K_STEPS = QK_DIM // 32  # 18 MFMA k-steps of 32 columns
NOPE_STEPS = V_DIM // 32  # 16
V_TILES = V_DIM // 16  # 32 tiles of 16 head-dim columns
NOPE_ROW_PAD_ELEMS = (
    16  # 32 B behind each nope row: bank-conflict free without a swizzle
)
NOPE_ROW_ELEMS = (
    V_DIM + NOPE_ROW_PAD_ELEMS
)  # bf16 elements per nope row in LDS (1056 B)
ROPE_ROW_ELEMS = QK_DIM - V_DIM  # 64
ROPE_BASE_ELEMS = BN * NOPE_ROW_ELEMS  # rope region starts behind the 32 nope rows
SLOT_ELEMS = ROPE_BASE_ELEMS + BN * ROPE_ROW_ELEMS  # 18944 bf16 = 37,888 B
SLOT_BYTES = SLOT_ELEMS * 2


# One wave instruction of global_load_lds_dwordx4: 64 lanes x 16 B at M0 + 16 l. The KV
# rows are read once per workgroup, so the loads carry the non-temporal hint.
def _asm_uniform(m0_add: int) -> str:
    """The DMA of one row: M0 = base + ``m0_add``, then the copy from the row pointer."""
    return f"s_add_u32 m0, $1, {m0_add}\n\ts_nop 0\n\tglobal_load_lds_dwordx4 $0, $2 nt"


_ASM_UNIFORM_CONSTRAINTS = "v,s,s,~{m0},~{scc}"
_ASM_LANE = "s_mov_b32 m0, $1\n\ts_nop 0\n\tglobal_load_lds_dwordx4 $0, off nt"
_ASM_LANE_CONSTRAINTS = "v,s,~{m0}"
_ASM_ID = "s_mov_b32 m0, $1\n\ts_nop 0\n\tglobal_load_lds_dword $0, off"
_ASM_ID_CONSTRAINTS = "v,s,~{m0}"
VMCNT_MAX = 63
# LDS reads of the K fragments (k-steps) and V^T fragments (16-column tiles) issued ahead
# of the MFMA that consumes them; each step holds two reads in flight (lgkmcnt is 4 bits).
READ_AHEAD = {4: (6, 6), 8: (1, 1)}  # (K, V) by waves: 8 waves must fit 256 registers
# Token ids are copied to LDS this many steps before the DMA that uses them; a ring of
# ID_LEAD + 1 id buffers of one dword per lane per wave holds them.
ID_LEAD = 2
ID_RING = ID_LEAD + 1
ID_BUF_BYTES = 64 * 4


def nope_elem(row, chunk, within=0):
    """Element offset inside a ring slot of element ``within`` of 16 B chunk ``chunk`` of nope row
    ``row`` (``row`` token rows of ``NOPE_ROW_ELEMS`` elements: the 32 B pad is the whole layout).

    The emitter calls it with :class:`IrIndex` operands, the layout test (through
    :func:`nope_byte`) with ints.
    """
    base = row * NOPE_ROW_ELEMS
    col = chunk * 8
    if not (isinstance(within, int) and within == 0):
        col = col + within
    return base + col


def nope_byte(row: int, chunk: int) -> int:
    """Byte offset inside a ring slot of 16 B chunk ``chunk`` of nope row ``row``."""
    return 2 * nope_elem(row, chunk)


def rope_xor(row):
    """The XOR the rope rows keep their 16 B chunks under: chunk ``c`` of rope row ``row``
    sits at position ``c ^ rope_xor(row)``. Ints (the model) or :class:`IrIndex` (the emitter).
    """
    return (row // 2) % 8


def rope_byte(row: int, chunk: int) -> int:
    """Byte offset inside a ring slot of 16 B chunk ``chunk`` of rope row ``row``."""
    return ROPE_BASE_ELEMS * 2 + row * ROPE_ROW_ELEMS * 2 + 16 * (chunk ^ rope_xor(row))


def two_stage(spec: MlaDecodeSpec) -> bool:
    """Whether a step scores tile ``t + 1`` while it finishes tile ``t`` (QK(t + 1) |
    softmax(t) | PV(t)): it needs the registers of its extra scores and probabilities, which
    only HPW 16 with 4 waves has. Otherwise one tile per step."""
    return spec.waves == 4 and spec.heads_per_wave == 16


def id_lds_bytes(spec: MlaDecodeSpec) -> int:
    return spec.waves * ID_RING * ID_BUF_BYTES


def ops_per_step(spec: MlaDecodeSpec) -> int:
    """Vector memory operations every wave issues per step at least: the token-id copy
    and its share of the nope rows (BN / waves). With 4 waves each also issues one rope
    instruction; with 8 only waves 0-3 do, so the counted model leaves it out (a wave
    with more operations in flight only waits longer)."""
    gw = spec.waves
    return 1 + BN // gw + (1 if gw == 4 else 0)


def lds_bytes(spec: MlaDecodeSpec) -> int:
    """LDS the KV ring and the token-id ring take."""
    return spec.slots() * SLOT_BYTES + id_lds_bytes(spec)


def supports_mla_decode_gfx950(spec: MlaDecodeSpec) -> tuple[bool, str]:
    """Whether this builder serves ``spec``, with the reason when it does not."""
    if spec.arch != "gfx950":
        return False, f"arch {spec.arch!r}: this builder is gfx950 only"
    if spec.waves not in WAVES_ALLOWED:
        return False, f"waves={spec.waves}: expected one of {WAVES_ALLOWED}"
    if spec.kv_nt:
        return False, (
            "kv_nt: the gfx950 kernel always loads the KV tiles non-temporally, so the "
            "knob would only rename the same code"
        )
    if spec.bn() != BN:
        return False, f"block_n={spec.bn()}: the tile is {BN} tokens"
    if spec.heads_per_wave not in (16, 32):
        return False, f"heads_per_wave={spec.heads_per_wave}: expected 16 or 32"
    if spec.waves == 8 and spec.heads_per_wave == 32:
        return False, (
            "waves=8 with heads_per_wave=32: the accumulators and Q of 32 heads per wave do "
            "not fit the 256 registers of two waves per SIMD (the kernel would spill to scratch)"
        )
    if (
        spec.route == "streamk"
        and spec.heads_per_wave == 32
        and spec.slots() < 4
        and spec.lazy_tau > 0
    ):
        return False, (
            "route streamk with heads_per_wave=32, kv_slots < 4 and lazy_tau > 0 spills "
            "registers to scratch"
        )
    p = spec.slots() - 1
    if spec.slots() < 3:
        return False, f"kv_slots={spec.slots()}: need at least 3"
    if lds_bytes(spec) > 163840:
        return (
            False,
            f"kv_slots={spec.slots()}: {lds_bytes(spec)} B exceed the 160 KiB LDS",
        )
    if (p - 2) * ops_per_step(spec) > VMCNT_MAX:
        return (
            False,
            f"kv_slots={spec.slots()}: the vmcnt wait exceeds the 6-bit counter",
        )
    return True, ""


@dataclass(frozen=True)
class _Pipe:
    """The vmcnt model of the KV ring. Step ``k`` of a wave issues the copy of the token
    ids of tile ``k + P + ID_LEAD`` (one operation), then the DMA of tile ``k + P``
    (``ops - 1`` operations). Step ``u`` starts with tile ``u + 1`` in use: the DMA of
    that tile is the last operation of step ``u + 1 - P`` (``P - 2`` whole steps follow
    it), and the ids of tile ``u + P`` are the first operation of step ``u - ID_LEAD``
    (the other ``ops - 1`` of that step and ``ID_LEAD - 1`` whole steps follow it). Both
    are in LDS; the ids are read back right after the wait."""

    depth: int  # P = slots - 1: tiles in flight beyond the one being used
    ops: int  # vector memory operations per step
    lead: int  # 1 when step u reads the K of tile u + 1 (two-stage), else 0

    @property
    def wait(self) -> int:
        after_dma = (self.depth - 1 - self.lead) * self.ops
        after_ids = (self.ops - 1) + (ID_LEAD - 1) * self.ops
        return min(after_dma, after_ids)


def _quad_reduce(b, x: Value, op) -> Value:
    """Combine ``x`` over the 4 lanes {l, l^16, l^32, l^48} that hold the four token
    groups of one head."""
    sw = b.bitcast(b.ds_swizzle_xor(b.bitcast(x, I32), 16), F32)
    x = op(x, sw)
    lo, hi = b.permlane32_swap(b.bitcast(x, I32), b.bitcast(x, I32))
    return op(b.bitcast(lo, F32), b.bitcast(hi, F32))


def build_mla_decode_fwd_gfx950(spec: MlaDecodeSpec) -> KernelDef:
    """Emit the main kernel for ``spec`` (see the module docstring)."""
    ok, why = supports_mla_decode_gfx950(spec)
    if not ok:
        raise ValueError(f"mla_decode gfx950: {why}")
    HPW = spec.heads_per_wave
    NH = HPW // 16  # head tiles per wave
    H = spec.num_heads
    HPWG = spec.heads_per_wg()
    S = spec.slots()
    P = S - 1
    W = spec.waves
    ROWS = BN // W  # token rows of a tile one wave stages
    OPS = ops_per_step(spec)
    # QK(t + 1) | softmax(t) | PV(t) per step needs the registers of its extra scores and
    # probabilities: only HPW 16 with 4 waves has them. Otherwise one tile per step, and
    # with 8 waves the second wave on a SIMD overlaps the phases.
    TWO_STAGE = two_stage(spec)
    pipe = _Pipe(P, OPS, 1 if TWO_STAGE else 0)
    k_ahead, v_ahead = READ_AHEAD[W]
    tau = float(spec.lazy_tau)
    # Partial O storage: fp32, or bf16 (the epilogue then stages and stores a partial exactly
    # like the direct output, only into ``part_o`` at the split's slot).
    PART_BF16 = spec.partial_dtype == "bf16"

    b, p = open_decode_kernel(spec)
    ci = b.const_i32

    # ---------------- ids and work ----------------
    tid = b.thread_id_x()
    lane = b.mod(tid, ci(64))
    wave = b.to_sgpr_u32(b.div(tid, ci(64)))
    lane16 = b.mod(lane, ci(16))
    lq = b.div(lane, ci(16))
    hg = b.block_id_x()
    # Both routes run the body below once per (batch row, token range): route split once, route
    # streamk once per segment of the workgroup (the scope closes after the epilogue).
    segment_scope = ExitStack()
    w = enter_route_work(b, p, spec, segment_scope)
    batch = w.batch
    if spec.route == "streamk":
        lane = pinned_lane(b, tid)
        lane16, lq = b.mod(lane, ci(16)), b.div(lane, ci(16))

    neg_inf = b.const_f32(float("-inf"))
    zero_f = b.const_f32(0.0)
    one_f = b.const_f32(1.0)
    head_wave = b.add(b.mul(hg, ci(HPWG)), b.mul(wave, ci(HPW)))
    heads = [b.add(head_wave, b.add(ci(16 * ht), lane16)) for ht in range(NH)]
    lse_lane = b.cmp_eq(lq, ci(0))  # one lane per head stores its LSE
    out_row = [b.add(b.mul(batch, ci(H)), heads[ht]) for ht in range(NH)]  # [B, H] row
    d_lane = b.mul(
        lq, ci(4)
    )  # this lane's first head-dim column inside a 16-column tile

    # Empty range: direct writes out = 0 and lse = -inf; a partial writes only its
    # lse = -inf (the merge reads no O of an empty split).
    with b.scf_if(b.cmp_ge(w.t0, w.t1)):
        branch = b.scf_if_else(w.direct)
        with branch as (direct_ctx, partial_ctx):
            with direct_ctx:
                zero_bf = b.vec_trunc_f32_to_bf16(b.zero_vec_f32(4))
                for ht in range(NH):
                    row = b.mul(out_row[ht], ci(V_DIM))
                    for n in range(V_TILES):
                        idx = b.add(row, b.add(ci(16 * n), d_lane))
                        b.global_store_vN(p.out, idx, zero_bf, 4, align=8)
                    with b.scf_if(lse_lane):
                        b.global_store(p.lse, out_row[ht], neg_inf, align=4)
            with partial_ctx:
                for ht in range(NH):
                    with b.scf_if(lse_lane):
                        slot_row = b.add(b.mul(w.slot, ci(H)), heads[ht])
                        b.global_store(p.part_lse, slot_row, neg_inf, align=4)
        if spec.route == "split":
            b.ret()
    range_scope = ExitStack()
    if spec.route == "streamk":
        # the walk goes on after an empty segment: the rest of the body runs only for a range
        range_scope.enter_context(b.scf_if(b.cmp_lt(w.t0, w.t1)))

    # ---------------- Q: B operand of S^T = K . Q^T, registers for the whole kernel ----
    q_frag = []

    def issue_q() -> None:
        for ht in range(NH):
            row = b.mul(out_row[ht], ci(QK_DIM))
            q_frag.append(
                [
                    b.global_load_vN(
                        p.q,
                        b.add(row, b.add(ci(32 * k), b.mul(lq, ci(8)))),
                        BF16,
                        8,
                        align=16,
                    )
                    for k in range(K_STEPS)
                ]
            )

    # ---------------- LDS ring and lane addresses ----------------
    smem = b.smem_alloc(BF16, [S, SLOT_ELEMS], name_hint="kvring")
    lds_base = b.to_sgpr_u32(b.trunc(b.smem_addr_of(smem), I32))

    # Nope rows keep their chunks in order (the row stride is padded instead, see the
    # module docstring), so every nope address is "a per-lane base + an immediate". The
    # rope rows (128 B, one DMA instruction for 8 rows) cannot be padded: row r keeps its
    # chunk c at position c ^ h(r), h(r) = (r >> 1) & 7, an XOR with a per-lane value
    # that touches the low bits of the chunk index only.
    # (``rope_xor`` and ``nope_elem`` are the functions the LDS-conflict test reads)
    h_k = rope_xor(IrIndex(b, lane16)).value
    # chunk 4 k + lq of nope row lane16, in elements (8 per chunk)
    k0 = nope_elem(IrIndex(b, lane16), IrIndex(b, lq)).value
    # rope chunk 4 kk + lq of a 64-element row: the same split with h
    r0 = b.add(
        ci(ROPE_BASE_ELEMS),
        b.add(
            b.mul(lane16, ci(ROPE_ROW_ELEMS)),
            b.mul(b.xor(lq, b.mod(h_k, ci(4))), ci(8)),
        ),
    )
    r_hi = b.mul(b.div(h_k, ci(4)), ci(32))

    # V ds_read_b64_tr_b16: lane reads 8 B of token row r16 = 4 lq + (lane / 4) % 4,
    # chunk 2 n + j.
    r16 = b.add(b.mul(lq, ci(4)), b.mod(b.div(lane, ci(4)), ci(4)))
    j_half = b.div(b.mod(lane, ci(4)), ci(2))
    v_half = b.mul(b.mod(lane, ci(2)), ci(4))
    v0 = nope_elem(IrIndex(b, r16), IrIndex(b, j_half), IrIndex(b, v_half)).value

    def opaque(x: Value) -> Value:
        """``x`` as the compiler sees a value it cannot hoist out of the loop."""
        return b.inline_asm("", "=v,0", [x], I32, sideeffect=True)

    def lane_terms():
        """The per-step copies of the address terms."""
        return {
            "k0": opaque(k0),
            "r0": opaque(r0),
            "r_hi": opaque(r_hi),
            "v0": opaque(v0),
        }

    def k_elem(t: dict, k: int, tb: int) -> Value:
        if k < NOPE_STEPS:
            return b.add(t["k0"], ci(32 * k + tb * 16 * NOPE_ROW_ELEMS))
        base = b.add(t["r0"], b.xor(t["r_hi"], ci(32 * (k - NOPE_STEPS))))
        return b.add(base, ci(tb * 16 * ROPE_ROW_ELEMS))

    def v_elem(t: dict, n: int, blk: int) -> Value:
        return b.add(t["v0"], ci(16 * n + blk * 16 * NOPE_ROW_ELEMS))

    # ---------------- KV DMA ----------------
    # The row stride in bytes is below 2^32: the compiler then forms id * stride from two
    # 32-bit multiplies (scalar) or one v_mad_u64_u32 (vector).
    stride_b = b.zext(b.mul(p.kv_row_stride, ci(2)), I64)
    # a nope row lands in order: lane p of every row fetches source chunk p
    lane_b = b.mul(lane, ci(16))
    kv_addr = b.global_ptr_to_i64(p.kv)

    # rope (waves 0-3): rows 8 wave + lane / 8, chunk lane % 8 fetched from the source
    # chunk (lane % 8) ^ h(row)
    # h(row) = (4 wave + lane / 16) % 8 = 4 (wave % 2) + lq, so the source chunk is
    # ((lane % 8) ^ lq) ^ 4 (wave % 2)

    def rope_voff() -> Value:
        chunk = b.xor(
            b.xor(b.mod(opaque(lane), ci(8)), opaque(lq)),
            b.mul(b.mod(wave, ci(2)), ci(4)),
        )
        return b.add(ci(V_DIM * 2), b.mul(chunk, ci(16)))

    # every wave copies the ids of all BN rows of a tile: lane l holds row l % BN
    ids_base = b.add(b.add(w.kv_row0, w.t0), b.mod(lane, ci(BN)))
    ids_last = b.add(w.kv_row0, b.sub(w.t1, ci(1)))

    ids_lds = b.smem_alloc(I32, [W, ID_RING, 64], name_hint="kvids")
    ids_lds_base = b.to_sgpr_u32(b.trunc(b.smem_addr_of(ids_lds), I32))

    def issue_ids(u: Value, ring_slot) -> None:
        """Copy the token ids of the BN rows of tile ``u`` to the id ring, clamped to the
        range so a prefetch past the end reads a real row."""
        pos = b.add(opaque(ids_base), b.mul(u, ci(BN)))
        pos = b.select(b.cmp_lt(pos, ids_last), pos, ids_last)
        ptr = b.global_ptr_add(p.kv_indices, b.mul(b.zext(pos, I64), b.const_i64(4)))
        slot = ci(ring_slot) if isinstance(ring_slot, int) else ring_slot
        m0 = b.add(
            ids_lds_base,
            b.add(
                b.mul(wave, ci(ID_RING * ID_BUF_BYTES)), b.mul(slot, ci(ID_BUF_BYTES))
            ),
        )
        b.inline_asm(_ASM_ID, _ASM_ID_CONSTRAINTS, [ptr, m0], None)

    def read_id(ring_slot: Value, row: Value) -> Value:
        """The token id of tile row ``row`` from the ids in ``ring_slot``."""
        return b.vec_extract(
            b.smem_load_vN(ids_lds, wave, ring_slot, row, dtype=I32, n=1), 0
        )

    def dma_chunks(ring_slot: Value, slot: Value) -> list:
        """The copy of one tile as callables, in issue order: the id reads (LDS), then one
        nope row each, then the rope rows (waves 0-3). Run in order they are the whole
        copy; the two-stage step spreads them over its MFMA chain instead."""
        m0_slot = b.add(lds_base, b.mul(slot, ci(SLOT_BYTES)))
        m0_wave = b.add(m0_slot, b.mul(wave, ci(ROWS * NOPE_ROW_ELEMS * 2)))
        st: dict = {}

        def rope_rid() -> Value:
            return read_id(ring_slot, b.add(b.mul(wave, ci(8)), b.lshr(lane, ci(3))))

        def read_ids() -> None:
            mine = read_id(ring_slot, lane)
            # address of the row of lane l (a 64-bit multiply-add for all 32 rows at
            # once); a row's address is then two readlane, no scalar arithmetic
            addr = b.add(kv_addr, b.mul(b.zext(mine, I64), stride_b))
            st["lo"] = b.trunc(addr, I32)
            st["hi"] = b.trunc(b.lshr(addr, b.const_i64(32)), I32)
            if W == 4:
                st["rid"] = rope_rid()

        def row(i: int):
            def f() -> None:
                idx = b.add(b.mul(wave, ci(ROWS)), ci(i))
                lo = b.zext(b.readlane(st["lo"], idx), I64)
                hi = b.zext(b.readlane(st["hi"], idx), I64)
                ptr = b.lor(lo, b.shl(hi, b.const_i64(32)))
                b.inline_asm(
                    _asm_uniform(i * NOPE_ROW_ELEMS * 2),
                    _ASM_UNIFORM_CONSTRAINTS,
                    [lane_b, m0_wave, ptr],
                    None,
                )

            return f

        def rope() -> None:
            def body() -> None:
                rid = st["rid"] if W == 4 else rope_rid()
                ptr = b.global_ptr_add(
                    b.global_ptr_add(p.kv, b.mul(b.zext(rid, I64), stride_b)),
                    rope_voff(),
                )
                m0 = b.add(
                    b.add(m0_slot, ci(ROPE_BASE_ELEMS * 2)), b.mul(wave, ci(1024))
                )
                b.inline_asm(_ASM_LANE, _ASM_LANE_CONSTRAINTS, [ptr, m0], None)

            if W == 4:
                body()
            else:
                with b.scf_if(b.cmp_lt(wave, ci(4))):
                    body()

        return [read_ids, *[row(i) for i in range(ROWS)], rope]

    def issue_dma(ring_slot: Value, slot: Value) -> None:
        for fn in dma_chunks(ring_slot, slot):
            fn()

    # Prologue: the id loads run ID_LEAD steps ahead of the DMA that uses them, the
    # same issue order as a loop step, so the loop's vmcnt wait holds from step 0.
    issued: list = []  # vector memory operations of this wave so far, in issue order
    # Tiles in flight beyond the one in use: the ring depth.
    PE = P

    for k in range(-PE - ID_LEAD, 0):
        if k + PE + ID_LEAD >= 0:
            u_id = k + PE + ID_LEAD
            issue_ids(ci(u_id), u_id % ID_RING)
            issued.append(("ids", u_id))
        if k == -PE - ID_LEAD + 2:
            # The Q loads go right behind the first two id loads: all of them are in
            # flight together, the DMA waits only for its ids.
            issue_q()
            issued.extend([("q", i) for i in range(NH * K_STEPS)])
        if k + PE >= 0:
            u = k + PE
            # the ids of tile u are in LDS once the operations after them are the only
            # ones still pending (a wait of more than VMCNT_MAX is already true)
            # The compiler is free to place the Q loads anywhere (they were seen behind
            # the DMA), so they are not counted: a wait that assumed them behind the id
            # load would pass before the ids landed.
            after = sum(
                1 for e in issued[issued.index(("ids", u)) + 1 :] if e[0] != "q"
            )
            if after <= VMCNT_MAX:
                b.s_waitcnt(vmcnt=after)
            b.inline_asm("", "~{memory}", [], None)  # the id read stays behind the wait
            issue_dma(ci(u % ID_RING), ci(u % S))
            issued.extend([("dma", u)] * (OPS - 1))

    # The compiler counts only the loads it sees. A Q load still pending at the loop entry
    # makes it wait (vmcnt) inside the loop, and a vmcnt that ignores the DMA asm drains
    # the prefetch. Retire Q here, once, together with the prologue tiles.
    b.s_waitcnt(vmcnt=0)

    # ---------------- softmax constants ----------------
    scale_log2 = b.fmul(p.sm_scale, b.const_f32(LOG2E))
    tau_raw = None
    if tau:
        tau_raw = b.fdiv(b.const_f32(tau), scale_log2)
    tok_lane = b.add(
        w.t0, b.mul(lq, ci(4))
    )  # + 16 tb + r + BN u: the token of S^T[tb][r]

    # ---------------- S^T = K . Q^T of one tile ----------------
    def qk_tile(slot: Value, t: dict, windows=None) -> list:
        """The 2 x NH score fragments (head tile major) of the tile in ring slot ``slot``:
        per head tile and token block a chain of 18 MFMAs. ``windows[k]`` holds callables
        emitted right behind k-step ``k``, so independent VALU work sits between MFMAs.
        """
        acc = [b.zero_vec_f32(4) for _ in range(2 * NH)]

        def issue(k):
            return [
                b.smem_load_vN(smem, slot, k_elem(t, k, tb), dtype=BF16, n=8)
                for tb in range(2)
            ]

        take = read_ahead(K_STEPS, k_ahead, issue)
        b.sched_barrier(0)
        for k in range(K_STEPS):
            kfs = take(k)
            for tb in range(2):
                for ht in range(NH):
                    acc[2 * ht + tb] = _mfma_16x16x32(
                        b, BF16, kfs[tb], q_frag[ht][k], acc[2 * ht + tb]
                    )
            if windows is not None:
                for fn in windows[k]:
                    fn()
            b.sched_barrier(0)
        return acc

    s_first = []
    if TWO_STAGE:
        # Tile 0 has landed; its scores are the first thing the loop carries.
        b.s_waitcnt(vmcnt=issued[::-1].index(("dma", 0)))
        b.s_barrier_bare(fence="compiler")
        s_first = qk_tile(ci(0), lane_terms())

    # ---------------- one step ----------------
    # Step t: QK(t + 1) and softmax(t) (VALU under the MFMA chain), then PV(t). The
    # ring holds tile t (V) and t + 1 (K) while the DMA of tile t + P fills the slot of
    # t - 1.
    n_state_acc = NH * V_TILES
    n_sc = 2 * NH if TWO_STAGE else 0

    def split_state(state):
        ms = list(state[:NH])
        ls = list(state[NH : 2 * NH])
        accs = list(state[2 * NH : 2 * NH + n_state_acc])
        sc = list(state[2 * NH + n_state_acc : 2 * NH + n_state_acc + n_sc])
        idsl, slotc = state[2 * NH + n_state_acc + n_sc :]
        return ms, ls, accs, sc, idsl, slotc

    def step(u: Value, state: list, masked: bool, final: bool = False) -> list:
        """One step. The two-stage pipeline's ``final`` step (the last tile, the only one
        that can be partial) waits for nothing, starts no further DMA and scores no next
        tile: its own tile landed and was made visible one step earlier."""
        ms, ls, accs, s_cur, idsl, slotc = split_state(state)
        dma = []
        if not final:
            # Tile t + 1 has landed (own DMA), then everyone's, and the slot the
            # previous step read is free for the DMA below.
            b.s_waitcnt(vmcnt=pipe.wait)
            b.s_barrier_bare(fence="compiler")
            ring_w = b.select(
                b.cmp_eq(idsl, ci(0)), ci(ID_RING - 1), b.sub(idsl, ci(1))
            )
            issue_ids(b.add(u, ci(PE + ID_LEAD)), ring_w)
            dma_slot = b.select(b.cmp_eq(slotc, ci(0)), ci(S - 1), b.sub(slotc, ci(1)))
            dma = dma_chunks(idsl, dma_slot)
            if TWO_STAGE:
                dma[0]()  # the id reads go first in the LDS queue
                dma = dma[1:]
            else:
                for fn in dma:
                    fn()
                dma = []
        slot_next = b.select(b.cmp_eq(slotc, ci(S - 1)), ci(0), b.add(slotc, ci(1)))

        # softmax(t), fast path (the running max stays): the pieces below are spread
        # over the QK(t + 1) chain.
        raw = [[None] * 8 for _ in range(NH)]
        lm = [None] * NH
        p_fast = [[None] * 8 for _ in range(NH)]
        l_fast = [None] * NH
        pb_fast = [None] * NH
        st: dict = {}

        def c_raw_max(ht):
            def f():
                vals = []
                for tb in range(2):
                    for r in range(4):
                        v = b.vec_extract(s_cur[2 * ht + tb], r)
                        if masked:
                            tok = b.add(
                                tok_lane, b.add(b.mul(u, ci(BN)), ci(16 * tb + r))
                            )
                            v = b.select(b.cmp_lt(tok, w.t1), v, b.const_f32(NEG_INF))
                        vals.append(v)
                raw[ht] = vals
                m = vals[0]
                for v in vals[1:]:
                    m = b.fmax(m, v)
                lm[ht] = m

            return f

        def c_grew():
            # Lane-local max first: when no lane of the wave exceeds its running max by
            # more than tau, nothing is reduced or rescaled.
            dmax = b.fsub(lm[0], ms[0])
            for ht in range(1, NH):
                dmax = b.fmax(dmax, b.fsub(lm[ht], ms[ht]))
            grew = b.fcmp("ogt", dmax, tau_raw if tau_raw is not None else zero_f)
            st["any"] = b.wave_any(b.select(grew, ci(1), ci(0)))
            for ht in range(NH):
                st[f"msc{ht}"] = b.fmul(ms[ht], scale_log2)

        def c_exp(ht, lo, hi):
            def f():
                for i in range(lo, hi):
                    p_fast[ht][i] = b.exp2_fast(
                        b.fma(raw[ht][i], scale_log2, b.fneg(st[f"msc{ht}"]))
                    )

            return f

        def c_fin(ht):
            def f():
                tot = p_fast[ht][0]
                for v in p_fast[ht][1:]:
                    tot = b.fadd(tot, v)
                l_fast[ht] = b.fadd(ls[ht], tot)
                pb_fast[ht] = b.vec_trunc_f32_to_bf16(b.vec_pack(p_fast[ht], F32))

            return f

        chunks = [c_raw_max(ht) for ht in range(NH)] + [c_grew]
        for ht in range(NH):
            chunks += [c_exp(ht, 0, 4), c_exp(ht, 4, 8), c_fin(ht)]
        windows = [[] for _ in range(K_STEPS)]
        for j, fn in enumerate(chunks):
            windows[1 + (j * (K_STEPS - 5)) // len(chunks)].append(fn)
        # The copy of tile t + P (address generation and the issue) hides behind the
        # QK chain too: one nope row per k-step window, the rope rows behind them.
        for j, fn in enumerate(dma):
            windows[1 + j].append(fn)
        terms = lane_terms()
        if TWO_STAGE and not final:
            s_next = qk_tile(slot_next, terms, windows)
        elif TWO_STAGE:
            s_next = s_cur  # nothing follows: the state keeps its shape
            for fn in chunks:
                fn()
        else:
            s_cur = qk_tile(slotc, terms)
            s_next = []
            for fn in chunks:
                fn()

        def issue_v(n):
            return b.vec_concat(
                b.ds_read_tr16_b64(smem, slotc, v_elem(terms, n, 0), dtype=BF16),
                b.ds_read_tr16_b64(smem, slotc, v_elem(terms, n, 1), dtype=BF16),
            )

        v_take = read_ahead(V_TILES, v_ahead, issue_v)

        any_need = st["any"]
        branch = b.scf_if_else(
            b.cmp_ne(any_need, ci(0)),
            result_types=[F32] * (3 * NH) + [VectorType(BF16, 8)] * NH,
        )
        with branch as (slow, fast):
            with slow:
                outs_m, outs_a, outs_l, outs_p = [], [], [], []
                for ht in range(NH):
                    cand = b.fmax(ms[ht], _quad_reduce(b, lm[ht], b.fmax))
                    if tau_raw is not None:
                        cand = b.select(
                            b.fcmp("ogt", cand, b.fadd(ms[ht], tau_raw)), cand, ms[ht]
                        )
                    alpha_h = b.exp2_fast(b.fmul(b.fsub(ms[ht], cand), scale_log2))
                    msc = b.fmul(cand, scale_log2)
                    pv = [
                        b.exp2_fast(b.fma(v, scale_log2, b.fneg(msc))) for v in raw[ht]
                    ]
                    tot = pv[0]
                    for v in pv[1:]:
                        tot = b.fadd(tot, v)
                    outs_m.append(cand)
                    outs_a.append(alpha_h)
                    outs_l.append(b.fadd(b.fmul(ls[ht], alpha_h), tot))
                    outs_p.append(b.vec_trunc_f32_to_bf16(b.vec_pack(pv, F32)))
                b.scf_yield(*outs_m, *outs_a, *outs_l, *outs_p)
            with fast:
                b.scf_yield(*ms, *[one_f for _ in range(NH)], *l_fast, *pb_fast)
        m_new = list(branch.results[:NH])
        alpha = list(branch.results[NH : 2 * NH])
        l_new = list(branch.results[2 * NH : 3 * NH])
        p_b = list(branch.results[3 * NH :])
        new_accs = []
        for ht in range(NH):
            new_accs += rescale_if_any(
                b,
                accs[ht * V_TILES : (ht + 1) * V_TILES],
                alpha[ht],
                any_need,
                tag=str(ht),
            )

        # O^T += V^T . P^T of tile t; the two token blocks share one 16x16x32 MFMA.
        for n in range(V_TILES):
            a_op = v_take(n)
            for ht in range(NH):
                new_accs[ht * V_TILES + n] = _mfma_16x16x32(
                    b, BF16, a_op, p_b[ht], new_accs[ht * V_TILES + n]
                )
            b.sched_barrier(0)

        ids_next = b.select(b.cmp_eq(idsl, ci(ID_RING - 1)), ci(0), b.add(idsl, ci(1)))
        return [*m_new, *l_new, *new_accs, *s_next, ids_next, slot_next]

    # ---------------- tile loops ----------------
    m_init = b.const_f32(NEG_INF)
    iter_args = (
        [(f"m{ht}", m_init) for ht in range(NH)]
        + [(f"l{ht}", zero_f) for ht in range(NH)]
        + [
            (f"acc{ht}_t{n}", b.zero_vec_f32(4))
            for ht in range(NH)
            for n in range(V_TILES)
        ]
        + [(f"sc{j}x", s_first[j]) for j in range(len(s_first))]
        + [("idsl", ci(PE % ID_RING)), ("slotc", ci(0))]
    )
    span = b.sub(w.t1, w.t0)
    n_tiles = b.div(b.add(span, ci(BN - 1)), ci(BN))
    if TWO_STAGE:
        # Every tile but the last is full: the loop runs them unmasked; the last one
        # (partial or not) is one masked step of its own, which scores no next tile.
        n_main = b.sub(n_tiles, ci(1))
        main_loop = b.scf_for_iter(
            ci(0), n_main, ci(1), iter_args=iter_args, iv_name="k_main"
        )
        with main_loop as (k_tile, state):
            b.scf_yield(*step(k_tile, state, False))
        final = step(n_main, list(main_loop.results), True, final=True)
    else:
        n_full = b.div(span, ci(BN))
        final = run_k_loops(
            b,
            iter_args,
            n_full=n_full,
            tail=(n_full, n_tiles),
            step=1,
            body=lambda u, state, masked: step(u, state, masked),
        )
    ms, ls, accs, _, _, _ = split_state(final)
    # Every copy of the pipeline has landed before the workgroup's LDS can be reused.
    b.s_waitcnt(vmcnt=0)

    # ---------------- epilogue ----------------
    # A lane holds 4 consecutive columns of every 16-column tile of its head, so a store
    # straight from the accumulators makes each wave instruction touch 16 rows x 64 B. The
    # accumulators are staged through the ring (idle now) and stored as one contiguous
    # run per instruction. Every wave must be done with the ring first.
    b.s_barrier_bare(fence="compiler")

    def stage_and_store(ht: int, acc_tiles: list, inv_l: Value, is_direct: bool):
        """Store the 16-column tiles ``acc_tiles`` of head tile ``ht``, scaled by
        ``inv_l``."""
        bf16_out = is_direct or PART_BF16
        elem_bytes = 2 if bf16_out else 4
        ncols = 16 * len(acc_tiles)
        rounds = 1
        while W * 16 * (ncols * elem_bytes // rounds + 16) > S * SLOT_BYTES:
            rounds *= 2
        cols = ncols // rounds  # columns per round
        n_round = cols // 16  # tiles per round
        cpr = cols * elem_bytes // 16  # 16 B chunks per row and round
        stride = cpr + 1  # padded row stride in chunks (conflict-free column writes)
        region = b.mul(wave, ci(16 * stride * 8))  # bf16 elements of the wave's region
        row_base = b.add(
            b.mul(batch if is_direct else w.slot, ci(H)),
            b.add(head_wave, ci(16 * ht)),
        )
        for r in range(rounds):
            for nl in range(n_round):
                o = scale_frag(b, acc_tiles[r * n_round + nl], inv_l)
                if bf16_out:
                    pos = b.add(
                        region,
                        b.add(
                            b.mul(lane16, ci(stride * 8)), b.add(ci(16 * nl), d_lane)
                        ),
                    )
                    b.smem_store_vN(smem, [ci(0), pos], b.vec_trunc_f32_to_bf16(o), 4)
                else:
                    pos = b.add(
                        region,
                        b.mul(
                            b.add(b.mul(lane16, ci(stride)), b.add(ci(4 * nl), lq)),
                            ci(8),
                        ),
                    )
                    b.smem_store_vN(
                        smem, [ci(0), pos], b.vec_bitcast(o, VectorType(BF16, 8)), 8
                    )
            b.inline_asm("", "~{memory}", [], None)  # reads stay behind the writes
            for j in range(16 * cpr // 64):
                if cpr >= 64:
                    row_j, colc = ci(j // (cpr // 64)), b.add(
                        ci((j % (cpr // 64)) * 64), lane
                    )
                else:
                    row_j = b.add(ci(j * (64 // cpr)), b.div(lane, ci(cpr)))
                    colc = b.mod(lane, ci(cpr))
                pos = b.add(region, b.mul(b.add(b.mul(row_j, ci(stride)), colc), ci(8)))
                v8 = b.smem_load_vN(smem, ci(0), pos, dtype=BF16, n=8)
                epc = 16 // elem_bytes  # elements per chunk
                idx = b.add(
                    b.mul(b.add(row_base, row_j), ci(V_DIM)),
                    b.add(ci(r * cols), b.mul(colc, ci(epc))),
                )
                if bf16_out:
                    b.global_store_vN(
                        p.out if is_direct else p.part_o, idx, v8, 8, align=16
                    )
                else:
                    b.global_store_vN(
                        p.part_o,
                        idx,
                        b.vec_bitcast(v8, VectorType(F32, 4)),
                        4,
                        align=16,
                    )
            b.inline_asm(
                "", "~{memory}", [], None
            )  # the next round's writes come after

    branch = b.scf_if_else(w.direct)
    with branch as (direct_ctx, partial_ctx):
        for ctx, is_direct in ((direct_ctx, True), (partial_ctx, False)):
            with ctx:
                for ht in range(NH):
                    l_tot = _quad_reduce(b, ls[ht], b.fadd)
                    inv_l = b.rcp(l_tot)
                    lse = natural_lse_from_log2_stats(
                        b, b.fmul(ms[ht], scale_log2), l_tot
                    )
                    if is_direct:
                        lse_ptr, lse_idx = p.lse, out_row[ht]
                    else:
                        lse_ptr = p.part_lse
                        lse_idx = b.add(b.mul(w.slot, ci(H)), heads[ht])
                    stage_and_store(
                        ht, accs[ht * V_TILES : (ht + 1) * V_TILES], inv_l, is_direct
                    )
                    with b.scf_if(lse_lane):
                        b.global_store(lse_ptr, lse_idx, lse, align=4)
    range_scope.close()
    leave_route_work(b, spec, segment_scope)
    return b.kernel
