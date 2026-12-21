# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Local fork of attention_bwd_rdna/fmha_bwd_dq_f32_gfx11.py for concrete gfx1250.
# Not vendored: written for this provider from the FlyDSL SDPA backward sweep (see README.md); its sources are listed below.
#
# Provenance carried over from the sweep snapshot:
# Derived from: AITER aiter/ops/flydsl/kernels/flash_attn_func_gfx1201.py @ 8253efc4059516f492df597b80ce5311e9fda8bd
# via the gfx11 backward dQ `fmha_bwd_dq_gfx11.py` (the runtime ABI, masks, bias / dB, dropout, varlen / GQA and padded-head semantics) and the
# VALU fp32 skeleton (the loop structure and LDS idioms). The loop dataflow follows AOTriton's `bwd_kernel_dq` (reference only).
# compiler: flydsl 0.3.4

"""FlyDSL fp32 backward dQ (and dB) for concrete gfx1250, using the donor VALU FMA schedule.

    P  = exp2(qk_scale * S - lse2')       S  = Q.K^T,  qk_scale = sm_scale * log2e,  lse2' = LSE' * log2e (LSE' = +inf for an empty row)
    dP = dO . V^T
    dS = P * (dP - delta)                 delta = rowsum(dO * O) from prep
    dQ = sm_scale * sum_j dS . K          dB = dS (bias builds; unscaled, fp32)

ABI = the gfx11 16-bit dQ launcher (`fmha_bwd_dq_gfx11.py`): Q, K, V, Bias, DO, DQ, DB, LSE, Delta, ..., rt_flags, stream; every tensor is fp32, strides in
4-byte elements, unit column stride. A `dump=1` object has one extra `dump: fx.Pointer` immediately before `stream` and is a separate nested launcher.

Algorithm (one workgroup per (query head, `block_m` query rows, sequence)): the workgroup owns `block_m` query rows and loops the kv axis in `block_n`-row
tiles. A kv step is

    (1) S and dP: one (q, kv) pair per thread slot (`pairs = block_m * block_n / T`), accumulated over the head dim in `D_CHUNK`-wide fp32 LDS slabs of Q, dO, K
        and V (row pitch D_CHUNK + 1);
    (2) P and dS per pair (scale, bias, visibility, exp2, dropout), dS to LDS; the dB element of a pair is stored by the pair's one thread;
    (3) the owner accumulators (thread -> row `tid / TPR`, `D_CHUNK / TPR` columns per slab) += dS . K over the kv tile, slab by slab.

Every accumulation is fp32 in a fixed order (no atomics, no cross-thread combine), so dQ and dB are bitwise repeatable; `sm_scale` is applied once at the store.

Rows past `seqlen_q` read zero Q/dO rows, `LSE' = +inf` and `Delta = 0`: P = dS = 0. A kv row past `seqlen_k` reads zeros and its P is selected to 0.
Visibility: plain / bias keep kv `< seqlen_k`; causal also keeps `q - wl <= kv <= q + wr` using the per-sequence bounds.
`rt_flags` bit 3 selects raw distances relative to the bottom-right diagonal. The kv loop walks only the tile range the Q block can see.
An empty block window skips the kv loop; live query rows with no visible keys still store zero dQ.
P is selected to 0 after the exponential, so no -inf is formed before `exp2`.

Padded head (`padded=1`): Q, K and the dQ store use `hdim_qk <= tile`, V and dO use `hdim_vo <= tile`; a column past its runtime extent loads 0 and the dQ store is
element-wise and guarded per column, so the region past `hdim_qk` (NaN-poisoned by the caller) is never read or written; a straddling chunk needs no special case.

Class `bias`: `score = sm_scale * S + bias` (natural units; the exponent is `(score - LSE') * log2e`); `bias[batch, head, q, kv]` strides `stride_b_*` (zero = broadcast; `stride_b_seq_q == 0` is a row-broadcast bias),
read per element, a kv column past `seqlen_k` reads column 0 and a q row past `seqlen_q` the Q tile's first row. dB (`store_db` builds only):
`dB[batch, head, q, kv] = dS`, stored only when `stride_db_seq_q != 0`, the q row is `< seqlen_q` and the kv column `< seqlen_k` (the null form: all dB strides
zero never touches the DB pointer). One thread owns each (q, kv) pair of a workgroup and workgroups own disjoint query rows, so every dB element has one writer.

Dropout (`meta.dropout`): `dP <- keep ? dP * dropout_scale : 0` on the f32 dP before dS (P stays undropped; Delta already carries the mask through the forward's O).
The mask is the shared stream of `philox.py` (`Philox.for_arch(arch)`; plane = `block_idx.z * num_head_q + head_q`, grid extents the max lengths, element (q, kv) at
counter `grid_offset(.., q, kv)` slot `kv % 4`), as the 16-bit kernels and the forward: a varlen mask is a function of the element coordinates and the two maxima.
Varlen and GQA are as the 16-bit dQ: the Q and K sides take their lengths from the decoder, each tensor starts at its own origin, LSE' and Delta come from the compact workspace, query head `h` reads KV head `h // (Hq / Hk)`.

Dump (`dump=1`, debug; version 2, the fp32 pair-ordered layout, not the version-1 WMMA lane layout): workgroup (0, 0, 0) stores, at its kv iterations 0, 1 and last,
S, P, dP, dS as `[block_m][block_n]` f32 and the dQ accumulators after the iteration as `[block_m][tile]` f32 (columns past `hdim_qk` are unspecified) into `dump`:
header of 64 u32 words (magic, version, kernel, block_m, block_n, n_iter, hdim_qk, 0, kv block of iteration 0, 1, last; -1 when absent), then slots 0 / 1 / last of
`4 * block_m * block_n + block_m * tile` words. S is -inf and dP 0 outside the visible region.
"""

from types import SimpleNamespace as _WireArgs


from kernels.attention_bwd_cdna import fmha_common_gfx1201 as fmha
from kernels.attention_bwd_gfx1250._window import resolve_window
from kernels.attention_bwd_rdna.flyc_polyfill import _if_then
from kernels.attention_rdna4.philox import Philox

from kernels.attention_bwd_rdna import flyc_polyfill as common_utils
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf as _scf
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

KERNEL_NAME = "fmha_bwd_dq_f32_gfx1250_kernel"
_LOG2E = 1.4426950408889634
WARP_SIZE = 32
DUMP_HEADER_WORDS = 64
DUMP_MAGIC = 0x52444E41
DUMP_VERSION = 2
DUMP_KERNEL_DQ = 1

# fast_fp_math keeps the FMA contraction of the fp32 VALU skeleton; the +inf LSE' of an empty row goes through `fmha.FastMath("noninf")` (no `ninf` flag).
_COMPILE_HINTS = {
    "fast_fp_math": True,
    "unsafe_fp_math": True,
}


def build_fmha_bwd_dq_f32_gfx1250_module_primary(
    meta,
    knobs,
    runtime_axes=(),
    *,
    fp32_wmma=False,
    wmma_runtime_seq=False,
    wmma_tail=False,
    wmma_channel_splits=1,
    wmma_pair_read=False,
):
    """Build the concrete gfx1250 fp32 dQ kernel for `meta` (`variant_gfx11.Meta`) and its resolved knob record (`bwd_dq_knobs`); returns the host launch function
    closing over the one `JitFunction`."""
    if knobs.arch != "gfx1250":
        raise ValueError("this fp32 dQ kernel requires the concrete gfx1250 target")
    runtime_axes = frozenset(runtime_axes)
    if runtime_axes:
        raise NotImplementedError(
            f"runtime axes {sorted(runtime_axes)}: gfx11 builds dropout baked (dform=bk) only"
        )
    if not knobs.legal:
        raise ValueError(f"the knob record is not legal: {knobs.why}")
    if (meta.dtype, meta.tile) != (knobs.dtype, knobs.tile):
        raise ValueError(
            f"meta ({meta.dtype}, {meta.tile}) and knobs ({knobs.dtype}, {knobs.tile}) disagree"
        )
    if meta.dtype != "fp32":
        raise ValueError(f"dtype {meta.dtype!r}: this kernel builds fp32 only")
    if meta.cls not in ("plain", "causal", "bias"):
        raise NotImplementedError(
            f"class {meta.cls!r}: the gfx11 fp32 dQ builds plain, causal and bias"
        )
    HD = meta.tile
    PADDED_HEAD = bool(meta.padded)
    if not PADDED_HEAD and not (meta.hdim_qk == meta.hdim_vo == HD):
        raise ValueError(
            f"an exact build needs hdim_qk == hdim_vo == tile ({HD}); got {meta.hdim_qk}, {meta.hdim_vo}"
        )
    if meta.hdim_qk > HD or meta.hdim_vo > HD:
        raise ValueError(f"hdim ({meta.hdim_qk}, {meta.hdim_vo}) exceeds the tile {HD}")

    BM = knobs.block_m
    BN = knobs.block_n
    NUM_WAVES = knobs.num_waves
    T = NUM_WAVES * WARP_SIZE
    if fp32_wmma and (
        meta.dropout
        or (meta.padded and not wmma_tail)
        or meta.cls not in (("plain", "causal", "bias") if wmma_tail else ("plain",))
        or knobs.dump
        or HD not in ((32, 64, 128, 256) if wmma_tail else (32, 64, 128))
        or BM != NUM_WAVES * 16
        or BN not in (16, 32)
        or HD % (16 * wmma_channel_splits) != 0
    ):
        raise ValueError(
            "FP32 WMMA requires plain attention and whole wave-owned tiles"
        )
    DC = knobs.d_chunk
    DCP = DC + 1
    NCH = HD // DC
    TPR = T // BM
    J = DC // TPR
    NPAIR = BM * BN // T
    NACC = NCH * J
    assert HD % DC == 0 and T % BM == 0 and (BM * BN) % T == 0 and DC % TPR == 0, (
        HD,
        DC,
        T,
        BM,
        BN,
    )
    assert BM & (BM - 1) == 0 and BN & (BN - 1) == 0 and DC & (DC - 1) == 0, (
        BM,
        BN,
        DC,
    )
    BN_LOG2 = BN.bit_length() - 1
    CAUSAL = meta.cls == "causal"
    BIAS = meta.cls == "bias"
    DROPOUT = bool(meta.dropout)
    STORE_DB = BIAS and bool(knobs.store_db)
    LPT = CAUSAL and knobs.lpt_tile_order
    DUMP = knobs.dump
    PHILOX = Philox(width=32)
    fastmath = fmha.FastMath(knobs.fp_mode)
    # Exponent chain of a bias object: contract only. No `nnan`/`ninf` (a -inf bias entry must reach exp2) and no `reassoc` (it would let the
    # compiler undo "combine in natural units, scale by log2 e last").
    fastmath_e = fmha.FastMath("safe")
    fastmath_e.flags = fx.arith.FastMathFlags.contract

    # ---- LDS layout (f32 words) ----
    O_Q = 0
    O_DO = O_Q + BM * DCP
    O_K = O_DO + BM * DCP
    O_V = O_K + BN * DCP
    O_DS = O_V + BN * DCP
    LDS_WORDS = O_DS + BM * BN
    assert LDS_WORDS * 4 == knobs.lds_bytes, (LDS_WORDS * 4, knobs.lds_bytes)

    DUMP_TILE_WORDS = BM * BN
    DUMP_SLOT_WORDS = 4 * DUMP_TILE_WORDS + BM * HD

    _cache_tag = (
        KERNEL_NAME,
        HD,
        PADDED_HEAD,
        BM,
        BN,
        NUM_WAVES,
        knobs.waves_per_eu,
        DUMP,
    )
    if CAUSAL:
        _cache_tag += ("causal", LPT)
    if BIAS:
        _cache_tag += ("bias", STORE_DB)
    if DROPOUT:
        _cache_tag += ("dropout", PHILOX.width)

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Float32, LDS_WORDS, 16]

    def _gptr(ptr, ty=fx.Float32):
        return fx.recast_iter(
            fx.PointerType.get(
                elem_ty=ty.ir_type, address_space=fx.AddressSpace.Global, alignment=4
            ),
            ptr,
        )

    LDS_PAD = 4 if (BIAS and HD in (64, 128)) else (2 if HD in (64, 128, 256) else 0)

    BL_STRIDE = (BN + 4) if (BIAS and HD in (64, 128)) else (BN + 1)
    BL_BASE = 2 * (BM + BN) * (HD + LDS_PAD)
    BL_WORDS = BM * BL_STRIDE if BIAS else 0

    @fx.struct
    class WmmaStorage:
        buf: fx.Array[fx.Float32, BL_BASE + BL_WORDS, 16]

    @flyc.jit
    def emit_dq_wmma(a):
        # Exact tile-aligned dense MHA. Keep every operand and accumulator in FP32.
        tide = fx.Int32(gpu.thread_idx.x)
        lane = tide % fx.Int32(16)
        half = (tide // fx.Int32(16)) % fx.Int32(2)
        wave = tide // fx.Int32(32)
        q_local = wave * fx.Int32(16) + lane
        by = fx.Int32(gpu.block_idx.y)
        q0 = (by // fx.Int32(wmma_channel_splits)) * fx.Int32(BM)
        col0 = (by % fx.Int32(wmma_channel_splits)) * fx.Int32(
            HD // wmma_channel_splits
        )
        h = fx.Int64(gpu.block_idx.x)
        b = fx.Int64(gpu.block_idx.z)
        hk = h // fx.Int64(a.num_head_q // a.num_head_k) if const_expr(wmma_tail) else h
        base_q = b * a.stride_q_batch + h * a.stride_q_head
        base_do = b * a.stride_do_batch + h * a.stride_do_head
        base_k = b * a.stride_k_batch + hk * a.stride_k_head
        base_v = b * a.stride_v_batch + hk * a.stride_v_head
        base_dq = b * a.stride_dq_batch + h * a.stride_dq_head
        q_ptr, do_ptr = _gptr(a.Q), _gptr(a.DO)
        k_ptr, v_ptr = _gptr(a.K), _gptr(a.V)
        dq_ptr = _gptr(a.DQ)
        lds = fx.SharedAllocator().allocate(WmmaStorage).peek().buf.ptr
        QL, DOL, KL, VL = 0, BM * HD, 2 * BM * HD, (2 * BM + BN) * HD

        def physical(index):
            return index + (index // fx.Int32(HD)) * fx.Int32(LDS_PAD)

        def stage_scalar(ptr, base, stride, first, offset, rows, length, dim):
            for it in range_constexpr(rows * HD // T):
                item = tide + fx.Int32(it * T)
                rr = item // fx.Int32(HD)
                cc = item % fx.Int32(HD)
                address = (
                    base + (fx.Int64(first) + fx.Int64(rr)) * stride + fx.Int64(cc)
                )
                if const_expr(wmma_tail):
                    valid = (fx.Int32(first) + rr < length) & (cc < dim)
                    addr = valid.select(address, base)
                    value = valid.select(
                        fx.ptr_load(ptr + addr, fx.Float32), fx.Float32(0)
                    )
                else:
                    value = fx.ptr_load(ptr + address, fx.Float32)
                fx.ptr_store(value, lds + physical(fx.Int32(offset) + item))

        def stage(ptr, base, stride, first, offset, rows, length, dim):
            if const_expr(BIAS and HD in (64, 128) and (rows * HD) % (T * 4) == 0):
                v4_ty = Vec.make_type(4, fx.Float32)
                aligned = (
                    (fx.Int64(fx.ptrtoint(ptr)) % fx.Int64(16) == fx.Int64(0))
                    & (base % fx.Int64(4) == fx.Int64(0))
                    & (stride % fx.Int64(4) == fx.Int64(0))
                    & (fx.Int32(first) + fx.Int32(rows) <= length)
                    & (dim == fx.Int32(HD))
                )
                if aligned:
                    for it in range_constexpr(rows * HD // (T * 4)):
                        vitem = tide + fx.Int32(it * T)
                        rr = vitem // fx.Int32(HD // 4)
                        cc = (vitem % fx.Int32(HD // 4)) * fx.Int32(4)
                        address = (
                            base
                            + (fx.Int64(first) + fx.Int64(rr)) * stride
                            + fx.Int64(cc)
                        )
                        val4 = fx.ptr_load(ptr + address, v4_ty)
                        fx.ptr_store(
                            val4,
                            lds + physical(fx.Int32(offset) + rr * fx.Int32(HD) + cc),
                        )
                else:
                    stage_scalar(ptr, base, stride, first, offset, rows, length, dim)
            else:
                stage_scalar(ptr, base, stride, first, offset, rows, length, dim)

        def ld(offset):
            return fx.ptr_load(lds + physical(fx.Int32(offset)), fx.Float32)

        def pair(offset):
            if const_expr(wmma_pair_read):
                return fx.ptr_load(
                    lds + physical(fx.Int32(offset)), Vec.make_type(2, fx.Float32)
                )
            return Vec.from_elements([ld(offset), ld(offset + fx.Int32(1))], fx.Float32)

        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 4, fx.Float32, fx.Float32))

        def dot(v, w, s):
            af = fx.make_rmem_tensor(2, fx.Float32)
            bf = fx.make_rmem_tensor(2, fx.Float32)
            cf = fx.make_rmem_tensor(8, fx.Float32)
            af.store(v)
            bf.store(w)
            cf.store(Vec(s))
            fx.gemm(atom, cf, af, bf, cf)
            return Vec(cf.load())

        def peer(x):
            return fx.Float32(x).shuffle_xor(fx.Int32(16), fx.Int32(32))

        stage(q_ptr, base_q, a.stride_q_seq, q0, QL, BM, a.max_seqlen_q, a.hdim_qk)
        stage(do_ptr, base_do, a.stride_do_seq, q0, DOL, BM, a.max_seqlen_q, a.hdim_vo)
        gpu.barrier()
        seq_q = a.max_seqlen_q if const_expr(wmma_runtime_seq) else fx.Int32(512)
        seq_k = a.max_seqlen_k if const_expr(wmma_runtime_seq) else fx.Int32(512)
        q_row = q0 + q_local
        if const_expr(wmma_tail):
            q_live = q_row < seq_q
            q_row = q_live.select(q_row, fx.Int32(0))
        offset = (b * fx.Int64(a.num_head_q) + h) * fx.Int64(seq_q) + fx.Int64(q_row)
        lse_nat = fx.ptr_load(_gptr(a.LSE) + offset, fx.Float32)
        lse = lse_nat * fx.Float32(_LOG2E)
        delta = fx.ptr_load(_gptr(a.Delta) + offset, fx.Float32)
        scale_log2 = a.sm_scale * fx.Float32(_LOG2E)
        if const_expr(BIAS):
            bias_ptr = _gptr(a.B)
            b_row = (
                b * a.stride_b_batch
                + h * a.stride_b_head
                + fx.Int64(q_row) * a.stride_b_seq_q
            )
        if const_expr(STORE_DB):
            db_ptr = _gptr(a.DB)
            db_row = (
                b * a.stride_db_batch
                + h * a.stride_db_head
                + fx.Int64(q_row) * a.stride_db_seq_q
            )
            db_requested = fx.Int64(a.stride_db_seq_q) != fx.Int64(0)
        zero = Vec.filled(8, 0.0, fx.Float32)
        chunks = HD // (16 * wmma_channel_splits)
        result = [zero.ir_value() for _ in range_constexpr(chunks)]
        last_key = fx.min(seq_k, q0 + fx.Int32(BM)) if const_expr(CAUSAL) else seq_k
        for k0, prior in range(fx.Int32(0), last_key, BN, init=result):
            stage(k_ptr, base_k, a.stride_k_seq, k0, KL, BN, last_key, a.hdim_qk)
            stage(v_ptr, base_v, a.stride_v_seq, k0, VL, BN, last_key, a.hdim_vo)
            if const_expr(BIAS):
                b_head_base = b * a.stride_b_batch + h * a.stride_b_head
                if const_expr(HD in (64, 128) and (BM * BN) % (T * 4) == 0):
                    v4_ty = Vec.make_type(4, fx.Float32)
                    b_aligned = (
                        (fx.Int64(fx.ptrtoint(bias_ptr)) % fx.Int64(16) == fx.Int64(0))
                        & (b_head_base % fx.Int64(4) == fx.Int64(0))
                        & (a.stride_b_seq_q % fx.Int64(4) == fx.Int64(0))
                        & (q0 + fx.Int32(BM) <= seq_q)
                        & (fx.Int32(k0) + fx.Int32(BN) <= seq_k)
                    )
                    if b_aligned:
                        for it in range_constexpr(BM * BN // (T * 4)):
                            vitem = tide + fx.Int32(it * T)
                            br = vitem // fx.Int32(BN // 4)
                            bc = (vitem % fx.Int32(BN // 4)) * fx.Int32(4)
                            b_addr = (
                                b_head_base
                                + fx.Int64(q0 + br) * a.stride_b_seq_q
                                + fx.Int64(fx.Int32(k0) + bc)
                            )
                            val4 = fx.ptr_load(bias_ptr + b_addr, v4_ty)
                            fx.ptr_store(
                                val4,
                                lds + fx.Int32(BL_BASE) + br * fx.Int32(BL_STRIDE) + bc,
                            )
                    else:
                        for it in range_constexpr(BM * BN // T):
                            item = tide + fx.Int32(it * T)
                            br = item // fx.Int32(BN)
                            bc = item % fx.Int32(BN)
                            q_abs = fx.Int64(q0 + br)
                            k_abs = fx.Int64(fx.Int32(k0) + bc)
                            b_valid = (q_abs < fx.Int64(seq_q)) & (
                                k_abs < fx.Int64(seq_k)
                            )
                            b_addr = (
                                b_head_base
                                + b_valid.select(q_abs, fx.Int64(0)) * a.stride_b_seq_q
                                + b_valid.select(k_abs, fx.Int64(0))
                            )
                            bv_s = b_valid.select(
                                fx.ptr_load(bias_ptr + b_addr, fx.Float32),
                                fx.Float32(0),
                            )
                            fx.ptr_store(
                                bv_s,
                                lds + fx.Int32(BL_BASE) + br * fx.Int32(BL_STRIDE) + bc,
                            )
                else:
                    for it in range_constexpr(BM * BN // T):
                        item = tide + fx.Int32(it * T)
                        br = item // fx.Int32(BN)
                        bc = item % fx.Int32(BN)
                        q_abs = fx.Int64(q0 + br)
                        k_abs = fx.Int64(fx.Int32(k0) + bc)
                        b_valid = (q_abs < fx.Int64(seq_q)) & (k_abs < fx.Int64(seq_k))
                        b_addr = (
                            b_head_base
                            + b_valid.select(q_abs, fx.Int64(0)) * a.stride_b_seq_q
                            + b_valid.select(k_abs, fx.Int64(0))
                        )
                        bv_s = b_valid.select(
                            fx.ptr_load(bias_ptr + b_addr, fx.Float32), fx.Float32(0)
                        )
                        fx.ptr_store(
                            bv_s,
                            lds + fx.Int32(BL_BASE) + br * fx.Int32(BL_STRIDE) + bc,
                        )
            gpu.barrier()
            scores = [zero for _ in range_constexpr(BN // 16)]
            dscores = [zero for _ in range_constexpr(BN // 16)]
            for step in range_constexpr(HD // 4):
                cc = fx.Int32(step * 4) + half * fx.Int32(2)
                q = pair(fx.Int32(QL) + q_local * fx.Int32(HD) + cc)
                do = pair(fx.Int32(DOL) + q_local * fx.Int32(HD) + cc)
                for group in range_constexpr(BN // 16):
                    row = lane + fx.Int32(group * 16)
                    scores[group] = dot(
                        pair(fx.Int32(KL) + row * fx.Int32(HD) + cc), q, scores[group]
                    )
                    dscores[group] = dot(
                        pair(fx.Int32(VL) + row * fx.Int32(HD) + cc), do, dscores[group]
                    )
            ds = []
            for group in range_constexpr(BN // 16):
                for j in range_constexpr(8):
                    k_local = fx.Int32(16 * group + j) + half * fx.Int32(8)
                    if const_expr(wmma_tail):
                        key_row = fx.Int32(k0) + k_local
                        visible = q_live & (key_row < seq_k)
                        if const_expr(CAUSAL):
                            visible = visible & (key_row <= q_row)
                    if const_expr(BIAS):
                        bv = fx.ptr_load(
                            lds
                            + fx.Int32(BL_BASE)
                            + q_local * fx.Int32(BL_STRIDE)
                            + k_local,
                            fx.Float32,
                        )
                        exponent = fastmath_e.mul(
                            fastmath_e.sub(
                                fastmath_e.add(
                                    fastmath_e.mul(
                                        fx.Float32(scores[group][j]), a.sm_scale
                                    ),
                                    bv,
                                ),
                                lse_nat,
                            ),
                            fx.Float32(_LOG2E),
                        )
                    else:
                        exponent = fx.Float32(scores[group][j]) * scale_log2 - lse
                    probability = fx.Float32(
                        rocdl.exp2(ir.F32Type.get(), fx.as_ir_value(exponent))
                    )
                    if const_expr(wmma_tail):
                        probability = visible.select(probability, fx.Float32(0))
                    derivative = probability * (fx.Float32(dscores[group][j]) - delta)
                    if const_expr(wmma_tail):
                        derivative = visible.select(derivative, fx.Float32(0))
                    if const_expr(STORE_DB):
                        do_store = (
                            (visible & db_requested)
                            if const_expr(wmma_tail)
                            else db_requested
                        )
                        if do_store:
                            fx.ptr_store(
                                derivative, db_ptr + db_row + fx.Int64(key_row)
                            )
                    ds.append(derivative)
            accum = [Vec(prior[d]) for d in range_constexpr(chunks)]
            for kstep in range_constexpr(BN // 4):
                key = 4 * kstep
                index = (key // 16) * 8 + key % 8
                owner = (key // 8) % 2
                weights = Vec.from_elements(
                    [
                        (half == fx.Int32(owner)).select(
                            ds[index + j + 2 * owner],
                            peer(ds[index + j + 2 * (1 - owner)]),
                        )
                        for j in range(2)
                    ],
                    fx.Float32,
                )
                kr = (fx.Int32(key) + half * fx.Int32(2)) * fx.Int32(HD) + fx.Int32(KL)
                diagonal = (
                    fx.Int32(k0) + fx.Int32(key + 3) > q0
                    if const_expr(CAUSAL)
                    else False
                )
                for d in range_constexpr(chunks):
                    current = accum[d]
                    if diagonal:
                        values = []
                        for j in range_constexpr(8):
                            col = col0 + fx.Int32(16 * d + j) + half * fx.Int32(8)
                            value = fx.Float32(accum[d][j])
                            for kr0 in range_constexpr(key, key + 4):
                                i0 = (kr0 // 16) * 8 + kr0 % 8
                                h0 = (kr0 // 8) % 2
                                ds0 = (half == fx.Int32(h0)).select(
                                    ds[i0], peer(ds[i0])
                                )
                                kk = fx.Int32(k0) + fx.Int32(kr0)
                                visible = q_live & (kk <= q_row) & (kk < seq_k)
                                term = ld(fx.Int32(KL + kr0 * HD) + col) * ds0
                                value = value + visible.select(term, fx.Float32(0))
                            values.append(value)
                        current = Vec.from_elements(values, fx.Float32)
                    else:
                        ix = kr + lane + col0 + fx.Int32(16 * d)
                        kval = Vec.from_elements(
                            [ld(ix), ld(ix + fx.Int32(HD))], fx.Float32
                        )
                        current = dot(kval, weights, accum[d])
                    accum[d] = current
            # No workgroup may overwrite the resident K/V tile while a peer reads it.
            gpu.barrier()
            result = yield [v.ir_value() for v in accum]
        dq_row = base_dq + fx.Int64(q0 + q_local) * a.stride_dq_seq
        for d in range_constexpr(chunks):
            tile = Vec(result[d])
            for j in range_constexpr(8):
                col = (
                    fx.Int64(col0) + fx.Int64(16 * d + j) + fx.Int64(half) * fx.Int64(8)
                )
                if const_expr(wmma_tail):
                    if q_live & (col < fx.Int64(a.hdim_qk)):
                        fx.ptr_store(
                            fx.Float32(tile[j]) * a.sm_scale, dq_ptr + dq_row + col
                        )
                else:
                    fx.ptr_store(
                        fx.Float32(tile[j]) * a.sm_scale, dq_ptr + dq_row + col
                    )

    @flyc.jit
    def emit_dq_valu(a):
        """The kernel body over one namespace `a` of the wire arguments (plus `a.dump` in a dump object)."""
        varlen_bits, num_seqlens, max_seqlen_q, max_seqlen_k = (
            a.varlen_bits,
            a.num_seqlens,
            a.max_seqlen_q,
            a.max_seqlen_k,
        )
        num_head_q, num_head_k, sm_scale = a.num_head_q, a.num_head_k, a.sm_scale
        f32_ty = ir.F32Type.get()

        q_p, k_p, v_p, do_p, dq_p = (
            _gptr(a.Q),
            _gptr(a.K),
            _gptr(a.V),
            _gptr(a.DO),
            _gptr(a.DQ),
        )
        lse_p, delta_p = _gptr(a.LSE), _gptr(a.Delta)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek().buf.ptr

        tid = fx.Int32(gpu.thread_idx.x)

        # ---- varlen prologue: VarlenBits -> sequence scalars ----
        z_i32 = fx.Int32(gpu.block_idx.z)
        seqlen_q, _, _ = fmha.decode_addressing(
            varlen_bits, 0, max_seqlen_q, a.seqinfo_q0, a.seqinfo_q1, z_i32
        )
        seqlen_k, _, _ = fmha.decode_addressing(
            varlen_bits, 8, max_seqlen_k, a.seqinfo_k0, a.seqinfo_k1, z_i32
        )

        head_q = fx.Index(gpu.block_idx.x)
        q_tile_idx = fx.Index(gpu.block_idx.y)
        if const_expr(LPT):
            # Longest-processing-time order: the heaviest (last) Q tile of the sequence is dispatched first; tiles past the sequence stay where they are.
            _n_qblk = (fx.Index(seqlen_q) + fx.Index(BM - 1)) // fx.Index(BM)
            q_tile_idx = fx.Index(
                _n_qblk - q_tile_idx - fx.Index(1)
                if q_tile_idx < _n_qblk
                else q_tile_idx
            )
        start_q = fx.Int32(q_tile_idx * fx.Index(BM))
        alive = start_q < seqlen_q
        head_k = head_q // (fx.Index(num_head_q) // fx.Index(num_head_k))

        # ---- element bases: each tensor's origin (`fmha.tensor_origin_gated`: its own offsets when ragged, its batch stride when dense) plus head, 64-bit ----
        q_origin = fmha.tensor_origin_gated(
            a.seqinfo_q1, a.mul_Q, z_i32, a.stride_q_batch, seqlen_q
        )
        do_origin = fmha.tensor_origin_gated(
            a.off_DO, a.mul_DO, z_i32, a.stride_do_batch, seqlen_q
        )
        dq_origin = fmha.tensor_origin_gated(
            a.off_DQ, a.mul_DQ, z_i32, a.stride_dq_batch, seqlen_q
        )
        k_origin = fmha.tensor_origin_gated(
            a.seqinfo_k1, a.mul_K, z_i32, a.stride_k_batch, seqlen_k
        )
        v_origin = fmha.tensor_origin_gated(
            a.off_V, a.mul_V, z_i32, a.stride_v_batch, seqlen_k
        )
        q_sseq, k_sseq, v_sseq = (
            fx.Index(a.stride_q_seq),
            fx.Index(a.stride_k_seq),
            fx.Index(a.stride_v_seq),
        )
        do_sseq, dq_sseq = fx.Index(a.stride_do_seq), fx.Index(a.stride_dq_seq)
        q_base = q_origin + head_q * fx.Index(a.stride_q_head)
        do_base = do_origin + head_q * fx.Index(a.stride_do_head)
        dq_base = dq_origin + head_q * fx.Index(a.stride_dq_head)
        k_base = k_origin + head_k * fx.Index(a.stride_k_head)
        v_base = v_origin + head_k * fx.Index(a.stride_v_head)

        sm_log2e = fastmath.mul(sm_scale, fx.Float32(_LOG2E))
        c_zero = fx.Float32(0.0)
        c_neg_inf = fx.Float32(float("-inf"))

        def lds_ld(word):
            return fx.ptr_load(lds + fx.Int32(word), fx.Float32)

        def lds_st(word, val):
            fx.ptr_store(val, lds + fx.Int32(word))

        def stage(
            ptr,
            base,
            sseq,
            row0,
            rows,
            row_limit,
            col_limit,
            lds_off,
            chunk,
            row_lo=None,
        ):
            """VRAM -> LDS: `rows` x DC slab of columns `chunk * DC ..` (row pitch DCP). A row below `row_lo` (None: no lower bound), a row at or past `row_limit`
            and a column at or past `col_limit` (None: no column mask) load 0; their addresses are clamped to element 0 of the row / sequence, so no read leaves the
            tensor. The value is selected, so a non-finite element of a masked-off row never reaches LDS.
            """
            for i in range_constexpr(rows * DC // T):
                idx = tid + fx.Int32(i * T)
                r = idx // fx.Int32(DC)
                c = idx % fx.Int32(DC)
                grow = row0 + r
                gcol = fx.Int32(chunk * DC) + c
                ok = grow < row_limit
                if const_expr(row_lo is not None):
                    # Keep both bounds signed: a reversed interval must not wrap to a large unsigned span.
                    ok = ok & (grow >= row_lo)
                rr = ok.select(grow, fx.Int32(0))
                if const_expr(col_limit is not None):
                    okc = gcol < col_limit
                    cc = okc.select(gcol, fx.Int32(0))
                    ok = ok & okc
                else:
                    cc = gcol
                g = base + fx.Index(rr) * sseq + fx.Index(cc)
                val = fx.ptr_load(ptr + fx.Int64(g), fx.Float32)
                lds_st(lds_off + r * fx.Int32(DCP) + c, ok.select(val, c_zero))

        qk_lim = fx.Int32(a.hdim_qk) if PADDED_HEAD else None
        vo_lim = fx.Int32(a.hdim_vo) if PADDED_HEAD else None

        # ---- per-pair constants: the (q row, kv column) slot of each of this thread's pairs ----
        pair_m = [
            (tid + fx.Int32(i * T)) // fx.Int32(BN) for i in range_constexpr(NPAIR)
        ]
        pair_n = [
            (tid + fx.Int32(i * T)) % fx.Int32(BN) for i in range_constexpr(NPAIR)
        ]
        pair_q = [start_q + pair_m[i] for i in range_constexpr(NPAIR)]
        pair_in = [pair_q[i] < seqlen_q for i in range_constexpr(NPAIR)]

        # LSE' and Delta of each pair's row: an out-of-range row is an empty row (LSE' = +inf, Delta = 0), so P = dS = 0
        lse2 = []
        delta = []
        ws_base = fmha.stats_ws_base(z_i32, head_q, num_head_q, max_seqlen_q)
        for i in range_constexpr(NPAIR):
            tok_row = fx.Index(
                common_utils.smax(
                    common_utils.smin(pair_q[i], seqlen_q - fx.Int32(1)), fx.Int32(0)
                )
            )
            lse_off = ws_base + tok_row
            lse_v = fx.ptr_load(lse_p + fx.Int64(lse_off), fx.Float32)
            delta_v = fx.ptr_load(delta_p + fx.Int64(lse_off), fx.Float32)
            if const_expr(BIAS):
                # natural: the bias exponent scales by log2 e last
                lse2.append(pair_in[i].select(lse_v, fx.Float32(float("inf"))))
            else:
                lse2.append(
                    fastmath.mul(
                        pair_in[i].select(lse_v, fx.Float32(float("inf"))),
                        fx.Float32(_LOG2E),
                    )
                )
            delta.append(pair_in[i].select(delta_v, c_zero))

        if const_expr(BIAS):
            b_p = _gptr(a.B)
            # A bias is dense: ragged graphs with a bias decline.
            b_base = fx.Index(z_i32) * fx.Index(a.stride_b_batch) + head_q * fx.Index(
                a.stride_b_head
            )
            b_sseq = fx.Index(a.stride_b_seq_q)
        if const_expr(STORE_DB):
            db_p = _gptr(a.DB)
            db_base = fx.Index(z_i32) * fx.Index(a.stride_db_batch) + head_q * fx.Index(
                a.stride_db_head
            )
            db_sseq = fx.Index(a.stride_db_seq_q)
            db_requested = fx.Int64(a.stride_db_seq_q) != fx.Int64(0)
        if const_expr(DROPOUT):
            ph_seed = fmha.philox_seed_value(a.philox_seed_ptr)
            ph_off = fmha.philox_offset_base(a.philox_offset1, a.philox_offset2)
            ph_base, ph_stride = PHILOX.grid_plane(
                ph_off,
                z_i32 * fx.Int32(num_head_q) + fx.Int32(head_q),
                max_seqlen_q,
                max_seqlen_k,
            )
            drop_scale = fx.Float32(a.dropout_scale)
            drop_thr = fx.Int32(a.idropout_p)

        # ---- the kv range [kv_lo, kv_hi) the Q block walks, in rows (a multiple of BN) ----
        if const_expr(CAUSAL):
            # The per-sequence bounds define key visibility as q - wl <= k <= q + wr.
            wl, wr = resolve_window(
                a.window_left, a.window_right, seqlen_q, seqlen_k, a.rt_flags
            )
            q_last = common_utils.smin(start_q + fx.Int32(BM), seqlen_q) - fx.Int32(1)
            # The live key interval [live_lo, live_hi) of this Q block: the keys some row of the block sees. K and V rows outside it are staged as zeros
            # (their pairs are all invisible: P = dS = 0), so a non-finite K or V at a key no row sees reaches neither S, dP nor the dS . K sum.
            live_lo = common_utils.smax(start_q - wl, fx.Int32(0))
            live_hi = common_utils.smin(q_last + wr + fx.Int32(1), seqlen_k)
            # Test the signed interval before tile rounding: an empty window can have both edges in the same KV tile.
            has_keys = alive & (live_lo < live_hi) & (wl >= fx.Int32(0) - wr)
            kv_lo_i32 = common_utils.sdiv_rd_pow2(live_lo, BN) * fx.Int32(BN)
            kv_hi_i32 = common_utils.ssel(
                has_keys,
                (common_utils.sdiv_rd_pow2(live_hi - fx.Int32(1), BN) + fx.Int32(1))
                * fx.Int32(BN),
                kv_lo_i32,
            )
            pair_first = [
                common_utils.smax(pair_q[i] - wl, fx.Int32(0))
                for i in range_constexpr(NPAIR)
            ]
            pair_span = [
                common_utils.smax(
                    common_utils.smin(pair_q[i] + wr + fx.Int32(1), seqlen_k)
                    - pair_first[i],
                    fx.Int32(0),
                )
                for i in range_constexpr(NPAIR)
            ]
        else:
            kv_lo_i32 = fx.Int32(0)
            kv_hi_i32 = common_utils.ssel(
                alive,
                ((seqlen_k + fx.Int32(BN - 1)) >> fx.Int32(BN_LOG2))
                << fx.Int32(BN_LOG2),
                fx.Int32(0),
            )

        own_row = tid // fx.Int32(TPR)
        cpart = tid % fx.Int32(TPR)

        if const_expr(DUMP):
            dump_p = _gptr(a.dump)
            dump_i = _gptr(a.dump, fx.Int32)
            n_iter = (kv_hi_i32 - kv_lo_i32) >> fx.Int32(BN_LOG2)
            if const_expr(LPT):
                is_wg0 = (
                    (fx.Int32(gpu.block_idx.x) == fx.Int32(0))
                    & (fx.Int32(q_tile_idx) == fx.Int32(0))
                    & (z_i32 == fx.Int32(0))
                )
            else:
                is_wg0 = (
                    (fx.Int32(gpu.block_idx.x) == fx.Int32(0))
                    & (fx.Int32(gpu.block_idx.y) == fx.Int32(0))
                    & (z_i32 == fx.Int32(0))
                )
            kv_blk0 = kv_lo_i32 >> fx.Int32(BN_LOG2)
            hdr = [
                fx.Int32(v) for v in (DUMP_MAGIC, DUMP_VERSION, DUMP_KERNEL_DQ, BM, BN)
            ] + [
                n_iter,
                fx.Int32(meta.hdim_qk),
                fx.Int32(0),
                (n_iter >= fx.Int32(1)).select(kv_blk0, fx.Int32(-1)),
                (n_iter >= fx.Int32(2)).select(kv_blk0 + fx.Int32(1), fx.Int32(-1)),
                (n_iter >= fx.Int32(3)).select(
                    kv_blk0 + n_iter - fx.Int32(1), fx.Int32(-1)
                ),
            ]
            with _if_then(_scf.IfOp(fx.as_ir_value(is_wg0 & (tid == fx.Int32(0))))):
                for w in range_constexpr(len(hdr)):
                    fx.ptr_store(fx.Int32(hdr[w]), dump_i + fx.Int64(w))

        def step(kv0_i32, accs):
            """One kv tile at row `kv0_i32` (the tile's first kv row): returns the new owner accumulators."""
            s = [c_zero for _ in range_constexpr(NPAIR)]
            dp = [c_zero for _ in range_constexpr(NPAIR)]

            # (1) S = Q.K^T and dP = dO.V^T over the head dim, slab by slab
            for c in range_constexpr(NCH):
                gpu.barrier()
                stage(q_p, q_base, q_sseq, start_q, BM, seqlen_q, qk_lim, O_Q, c)
                stage(do_p, do_base, do_sseq, start_q, BM, seqlen_q, vo_lim, O_DO, c)
                if const_expr(CAUSAL):
                    stage(
                        k_p,
                        k_base,
                        k_sseq,
                        kv0_i32,
                        BN,
                        live_hi,
                        qk_lim,
                        O_K,
                        c,
                        live_lo,
                    )
                    stage(
                        v_p,
                        v_base,
                        v_sseq,
                        kv0_i32,
                        BN,
                        live_hi,
                        vo_lim,
                        O_V,
                        c,
                        live_lo,
                    )
                else:
                    stage(k_p, k_base, k_sseq, kv0_i32, BN, seqlen_k, qk_lim, O_K, c)
                    stage(v_p, v_base, v_sseq, kv0_i32, BN, seqlen_k, vo_lim, O_V, c)
                gpu.barrier()
                for i in range_constexpr(NPAIR):
                    qm = pair_m[i] * fx.Int32(DCP)
                    kn = pair_n[i] * fx.Int32(DCP)
                    for d in range_constexpr(DC):
                        s[i] = s[i] + lds_ld(O_Q + qm + fx.Int32(d)) * lds_ld(
                            O_K + kn + fx.Int32(d)
                        )
                        dp[i] = dp[i] + lds_ld(O_DO + qm + fx.Int32(d)) * lds_ld(
                            O_V + kn + fx.Int32(d)
                        )

            # (2) P and dS per pair; dS to LDS, dB to global
            for i in range_constexpr(NPAIR):
                kv_col = kv0_i32 + pair_n[i]
                if const_expr(BIAS):
                    sc = fastmath_e.mul(s[i], sm_scale)
                    # added after the scale: `sm_scale * S + bias` (natural units); a column past seqlen_k reads column 0, a row past seqlen_q the tile's first row
                    b_row = pair_in[i].select(pair_q[i], start_q)
                    b_col = (kv_col < seqlen_k).select(kv_col, fx.Int32(0))
                    b_val = fx.ptr_load(
                        b_p
                        + fx.Int64(b_base + fx.Index(b_row) * b_sseq + fx.Index(b_col)),
                        fx.Float32,
                    )
                    sc = fastmath_e.add(sc, b_val)
                    ex = fastmath_e.mul(fastmath_e.sub(sc, lse2[i]), fx.Float32(_LOG2E))
                else:
                    sc = fastmath.mul(s[i], sm_log2e)
                    ex = fastmath.sub(sc, lse2[i])
                e = fx.Float32(rocdl.exp2(f32_ty, fx.as_ir_value(ex)))
                if const_expr(CAUSAL):
                    vis = fx.Uint32(kv_col - pair_first[i]) < fx.Uint32(pair_span[i])
                else:
                    vis = kv_col < seqlen_k
                p = vis.select(e, c_zero)
                dpi = dp[i]
                if const_expr(DROPOUT):
                    # dP <- keep ? dP * scale : 0, before dS. Element (q, kv) is slot `kv % 4` of the Philox call at `grid_offset(.., q, kv)`
                    w = PHILOX.u32(
                        ph_seed,
                        PHILOX.grid_offset(ph_base, ph_stride, pair_q[i], kv_col),
                    )
                    slot = kv_col & fx.Int32(3)
                    word = (slot == fx.Int32(0)).select(
                        fx.Int32(w[0]),
                        (slot == fx.Int32(1)).select(
                            fx.Int32(w[1]),
                            (slot == fx.Int32(2)).select(
                                fx.Int32(w[2]), fx.Int32(w[3])
                            ),
                        ),
                    )
                    keep = word > drop_thr
                    dpi = keep.select(fastmath.mul(dpi, drop_scale), c_zero)
                ds = fastmath.mul(p, fastmath.sub(dpi, delta[i]))
                lds_st(O_DS + pair_m[i] * fx.Int32(BN) + pair_n[i], ds)
                if const_expr(STORE_DB):
                    # one writer per element: this pair's thread; only a requested dB (`stride_db_seq_q != 0`), a live q row and a live kv column
                    with _if_then(
                        _scf.IfOp(
                            fx.as_ir_value(
                                db_requested & pair_in[i] & (kv_col < seqlen_k)
                            )
                        )
                    ):
                        fx.ptr_store(
                            ds,
                            db_p
                            + fx.Int64(
                                db_base
                                + fx.Index(pair_m[i] + start_q) * db_sseq
                                + fx.Index(kv_col)
                            ),
                        )
                if const_expr(DUMP):
                    it = (kv0_i32 - kv_lo_i32) >> fx.Int32(BN_LOG2)
                    slot_i = (it == fx.Int32(0)).select(
                        fx.Int32(0),
                        (it == fx.Int32(1)).select(fx.Int32(1), fx.Int32(2)),
                    )
                    do_dump = is_wg0 & (
                        (it == fx.Int32(0))
                        | (it == fx.Int32(1))
                        | ((it >= fx.Int32(2)) & (it == n_iter - fx.Int32(1)))
                    )
                    sbase = (
                        fx.Int64(DUMP_HEADER_WORDS)
                        + fx.Int64(slot_i) * fx.Int64(DUMP_SLOT_WORDS)
                        + fx.Int64(pair_m[i] * fx.Int32(BN) + pair_n[i])
                    )
                    ok = vis & pair_in[i]
                    sd = fastmath.mul(s[i], sm_scale)
                    if const_expr(BIAS):
                        sd = fastmath.add(sd, b_val)
                    with _if_then(_scf.IfOp(fx.as_ir_value(do_dump))):
                        fx.ptr_store(ok.select(sd, c_neg_inf), dump_p + sbase)
                        fx.ptr_store(p, dump_p + sbase + fx.Int64(DUMP_TILE_WORDS))
                        fx.ptr_store(
                            ok.select(dpi, c_zero),
                            dump_p + sbase + fx.Int64(2 * DUMP_TILE_WORDS),
                        )
                        fx.ptr_store(ds, dump_p + sbase + fx.Int64(3 * DUMP_TILE_WORDS))

            # (3) owner accumulators += dS . K over the kv tile, slab by slab
            new = list(accs)
            for c in range_constexpr(NCH):
                gpu.barrier()
                if const_expr(CAUSAL):
                    stage(
                        k_p,
                        k_base,
                        k_sseq,
                        kv0_i32,
                        BN,
                        live_hi,
                        qk_lim,
                        O_K,
                        c,
                        live_lo,
                    )
                else:
                    stage(k_p, k_base, k_sseq, kv0_i32, BN, seqlen_k, qk_lim, O_K, c)
                gpu.barrier()
                for m in range_constexpr(BN):
                    dsv = lds_ld(O_DS + own_row * fx.Int32(BN) + fx.Int32(m))
                    for j in range_constexpr(J):
                        col = cpart + fx.Int32(j * TPR)
                        aidx = c * J + j
                        new[aidx] = new[aidx] + dsv * lds_ld(
                            O_K + fx.Int32(m * DCP) + col
                        )

            if const_expr(DUMP):
                with _if_then(_scf.IfOp(fx.as_ir_value(do_dump))):
                    abase = (
                        fx.Int64(DUMP_HEADER_WORDS)
                        + fx.Int64(slot_i) * fx.Int64(DUMP_SLOT_WORDS)
                        + fx.Int64(4 * DUMP_TILE_WORDS)
                    )
                    for c in range_constexpr(NCH):
                        for j in range_constexpr(J):
                            col = fx.Int32(c * DC + j * TPR) + cpart
                            fx.ptr_store(
                                new[c * J + j],
                                dump_p + abase + fx.Int64(own_row * fx.Int32(HD) + col),
                            )
            return [fx.as_ir_value(v) for v in new]

        accs = [fx.as_ir_value(c_zero) for _ in range_constexpr(NACC)]
        loop_results = accs
        for kv_block_start, inner in range(
            fx.Index(kv_lo_i32), fx.Index(kv_hi_i32), BN, init=accs
        ):
            loop_results = yield step(
                fx.Int32(kv_block_start),
                [fx.Float32(inner[i]) for i in range_constexpr(NACC)],
            )
        # an scf.for with one carried value hands it back unwrapped
        if const_expr(NACC == 1):
            loop_results = [loop_results]

        # ---- scale and store dQ (sm_scale applied once): element-wise, so a column past hdim_qk is never written ----
        own_q = start_q + own_row
        q_live = own_q < seqlen_q
        if const_expr(CAUSAL):
            # An empty row can share a KV iteration with a nonempty row; it still owns a zero store.
            row_has_keys = common_utils.smax(
                own_q - wl, fx.Int32(0)
            ) < common_utils.smin(own_q + wr + fx.Int32(1), seqlen_k)
        for c in range_constexpr(NCH):
            for j in range_constexpr(J):
                col = fx.Int32(c * DC + j * TPR) + cpart
                cond = q_live
                if const_expr(PADDED_HEAD):
                    cond = cond & (col < qk_lim)
                with _if_then(_scf.IfOp(fx.as_ir_value(cond))):
                    val = fx.Float32(loop_results[c * J + j]) * sm_scale
                    if const_expr(CAUSAL):
                        val = row_has_keys.select(val, c_zero)
                    fx.ptr_store(
                        val,
                        dq_p
                        + fx.Int64(dq_base + fx.Index(own_q) * dq_sseq + fx.Index(col)),
                    )

    emit_dq_body = emit_dq_wmma if fp32_wmma else emit_dq_valu

    # ---- kernel + launcher -------------------------------------------------------------------------------------------------------
    _value_attrs = (
        {"rocdl.waves_per_eu": knobs.waves_per_eu} if knobs.waves_per_eu else {}
    )

    @flyc.kernel(known_block_size=[T, 1, 1])
    def fmha_bwd_dq_f32_gfx1250_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        B: fx.Pointer,
        DO: fx.Pointer,
        DQ: fx.Pointer,
        DB: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        mul_Q: fx.Int64,
        mul_K: fx.Int64,
        off_V: fx.Pointer,
        mul_V: fx.Int64,
        off_DO: fx.Pointer,
        mul_DO: fx.Int64,
        off_DQ: fx.Pointer,
        mul_DQ: fx.Int64,
        varlen_bits: fx.Int32,
        num_seqlens: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        philox_seed_ptr: fx.Pointer,
        philox_offset1: fx.Pointer,
        philox_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        num_head_q: fx.Int32,
        num_head_k: fx.Int32,
        hdim_qk: fx.Int32,
        hdim_vo: fx.Int32,
        sm_scale: fx.Float32,
        stride_q_batch: fx.Int64,
        stride_q_head: fx.Int64,
        stride_q_seq: fx.Int64,
        stride_k_batch: fx.Int64,
        stride_k_head: fx.Int64,
        stride_k_seq: fx.Int64,
        stride_v_batch: fx.Int64,
        stride_v_head: fx.Int64,
        stride_v_seq: fx.Int64,
        stride_do_batch: fx.Int64,
        stride_do_head: fx.Int64,
        stride_do_seq: fx.Int64,
        stride_dq_batch: fx.Int64,
        stride_dq_head: fx.Int64,
        stride_dq_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        stride_db_batch: fx.Int64,
        stride_db_head: fx.Int64,
        stride_db_seq_q: fx.Int64,
        rt_flags: fx.Int32,
    ):
        emit_dq_body(
            _WireArgs(
                Q=Q,
                K=K,
                V=V,
                DO=DO,
                DQ=DQ,
                LSE=LSE,
                Delta=Delta,
                seqinfo_q0=seqinfo_q0,
                seqinfo_q1=seqinfo_q1,
                seqinfo_k0=seqinfo_k0,
                seqinfo_k1=seqinfo_k1,
                mul_Q=mul_Q,
                mul_K=mul_K,
                off_V=off_V,
                mul_V=mul_V,
                off_DO=off_DO,
                mul_DO=mul_DO,
                off_DQ=off_DQ,
                mul_DQ=mul_DQ,
                varlen_bits=varlen_bits,
                num_seqlens=num_seqlens,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                window_left=window_left,
                window_right=window_right,
                philox_seed_ptr=philox_seed_ptr,
                philox_offset1=philox_offset1,
                philox_offset2=philox_offset2,
                idropout_p=idropout_p,
                dropout_scale=dropout_scale,
                num_head_q=num_head_q,
                num_head_k=num_head_k,
                hdim_qk=hdim_qk,
                hdim_vo=hdim_vo,
                sm_scale=sm_scale,
                stride_q_batch=stride_q_batch,
                stride_q_head=stride_q_head,
                stride_q_seq=stride_q_seq,
                stride_k_batch=stride_k_batch,
                stride_k_head=stride_k_head,
                stride_k_seq=stride_k_seq,
                stride_v_batch=stride_v_batch,
                stride_v_head=stride_v_head,
                stride_v_seq=stride_v_seq,
                stride_do_batch=stride_do_batch,
                stride_do_head=stride_do_head,
                stride_do_seq=stride_do_seq,
                stride_dq_batch=stride_dq_batch,
                stride_dq_head=stride_dq_head,
                stride_dq_seq=stride_dq_seq,
                B=B,
                DB=DB,
                stride_b_batch=stride_b_batch,
                stride_b_head=stride_b_head,
                stride_b_seq_q=stride_b_seq_q,
                stride_db_batch=stride_db_batch,
                stride_db_head=stride_db_head,
                stride_db_seq_q=stride_db_seq_q,
                rt_flags=rt_flags,
            )
        )

    @flyc.jit
    def launch_fmha_bwd_dq_f32_gfx11(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        Bias: fx.Pointer,
        DO: fx.Pointer,
        DQ: fx.Pointer,
        DB: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        batch_size: fx.Int32,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        mul_Q: fx.Int64,
        mul_K: fx.Int64,
        off_V: fx.Pointer,
        mul_V: fx.Int64,
        off_DO: fx.Pointer,
        mul_DO: fx.Int64,
        off_DQ: fx.Pointer,
        mul_DQ: fx.Int64,
        varlen_bits: fx.Int32,
        num_seqlens: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        philox_seed_ptr: fx.Pointer,
        philox_offset1: fx.Pointer,
        philox_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        num_head_q: fx.Int32,
        num_head_k: fx.Int32,
        hdim_qk: fx.Int32,
        hdim_vo: fx.Int32,
        sm_scale: fx.Float32,
        stride_q_batch: fx.Int64,
        stride_q_head: fx.Int64,
        stride_q_seq: fx.Int64,
        stride_k_batch: fx.Int64,
        stride_k_head: fx.Int64,
        stride_k_seq: fx.Int64,
        stride_v_batch: fx.Int64,
        stride_v_head: fx.Int64,
        stride_v_seq: fx.Int64,
        stride_do_batch: fx.Int64,
        stride_do_head: fx.Int64,
        stride_do_seq: fx.Int64,
        stride_dq_batch: fx.Int64,
        stride_dq_head: fx.Int64,
        stride_dq_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        stride_db_batch: fx.Int64,
        stride_db_head: fx.Int64,
        stride_db_seq_q: fx.Int64,
        rt_flags: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = _cache_tag
        bs_idx = fx.Index(num_seqlens if num_seqlens != fx.Int32(0) else batch_size)
        num_q_blocks = (fx.Index(max_seqlen_q) + BM - 1) // BM
        fmha_bwd_dq_f32_gfx1250_kernel(
            Q,
            K,
            V,
            Bias,
            DO,
            DQ,
            DB,
            LSE,
            Delta,
            seqinfo_q0,
            seqinfo_q1,
            seqinfo_k0,
            seqinfo_k1,
            mul_Q,
            mul_K,
            off_V,
            mul_V,
            off_DO,
            mul_DO,
            off_DQ,
            mul_DQ,
            varlen_bits,
            num_seqlens,
            max_seqlen_q,
            max_seqlen_k,
            window_left,
            window_right,
            philox_seed_ptr,
            philox_offset1,
            philox_offset2,
            idropout_p,
            dropout_scale,
            num_head_q,
            num_head_k,
            hdim_qk,
            hdim_vo,
            sm_scale,
            stride_q_batch,
            stride_q_head,
            stride_q_seq,
            stride_k_batch,
            stride_k_head,
            stride_k_seq,
            stride_v_batch,
            stride_v_head,
            stride_v_seq,
            stride_do_batch,
            stride_do_head,
            stride_do_seq,
            stride_dq_batch,
            stride_dq_head,
            stride_dq_seq,
            stride_b_batch,
            stride_b_head,
            stride_b_seq_q,
            stride_db_batch,
            stride_db_head,
            stride_db_seq_q,
            rt_flags,
            value_attrs=_value_attrs,
        ).launch(
            grid=(num_head_q, num_q_blocks, bs_idx), block=(T, 1, 1), stream=stream
        )

    _entry = launch_fmha_bwd_dq_f32_gfx11

    if DUMP:

        @flyc.kernel(known_block_size=[T, 1, 1])
        def fmha_bwd_dq_f32_gfx11_dump_kernel(
            Q: fx.Pointer,
            K: fx.Pointer,
            V: fx.Pointer,
            B: fx.Pointer,
            DO: fx.Pointer,
            DQ: fx.Pointer,
            DB: fx.Pointer,
            LSE: fx.Pointer,
            Delta: fx.Pointer,
            seqinfo_q0: fx.Pointer,
            seqinfo_q1: fx.Pointer,
            seqinfo_k0: fx.Pointer,
            seqinfo_k1: fx.Pointer,
            mul_Q: fx.Int64,
            mul_K: fx.Int64,
            off_V: fx.Pointer,
            mul_V: fx.Int64,
            off_DO: fx.Pointer,
            mul_DO: fx.Int64,
            off_DQ: fx.Pointer,
            mul_DQ: fx.Int64,
            varlen_bits: fx.Int32,
            num_seqlens: fx.Int32,
            max_seqlen_q: fx.Int32,
            max_seqlen_k: fx.Int32,
            window_left: fx.Int32,
            window_right: fx.Int32,
            philox_seed_ptr: fx.Pointer,
            philox_offset1: fx.Pointer,
            philox_offset2: fx.Int64,
            idropout_p: fx.Int32,
            dropout_scale: fx.Float32,
            num_head_q: fx.Int32,
            num_head_k: fx.Int32,
            hdim_qk: fx.Int32,
            hdim_vo: fx.Int32,
            sm_scale: fx.Float32,
            stride_q_batch: fx.Int64,
            stride_q_head: fx.Int64,
            stride_q_seq: fx.Int64,
            stride_k_batch: fx.Int64,
            stride_k_head: fx.Int64,
            stride_k_seq: fx.Int64,
            stride_v_batch: fx.Int64,
            stride_v_head: fx.Int64,
            stride_v_seq: fx.Int64,
            stride_do_batch: fx.Int64,
            stride_do_head: fx.Int64,
            stride_do_seq: fx.Int64,
            stride_dq_batch: fx.Int64,
            stride_dq_head: fx.Int64,
            stride_dq_seq: fx.Int64,
            stride_b_batch: fx.Int64,
            stride_b_head: fx.Int64,
            stride_b_seq_q: fx.Int64,
            stride_db_batch: fx.Int64,
            stride_db_head: fx.Int64,
            stride_db_seq_q: fx.Int64,
            rt_flags: fx.Int32,
            dump: fx.Pointer,
        ):
            emit_dq_body(
                _WireArgs(
                    Q=Q,
                    K=K,
                    V=V,
                    DO=DO,
                    DQ=DQ,
                    LSE=LSE,
                    Delta=Delta,
                    seqinfo_q0=seqinfo_q0,
                    seqinfo_q1=seqinfo_q1,
                    seqinfo_k0=seqinfo_k0,
                    seqinfo_k1=seqinfo_k1,
                    mul_Q=mul_Q,
                    mul_K=mul_K,
                    off_V=off_V,
                    mul_V=mul_V,
                    off_DO=off_DO,
                    mul_DO=mul_DO,
                    off_DQ=off_DQ,
                    mul_DQ=mul_DQ,
                    varlen_bits=varlen_bits,
                    num_seqlens=num_seqlens,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_seqlen_k,
                    window_left=window_left,
                    window_right=window_right,
                    philox_seed_ptr=philox_seed_ptr,
                    philox_offset1=philox_offset1,
                    philox_offset2=philox_offset2,
                    idropout_p=idropout_p,
                    dropout_scale=dropout_scale,
                    num_head_q=num_head_q,
                    num_head_k=num_head_k,
                    hdim_qk=hdim_qk,
                    hdim_vo=hdim_vo,
                    sm_scale=sm_scale,
                    stride_q_batch=stride_q_batch,
                    stride_q_head=stride_q_head,
                    stride_q_seq=stride_q_seq,
                    stride_k_batch=stride_k_batch,
                    stride_k_head=stride_k_head,
                    stride_k_seq=stride_k_seq,
                    stride_v_batch=stride_v_batch,
                    stride_v_head=stride_v_head,
                    stride_v_seq=stride_v_seq,
                    stride_do_batch=stride_do_batch,
                    stride_do_head=stride_do_head,
                    stride_do_seq=stride_do_seq,
                    stride_dq_batch=stride_dq_batch,
                    stride_dq_head=stride_dq_head,
                    stride_dq_seq=stride_dq_seq,
                    B=B,
                    DB=DB,
                    stride_b_batch=stride_b_batch,
                    stride_b_head=stride_b_head,
                    stride_b_seq_q=stride_b_seq_q,
                    stride_db_batch=stride_db_batch,
                    stride_db_head=stride_db_head,
                    stride_db_seq_q=stride_db_seq_q,
                    rt_flags=rt_flags,
                    dump=dump,
                )
            )

        @flyc.jit
        def launch_fmha_bwd_dq_f32_gfx11_dump(
            Q: fx.Pointer,
            K: fx.Pointer,
            V: fx.Pointer,
            Bias: fx.Pointer,
            DO: fx.Pointer,
            DQ: fx.Pointer,
            DB: fx.Pointer,
            LSE: fx.Pointer,
            Delta: fx.Pointer,
            batch_size: fx.Int32,
            seqinfo_q0: fx.Pointer,
            seqinfo_q1: fx.Pointer,
            seqinfo_k0: fx.Pointer,
            seqinfo_k1: fx.Pointer,
            mul_Q: fx.Int64,
            mul_K: fx.Int64,
            off_V: fx.Pointer,
            mul_V: fx.Int64,
            off_DO: fx.Pointer,
            mul_DO: fx.Int64,
            off_DQ: fx.Pointer,
            mul_DQ: fx.Int64,
            varlen_bits: fx.Int32,
            num_seqlens: fx.Int32,
            max_seqlen_q: fx.Int32,
            max_seqlen_k: fx.Int32,
            window_left: fx.Int32,
            window_right: fx.Int32,
            philox_seed_ptr: fx.Pointer,
            philox_offset1: fx.Pointer,
            philox_offset2: fx.Int64,
            idropout_p: fx.Int32,
            dropout_scale: fx.Float32,
            num_head_q: fx.Int32,
            num_head_k: fx.Int32,
            hdim_qk: fx.Int32,
            hdim_vo: fx.Int32,
            sm_scale: fx.Float32,
            stride_q_batch: fx.Int64,
            stride_q_head: fx.Int64,
            stride_q_seq: fx.Int64,
            stride_k_batch: fx.Int64,
            stride_k_head: fx.Int64,
            stride_k_seq: fx.Int64,
            stride_v_batch: fx.Int64,
            stride_v_head: fx.Int64,
            stride_v_seq: fx.Int64,
            stride_do_batch: fx.Int64,
            stride_do_head: fx.Int64,
            stride_do_seq: fx.Int64,
            stride_dq_batch: fx.Int64,
            stride_dq_head: fx.Int64,
            stride_dq_seq: fx.Int64,
            stride_b_batch: fx.Int64,
            stride_b_head: fx.Int64,
            stride_b_seq_q: fx.Int64,
            stride_db_batch: fx.Int64,
            stride_db_head: fx.Int64,
            stride_db_seq_q: fx.Int64,
            rt_flags: fx.Int32,
            dump: fx.Pointer,
            stream: fx.Stream = fx.Stream(None),
        ):
            _ = _cache_tag
            bs_idx = fx.Index(num_seqlens if num_seqlens != fx.Int32(0) else batch_size)
            num_q_blocks = (fx.Index(max_seqlen_q) + BM - 1) // BM
            fmha_bwd_dq_f32_gfx11_dump_kernel(
                Q,
                K,
                V,
                Bias,
                DO,
                DQ,
                DB,
                LSE,
                Delta,
                seqinfo_q0,
                seqinfo_q1,
                seqinfo_k0,
                seqinfo_k1,
                mul_Q,
                mul_K,
                off_V,
                mul_V,
                off_DO,
                mul_DO,
                off_DQ,
                mul_DQ,
                varlen_bits,
                num_seqlens,
                max_seqlen_q,
                max_seqlen_k,
                window_left,
                window_right,
                philox_seed_ptr,
                philox_offset1,
                philox_offset2,
                idropout_p,
                dropout_scale,
                num_head_q,
                num_head_k,
                hdim_qk,
                hdim_vo,
                sm_scale,
                stride_q_batch,
                stride_q_head,
                stride_q_seq,
                stride_k_batch,
                stride_k_head,
                stride_k_seq,
                stride_v_batch,
                stride_v_head,
                stride_v_seq,
                stride_do_batch,
                stride_do_head,
                stride_do_seq,
                stride_dq_batch,
                stride_dq_head,
                stride_dq_seq,
                stride_b_batch,
                stride_b_head,
                stride_b_seq_q,
                stride_db_batch,
                stride_db_head,
                stride_db_seq_q,
                rt_flags,
                dump,
                value_attrs=_value_attrs,
            ).launch(
                grid=(num_head_q, num_q_blocks, bs_idx), block=(T, 1, 1), stream=stream
            )

        _entry = launch_fmha_bwd_dq_f32_gfx11_dump

    def _launch(*packed):
        """`packed` = the launcher's arguments in wire order, stream last."""
        with CompilationContext.compile_hints(_COMPILE_HINTS):
            return _entry(*packed)

    _launch.knobs = knobs
    _launch.block_m = BM
    _launch.cache_tag = _cache_tag
    return _launch
