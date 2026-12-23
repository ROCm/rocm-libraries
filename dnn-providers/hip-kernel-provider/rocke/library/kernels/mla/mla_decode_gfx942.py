# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""gfx942 bf16 weight-absorbed MLA decode main kernel, routes split and streamk.

One latent KV head, ``H`` query heads, query length 1. A workgroup of four waves
owns ``4 * heads_per_wave`` consecutive heads of one batch row and a token range
``[t0, t1)`` of it (:func:`kernels.mla._mla_decode_common.emit_split_work`). It
walks the range in tiles of 16 tokens and writes either the final bf16 output
and the natural-log LSE (``direct``: the workgroup covers the whole batch row) or
a normalised partial ``O`` (fp32, or bf16 with ``spec.partial_dtype == "bf16"``) and its
LSE (the merge kernel combines those). Route streamk runs the same body once per segment of
a persistent workgroup (``enter_route_work`` / ``leave_route_work``).

Dataflow of one step, per wave (``HPW`` heads = ``HPW / 16`` head tiles)::

    Sᵀ[16 tok, 16 heads] = K . Qᵀ      36 MFMA 16x16x16 per head tile; Q lives in
                                       registers for the whole kernel
    online softmax per head            one head per lane and token group; exp2 with
                                       log2(e) folded into the scale, lazy rescale
    Oᵀ[512 latent, 16 heads] += Vᵀ . Pᵀ   32 MFMA per head tile; P stays in registers

The 16-token KV tile (16 rows of 1152 B: 512 nope + 64 rope columns, gathered by
``kv_indices``) goes global -> LDS directly (``buffer_load ... lds``, one dword
per lane = 256 contiguous LDS bytes per wave instruction) into a ring of
``kv_slots`` slots, and serves K (all 576 columns) and V (the first 512).

**LDS layout.** Per slot the nope part is ``[16][1024 B]`` and the rope part
``[16][128 B]``, both unpadded. Rows are XOR-swizzled at 16 B granularity inside
each 128 B block (granule ``g`` of row ``r`` sits at ``g ^ sw(r)``, ``sw`` swapping
bits 1 and 2 of ``r & 7``; the plain ``r & 7`` leaves the V reads with bank
conflicts, see the swizzle notes in the builder). A direct
LDS load writes lane ``i`` to ``M0 + 4 i`` whatever its source, so the swizzle is
applied in the per-lane *source* address; the K reads (``ds_read_b128``: eight
consecutive rows at one column) and the V reads (``ds_read_b128``: sixteen
consecutive 16 B column slices of one row) then spread over all banks. A wave
moves four rows per tile: 16 instructions of 256 B for the nope halves and 2 for
the rope halves (two rows each).

**Schedules.** ``kv_slots == 2`` runs one sequential step per tile (scores, softmax,
PV). ``kv_slots == 3`` runs a software-pipelined step: step ``i`` computes the scores
of tile ``i + 1`` while the VALU and cross-lane work of the softmax of tile ``i`` runs
in the gaps between those MFMAs (a ``sched_barrier`` between rounds keeps the
interleaving), then the PV of tile ``i``. The DMA of tile ``i + 2`` goes into the
slot tile ``i - 1`` just vacated. Both run the loop unrolled by the ring depth, so the
slot of every access is static. The masked tail runs only the steps whose tile exists
(a zero- or one-trip loop per step) and issues no DMA for a tile past the end, so a
range of one or two tiles does not walk the empty steps of the unrolled body.

**K and V operands.** K is the MFMA A operand (``m`` = token), read 16 B per lane:
pair ``p`` gives columns ``32 p + 8 g .. + 8`` (``g = lane // 16``), two k-steps;
Q carries the same column permutation. V is read without a transpose: row ``m`` of
latent tile ``8 G + e`` is column ``128 G + 8 m + e``, so one 16 B read of a token row
hands a lane its element of eight latent tiles and four reads (one per token of the
lane's group) feed eight MFMAs after a ``v_perm`` gather. The accumulator rows come
back in the same permutation: register ``r`` of tile ``8 G + e`` of lane group ``g``
is latent column ``128 G + 32 g + 8 r + e``. The output tile (the fp32 accumulator,
rounded to bf16 for a bf16 partial or the final output) goes to global memory
through LDS (the ring is idle after the loop) so that it leaves as full lines.

**Pool limit.** Row offsets are 32-bit byte offsets: ``kv`` rows must lie below
2 GiB (``KV_RSRC_BYTES``); the host must refuse larger pools.
"""

from __future__ import annotations

from contextlib import ExitStack

from rocke.core.ir import BF16, F32, I64, NON_TEMPORAL, KernelDef
from rocke.helpers.attention import safe_inv_l
from rocke.helpers.attention_fwd_ext import natural_lse_from_log2_stats

from kernels.common._bf16_rne import bf16x4_rne_finite
from kernels.common._read_ahead import read_ahead
from kernels.mla._mla_body import (
    half4,
    lane_ids,
    mfma_16x16x16,
    pack_p,
    pick4,
    query_reduce,
    rescale_if_any,
    run_k_loops,
    shift,
    softmax_consts,
    softmax_iter_args,
    split_softmax_state,
    acc_iter_args,
    zero_tiles,
)
from kernels.mla._mla_prefill_gfx942_body import AgprAcc
from kernels.mla._mla_decode_common import (
    IrIndex,
    MlaDecodeSpec,
    enter_route_work,
    leave_route_work,
    loaded_llvm_major,
    open_decode_kernel,
    pinned_lane,
)

__all__ = [
    "supports_mla_decode_gfx942",
    "compiler_refusal",
    "build_mla_decode_fwd_gfx942",
    "KV_RSRC_BYTES",
]

# Tokens per step: one 16x16x16 MFMA tile of keys.
BN = 16
# Waves per workgroup (the DMA split and the head ownership assume four).
WAVES = 4
# 512 latent columns = 32 MFMA tiles of 16 per head tile.
N_LAT = 32
# K reduction: 576 columns = 18 pairs of two 16-wide k-steps.
K_PAIRS = 18
NOPE_PAIRS = 16
# One KV slot: 16 nope rows of 1024 B and 16 rope rows of 128 B.
NOPE_ELEMS = BN * 512
ROPE_ELEMS = BN * 64
SLOT_BYTES = (NOPE_ELEMS + ROPE_ELEMS) * 2
# DMA instructions one wave issues per tile: 4 rows x 4 nope chunks + 2 rope.
DMA_PER_TILE = 18
# Read-ahead depths (k-step pairs / PV groups) of the LDS operand reads, by head
# tiles per wave: two tiles hold twice the Q and score registers, and the deeper
# read-ahead of the one-tile layout spills there.
K_PREFETCH = {1: 8, 2: 1}
V_PREFETCH = {1: 2, 2: 1}
# k-step pairs of the next tile's scores issued after each softmax stage.
QK_PAIRS_PER_STAGE = 5
# ``num_records`` of the kv buffer resource (offsets are 32-bit bytes).
KV_RSRC_BYTES = 0x7FFF0000
LDS_BYTES = 65536
# The AGPR-pinned accumulator needs a backend that keeps its own allocations out of
# the AGPR file (the ``agpr_alloc`` attribute); older compilers ignore it.
AGPR_MIN_LLVM_MAJOR = 22


def supports_mla_decode_gfx942(spec: MlaDecodeSpec) -> tuple[bool, str]:
    """Admission of ``spec`` by the gfx942 main kernel, with the reason when refused."""
    if spec.arch != "gfx942":
        return False, f"arch {spec.arch!r}: this kernel is gfx942 only"
    if spec.bn() != BN:
        return False, f"block_n {spec.bn()}: the gfx942 kernel steps {BN} tokens"
    if spec.waves != WAVES:
        return False, f"waves {spec.waves}: the gfx942 kernel runs {WAVES} waves"
    if spec.slots() < 2 or spec.slots() * SLOT_BYTES > LDS_BYTES:
        return False, (
            f"kv_slots {spec.slots()}: {SLOT_BYTES} B per slot must fit "
            f"{LDS_BYTES} B of LDS in 2..{LDS_BYTES // SLOT_BYTES} slots"
        )
    return True, ""


def compiler_refusal(spec: MlaDecodeSpec, llvm_major: int | None) -> str:
    """Why a compiler of LLVM major ``llvm_major`` cannot compile ``spec`` ('' when it can).

    Admission above is a function of the spec alone (the emitted IR does not depend on the
    compiler that is loaded), so dispatch admission does not change with the host's COMGR.
    Whether the *backend* honours what the IR asks for is a property of the compiler that
    compiles it: ``heads_per_wave=32`` pins the accumulator in AGPRs with ``agpr_alloc``,
    which older backends ignore. :func:`build_mla_decode_fwd_gfx942` (the one place every
    compile of a decode kernel starts: the runner, the dispatch candidate's ``build``)
    calls this with the major of the loaded compiler; ``None`` (not queryable) is let through.
    """
    if _agpr_acc(spec) and llvm_major is not None and llvm_major < AGPR_MIN_LLVM_MAJOR:
        return (
            "heads_per_wave=32 pins the accumulator in AGPRs, which needs the "
            f"backend to honour agpr_alloc (LLVM {AGPR_MIN_LLVM_MAJOR}+), got "
            f"LLVM {llvm_major}"
        )
    return ""


def _agpr_acc(spec: MlaDecodeSpec) -> bool:
    """Whether the O accumulator lives in fixed AGPRs (256 registers at 32 heads)."""
    return spec.heads_per_wave == 32


def swizzle(row):
    """The 16 B-granule XOR of KV row ``row`` inside each 128 B block of its LDS row:
    ``sw(r) = r0 | r2 << 1 | r1 << 2`` over the low three bits of ``r`` (module docstring).
    Ints (the model) or :class:`IrIndex` (the emitter)."""
    return (row & 1) + ((row // 4) & 1) * 2 + ((row // 2) & 1) * 4


def nope_byte(row: int, granule: int) -> int:
    """Byte offset inside the nope tile of 16 B granule ``granule`` (0..63) of row ``row``:
    rows are ``[16][1024 B]`` and the granule sits at ``g ^ swizzle(row)`` in its 128 B block.
    """
    block, g = divmod(granule, 8)
    return row * 1024 + block * 128 + 16 * (g ^ swizzle(row))


def rope_byte(row: int, granule: int) -> int:
    """Byte offset inside the rope tile (``[16][128 B]``) of granule ``granule`` (0..7) of row ``row``."""
    return row * 128 + 16 * (granule ^ swizzle(row))


def build_mla_decode_fwd_gfx942(spec: MlaDecodeSpec) -> KernelDef:
    """The gfx942 route-split decode kernel for ``spec`` (see the module docstring)."""
    ok, why = supports_mla_decode_gfx942(spec)
    if not ok:
        raise ValueError(f"build_mla_decode_fwd_gfx942: {why}")
    why = compiler_refusal(spec, loaded_llvm_major())
    if why:
        raise ValueError(f"build_mla_decode_fwd_gfx942: {spec.kernel_name()}: {why}")
    dtype = BF16
    HPW = spec.heads_per_wave
    MT = HPW // 16  # head tiles per wave
    SLOTS = spec.slots()
    # Three slots run the software-pipelined step (QK of tile i + 1 overlaps the
    # softmax of tile i); two run the sequential QK -> softmax -> PV step.
    PIPELINED = SLOTS == 3
    D = SLOTS - 1  # tiles in flight ahead of the one being read
    H = spec.num_heads
    # Cache policy of the KV tile loads: every row is read once per launch, so a pool
    # larger than the last-level cache gains from not allocating it (non-temporal);
    # a small pool re-read by the next launch loses its cache hits.
    kv_aux = NON_TEMPORAL if spec.kv_nt else 0
    # Partial O storage: fp32, or bf16 rounded to nearest even (the merge reads half the bytes).
    PART_BF16 = spec.partial_dtype == "bf16"

    AGPR = _agpr_acc(spec)
    b, p = open_decode_kernel(spec)
    b.kernel.attrs["lds_alias_scopes"] = True
    if AGPR:
        # The accumulator is pinned by inline asm; keep the backend out of the AGPRs.
        b.kernel.attrs["agpr_alloc"] = (0, 0)

    lanes = lane_ids(b)
    lane, lane_row, lane_kq = lanes.lane, lanes.lane_row, lanes.lane_kq
    wave_u = b.readfirstlane(lanes.wave)
    c = lambda v: b.const_i32(v)  # noqa: E731

    hg = b.block_id_x()
    # Both routes run the body below once per (batch row, token range): route split once, route
    # streamk once per segment of the workgroup (the scope closes after the epilogue).
    segment_scope = ExitStack()
    w = enter_route_work(b, p, spec, segment_scope)
    batch = w.batch
    if spec.route == "streamk":
        lane = pinned_lane(b, lanes.tid)
        lane_row, lane_kq = b.mod(lane, c(16)), b.mul(b.div(lane, c(16)), c(4))

    len_r = b.sub(w.t1, w.t0)
    n_tiles = b.div(b.add(len_r, c(BN - 1)), c(BN))
    consts = softmax_consts(b, p.sm_scale)
    neg_inf = b.const_f32(float("-inf"))

    # The wave's heads: HPW consecutive heads of the workgroup's group.
    head_wave = b.add(b.mul(hg, c(WAVES * HPW)), b.mul(wave_u, c(HPW)))

    def head_of(mt: int):
        return b.add(shift(b, 16 * mt, head_wave), lane_row)

    g = b.div(lane, c(16))  # lane group: tokens 4 g .. 4 g + 3 of a 16-row tile

    def emit_empty():
        # No token: out = 0 / lse = -inf (direct), or part_lse = -inf (partial).
        for mt in range(MT):
            head = head_of(mt)
            with b.scf_if(b.cmp_lt(lane, c(16))):
                with b.scf_if_else(w.direct) as (then_c, else_c):
                    with then_c:
                        b.global_store(
                            p.lse, b.add(b.mul(batch, c(H)), head), neg_inf, align=4
                        )
                    with else_c:
                        b.global_store(
                            p.part_lse,
                            b.add(b.mul(w.slot, c(H)), head),
                            neg_inf,
                            align=4,
                        )
            with b.scf_if(w.direct):
                zeros = b.vec_trunc_f32_to_bf16(b.zero_vec_f32(4))
                row = b.mul(b.add(b.mul(batch, c(H)), head), c(512))
                for wi in range(N_LAT // 4):
                    for r in range(4):
                        b.global_store_vN(
                            p.out,
                            shift(b, 64 * wi + 4 * r, b.add(row, b.mul(lane_kq, c(4)))),
                            zeros,
                            4,
                            align=8,
                        )

    def emit_work():
        stride_b = b.mul(p.kv_row_stride, c(2))
        rsrc = b.buffer_rsrc(p.kv, b.const_i32(KV_RSRC_BYTES))
        last_tok = b.sub(w.t1, c(1))

        # ---- LDS ring: per slot, a nope tile and a rope tile -------------------
        nope = [
            b.smem_alloc(dtype, [NOPE_ELEMS], name_hint=f"nope{i}")
            for i in range(SLOTS)
        ]
        rope = [
            b.smem_alloc(dtype, [ROPE_ELEMS], name_hint=f"rope{i}")
            for i in range(SLOTS)
        ]
        nope_addr = [b.smem_addr_of(x) for x in nope]
        rope_addr = [b.smem_addr_of(x) for x in rope]

        # ---- query fragments: B operands, held for the whole range ------------
        # Lane (head n = lane % 16, group g) takes columns 32 pp + 8 g .. + 8 of
        # pair pp; half h of them is k-step 2 pp + h.
        q_frags = []

        def load_q():
            """Issue the query loads (filled into ``q_frags``): first of all the
            kernel's memory traffic, so they come back ahead of the tile DMAs."""
            for mt in range(MT):
                head = head_of(mt)
                base = b.add(
                    b.mul(b.add(b.mul(batch, c(H)), head), c(576)), b.mul(g, c(8))
                )
                frags = []
                for pp in range(K_PAIRS):
                    v8 = b.global_load_vN(
                        p.q, shift(b, 32 * pp, base), dtype, 8, align=16
                    )
                    frags += [half4(b, v8, 0, dtype), half4(b, v8, 1, dtype)]
                q_frags.append(frags)

        load_q()

        # ---- per-lane LDS offsets (elements) ------------------------------------
        m7 = b.land(lane_row, c(7))
        # The swizzle of row r is sw(r) = r0 | r2 << 1 | r1 << 2 (bits r1 and r2
        # swapped). The plain r & 7 makes two ``ds_read_b128`` lane groups of the V
        # read (rows 4 g + j, g odd or even) differ in bit 2 of the granule, which
        # the LDS reports as bank conflicts; swapped, they differ in bit 1 and the K
        # reads (one row per lane) stay conflict-free as well.
        m_rot = swizzle(IrIndex(b, lane_row)).value
        # K reads: row m, granule G (logical) of its 128 B block sits at G ^ sw(m).
        kn = [
            b.add(
                b.mul(lane_row, c(512)), b.mul(b.xor(b.add(g, c(4 * h)), m_rot), c(8))
            )
            for h in range(2)
        ]
        kr = [
            b.add(b.mul(lane_row, c(64)), b.mul(b.xor(b.add(g, c(4 * h)), m_rot), c(8)))
            for h in range(2)
        ]
        # V reads: token row 4 g + j, 16 B granule m + 16 G of the row (lane row m,
        # group G of 128 latent columns); its physical place is the logical granule
        # xor sw(4 g + j) = sw_j(j) ^ 2 (g & 1) in the low three bits, with
        # sw_j(j) = j0 | j1 << 2.
        v_gran = b.xor(b.land(lane_row, c(7)), b.mul(b.land(g, c(1)), c(2)))
        v_off = [
            b.add(
                b.add(b.mul(g, c(4 * 512)), c(512 * j)),
                b.mul(
                    b.add(
                        b.xor(v_gran, c((j & 1) | ((j >> 1) << 2))),
                        b.land(lane_row, c(8)),
                    ),
                    c(8),
                ),
            )
            for j in range(4)
        ]

        # ---- per-lane DMA source offsets (bytes within a row) -------------------
        # Wave rows 4 w + j; sw(row) = 2 (w & 1) ^ sw_j(j), sw_j(j) = j0 | j1 << 2.
        r0 = b.mul(b.land(wave_u, c(1)), c(2))
        u0 = b.xor(b.div(b.mod(lane, c(32)), c(4)), r0)
        vlow = b.add(b.mul(b.div(lane, c(32)), c(128)), b.mul(b.mod(lane, c(4)), c(4)))
        nope_voff = [
            b.add(vlow, b.mul(b.xor(u0, c((j & 1) | ((j >> 1) << 2))), c(16)))
            for j in range(4)
        ]
        half = b.div(lane, c(32))
        u_rope = b.div(b.mod(lane, c(32)), c(4))
        rope_voff = [
            b.add(
                b.add(
                    b.mul(
                        b.xor(u_rope, b.xor(r0, b.add(c(4 * cp), half))),
                        c(16),
                    ),
                    b.mul(b.mod(lane, c(4)), c(4)),
                ),
                c(1024),
            )
            for cp in range(2)
        ]
        lo_half = b.cmp_lt(lane, c(32))

        def load_ids(tile):
            """Token ids of the wave's four rows of ``tile`` (clamped to the range)."""
            base = b.add(b.add(w.t0, b.mul(tile, c(BN))), b.mul(wave_u, c(4)))
            return [
                b.global_load_i32(
                    p.kv_indices,
                    b.add(w.kv_row0, b.smin(shift(b, j, base), last_tok)),
                )
                for j in range(4)
            ]

        def dma_ops(ids, slot):
            """One thunk per DMA instruction of a tile into ``slot``."""
            toks = [b.mul(i, stride_b) for i in ids]
            row0 = b.mul(wave_u, c(4))
            ops = []
            for j in range(4):
                for ch in range(4):

                    def _n(j=j, ch=ch):
                        lds = b.smem_ptr_add(
                            nope_addr[slot],
                            b.zext(
                                shift(b, 256 * ch, b.mul(shift(b, j, row0), c(1024))),
                                I64,
                            ),
                        )
                        b.async_buffer_load_lds_addr(
                            rsrc,
                            lds,
                            nope_voff[j],
                            shift(b, 256 * ch, toks[j]),
                            1,
                            kv_aux,
                        )

                    ops.append(_n)
            for cp in range(2):

                def _r(cp=cp):
                    lds = b.smem_ptr_add(
                        rope_addr[slot],
                        b.zext(b.mul(shift(b, 2 * cp, row0), c(128)), I64),
                    )
                    voff = b.add(
                        b.select(lo_half, toks[2 * cp], toks[2 * cp + 1]), rope_voff[cp]
                    )
                    b.async_buffer_load_lds_addr(rsrc, lds, voff, c(0), 1, kv_aux)

                ops.append(_r)
            return ops

        iter_args = softmax_iter_args(consts, MT)
        if AGPR:
            acc_file = AgprAcc(b, MT * N_LAT)
        else:
            iter_args += acc_iter_args(b, MT, N_LAT)

        def qk_steps(slot, out):
            """Sᵀ = K . Qᵀ of the tile in ``slot`` as a generator: it yields after
            every pair of k-steps, and leaves one f32x4 per head tile in ``out``."""
            nope_s, rope_s = nope[slot], rope[slot]

            def k_read(pp):
                if pp < NOPE_PAIRS:
                    return b.smem_load_vN(
                        nope_s, shift(b, 64 * (pp // 2), kn[pp % 2]), dtype=dtype, n=8
                    )
                return b.smem_load_vN(rope_s, kr[pp - NOPE_PAIRS], dtype=dtype, n=8)

            s_acc = zero_tiles(b, MT)
            take_k = read_ahead(K_PAIRS, K_PREFETCH[MT], k_read)
            for pp in range(K_PAIRS):
                v8 = take_k(pp)
                for h in range(2):
                    a = half4(b, v8, h, dtype)
                    for mt in range(MT):
                        s_acc[mt] = mfma_16x16x16(
                            b, dtype, a, q_frags[mt][2 * pp + h], s_acc[mt]
                        )
                yield
            out.extend(s_acc)

        def softmax_stages(s_acc, ms, ls, k_tile, masked, out):
            """Online-softmax update of every head tile with the scores of tile
            ``k_tile``, as a generator yielding after each cross-lane exchange:
            ``out`` receives ``(m, l, alpha, any-lane-moved, P)`` lists per head
            tile. ``l`` stays a per-lane partial (its four lane groups are summed
            once, in the epilogue)."""
            kb = b.add(b.add(w.t0, b.mul(k_tile, c(BN))), lane_kq)
            sv, keep, lmax = [], [], []
            for mt in range(MT):
                svm, keepm = [], []
                for r in range(4):
                    sc = b.fmul(b.vec_extract(s_acc[mt], r), consts.scale_log2)
                    if masked:
                        kp = b.cmp_lt(shift(b, r, kb), w.t1)
                        keepm.append(kp)
                        sc = b.select(kp, sc, consts.neg_inf)
                    svm.append(sc)
                lm = svm[0]
                for v in svm[1:]:
                    lm = b.fmax(lm, v)
                sv.append(svm)
                keep.append(keepm)
                lmax.append(lm)
            # row max over the four lane groups of a head: xor 16, then xor 32
            half = [b.warp_shuffle_xor(lm, 16) for lm in lmax]
            yield
            lmax = [b.fmax(lm, h) for lm, h in zip(lmax, half, strict=True)]
            full = [b.warp_shuffle_xor(lm, 32) for lm in lmax]
            yield
            new_ms, new_ls, p_frags, alphas, needs = [], [], [], [], []
            for mt in range(MT):
                m_new = b.fmax(ms[mt], b.fmax(lmax[mt], full[mt]))
                need = b.fcmp("ogt", m_new, b.fadd(ms[mt], b.const_f32(spec.lazy_tau)))
                if spec.lazy_tau:
                    m_new = b.select(need, m_new, ms[mt])
                alpha = b.exp2_fast(b.fsub(ms[mt], m_new))
                pv = [b.exp2_fast(b.fsub(v, m_new)) for v in sv[mt]]
                if masked:
                    pv = [
                        b.select(kp, v, consts.zero)
                        for kp, v in zip(keep[mt], pv, strict=True)
                    ]
                lsum = b.fadd(b.fadd(pv[0], pv[1]), b.fadd(pv[2], pv[3]))
                new_ms.append(m_new)
                new_ls.append(b.fadd(b.fmul(ls[mt], alpha), lsum))
                alphas.append(alpha)
                needs.append(b.wave_any(b.select(need, c(1), c(0))))
                p_frags.append(pack_p(b, pv, 1, rne=True)[0])
            yield
            out.extend((new_ms, new_ls, alphas, needs, p_frags))

        def drain(gen):
            for _ in gen:
                pass

        def overlap(sm, qk, per_stage, dma):
            """Interleave the generators: ``per_stage`` k-step pairs of ``qk``
            after each stage of ``sm`` (a cross-lane exchange issues, MFMAs run
            while it completes), a ``sched_barrier`` between rounds so the
            scheduler keeps the order, then whatever is left of ``qk``."""
            per_round = -(-len(dma) // 4)
            for _ in sm:
                for _ in range(per_stage):
                    next(qk, None)
                for _ in range(per_round):
                    if dma:
                        dma.pop(0)()
                b.sched_barrier(0)
            drain(qk)
            while dma:
                dma.pop(0)()

        def v_reader(slot):
            """Read-ahead of the PV operands of the tile in ``slot``: the first
            groups are issued now, so their latency hides behind what runs before
            the PV."""
            nope_s = nope[slot]

            def v_read(grp):
                return [
                    b.smem_load_vN(
                        nope_s, shift(b, 128 * grp, v_off[j]), dtype=dtype, n=8
                    )
                    for j in range(4)
                ]

            return read_ahead(N_LAT // 8, V_PREFETCH[MT], v_read)

        def emit_pv(take_v, accs, alphas, needs, p_frags, tag):
            """Rescale the accumulator where some row max moved, then
            Oᵀ += Vᵀ . Pᵀ with V read without a transpose."""
            for mt in range(MT):
                if AGPR:
                    acc_file.scale_if(
                        needs[mt], range(mt * N_LAT, (mt + 1) * N_LAT), alphas[mt]
                    )
                else:
                    accs[mt] = rescale_if_any(
                        b, accs[mt], alphas[mt], needs[mt], tag=f"{tag}{mt}"
                    )
            for grp in range(N_LAT // 8):
                xs = take_v(grp)
                for e in range(8):
                    a_t = pick4(b, xs, e, dtype)
                    for mt in range(MT):
                        if AGPR:
                            acc_file.mfma(mt * N_LAT + 8 * grp + e, a_t, p_frags[mt])
                        else:
                            accs[mt][8 * grp + e] = mfma_16x16x16(
                                b, dtype, a_t, p_frags[mt], accs[mt][8 * grp + e]
                            )

        n_state = 4 + (MT if PIPELINED else 0)
        # ---- prologue: tiles 0 .. D-1 in flight, ids of tile D carried ---------
        if PIPELINED:
            # Tiles 0 and 1 in flight; tile 0's scores computed before the loop.
            for op in dma_ops(load_ids(c(0)), 0):
                op()
            with b.scf_if(b.cmp_gt(n_tiles, c(1))):
                for op in dma_ops(load_ids(c(1)), 1):
                    op()
            ids_carry = load_ids(c(2))
            # Tile 0 must have landed: tile 1's DMA behind it was issued only when
            # the range has a second tile.
            with b.scf_if_else(b.cmp_gt(n_tiles, c(1))) as (two_c, one_c):
                with two_c:
                    b.s_waitcnt(vmcnt=DMA_PER_TILE, lgkmcnt=0)
                with one_c:
                    b.s_waitcnt(vmcnt=0, lgkmcnt=0)
            b.s_barrier_bare(fence="compiler")
            s0 = []
            drain(qk_steps(0, s0))
            iter_args += [(f"s{mt}", s0[mt]) for mt in range(MT)]
        else:
            for t in range(D):
                for op in dma_ops(load_ids(c(t)), t):
                    op()
            ids_carry = load_ids(c(D))
        iter_args += [(f"id{j}", ids_carry[j]) for j in range(4)]

        def step(k_tile, state, masked, slot):
            ms, ls, accs = split_softmax_state(
                state[:-n_state], MT, 0 if AGPR else N_LAT
            )
            ids_in = list(state[-4:])
            tag = f"{int(masked)}{slot}"
            if PIPELINED:
                # Step i: the scores of tile i are in hand; tile i + 1 must have
                # landed (this wave's DMA, then every wave's) and every wave be done
                # with step i - 1, which frees the slot tile i + 2 goes into.
                # QK(i + 1) then runs on the MFMA pipe while the VALU and cross-lane
                # work of softmax(i) proceeds; PV(i) follows.
                s_cur = list(state[-n_state:-4])
                b.s_waitcnt(vmcnt=0, lgkmcnt=0)
                b.s_barrier_bare(fence="compiler")
                dma = dma_ops(ids_in, (slot + 2) % SLOTS)
                if masked:
                    # Only tiles that exist: a DMA of the tile past the end would
                    # only delay the epilogue's wait for it.
                    ahead = b.cmp_lt(b.add(k_tile, c(2)), n_tiles)
                    dma = [_guard_op(ahead, op) for op in dma]
                ids_out = load_ids(b.add(k_tile, c(3)))
                s_next, sm_out = [], []
                take_v = v_reader(slot)
                overlap(
                    softmax_stages(s_cur, ms, ls, k_tile, masked, sm_out),
                    qk_steps((slot + 1) % SLOTS, s_next),
                    QK_PAIRS_PER_STAGE,
                    dma,
                )
                ms, ls, alphas, needs, p_frags = sm_out
                emit_pv(take_v, accs, alphas, needs, p_frags, tag)
                tail = [*s_next, *ids_out]
            else:
                # Tile k_tile has landed (this wave's DMA, then every wave's), and
                # every wave has finished the previous tile: its slot is free for
                # tile k_tile + D.
                b.s_waitcnt(vmcnt=(D - 1) * DMA_PER_TILE, lgkmcnt=0)
                b.s_barrier_bare(fence="compiler")
                ops = dma_ops(ids_in, (slot + D) % SLOTS)
                if masked:
                    ahead = b.cmp_lt(b.add(k_tile, c(D)), n_tiles)
                    ops = [_guard_op(ahead, op) for op in ops]
                for op in ops:
                    op()
                ids_out = load_ids(b.add(k_tile, c(D + 1)))
                s_acc, sm_out = [], []
                drain(qk_steps(slot, s_acc))
                drain(softmax_stages(s_acc, ms, ls, k_tile, masked, sm_out))
                ms, ls, alphas, needs, p_frags = sm_out
                emit_pv(v_reader(slot), accs, alphas, needs, p_frags, tag)
                tail = ids_out
            flat = [a for row in accs for a in row]
            return [*ms, *ls, *flat, *tail]

        n_full_t = b.div(len_r, c(BN))
        n_full = b.mul(b.div(n_full_t, c(SLOTS)), c(SLOTS))
        n_pad = b.add(
            n_full,
            b.mul(
                b.div(b.add(b.sub(n_tiles, n_full), c(SLOTS - 1)), c(SLOTS)), c(SLOTS)
            ),
        )

        def _guard_op(cond, op):
            def run():
                with b.scf_if(cond):
                    op()

            return run

        def guarded_step(k_tile, state, s):
            """Step ``s`` of the masked tail, run only when its tile exists (a
            zero- or one-trip loop on the workgroup-uniform flag carries the state
            through): a tail of one or two tiles skips the steps that would only
            walk masked tiles."""
            kt = shift(b, s, k_tile)
            skip_loop = b.scf_for_iter(
                b.const_i32(0),
                b.select(b.cmp_lt(kt, n_tiles), c(1), c(0)),
                c(1),
                iter_args=[(f"gs{s}v{i}t", v) for i, v in enumerate(state)],
                iv_name=f"tail_step{s}",
            )
            with skip_loop as (_, st):
                b.scf_yield(*step(kt, list(st), True, s))
            return list(skip_loop.results)

        def drive(k_tile, state, masked):
            for s in range(SLOTS):
                if masked and s > 0:
                    state = guarded_step(k_tile, state, s)
                else:
                    state = step(shift(b, s, k_tile), state, masked, s)
            return state

        res = run_k_loops(
            b, iter_args, n_full=n_full, tail=(n_full, n_pad), step=SLOTS, body=drive
        )
        ms, ls, accs = split_softmax_state(res[:-n_state], MT, 0 if AGPR else N_LAT)
        if AGPR:
            acc_file.fence()

        # ---- epilogue ----------------------------------------------------------
        # The ring is idle from here on (every DMA landed, every wave is past its
        # last read), so the first nope buffer stages the partial output: 4 KB per
        # wave, 16 heads x 64 floats of one half of a 128-column group.
        b.s_waitcnt(vmcnt=0, lgkmcnt=0)
        b.s_barrier_bare(fence="compiler")
        epi_base = b.mul(wave_u, c(2048))  # bf16 elements
        epi_wcol = b.mul(b.land(g, c(1)), c(8))
        epi_ul = b.mod(lane, c(16))
        for mt in range(MT):
            head_base_mt = shift(b, 16 * mt, head_wave)
            l_tot = query_reduce(b, ls[mt], combine="sum")
            inv = safe_inv_l(b, l_tot)
            lse = natural_lse_from_log2_stats(b, ms[mt], l_tot)
            head = head_of(mt)
            col = b.mul(lane_kq, c(8))

            def tiles_of(grp):
                # The eight latent tiles of group ``grp``. Read out of the AGPR file
                # on each branch separately: a value read in one arm of the
                # direct/partial if does not dominate the other.
                if AGPR:
                    return [acc_file.read(mt * N_LAT + 8 * grp + e) for e in range(8)]
                return [accs[mt][8 * grp + e] for e in range(8)]

            def scaled(tiles, r):
                return [b.fmul(b.vec_extract(t, r), inv) for t in tiles]

            with b.scf_if_else(w.direct) as (then_c, else_c):
                with then_c:
                    row = b.mul(b.add(b.mul(batch, c(H)), head), c(512))
                    for grp in range(N_LAT // 8):
                        tiles = tiles_of(grp)
                        for r in range(4):
                            vals = scaled(tiles, r)
                            for hh in range(2):
                                b.global_store_vN(
                                    p.out,
                                    shift(
                                        b, 128 * grp + 8 * r + 4 * hh, b.add(row, col)
                                    ),
                                    bf16x4_rne_finite(b, vals[4 * hh : 4 * hh + 4]),
                                    4,
                                    align=8,
                                )
                    with b.scf_if(b.cmp_lt(lane, c(16))):
                        b.global_store(
                            p.lse, b.add(b.mul(batch, c(H)), head), lse, align=4
                        )
                with else_c:
                    # The accumulator layout gives each lane 8 floats per row of a
                    # latent group, rows (heads) 2 KB apart: direct stores would be
                    # 64 partial lines per instruction. Stage through LDS so the fp32
                    # partial goes out as full lines (LDS rows are 16 B-unit swizzled
                    # by the head so the writes and the reads are conflict-free).
                    for grp in range(N_LAT // 8):
                        tiles = tiles_of(grp)
                        vals = [scaled(tiles, r) for r in range(4)]
                        for half_p in range(2):
                            # Two staging buffers by pass parity: the writes of
                            # the next pass do not wait for this pass's reads.
                            stage = nope[(2 * grp + half_p) % 2]
                            with b.scf_if(b.cmp_eq(b.div(g, c(2)), c(half_p))):
                                for r in range(4):
                                    for hh in range(2):
                                        u_w = b.add(epi_wcol, b.xor(c(2 * r + hh), m7))
                                        b.smem_store_vN_f32(
                                            stage,
                                            [
                                                b.add(
                                                    epi_base,
                                                    b.mul(
                                                        b.add(
                                                            b.mul(lane_row, c(64)),
                                                            b.mul(u_w, c(4)),
                                                        ),
                                                        c(2),
                                                    ),
                                                )
                                            ],
                                            b.vec_pack(
                                                vals[r][4 * hh : 4 * hh + 4], F32
                                            ),
                                            4,
                                        )
                            for q in range(4):
                                hd = b.add(g, c(4 * q))
                                u_r = b.add(
                                    b.land(epi_ul, c(8)),
                                    b.xor(b.land(epi_ul, c(7)), b.land(hd, c(7))),
                                )
                                v4 = b.smem_load_vN_f32(
                                    stage,
                                    b.add(
                                        epi_base,
                                        b.mul(
                                            b.add(b.mul(hd, c(64)), b.mul(u_r, c(4))),
                                            c(2),
                                        ),
                                    ),
                                    n=4,
                                )
                                part_idx = b.add(
                                    b.mul(
                                        b.add(
                                            b.add(b.mul(w.slot, c(H)), head_base_mt),
                                            hd,
                                        ),
                                        c(512),
                                    ),
                                    b.add(
                                        b.mul(epi_ul, c(4)),
                                        c(128 * grp + 64 * half_p),
                                    ),
                                )
                                if PART_BF16:
                                    b.global_store_vN(
                                        p.part_o,
                                        part_idx,
                                        bf16x4_rne_finite(
                                            b, [b.vec_extract(v4, k) for k in range(4)]
                                        ),
                                        4,
                                        align=8,
                                    )
                                else:
                                    b.global_store_vN(
                                        p.part_o, part_idx, v4, 4, align=16
                                    )
                    with b.scf_if(b.cmp_lt(lane, c(16))):
                        b.global_store(
                            p.part_lse, b.add(b.mul(w.slot, c(H)), head), lse, align=4
                        )

    with b.scf_if_else(b.cmp_gt(n_tiles, c(0))) as (then_c, else_c):
        with then_c:
            emit_work()
        with else_c:
            emit_empty()
    leave_route_work(b, spec, segment_scope)
    return b.kernel
