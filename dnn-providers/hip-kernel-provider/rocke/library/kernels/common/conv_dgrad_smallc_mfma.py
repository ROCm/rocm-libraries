# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Small-C NHWC dgrad on wave64 MFMA (gfx950): a GEMM over the flattened
filter into an LDS column tile, then col2im in LDS, in one launch.

For a dgrad whose dX has few channels (C = 4 .. 16) the natural GEMM (dX
pixels x C, reducing over K * R * S) has an N side of a few channels and a
long, latency-bound reduction. Here the GEMM is

    Z[q, (r, s, c)] = sum_k dY[q, k] * W[k, r, s, c]       q = dY pixel

(the KRSC filter is the row-major ``[K][R*S*C]`` B operand already) and

    dX[h, w, c] = sum_{r, s} Z[(h + PAD - r, w + PAD - s), (r, s, c)]

(stride 1). A block owns an ``out_h x out_w`` dX tile with every channel and
computes Z for the ``(out_h + R - 1) x (out_w + S - 1)`` dY window that
reaches it (neighbouring blocks recompute the halo pixels, which costs little
on these memory-bound layers):

* dY: an A fragment (16 window pixels x 32 channels) is one 16-byte buffer
  load per lane straight into registers (NHWC: a pixel's channels are
  contiguous); pixels outside the image load zeros. The fragments of chunk
  ``j + 1`` are loaded while chunk ``j`` runs.
* W: per ``ck``-channel chunk the contiguous ``ck x R*S*C`` slice of the
  filter is DMA'd into LDS (double-buffered) and read as B fragments with
  transposing LDS reads.
* Z (fp32) overlays the W buffers after the channel loop, kept transposed
  (``[column][pixel]``, each lane's 4 accumulator rows one 16-byte store);
  each thread then forms one dX pixel (all channels) from R*S*C LDS reads
  and stores it with one vector store.

AOT: batch, extents and K (dY channels) are kernargs (direct-conv dgrad ABI);
filter, padding, C and the tile are baked. Limits: stride 1, ungrouped,
undilated, square filter, one padding, C in (4, 8, 16), K % ck == 0, a
grid within HIP's y / z limit.
"""

from __future__ import annotations

from dataclasses import dataclass

from rocke.core.arch import ArchTarget
from rocke.core.ir import F32, I64, IRBuilder, KernelDef, Value, VectorType
from rocke.helpers.spec import align_up, ceil_div, require_int_fields

from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    _buf_load_vN,
    _buf_store_vN,
    _io_type,
    _mfma,
    _trunc_f32,
    direct_lds_dma_mfma_caps_reason,
    emit_direct_params,
    one_padding_reason,
    problem_dims_reason,
)
from kernels.common.launch_limits import HIP_GRID_YZ_MAX

WAVE = 64
SMALLC_MFMA_CHANNELS = (4, 8, 16)
SMALLC_MFMA_VGPR_BUDGET = 192
_OOB = 0x7F000000
I32_MAX = 0x7FFFFFFF


@dataclass(frozen=True)
class DgradSmallcMfmaSpec:
    """One configuration of :func:`build_dgrad_smallc_mfma`."""

    problem: DirectConvProblem
    name: str = "dgrad_smallc_mfma"
    waves: int = 4
    out_h: int = 4  # dX rows per block
    out_w: int = 16  # dX columns per block
    ck: int = 64  # dY channels per W stage
    wave_size: int = 64
    # occupancy hint (amdgpu-waves-per-eu): 2 keeps the whole VGPR file open
    waves_per_eu: int = 2

    def __post_init__(self) -> None:
        # Every knob is baked into the kernel and its name: a bool or a float
        # (True, 64.0) would pass the range checks by equality and name the
        # kernel "ck64.0"; the C++ spec takes C ints only.
        require_int_fields(
            self, "waves", "out_h", "out_w", "ck", "wave_size", "waves_per_eu"
        )

    @property
    def ncols(self) -> int:  # GEMM columns: R*S*C
        p = self.problem
        return p.KH * p.KW * p.cpg

    @property
    def n_tiles(self) -> int:
        return ceil_div(self.ncols, 16)

    @property
    def dy_h(self) -> int:
        return self.out_h + self.problem.KH - 1

    @property
    def dy_w(self) -> int:
        return self.out_w + self.problem.KW - 1

    @property
    def n_px(self) -> int:
        return self.dy_h * self.dy_w

    @property
    def m_total(self) -> int:  # 16-pixel GEMM tiles of the window
        return ceil_div(self.n_px, 16)

    @property
    def m_tiles(self) -> int:  # per wave
        return ceil_div(self.m_total, self.waves)

    @property
    def threads_per_block(self) -> int:
        return self.waves * WAVE

    @property
    def chunk_bytes(self) -> int:
        return self.ck * self.ncols * 2

    @property
    def w_rounds(self) -> int:  # 16-byte DMA rounds of one W chunk
        return ceil_div(self.chunk_bytes, 16 * self.threads_per_block)

    @property
    def w_buf_bytes(self) -> int:
        # every DMA round lands whole; the B reads of the last row's padded
        # tile run up to 32 bytes past the chunk
        return align_up(
            max(self.w_rounds * 16 * self.threads_per_block, self.chunk_bytes + 64), 16
        )

    @property
    def z_pitch(self) -> int:  # fp32 elements per Z column
        return self.m_total * 16 + 4

    def lds_bytes(self) -> int:
        z = 4 * self.n_tiles * 16 * self.z_pitch
        return align_up(max(2 * self.w_buf_bytes, z), 16)

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            f"f{p.KH}x{p.KW}",
            f"s{p.stride}",
            f"p{p.PAD}",
            f"c{p.cpg}",
            f"w{self.waves}",
            f"oh{self.out_h}",
            f"ow{self.out_w}",
            f"ck{self.ck}",
            flags={"bf16": p.dtype == "bf16"},
        )

    def grid(self) -> tuple[int, int, int]:
        p = self.problem
        return (ceil_div(p.W, self.out_w), ceil_div(p.H, self.out_h), p.N)

    def launch_geometry(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        return self.grid(), (self.threads_per_block, 1, 1)


def dgrad_smallc_mfma_tile_efficiency(spec: DgradSmallcMfmaSpec) -> float:
    p = spec.problem
    return (p.H * p.W) / (align_up(p.H, spec.out_h) * align_up(p.W, spec.out_w))


def dgrad_smallc_mfma_reason(
    spec: DgradSmallcMfmaSpec, arch: str = "gfx950"
) -> str | None:
    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return str(e)
    p = spec.problem
    if p.dtype not in ("fp16", "bf16"):
        return f"unsupported dtype {p.dtype!r}"
    why = direct_lds_dma_mfma_caps_reason(
        target,
        arch,
        family="dgrad_smallc_mfma",
        bf16=p.dtype == "bf16",
        wave_size=spec.wave_size,
        needs_ds_read_tr=True,
    )
    if why is not None:
        return why
    why = problem_dims_reason(p)
    if why is not None:
        return why
    if p.groups != 1 or p.is_dilated:
        return "ungrouped, undilated convolutions only"
    if p.stride != 1:
        return "stride 1 only"
    if p.KH != p.KW or p.KH < 2 or p.KH > 7:
        return "square filters 2..7"
    if p.cpg not in SMALLC_MFMA_CHANNELS:
        return f"C {p.cpg} not in {SMALLC_MFMA_CHANNELS}"
    if not 0 <= p.PAD <= p.KH - 1:
        return f"PAD {p.PAD} outside 0..K-1"
    why = one_padding_reason(p)
    if why is not None:
        return why
    if spec.ck not in (32, 64, 128):
        return f"ck {spec.ck} not in (32, 64, 128)"
    if p.kpg % spec.ck:
        return f"K {p.kpg} must be a multiple of ck {spec.ck}"
    if spec.waves not in (2, 4, 8):
        return "waves 2 / 4 / 8"
    if spec.waves_per_eu not in (1, 2, 4):
        return "waves_per_eu 1 / 2 / 4"
    if spec.out_h < 1 or spec.out_w < 1 or spec.out_h * spec.out_w > 1024:
        return f"out tile {spec.out_h}x{spec.out_w}"
    if not target.fits_lds(spec.lds_bytes()):
        return f"LDS {spec.lds_bytes()} B > {target.lds_capacity_bytes}"
    katoms = spec.ck // 32
    vgprs = 4 * spec.m_tiles * spec.n_tiles + 2 * 4 * spec.m_tiles * katoms
    if vgprs > SMALLC_MFMA_VGPR_BUDGET:
        return f"~{vgprs} VGPRs of accumulators and fragments"
    # every buffer offset is an i32 below the _OOB sentinel: dY, dX and the
    # filter (the W chunk DMA walks the whole KRSC filter, c * CHB + 16 u)
    tensor_bytes = (
        2 * p.N * p.Ho * p.Wo * p.total_k,
        2 * p.total_k * p.KH * p.KW * p.cpg,
        2 * p.N * p.H * p.W * p.total_c,
    )
    if max(tensor_bytes) > _OOB - 2 * p.total_k:
        return f"tensors of {max(tensor_bytes)} B exceed the i32 byte offsets"
    # grid (column tiles, row tiles, images): HIP caps gridDim.y / .z
    gx, gy, gz = spec.grid()
    if max(gy, gz) > HIP_GRID_YZ_MAX:
        return f"grid {gx}x{gy}x{gz}: y / z above {HIP_GRID_YZ_MAX}"
    return None


def is_valid_dgrad_smallc_mfma_spec(
    spec: DgradSmallcMfmaSpec, arch: str = "gfx950"
) -> tuple[bool, str]:
    why = dgrad_smallc_mfma_reason(spec, arch)
    return (why is None, why or "ok")


def build_dgrad_smallc_mfma(
    spec: DgradSmallcMfmaSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the small-C dgrad of ``spec`` (see the module docstring)."""
    why = dgrad_smallc_mfma_reason(spec, arch)
    if why is not None:
        raise ValueError(f"invalid DgradSmallcMfmaSpec for {arch}: {why}")
    p = spec.problem
    dtype = p.dtype
    io = _io_type(dtype)
    KH, KW, PAD, C = p.KH, p.KW, p.PAD, p.cpg
    NC, NT = spec.ncols, spec.n_tiles
    OH, OW, DH, DW = spec.out_h, spec.out_w, spec.dy_h, spec.dy_w
    NPX, MTOT, MT = spec.n_px, spec.m_total, spec.m_tiles
    T, NWV, CK = spec.threads_per_block, spec.waves, spec.ck
    KATOMS = CK // 32
    CHB, WR, WBUF = spec.chunk_bytes, spec.w_rounds, spec.w_buf_bytes
    ZP = spec.z_pitch

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = T
    b.kernel.attrs["waves_per_eu"] = int(spec.waves_per_eu)
    params = emit_direct_params(b, direction="dgrad", io_type=io)
    dY, Wt, dX = params["A"], params["B"], params["D"]
    p_H, p_W = params["p_Hi"], params["p_Wi"]
    p_Ho, p_Wo = params["p_Ho"], params["p_Wo"]
    K = params["p_total_k"]
    dy_sn, dy_sh = params["p_dY_stride_n"], params["p_dY_stride_ho"]
    dx_sn, dx_sh = params["p_dX_stride_n"], params["p_dX_stride_hi"]

    def ci(v: int) -> Value:
        return b.const_i32(v)

    c0, c1 = ci(0), ci(1)
    oob = ci(_OOB)
    dy_rsrc = b.buffer_rsrc(dY, params["A_bytes"])
    w_rsrc = b.buffer_rsrc(Wt, params["B_bytes"])
    dx_rsrc = b.buffer_rsrc(dX, params["D_bytes"])

    lds = b.smem_alloc(io, [1, spec.lds_bytes() // 2], name_hint="lds_scm")
    lds_addr = b.smem_addr_of(lds)

    def lds_at(byte_off: Value) -> Value:
        return b.smem_ptr_add(lds_addr, b.zext(byte_off, I64))

    tid = b.thread_id_x()
    lane = b.mod(tid, ci(WAVE))
    wave_u = b.readfirstlane(b.div(tid, ci(WAVE)))
    l16 = b.mod(lane, ci(16))
    gi = b.div(lane, ci(16))

    # ---- block: dX tile (h0, w0) of image n (grid x = column tiles).
    w0 = b.mul(b.block_id_x(), ci(OW))
    h0 = b.mul(b.block_id_y(), ci(OH))
    n_img = b.block_id_z()
    i_base = b.add(h0, ci(PAD - (KH - 1)))
    j_base = b.add(w0, ci(PAD - (KW - 1)))
    dy_img = b.mul(n_img, dy_sn)

    # ---- A fragments: wave tile t = wave*MT + mt (clamped: a duplicate tile
    # recomputes the last one, its Z stores write the same values), lane pixel
    # q = t*16 + l16 of the window, channels k0 + gi*8 .. +7.
    a_off, t_tile = [], []
    for mt in range(MT):
        t = b.smin(b.add(b.mul(wave_u, ci(MT)), ci(mt)), ci(MTOT - 1))
        t_tile.append(t)
        q = b.add(b.mul(t, ci(16)), l16)
        i = b.add(i_base, b.div(q, ci(DW)))
        j = b.add(j_base, b.mod(q, ci(DW)))
        valid = b.land(
            b.land(b.cmp_lt(q, ci(NPX)), b.land(b.cmp_ge(i, c0), b.cmp_lt(i, p_Ho))),
            b.land(b.cmp_ge(j, c0), b.cmp_lt(j, p_Wo)),
        )
        elem = b.add(
            b.add(dy_img, b.mul(i, dy_sh)), b.add(b.mul(j, K), b.mul(gi, ci(8)))
        )
        a_off.append(b.select(valid, b.mul(elem, ci(2)), oob))

    def load_a(c_idx: Value) -> list:
        kb = b.mul(c_idx, ci(CK * 2))
        out = []
        for mt in range(MT):
            for ka in range(KATOMS):
                off = b.add(a_off[mt], b.add(kb, ci(ka * 64)))
                out.append(_buf_load_vN(b, dtype, dy_rsrc, off, c0, 4))
        return out

    # ---- W chunk DMA: the contiguous bytes [c*CHB, (c+1)*CHB) of the KRSC
    # filter, 16 bytes per lane, into W buffer ``buf`` (row-major [k][n]).
    w_dma = []
    for jr in range(WR):
        u = b.add(tid, ci(jr * T))
        valid = b.cmp_lt(u, ci(CHB // 16))
        lo = b.mul(b.add(ci(jr * T), b.mul(wave_u, ci(WAVE))), ci(16))
        w_dma.append((b.select(valid, b.mul(u, ci(16)), oob), lo))

    def issue_w(c_idx: Value, buf: Value) -> None:
        cw = b.mul(c_idx, ci(CHB))
        wb = b.mul(buf, ci(WBUF))
        for off, lo in w_dma:
            b.async_buffer_load_lds(
                w_rsrc, lds_at(b.add(wb, lo)), b.add(off, cw), c0, 4
            )

    # B fragment (n tile nt, K atom ka) of buffer element base wo: lane column
    # n = nt*16 + l16, channels ka*32 + gi*8 .. +7, two transposing reads.
    w_lane = b.add(
        b.mul(b.add(b.mul(gi, ci(8)), b.div(l16, ci(4))), ci(NC)),
        b.mul(b.mod(l16, ci(4)), ci(4)),
    )

    n_acc = MT * NT
    n_af = MT * KATOMS
    n_chunks = b.div(K, ci(CK))
    issue_w(c0, c0)
    a0 = load_a(c0)
    zero = b.zero_vec_f32(4)
    loop = b.scf_for_iter(
        c0,
        n_chunks,
        c1,
        [(f"acc{x}", zero) for x in range(n_acc)]
        + [(f"af{x}", a0[x]) for x in range(n_af)],
        iv_name="k_iter",
        elide_trailing_barrier=False,
    )
    with loop as (c_iv, carried):
        accs = list(carried[:n_acc])
        afr = list(carried[n_acc:])
        buf = b.mod(c_iv, ci(2))
        b.s_waitcnt(vmcnt=0)
        b.sync(fence="workgroup")
        b.sched_barrier(0)
        c_nx = b.add(c_iv, c1)
        with b.scf_if(b.cmp_lt(c_nx, n_chunks)):
            issue_w(c_nx, b.sub(c1, buf))
        a_nx = load_a(b.smin(c_nx, b.sub(n_chunks, c1)))
        b.sched_barrier(0)
        wo = b.add(w_lane, b.mul(buf, ci(WBUF // 2)))
        for ka in range(KATOMS):
            wf = []
            for nt in range(NT):
                base = b.add(wo, ci(ka * 32 * NC + nt * 16))
                r0 = b.ds_read_tr16_b64(lds, c0, base, dtype=io)
                r1 = b.ds_read_tr16_b64(lds, c0, b.add(base, ci(4 * NC)), dtype=io)
                wf.append(b.vec_concat(r0, r1))
            for mt in range(MT):
                xf = afr[mt * KATOMS + ka]
                for nt in range(NT):
                    ix = mt * NT + nt
                    accs[ix] = _mfma(b, dtype, "16x16x32", xf, wf[nt], accs[ix])
        b.scf_yield(*accs, *a_nx)
    accs = list(loop.results[:n_acc])

    # ---- Z to LDS (over the W buffers): lane holds column nt*16 + l16, window
    # pixels t*16 + gi*4 .. +3 (fp32 Z element z at io elements 2z, 2z + 1).
    b.s_waitcnt(vmcnt=0)
    b.sync_lds_only()
    v8 = VectorType(io, 8)
    for mt in range(MT):
        q0 = b.add(b.mul(t_tile[mt], ci(16)), b.mul(gi, ci(4)))
        for nt in range(NT):
            col = b.add(ci(nt * 16), l16)
            zi = b.add(b.mul(col, ci(ZP)), q0)
            b.smem_store_vN(
                lds, [c0, b.mul(zi, ci(2))], b.bitcast(accs[mt * NT + nt], v8), n=8
            )
    b.sync_lds_only()

    # ---- col2im: one dX pixel (all C) per thread and pass.
    PTS = OH * OW
    for it in range(ceil_div(PTS, T)):
        pt = b.add(tid, ci(it * T))
        ptc = b.smin(pt, ci(PTS - 1)) if (it + 1) * T > PTS else pt
        a = b.div(ptc, ci(OW))
        bb = b.mod(ptc, ci(OW))
        h = b.add(h0, a)
        w = b.add(w0, bb)
        ok = b.land(b.land(b.cmp_lt(pt, ci(PTS)), b.cmp_lt(h, p_H)), b.cmp_lt(w, p_W))
        zq = b.add(b.mul(a, ci(DW)), bb)  # window pixel of tap (KH-1, KW-1)
        sums = [None] * C
        for r in range(KH):
            for s in range(KW):
                qq = b.add(zq, ci((KH - 1 - r) * DW + (KW - 1 - s)))
                for c in range(C):
                    zi = b.add(b.mul(ci((r * KW + s) * C + c), ci(ZP)), qq)
                    v = b.bitcast(
                        b.smem_load_vN(lds, c0, b.mul(zi, ci(2)), dtype=io, n=2), F32
                    )
                    sums[c] = v if sums[c] is None else b.fadd(sums[c], v)
        elem = b.add(b.add(b.mul(n_img, dx_sn), b.mul(h, dx_sh)), b.mul(w, ci(C)))
        for part in range(ceil_div(C, 8)):
            nel = min(8, C - part * 8)
            pv = _trunc_f32(b, dtype, b.vec_pack(sums[part * 8 : part * 8 + nel], F32))
            off = b.select(ok, b.mul(b.add(elem, ci(part * 8)), ci(2)), oob)
            _buf_store_vN(b, dtype, dx_rsrc, off, c0, pv, nel // 2)
    return b.kernel


__all__ = [
    "DgradSmallcMfmaSpec",
    "build_dgrad_smallc_mfma",
    "dgrad_smallc_mfma_reason",
    "dgrad_smallc_mfma_tile_efficiency",
    "is_valid_dgrad_smallc_mfma_spec",
]
