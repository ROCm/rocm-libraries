# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Forward convolutions with a tiny channel count on wave32 WMMA (gfx1250).

Two direct forward kernels for the layers where implicit GEMM leaves most of
every MMA tile empty:

``build_fwd_smallc_wmma`` -- few *input* channels (stem convolutions, C <= 4).
    The GEMM is ``Y[px, k] = sum_j W[k, j] * im2col(X)[j, px]`` with the
    reduction ``j = (r, s, c)`` flattened over the whole filter, so a 3x3x3
    stem is a single 16x16x32 WMMA step. For a small C an input row is a short
    contiguous run of ``W * C`` elements in NHWC: a block stages its output
    tile's input window (rows x columns x C) with one 2-D TDM transfer into
    LDS, and each lane gathers its im2col fragment straight from that window.
    The weights of the block's output channels stay in registers for every
    tile it serves (``tiles_per_block`` tiles with a double-buffered window).

    Fragment layout: lane half ``h`` of a WMMA operand holds reduction
    indices ``h*16 .. h*16+15``. Each filter row's ``KW*C`` contiguous window
    elements are split in two runs of ``E0 = ceil(KW*C / 2)``: half 0 takes
    the first run of every filter row, half 1 the second run, which is the
    same window offsets shifted by ``E0``. So a lane's fragment is read at
    compile-time offsets from one lane base. When ``KW*C`` is odd the last
    slot of half 1 reads one element past the filter row; its weight is zero.

    Image edges: the window's first column lands at a runtime LDS offset that
    keeps the TDM destination 16-byte aligned; the transfer is clipped to the
    window so the cells left / above the image (zeroed once per tile) and
    right / below it (zero-filled by the hardware) read as padding.

``build_fwd_smallk_wmma`` -- few *output* channels (K <= 8). The forward
    mirror of the small-C dgrad: ``Z[q, (r, s, k)] = sum_c X[q, c] W[k, r, s, c]``
    for every input pixel ``q`` of the output tile's window (a 1x1 GEMM with
    the taps and output channels as its M dimension), then the overlap-add
    ``Y[p, k] = sum_{r,s} Z[p*S - PAD + (r, s), (r, s, k)]`` in fp32 LDS.
    Input channel chunks stream through a TDM ring. Filters may be
    rectangular with their own column padding (the 1x7 HiFi-GAN ``conv_post``)
    and K any count up to 8 (a K that is not a power of two reads and writes
    its output channels one by one).

AOT: batch, extents and the *other* channel count are kernargs; filter,
stride, padding, the small channel count and the tile geometry are baked.
"""

from __future__ import annotations

from dataclasses import dataclass

from rocke.core.arch import ArchTarget
from rocke.core.codegen_policy import (
    CodegenPolicy,
    apply_codegen_policy,
    scheduler_strategy_reason,
)
from rocke.core.ir import F32, I32, IRBuilder, KernelDef, Value
from rocke.helpers.spec import align_up, ceil_div

from kernels.common.conv_direct_fwd_wmma import (
    _lds_frag16,
    _tdm_descriptor_3d,
    _tdm_ring_wait,
)
from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    _io_type,
    _trunc_f32,
    emit_direct_params,
)
from kernels.common.conv_fwd_wmma_gate import (
    CH_PAD,
    WMMA_K,
    wmma_fwd_gate,
    wmma_fwd_op,
    wmma_fwd_tensor_bytes_reason,
)
from kernels.common.conv_wmma_rdna import (
    OOB_VOFF,
    RDNA_WMMA_K,
    rdna_wmma_atom,
    read_frag,
)

# Without TDM (RDNA): the 256 architectural VGPRs of a lane, less the
# addresses and loop state the estimate leaves out.
SMALL_WMMA_RDNA_VGPR_BUDGET = 224
# Window elements a lane loads before it stores them to LDS (small C, RDNA).
SMALLC_RDNA_LOAD_BATCH = 16

SMALL_WMMA_VGPR_BUDGET = 448
SMALLC_MAX_C = 4
# RDNA also takes C in 8..32, a multiple of 8: the "tap-major" reduction
# (see _build_fwd_smallc_rdna), where every 8-slot half of a K16 step is one
# tap's 8 contiguous channels -- one 16-byte LDS read, one 16-byte weight load.
SMALLC_RDNA_VEC_MAX_C = 32
# 16-byte window loads a lane holds before its LDS stores (tap-major path).
SMALLC_RDNA_VEC_LOAD_BATCH = 4
SMALLK_MAX_K = 8


def _common_reason(
    p: DirectConvProblem,
    arch: str,
    name: str,
    wave_size: int,
    *,
    square: bool = True,
    register_staged: bool = False,
) -> tuple[str | None, ArchTarget | None]:
    """The rules small C and small K share: the WMMA forward gate, then the
    problem shapes both serve. ``square=False`` (small K) also takes
    rectangular filters with their own column padding; ``register_staged``
    admits RDNA (see :func:`wmma_fwd_gate`). Returns ``(why, target)`` like
    :func:`wmma_fwd_gate`."""
    why, target = wmma_fwd_gate(
        p,
        arch,
        name,
        wave_size,
        per_axis_pad=not square,
        register_staged=register_staged,
    )
    if why:
        return why, target
    return _common_shape_reason(p, square), target


def _common_shape_reason(p: DirectConvProblem, square: bool = True) -> str | None:
    if p.groups != 1 or p.is_dilated:
        return "ungrouped, undilated convolutions only"
    if square and p.KH != p.KW:
        return "square filters only"
    if not 0 <= p.PAD <= p.KH - 1:
        return f"PAD {p.PAD} outside 0..K-1"
    if not 0 <= p.PAD_W <= p.KW - 1:
        return f"column PAD {p.PAD_W} outside 0..KW-1"
    if p.stride < 1:  # before Ho / Wo divide by it
        return f"stride {p.stride} < 1"
    return wmma_fwd_tensor_bytes_reason(p)


# --------------------------------------------------------------------------
# Small C: im2col from an LDS input window, one GEMM over (r, s, c).
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FwdSmallcWmmaSpec:
    """One configuration of :func:`build_fwd_smallc_wmma`."""

    problem: DirectConvProblem
    name: str = "fwd_smallc_wmma"
    waves_k: int = 1  # waves along output channels
    waves_p: int = 4  # waves along output pixels
    tiles_k: int = 2  # 16-channel tiles per wave
    tiles_p: int = 4  # 16-pixel tiles per wave
    out_h: int = 8  # output rows per tile
    out_w: int = 32  # output columns per tile
    tiles_per_block: int = 1  # output tiles a block walks (weights stay resident)
    tdm_store: bool = False  # stage the output tile in LDS, one TDM store
    # RDNA: grid x walks the output-channel blocks of one tile group, so the
    # blocks in flight write whole NHWC pixel rows (DRAM page locality when
    # K spans several blocks); grid y walks the tile groups.
    k_fast: bool = False
    sched: str | None = None
    wave_size: int = 32

    @property
    def S(self) -> int:
        return self.problem.stride

    @property
    def run(self) -> int:  # E0: window elements per filter row and lane half
        p = self.problem
        return ceil_div(p.KW * p.cpg, 2)

    @property
    def tap_major(self) -> bool:
        """RDNA's C % 8 == 0 layout: reduction ``j = (r, s, c)`` in weight
        order, 16 per K step (C <= 4 keeps the split-run layout)."""
        return self.problem.cpg % 8 == 0

    @property
    def steps(self) -> int:
        if self.tap_major:
            p = self.problem
            return ceil_div(p.KH * p.KW * p.cpg, 16)
        return ceil_div(self.problem.KH * self.run, 16)

    @property
    def win_h(self) -> int:
        return (self.out_h - 1) * self.S + self.problem.KH

    @property
    def win_w(self) -> int:  # + one column for the odd-run slot
        return (self.out_w - 1) * self.S + self.problem.KW + 1

    @property
    def row_pitch(self) -> int:
        # A row lands at most 7 elements right of its first column (the
        # aligned landing offset) and must hold the whole window row.
        return align_up(self.win_w * self.problem.cpg, 8) + 8

    @property
    def buf_elems(self) -> int:
        # The tile is ``win_h`` rows from the landing row (up to PAD rows
        # down) plus the last row's wrap of up to one landing offset.
        return (self.win_h + self.problem.PAD + 1) * self.row_pitch

    @property
    def nbuf(self) -> int:
        return 2 if self.tiles_per_block > 1 else 1

    @property
    def block_k(self) -> int:
        return self.waves_k * self.tiles_k * 16

    @property
    def block_p(self) -> int:
        return self.waves_p * self.tiles_p * 16

    @property
    def threads_per_block(self) -> int:
        return self.waves_k * self.waves_p * self.wave_size

    @property
    def out_elems(self) -> int:
        return self.block_p * self.block_k if self.tdm_store else 0

    def lds_bytes(self) -> int:
        return 2 * (self.nbuf * self.buf_elems + self.out_elems)

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            f"f{p.KH}x{p.KW}",
            f"s{p.stride}",
            f"p{p.PAD}",
            f"c{p.cpg}",
            f"wk{self.waves_k}",
            f"wp{self.waves_p}",
            f"tk{self.tiles_k}",
            f"tp{self.tiles_p}",
            f"oh{self.out_h}",
            f"ow{self.out_w}",
            f"tb{self.tiles_per_block}",
            "ts" if self.tdm_store else "",
            "kf" if self.k_fast else "",
            f"s{self.sched}" if self.sched else "",
            flags={"bf16": p.dtype == "bf16"},
        )

    def n_tiles(self) -> int:
        p = self.problem
        return p.N * ceil_div(p.Ho, self.out_h) * ceil_div(p.Wo, self.out_w)

    def grid(self) -> tuple[int, int, int]:
        p = self.problem
        tiles = ceil_div(self.n_tiles(), self.tiles_per_block)
        kblocks = ceil_div(p.total_k, self.block_k)
        if self.k_fast:
            return (kblocks, tiles, 1)
        return (tiles, kblocks, 1)

    def launch_geometry(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        return self.grid(), (self.threads_per_block, 1, 1)


def fwd_smallc_tile_efficiency(spec: FwdSmallcWmmaSpec) -> float:
    p = spec.problem
    oh, ow = spec.out_h, spec.out_w
    return (p.Ho * p.Wo) / (align_up(p.Ho, oh) * align_up(p.Wo, ow))


def fwd_smallc_rdna_vgprs(spec: FwdSmallcWmmaSpec, frag: int) -> int:
    """VGPRs per lane without TDM: the accumulators, the resident A
    fragments (two WMMAs of ``frag`` halves per 32-wide step), one B
    fragment set and the window elements a lane holds between its loads and
    its LDS stores (at most a batch)."""
    p = spec.problem
    win = spec.win_h * spec.win_w * p.cpg
    if spec.tap_major:
        # One WMMA (``frag`` halves) per step; 16-byte window loads.
        return (
            8 * spec.tiles_k * spec.tiles_p
            + frag // 2 * spec.tiles_k * spec.steps
            + frag // 2 * spec.tiles_p
            + 4
            * min(ceil_div(win, 8 * spec.threads_per_block), SMALLC_RDNA_VEC_LOAD_BATCH)
        )
    return (
        8 * spec.tiles_k * spec.tiles_p
        + frag * spec.tiles_k * spec.steps
        + frag * spec.tiles_p
        + min(ceil_div(win, spec.threads_per_block), SMALLC_RDNA_LOAD_BATCH)
    )


def fwd_smallc_reason(spec: FwdSmallcWmmaSpec, arch: str = "gfx1250") -> str | None:
    p = spec.problem
    why, target = _common_reason(
        p, arch, "fwd_smallc_wmma", spec.wave_size, register_staged=True
    )
    if why:
        return why
    if not target.memory.has_tdm:
        # RDNA: the window is staged through registers and every lane stores
        # its own 16-byte output runs (see _build_fwd_smallc_rdna).
        if spec.tdm_store:
            return "tdm_store needs TDM"
    elif spec.k_fast:
        return "k_fast is the RDNA raster"
    if p.cpg > SMALLC_MAX_C and (
        target.memory.has_tdm or p.cpg % 8 or p.cpg > SMALLC_RDNA_VEC_MAX_C
    ):
        if target.memory.has_tdm:
            return f"C {p.cpg} > {SMALLC_MAX_C}"
        return (
            f"C {p.cpg}: neither <= {SMALLC_MAX_C} nor a multiple of 8 "
            f"<= {SMALLC_RDNA_VEC_MAX_C}"
        )
    if p.kpg % 8:
        return f"K {p.kpg} must be a multiple of 8 (16-byte output rows)"
    if min(spec.waves_k, spec.waves_p, spec.tiles_k, spec.tiles_p) < 1:
        return "waves and tiles must be >= 1"
    if spec.tiles_per_block < 1:
        return "tiles_per_block must be >= 1"
    if spec.out_h * spec.out_w != spec.block_p:
        return (
            f"out tile {spec.out_h}x{spec.out_w} must hold exactly the "
            f"{spec.block_p} GEMM pixels"
        )
    tdm = target.memory.has_tdm
    if tdm and (spec.row_pitch > 0xFFFF or spec.win_h > 0xFFFF):
        return "window too large for one TDM tile"
    if spec.threads_per_block > target.limits.max_threads_per_block:
        return f"{spec.threads_per_block} threads per block"
    if spec.k_fast and spec.grid()[1] > 65535:
        return f"{spec.grid()[1]} tile groups > 65535 (grid y)"
    if not target.fits_lds(spec.lds_bytes()):
        return f"LDS {spec.lds_bytes()} B > {target.lds_capacity_bytes}"
    if not tdm:
        vgprs = fwd_smallc_rdna_vgprs(spec, rdna_wmma_atom(arch, p.dtype).frag)
        if vgprs > SMALL_WMMA_RDNA_VGPR_BUDGET:
            return f"~{vgprs} VGPRs of accumulators, fragments and staged loads"
    vgprs = 8 * spec.tiles_k * (spec.tiles_p + spec.steps) + 8 * spec.tiles_p
    if tdm and vgprs > SMALL_WMMA_VGPR_BUDGET:
        return f"~{vgprs} VGPRs of accumulators and fragments"
    return scheduler_strategy_reason(spec.sched)


def is_valid_fwd_smallc_spec(
    spec: FwdSmallcWmmaSpec, arch: str = "gfx1250"
) -> tuple[bool, str]:
    why = fwd_smallc_reason(spec, arch)
    return (why is None, why or "ok")


def build_fwd_smallc_wmma(spec: FwdSmallcWmmaSpec, arch: str = "gfx1250") -> KernelDef:
    why = fwd_smallc_reason(spec, arch)
    if why is not None:
        raise ValueError(f"invalid FwdSmallcWmmaSpec for {arch}: {why}")
    if not ArchTarget.from_gfx(arch).memory.has_tdm:
        return _build_fwd_smallc_rdna(spec, arch)

    p = spec.problem
    KH, KW, S, PAD, C = p.KH, p.KW, p.stride, p.PAD, p.cpg
    NC = KH * KW * C
    RUN = KW * C  # window elements of one filter row
    E0 = spec.run
    STEPS = spec.steps
    io_type = _io_type(p.dtype)
    wmma_op = wmma_fwd_op(p.dtype, arch)

    WAVE = spec.wave_size
    WK = spec.waves_k
    TM, TN = spec.tiles_k, spec.tiles_p
    THREADS = spec.threads_per_block
    BK = spec.block_k
    TOH, TOW = spec.out_h, spec.out_w
    WIN_H = spec.win_h
    WP = spec.row_pitch
    BUF = spec.buf_elems
    NB = spec.nbuf
    T = spec.tiles_per_block
    OUT0 = NB * BUF  # output staging tile (tdm_store), in 2-byte elements

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    if spec.sched:
        apply_codegen_policy(b.kernel, CodegenPolicy(scheduler_strategy=spec.sched))
    params = emit_direct_params(b, direction="fwd", io_type=io_type)
    A, Bp, D = params["A"], params["B"], params["D"]

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c2 = b.const_i32(2)
    c8 = b.const_i32(8)
    c16 = b.const_i32(16)
    c_N = params["p_N"]
    c_K = params["p_total_k"]
    c_H, c_W = params["p_Hi"], params["p_Wi"]
    c_Ho, c_Wo = params["p_Ho"], params["p_Wo"]
    c_C = b.const_i32(C)

    tid = b.thread_id_x()
    c_wave = b.const_i32(WAVE)
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)
    l16 = b.mod(lane, c16)
    lhalf = b.div(lane, c16)
    wave_k = b.mod(wave_id, b.const_i32(WK))
    wave_p = b.div(wave_id, b.const_i32(WK))

    n_ht = b.div(b.add(c_Ho, b.const_i32(TOH - 1)), b.const_i32(TOH))
    n_wt = b.div(b.add(c_Wo, b.const_i32(TOW - 1)), b.const_i32(TOW))
    n_tiles = b.mul(b.mul(c_N, n_ht), n_wt)
    k_blk = b.mul(b.block_id_y(), b.const_i32(BK))

    lds = b.smem_alloc(io_type, [1, spec.lds_bytes() // 2], name_hint="sc_lds")
    lds_addr = b.trunc(b.smem_addr_of(lds), I32)

    # ---- weights: A fragments of every (m tile, step), resident.
    zero_e = b.vec_extract(b.zero_vec(io_type, 2), 0)
    a_frags = []
    for m in range(TM):
        k = b.add(
            k_blk,
            b.add(
                b.mul(b.add(b.mul(wave_k, b.const_i32(TM)), b.const_i32(m)), c16), l16
            ),
        )
        k_ok = b.cmp_lt(k, c_K)
        k_row = b.mul(k, b.const_i32(NC))
        per_step = []
        for t in range(STEPS):
            elems = []
            for i in range(16):
                g = t * 16 + i
                if g >= KH * E0:
                    elems.append(zero_e)
                    continue
                r, e = divmod(g, E0)
                ok0 = e < RUN
                ok1 = e + E0 < RUN
                if not ok0 and not ok1:
                    elems.append(zero_e)
                    continue
                j = b.add(b.const_i32(r * RUN + e), b.mul(lhalf, b.const_i32(E0)))
                ok = k_ok
                if not ok1:
                    ok = b.land(ok, b.cmp_eq(lhalf, c0))
                elems.append(
                    b.masked_global_load(
                        Bp, b.add(k_row, j), ok, zero_e, io_type, align=2
                    )
                )
            per_step.append(b.vec_pack(elems, io_type))
        a_frags.append(per_step)

    # ---- per-lane pixel geometry (tile independent).
    lane_px = []  # (ty, tx) of each pixel tile's lane pixel
    for tn in range(TN):
        q = b.add(
            b.mul(b.add(b.mul(wave_p, b.const_i32(TN)), b.const_i32(tn)), c16), l16
        )
        lane_px.append((b.div(q, b.const_i32(TOW)), b.mod(q, b.const_i32(TOW))))
    lane_off = []  # LDS element offset of tap (0, 0), half run included
    for ty, tx in lane_px:
        lane_off.append(
            b.add(
                b.add(
                    b.mul(b.mul(ty, b.const_i32(S)), b.const_i32(WP)),
                    b.mul(tx, b.const_i32(S * C)),
                ),
                b.mul(lhalf, b.const_i32(E0)),
            )
        )

    def _tile_geom(tile: Value):
        tw = b.mod(tile, n_wt)
        rest = b.div(tile, n_wt)
        th = b.mod(rest, n_ht)
        n_img = b.div(rest, n_ht)
        oh0 = b.mul(th, b.const_i32(TOH))
        ow0 = b.mul(tw, b.const_i32(TOW))
        h_start = b.sub(b.mul(oh0, b.const_i32(S)), b.const_i32(PAD))
        w_start = b.sub(b.mul(ow0, b.const_i32(S)), b.const_i32(PAD))
        hs = b.smax(b.sub(c0, h_start), c0)
        sw = b.smax(b.sub(c0, w_start), c0)
        swc = b.mul(sw, c_C)
        land = b.mul(b.div(b.add(swc, b.const_i32(7)), c8), c8)
        o0 = b.sub(land, swc)  # LDS position of virtual column w_start
        return dict(
            n=n_img,
            oh0=oh0,
            ow0=ow0,
            h_start=h_start,
            w_start=w_start,
            hs=hs,
            sw=sw,
            land=land,
            o0=o0,
        )

    def _stage(tile: Value, buf: int) -> None:
        """Zero the padding prefix, then TDM the input window into ``buf``."""
        g = _tile_geom(tile)
        base = buf * BUF
        prefix = b.add(b.mul(g["hs"], b.const_i32(WP)), g["land"])
        zero_v = b.zero_vec(io_type, 8)
        max_prefix = PAD * WP + align_up(PAD * C, 8)
        if max_prefix:
            nvec = b.div(prefix, c8)
            for j in range(0, ceil_div(max_prefix, 8), THREADS):
                v = b.add(tid, b.const_i32(j))
                with b.scf_if(b.cmp_lt(v, nvec)):
                    b.smem_store_vN(
                        lds, [c0, b.add(b.mul(v, c8), b.const_i32(base))], zero_v, n=8
                    )
        hr0 = b.add(g["h_start"], g["hs"])
        wc0 = b.add(g["w_start"], g["sw"])
        with b.scf_if(b.cmp_eq(wave_id, c0)):
            off = b.add(
                b.add(
                    b.mul(g["n"], params["p_A_stride_n"]),
                    b.mul(hr0, params["p_A_stride_hi"]),
                ),
                b.mul(wc0, params["p_A_stride_wi"]),
            )
            src = b.global_ptr_add(A, b.mul(off, c2))
            dst = b.add(lds_addr, b.mul(b.add(prefix, b.const_i32(base)), c2))
            d0 = b.smax(
                b.smin(b.mul(b.sub(c_W, wc0), c_C), b.sub(b.const_i32(WP), g["land"])),
                c0,
            )
            d1 = b.smax(b.smin(b.sub(c_H, hr0), b.sub(b.const_i32(WIN_H), g["hs"])), c0)
            b.tensor_load_to_lds(
                *_tdm_descriptor_3d(
                    b,
                    src,
                    dst,
                    dims=(d0, d1, c1),
                    strides=(params["p_A_stride_hi"], params["p_A_stride_n"]),
                    tile0=WP,
                    tile1=WIN_H,
                    tile2=c1,
                )
            )

    def _compute(tile: Value, buf: int) -> None:
        g = _tile_geom(tile)
        base = b.add(g["o0"], b.const_i32(buf * BUF))
        accs = [b.zero_vec_f32(8) for _ in range(TM * TN)]
        for tn in range(TN):
            lb = b.add(base, lane_off[tn])
            for t in range(STEPS):
                elems = []
                for i in range(16):
                    gs = t * 16 + i
                    if gs >= KH * E0:
                        elems.append(zero_e)
                        continue
                    r, e = divmod(gs, E0)
                    if e >= RUN:  # neither half is a real tap
                        elems.append(zero_e)
                        continue
                    v = b.smem_load_vN(
                        lds, c0, b.add(lb, b.const_i32(r * WP + e)), dtype=io_type, n=1
                    )
                    elems.append(b.vec_extract(v, 0))
                bf = b.vec_pack(elems, io_type)
                for m in range(TM):
                    i = m * TN + tn
                    accs[i] = b.mma(wmma_op, a_frags[m][t], bf, accs[i])
        if spec.tdm_store:
            # ---- epilogue: the [out_h][out_w][block_k] tile to LDS, then one
            # TDM store clipped to the image and to K.
            for tn in range(TN):
                q = b.add(
                    b.mul(b.add(b.mul(wave_p, b.const_i32(TN)), b.const_i32(tn)), c16),
                    l16,
                )
                for m in range(TM):
                    kl = b.add(
                        b.mul(
                            b.add(b.mul(wave_k, b.const_i32(TM)), b.const_i32(m)), c16
                        ),
                        b.mul(lhalf, c8),
                    )
                    oi = b.add(b.add(b.mul(q, b.const_i32(BK)), kl), b.const_i32(OUT0))
                    b.smem_store_vN(
                        lds, [c0, oi], _trunc_f32(b, p.dtype, accs[m * TN + tn]), n=8
                    )
            b.sync_lds_only()
            with b.scf_if(b.cmp_eq(wave_id, c0)):
                off = b.add(
                    b.add(
                        b.add(
                            b.mul(g["n"], params["p_D_stride_n"]),
                            b.mul(g["oh0"], params["p_D_stride_ho"]),
                        ),
                        b.mul(g["ow0"], params["p_D_stride_wo"]),
                    ),
                    k_blk,
                )
                b.tensor_store_from_lds(
                    *_tdm_descriptor_3d(
                        b,
                        b.global_ptr_add(D, b.mul(off, c2)),
                        b.add(lds_addr, b.const_i32(OUT0 * 2)),
                        dims=(
                            b.smax(b.smin(b.sub(c_K, k_blk), b.const_i32(BK)), c0),
                            b.smax(b.sub(c_Wo, g["ow0"]), c0),
                            b.smax(b.sub(c_Ho, g["oh0"]), c0),
                        ),
                        strides=(params["p_D_stride_wo"], params["p_D_stride_ho"]),
                        tile0=BK,
                        tile1=TOW,
                        tile2=b.const_i32(TOH),
                    )
                )
            return
        # ---- epilogue: 8 consecutive output channels per lane, 16 B stores.
        for tn in range(TN):
            ty, tx = lane_px[tn]
            oh = b.add(g["oh0"], ty)
            ow = b.add(g["ow0"], tx)
            px_ok = b.land(b.cmp_lt(oh, c_Ho), b.cmp_lt(ow, c_Wo))
            px_off = b.add(
                b.add(
                    b.mul(g["n"], params["p_D_stride_n"]),
                    b.mul(oh, params["p_D_stride_ho"]),
                ),
                b.mul(ow, params["p_D_stride_wo"]),
            )
            for m in range(TM):
                k = b.add(
                    k_blk,
                    b.add(
                        b.mul(
                            b.add(b.mul(wave_k, b.const_i32(TM)), b.const_i32(m)), c16
                        ),
                        b.mul(lhalf, c8),
                    ),
                )
                with b.scf_if(b.land(px_ok, b.cmp_lt(k, c_K))):
                    b.global_store_vN(
                        D,
                        b.add(px_off, k),
                        _trunc_f32(b, p.dtype, accs[m * TN + tn]),
                        8,
                        align=16,
                    )

    first = b.mul(b.block_id_x(), b.const_i32(T))
    if T == 1:
        _stage(first, 0)
        b.s_wait_tensorcnt(0)
        b.sync_lds_only()
        _compute(first, 0)
        if spec.tdm_store:
            with b.scf_if(b.cmp_eq(wave_id, c0)):
                b.s_wait_tensorcnt(0)
        return b.kernel

    with b.scf_if(b.cmp_lt(first, n_tiles)):
        _stage(first, 0)
    # Unrolled over the block's tiles: the window buffer alternates.
    for t in range(T):
        tile = b.add(first, b.const_i32(t))
        b.s_wait_tensorcnt(0)
        b.sync_lds_only()
        if t + 1 < T:
            nxt = b.add(tile, c1)
            with b.scf_if(b.cmp_lt(nxt, n_tiles)):
                _stage(nxt, (t + 1) % NB)
        with b.scf_if(b.cmp_lt(tile, n_tiles)):
            _compute(tile, t % NB)
    if spec.tdm_store:
        with b.scf_if(b.cmp_eq(wave_id, c0)):
            b.s_wait_tensorcnt(0)
    return b.kernel


def _build_fwd_smallc_rdna(spec: FwdSmallcWmmaSpec, arch: str) -> KernelDef:
    """:func:`build_fwd_smallc_wmma` without TDM (RDNA).

    The reduction layout is gfx1250's (step ``t`` holds reduction slots
    ``t * 16 + i`` of both lane halves, half 1 shifted by ``E0`` window
    elements), issued as two 16x16x16 WMMAs per step: on gfx12 over slots
    0..7 and 8..15 (the lane halves split K, as on gfx1250); on gfx11, whose
    lane halves repeat each other, over half 0 and half 1 of the same 16
    slots. The input
    window is staged element by element with buffer loads (a masked lane
    reads past the tensor and gets 0, which is the padding) to LDS, row ``r``
    being input row ``h_start + r`` and column 0 input element
    ``w_start * C``; each lane stores its own output runs.

    C a multiple of 8 (``spec.tap_major``): the reduction is ``j = (r, s, c)``
    in weight order, one 16x16x16 WMMA per 16 slots, and a lane's ``frag``
    slots are whole 8-channel runs of one tap -- a 16-byte weight load and a
    16-byte LDS read each; the window is staged with 16-byte loads. Slots
    past ``KH * KW * C`` (gfx12's upper lane half of the last step when the
    reduction is an odd number of 8-runs) have zero weights and read the
    lower half's window cells."""
    p = spec.problem
    KH, KW, S, PAD, C = p.KH, p.KW, p.stride, p.PAD, p.cpg
    NC = KH * KW * C
    RUN = KW * C  # window elements of one filter row
    E0 = spec.run
    STEPS = spec.steps
    io_type = _io_type(p.dtype)
    atom = rdna_wmma_atom(arch, p.dtype)

    WAVE = spec.wave_size
    WK = spec.waves_k
    TM, TN = spec.tiles_k, spec.tiles_p
    THREADS = spec.threads_per_block
    BK = spec.block_k
    TOH, TOW = spec.out_h, spec.out_w
    WIN_H = spec.win_h
    RUNW = spec.win_w * C  # window elements of one input row
    WP = spec.row_pitch
    BUF = spec.buf_elems
    NB = spec.nbuf
    T = spec.tiles_per_block

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    if spec.sched:
        apply_codegen_policy(b.kernel, CodegenPolicy(scheduler_strategy=spec.sched))
    params = emit_direct_params(b, direction="fwd", io_type=io_type)
    A, Bp, D = params["A"], params["B"], params["D"]

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c2 = b.const_i32(2)
    c8 = b.const_i32(8)
    c16 = b.const_i32(16)
    c_N = params["p_N"]
    c_K = params["p_total_k"]
    c_H, c_W = params["p_Hi"], params["p_Wi"]
    c_Ho, c_Wo = params["p_Ho"], params["p_Wo"]
    c_C = b.const_i32(C)
    oob = b.const_i32(OOB_VOFF)
    x_rsrc = b.buffer_rsrc(A, params["A_bytes"])
    y_rsrc = b.buffer_rsrc(D, params["D_bytes"])

    tid = b.thread_id_x()
    c_wave = b.const_i32(WAVE)
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)
    l16 = b.mod(lane, c16)
    lhalf = b.div(lane, c16)
    wave_k = b.mod(wave_id, b.const_i32(WK))
    wave_p = b.div(wave_id, b.const_i32(WK))

    n_ht = b.div(b.add(c_Ho, b.const_i32(TOH - 1)), b.const_i32(TOH))
    n_wt = b.div(b.add(c_Wo, b.const_i32(TOW - 1)), b.const_i32(TOW))
    n_tiles = b.mul(b.mul(c_N, n_ht), n_wt)
    k_blk = b.mul((b.block_id_x() if spec.k_fast else b.block_id_y()), b.const_i32(BK))

    lds = b.smem_alloc(io_type, [1, spec.lds_bytes() // 2], name_hint="sc_lds")

    VEC = spec.tap_major
    if VEC:
        return _smallc_rdna_tap_major(
            b,
            spec,
            arch,
            params,
            atom,
            io_type,
            lds,
            x_rsrc,
            y_rsrc,
            tid,
            lhalf,
            l16,
            wave_k,
            wave_p,
            n_ht,
            n_wt,
            n_tiles,
            k_blk,
        )

    # The two WMMAs of a step: (reduction slots, lane-half shift). gfx12: the
    # slots split in two, each lane half shifted by its own h * E0 window
    # elements; gfx11: all 16 slots, every lane taking both shifts in turn.
    if atom.split_k:
        pieces = [(range(0, 8), lhalf), (range(8, 16), lhalf)]
    else:
        pieces = [(range(16), 0), (range(16), 1)]

    def _slot(t: int, i: int):
        """(filter row, window element) of reduction slot i of step t, or
        None when no lane half holds a real tap there."""
        g = t * 16 + i
        if g >= KH * E0:
            return None
        r, e = divmod(g, E0)
        return None if e >= RUN else (r, e)

    # ---- weights: A fragments of every (m tile, step, piece), resident.
    zero_e = b.vec_extract(b.zero_vec(io_type, 2), 0)
    a_frags = []
    for m in range(TM):
        k = b.add(
            k_blk,
            b.add(
                b.mul(b.add(b.mul(wave_k, b.const_i32(TM)), b.const_i32(m)), c16), l16
            ),
        )
        k_ok = b.cmp_lt(k, c_K)
        k_row = b.mul(k, b.const_i32(NC))
        per_step = []
        for t in range(STEPS):
            frags = []
            for slots, h in pieces:
                elems = []
                for i in slots:
                    sl = _slot(t, i)
                    if sl is None:
                        elems.append(zero_e)
                        continue
                    r, e = sl
                    ok1 = e + E0 < RUN  # half 1 is a real tap too
                    if isinstance(h, int):  # gfx11: a fixed shift
                        if h and not ok1:
                            elems.append(zero_e)
                            continue
                        j = b.const_i32(r * RUN + e + h * E0)
                        ok = k_ok
                    else:
                        j = b.add(b.const_i32(r * RUN + e), b.mul(h, b.const_i32(E0)))
                        ok = k_ok if ok1 else b.land(k_ok, b.cmp_eq(h, c0))
                    elems.append(
                        b.masked_global_load(
                            Bp, b.add(k_row, j), ok, zero_e, io_type, align=2
                        )
                    )
                frags.append(b.vec_pack(elems, io_type))
            per_step.append(frags)
        a_frags.append(per_step)

    # ---- per-lane pixel geometry (tile independent).
    lane_px = []  # (ty, tx) of each pixel tile's lane pixel
    for tn in range(TN):
        q = b.add(
            b.mul(b.add(b.mul(wave_p, b.const_i32(TN)), b.const_i32(tn)), c16), l16
        )
        lane_px.append((b.div(q, b.const_i32(TOW)), b.mod(q, b.const_i32(TOW))))
    lane_off = [  # LDS element offset of tap (0, 0) of the lane's pixel
        b.add(
            b.mul(b.mul(ty, b.const_i32(S)), b.const_i32(WP)),
            b.mul(tx, b.const_i32(S * C)),
        )
        for ty, tx in lane_px
    ]

    def _tile_geom(tile: Value):
        tw = b.mod(tile, n_wt)
        rest = b.div(tile, n_wt)
        th = b.mod(rest, n_ht)
        oh0 = b.mul(th, b.const_i32(TOH))
        ow0 = b.mul(tw, b.const_i32(TOW))
        return dict(
            n=b.div(rest, n_ht),
            oh0=oh0,
            ow0=ow0,
            h_start=b.sub(b.mul(oh0, b.const_i32(S)), b.const_i32(PAD)),
            w_start=b.sub(b.mul(ow0, b.const_i32(S)), b.const_i32(PAD)),
        )

    total = WIN_H * RUNW
    row_elems = b.mul(c_W, c_C)

    def _stage(tile: Value, buf: int) -> None:
        """The input window of ``tile`` into buffer ``buf``, zeros outside
        the image."""
        g = _tile_geom(tile)
        img = b.mul(g["n"], params["p_A_stride_n"])
        e0 = b.mul(g["w_start"], c_C)
        vals = []
        for j in range(0, total, THREADS):
            v = b.add(tid, b.const_i32(j))
            if j + THREADS > total:
                v = b.smin(v, b.const_i32(total - 1))  # repeats the last element
            row = b.div(v, b.const_i32(RUNW))
            e = b.mod(v, b.const_i32(RUNW))
            h = b.add(g["h_start"], row)
            we = b.add(e0, e)
            ok = b.land(
                b.land(b.cmp_ge(h, c0), b.cmp_lt(h, c_H)),
                b.land(b.cmp_ge(we, c0), b.cmp_lt(we, row_elems)),
            )
            off = b.add(img, b.add(b.mul(h, params["p_A_stride_hi"]), we))
            x = b.buffer_load(x_rsrc, b.select(ok, b.mul(off, c2), oob), c0, io_type)
            loff = b.add(b.mul(row, b.const_i32(WP)), b.add(e, b.const_i32(buf * BUF)))
            vals.append((loff, x))
            if len(vals) == SMALLC_RDNA_LOAD_BATCH:
                for lo, xv in vals:
                    b.smem_store_vN(lds, [c0, lo], xv, n=1)
                vals = []
        for loff, x in vals:
            b.smem_store_vN(lds, [c0, loff], x, n=1)

    def _compute(tile: Value, buf: int) -> None:
        g = _tile_geom(tile)
        accs = [b.zero_vec_f32(8) for _ in range(TM * TN)]
        for tn in range(TN):
            lb = b.add(lane_off[tn], b.const_i32(buf * BUF))
            for t in range(STEPS):
                for pi, (slots, h) in enumerate(pieces):
                    if isinstance(h, int):
                        lbh = b.add(lb, b.const_i32(h * E0))
                    else:
                        lbh = b.add(lb, b.mul(h, b.const_i32(E0)))
                    elems = []
                    for i in slots:
                        sl = _slot(t, i)
                        if sl is None:
                            elems.append(zero_e)
                            continue
                        r, e = sl
                        v = b.smem_load_vN(
                            lds,
                            c0,
                            b.add(lbh, b.const_i32(r * WP + e)),
                            dtype=io_type,
                            n=1,
                        )
                        elems.append(b.vec_extract(v, 0))
                    bf = b.vec_pack(elems, io_type)
                    for m in range(TM):
                        i = m * TN + tn
                        accs[i] = b.mma(atom.op, a_frags[m][t][pi], bf, accs[i])
        # ---- epilogue: each lane stores its 8 output channels.
        for tn in range(TN):
            ty, tx = lane_px[tn]
            oh = b.add(g["oh0"], ty)
            ow = b.add(g["ow0"], tx)
            px_ok = b.land(b.cmp_lt(oh, c_Ho), b.cmp_lt(ow, c_Wo))
            px_off = b.add(
                b.add(
                    b.mul(g["n"], params["p_D_stride_n"]),
                    b.mul(oh, params["p_D_stride_ho"]),
                ),
                b.mul(ow, params["p_D_stride_wo"]),
            )
            for m in range(TM):
                k0 = b.add(
                    k_blk,
                    b.mul(b.add(b.mul(wave_k, b.const_i32(TM)), b.const_i32(m)), c16),
                )
                val = b.vec_cast_f32_to(accs[m * TN + tn], io_type)
                if atom.split_k:
                    # Lane half h holds output channels 8h .. 8h + 7.
                    k = b.add(k0, b.mul(lhalf, c8))
                    ok = b.land(px_ok, b.cmp_lt(k, c_K))
                    voff = b.select(ok, b.mul(b.add(px_off, k), c2), oob)
                    b.buffer_store_vN(y_rsrc, voff, c0, val)
                    continue
                for e in range(8):  # gfx11: channel 2 * e + lane half
                    k = b.add(k0, b.add(b.const_i32(2 * e), lhalf))
                    ok = b.land(px_ok, b.cmp_lt(k, c_K))
                    voff = b.select(ok, b.mul(b.add(px_off, k), c2), oob)
                    one = b.vec_pack([b.vec_extract(val, e)], io_type)
                    b.buffer_store_vN(y_rsrc, voff, c0, one)

    first = b.mul((b.block_id_y() if spec.k_fast else b.block_id_x()), b.const_i32(T))
    if T == 1:
        _stage(first, 0)
        b.sync_lds_only()
        _compute(first, 0)
        return b.kernel

    with b.scf_if(b.cmp_lt(first, n_tiles)):
        _stage(first, 0)
    # Unrolled over the block's tiles: the window buffer alternates.
    for t in range(T):
        tile = b.add(first, b.const_i32(t))
        b.sync_lds_only()
        if t + 1 < T:
            nxt = b.add(tile, c1)
            with b.scf_if(b.cmp_lt(nxt, n_tiles)):
                _stage(nxt, (t + 1) % NB)
        with b.scf_if(b.cmp_lt(tile, n_tiles)):
            _compute(tile, t % NB)
    return b.kernel


def _smallc_rdna_tap_major(
    b: IRBuilder,
    spec: FwdSmallcWmmaSpec,
    arch: str,
    params: dict,
    atom,
    io_type,
    lds: Value,
    x_rsrc: Value,
    y_rsrc: Value,
    tid: Value,
    lhalf: Value,
    l16: Value,
    wave_k: Value,
    wave_p: Value,
    n_ht: Value,
    n_wt: Value,
    n_tiles: Value,
    k_blk: Value,
) -> KernelDef:
    """The C % 8 == 0 body of :func:`_build_fwd_smallc_rdna` (tap-major
    reduction, 16-byte weight / window / LDS accesses)."""
    p = spec.problem
    KW, S, PAD, C = p.KW, p.stride, p.PAD, p.cpg
    NC = p.KH * KW * C
    STEPS = spec.steps
    TM, TN = spec.tiles_k, spec.tiles_p
    THREADS = spec.threads_per_block
    TOH, TOW = spec.out_h, spec.out_w
    WIN_H = spec.win_h
    RV = spec.win_w * C // 8  # 8-element runs of one window row
    WP = spec.row_pitch
    BUF = spec.buf_elems
    NB = spec.nbuf
    T = spec.tiles_per_block
    # 8-slot runs a lane reads per step: gfx12 one (its lane half's), gfx11
    # both (the lane halves repeat each other).
    RUNS = 1 if atom.split_k else 2

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c2 = b.const_i32(2)
    c8 = b.const_i32(8)
    c16 = b.const_i32(16)
    c_K = params["p_total_k"]
    c_H = params["p_Hi"]
    c_Ho, c_Wo = params["p_Ho"], params["p_Wo"]
    c_C = b.const_i32(C)
    oob = b.const_i32(OOB_VOFF)
    w_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    hi_half = b.cmp_eq(lhalf, c1)

    def _j(t: int, q: int, half: int) -> int:
        """First reduction slot of run ``q`` of step ``t`` (gfx12: of lane
        half ``half``, one run each), or -1 past the reduction."""
        j = t * 16 + (half * 8 if atom.split_k else q * 8)
        return j if j < NC else -1

    # ---- weights: one fragment per (m tile, step), resident.
    a_frags = []
    for m in range(TM):
        k = b.add(
            k_blk,
            b.add(
                b.mul(b.add(b.mul(wave_k, b.const_i32(TM)), b.const_i32(m)), c16), l16
            ),
        )
        k_ok = b.cmp_lt(k, c_K)
        k_row = b.mul(k, b.const_i32(NC))
        per_step = []
        for t in range(STEPS):
            parts = []
            for q in range(RUNS):
                if atom.split_k:
                    j = b.add(b.const_i32(t * 16), b.mul(lhalf, c8))
                    ok = k_ok
                    if _j(t, q, 1) < 0:  # the upper half is past the reduction
                        ok = b.land(k_ok, b.cmp_eq(lhalf, c0))
                else:
                    if _j(t, q, 0) < 0:  # past the reduction: zero weights
                        parts.append(b.zero_vec(io_type, 8))
                        continue
                    j = b.const_i32(_j(t, q, 0))
                    ok = k_ok
                voff = b.select(ok, b.mul(b.add(k_row, j), c2), oob)
                parts.append(b.buffer_load_vN(w_rsrc, voff, c0, io_type, 8))
            per_step.append(parts[0] if RUNS == 1 else b.vec_concat(*parts))
        a_frags.append(per_step)

    def _tap_off(j: int) -> int:
        """Window element offset of reduction slot ``j`` from the lane's
        pixel base."""
        tap, c = divmod(j, C)
        r, s_ = divmod(tap, KW)
        return r * WP + s_ * C + c

    # Per-step window offsets of a lane's runs (gfx12: picked by its lane
    # half; gfx11: both runs, a run past the reduction reading run 0's cells).
    run_off = []
    for t in range(STEPS):
        offs = []
        for q in range(RUNS):
            if atom.split_k:
                lo = _tap_off(_j(t, q, 0))
                hi = _tap_off(_j(t, q, 1)) if _j(t, q, 1) >= 0 else lo
                offs.append(b.select(hi_half, b.const_i32(hi), b.const_i32(lo)))
            else:
                j = _j(t, q, 0)
                offs.append(b.const_i32(_tap_off(j if j >= 0 else _j(t, 0, 0))))
        run_off.append(offs)

    # ---- per-lane pixel geometry (tile independent).
    lane_px = []
    for tn in range(TN):
        q = b.add(
            b.mul(b.add(b.mul(wave_p, b.const_i32(TN)), b.const_i32(tn)), c16), l16
        )
        lane_px.append((b.div(q, b.const_i32(TOW)), b.mod(q, b.const_i32(TOW))))
    lane_off = [
        b.add(
            b.mul(b.mul(ty, b.const_i32(S)), b.const_i32(WP)),
            b.mul(tx, b.const_i32(S * C)),
        )
        for ty, tx in lane_px
    ]

    def _tile_geom(tile: Value):
        tw = b.mod(tile, n_wt)
        rest = b.div(tile, n_wt)
        th = b.mod(rest, n_ht)
        oh0 = b.mul(th, b.const_i32(TOH))
        ow0 = b.mul(tw, b.const_i32(TOW))
        return dict(
            n=b.div(rest, n_ht),
            oh0=oh0,
            ow0=ow0,
            h_start=b.sub(b.mul(oh0, b.const_i32(S)), b.const_i32(PAD)),
            w_start=b.sub(b.mul(ow0, b.const_i32(S)), b.const_i32(PAD)),
        )

    total = WIN_H * RV
    row_elems = b.mul(params["p_Wi"], c_C)

    def _stage(tile: Value, buf: int) -> None:
        """The input window of ``tile`` into buffer ``buf`` in 8-channel
        runs, zeros outside the image."""
        g = _tile_geom(tile)
        img = b.mul(g["n"], params["p_A_stride_n"])
        e0 = b.mul(g["w_start"], c_C)
        vals = []
        for j in range(0, total, THREADS):
            v = b.add(tid, b.const_i32(j))
            if j + THREADS > total:
                v = b.smin(v, b.const_i32(total - 1))  # repeats the last run
            row = b.div(v, b.const_i32(RV))
            e = b.mul(b.mod(v, b.const_i32(RV)), c8)
            h = b.add(g["h_start"], row)
            we = b.add(e0, e)
            ok = b.land(
                b.land(b.cmp_ge(h, c0), b.cmp_lt(h, c_H)),
                b.land(b.cmp_ge(we, c0), b.cmp_lt(we, row_elems)),
            )
            off = b.add(img, b.add(b.mul(h, params["p_A_stride_hi"]), we))
            x = b.buffer_load_vN(
                x_rsrc, b.select(ok, b.mul(off, c2), oob), c0, io_type, 8
            )
            loff = b.add(b.mul(row, b.const_i32(WP)), b.add(e, b.const_i32(buf * BUF)))
            vals.append((loff, x))
            if len(vals) == SMALLC_RDNA_VEC_LOAD_BATCH:
                for lo, xv in vals:
                    b.smem_store_vN(lds, [c0, lo], xv, n=8)
                vals = []
        for loff, x in vals:
            b.smem_store_vN(lds, [c0, loff], x, n=8)

    def _compute(tile: Value, buf: int) -> None:
        g = _tile_geom(tile)
        accs = [b.zero_vec_f32(8) for _ in range(TM * TN)]
        for tn in range(TN):
            lb = b.add(lane_off[tn], b.const_i32(buf * BUF))
            for t in range(STEPS):
                parts = [
                    b.smem_load_vN(lds, c0, b.add(lb, o), dtype=io_type, n=8)
                    for o in run_off[t]
                ]
                bf = parts[0] if RUNS == 1 else b.vec_concat(*parts)
                for m in range(TM):
                    i = m * TN + tn
                    accs[i] = b.mma(atom.op, a_frags[m][t], bf, accs[i])
        # ---- epilogue: each lane stores its 8 output channels.
        for tn in range(TN):
            ty, tx = lane_px[tn]
            oh = b.add(g["oh0"], ty)
            ow = b.add(g["ow0"], tx)
            px_ok = b.land(b.cmp_lt(oh, c_Ho), b.cmp_lt(ow, c_Wo))
            px_off = b.add(
                b.add(
                    b.mul(g["n"], params["p_D_stride_n"]),
                    b.mul(oh, params["p_D_stride_ho"]),
                ),
                b.mul(ow, params["p_D_stride_wo"]),
            )
            for m in range(TM):
                k0 = b.add(
                    k_blk,
                    b.mul(b.add(b.mul(wave_k, b.const_i32(TM)), b.const_i32(m)), c16),
                )
                val = b.vec_cast_f32_to(accs[m * TN + tn], io_type)
                if atom.split_k:
                    # Lane half h holds output channels 8h .. 8h + 7.
                    k = b.add(k0, b.mul(lhalf, c8))
                    ok = b.land(px_ok, b.cmp_lt(k, c_K))
                    voff = b.select(ok, b.mul(b.add(px_off, k), c2), oob)
                    b.buffer_store_vN(y_rsrc, voff, c0, val)
                    continue
                for e in range(8):  # gfx11: channel 2 * e + lane half
                    k = b.add(k0, b.add(b.const_i32(2 * e), lhalf))
                    ok = b.land(px_ok, b.cmp_lt(k, c_K))
                    voff = b.select(ok, b.mul(b.add(px_off, k), c2), oob)
                    one = b.vec_pack([b.vec_extract(val, e)], io_type)
                    b.buffer_store_vN(y_rsrc, voff, c0, one)

    first = b.mul((b.block_id_y() if spec.k_fast else b.block_id_x()), b.const_i32(T))
    if T == 1:
        _stage(first, 0)
        b.sync_lds_only()
        _compute(first, 0)
        return b.kernel

    with b.scf_if(b.cmp_lt(first, n_tiles)):
        _stage(first, 0)
    for t in range(T):
        tile = b.add(first, b.const_i32(t))
        b.sync_lds_only()
        if t + 1 < T:
            nxt = b.add(tile, c1)
            with b.scf_if(b.cmp_lt(nxt, n_tiles)):
                _stage(nxt, (t + 1) % NB)
        with b.scf_if(b.cmp_lt(tile, n_tiles)):
            _compute(tile, t % NB)
    return b.kernel


# --------------------------------------------------------------------------
# Small K: Z = X * W[(r, s, k), c] over the window, then overlap-add.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FwdSmallkWmmaSpec:
    """One configuration of :func:`build_fwd_smallk_wmma`."""

    problem: DirectConvProblem
    name: str = "fwd_smallk_wmma"
    waves_c: int = 1  # waves along GEMM columns (r, s, k)
    waves_p: int = 4  # waves along window pixels
    tiles_c: int = 3
    tiles_p: int = 6
    out_h: int = 16  # output rows per block
    out_w: int = 16  # output columns per block
    ck: int = 32
    stages: int = 2
    prefetch: bool = False
    sched: str | None = None
    wave_size: int = 32

    @property
    def S(self) -> int:
        return self.problem.stride

    @property
    def ncols(self) -> int:  # real GEMM columns: R*S*K
        p = self.problem
        return p.KH * p.KW * p.kpg

    @property
    def win_h(self) -> int:
        return (self.out_h - 1) * self.S + self.problem.KH

    @property
    def win_w(self) -> int:
        return (self.out_w - 1) * self.S + self.problem.KW

    @property
    def block_c(self) -> int:
        return self.waves_c * self.tiles_c * 16

    @property
    def block_p(self) -> int:
        return self.waves_p * self.tiles_p * 16

    @property
    def threads_per_block(self) -> int:
        return self.waves_c * self.waves_p * self.wave_size

    @property
    def x_pitch(self) -> int:
        return self.ck + CH_PAD

    @property
    def w_pitch(self) -> int:
        return self.ck + CH_PAD

    @property
    def z_pitch(self) -> int:
        return self.block_c + 8

    @property
    def x_elems(self) -> int:
        # The GEMM pixels plus the last window row's wrap past the window.
        return (self.block_p + self.problem.PAD_W + 1) * self.x_pitch

    @property
    def wei_elems(self) -> int:
        return self.block_c * self.w_pitch

    def lds_bytes(self) -> int:
        ring = 2 * self.stages * (self.x_elems + self.wei_elems)
        z = 4 * self.block_p * self.z_pitch
        return max(ring, z)

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            f"f{p.KH}x{p.KW}",
            f"s{p.stride}",
            f"p{p.PAD}",
            f"pw{p.PAD_W}" if p.PAD_W != p.PAD else "",
            f"k{p.kpg}",
            f"wc{self.waves_c}",
            f"wp{self.waves_p}",
            f"tc{self.tiles_c}",
            f"tp{self.tiles_p}",
            f"oh{self.out_h}",
            f"ow{self.out_w}",
            f"ck{self.ck}",
            f"st{self.stages}",
            "pf" if self.prefetch else "",
            f"s{self.sched}" if self.sched else "",
            flags={"bf16": p.dtype == "bf16"},
        )

    def grid(self) -> tuple[int, int, int]:
        p = self.problem
        return (
            p.N * ceil_div(p.Ho, self.out_h) * ceil_div(p.Wo, self.out_w),
            1,
            1,
        )

    def launch_geometry(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        return self.grid(), (self.threads_per_block, 1, 1)


def fwd_smallk_tile_efficiency(spec: FwdSmallkWmmaSpec) -> float:
    p = spec.problem
    oh, ow = spec.out_h, spec.out_w
    return (p.Ho * p.Wo) / (align_up(p.Ho, oh) * align_up(p.Wo, ow))


def fwd_smallk_rdna_vgprs(spec: FwdSmallkWmmaSpec, frag: int) -> int:
    """VGPRs per lane without TDM: the accumulators, one A and one B
    fragment set (two with prefetch) of ``frag`` halves, and the next chunk's
    16-byte loads held across the WMMAs (window cells and weight rows)."""
    p = spec.problem
    vecs = (spec.win_h * spec.win_w + spec.block_c) * (spec.ck // 8)
    frags = (frag // 2) * (spec.tiles_c + spec.tiles_p) * (2 if spec.prefetch else 1)
    return (
        8 * spec.tiles_c * spec.tiles_p
        + frags
        + 4 * ceil_div(vecs, spec.threads_per_block)
    )


def fwd_smallk_reason(spec: FwdSmallkWmmaSpec, arch: str = "gfx1250") -> str | None:
    p = spec.problem
    why, target = _common_reason(
        p, arch, "fwd_smallk_wmma", spec.wave_size, square=False, register_staged=True
    )
    if why:
        return why
    tdm = target.memory.has_tdm
    if p.kpg > SMALLK_MAX_K:
        return f"K {p.kpg} > {SMALLK_MAX_K}"
    if p.cpg % 8:
        return f"C {p.cpg} must be a multiple of 8 (16-byte input rows)"
    k_step = WMMA_K if tdm else RDNA_WMMA_K
    if spec.ck % k_step or spec.ck <= 0:
        return f"ck {spec.ck} must be a positive multiple of {k_step}"
    if min(spec.waves_c, spec.waves_p, spec.tiles_c, spec.tiles_p) < 1:
        return "waves and tiles must be >= 1"
    if spec.block_c < spec.ncols or spec.block_c - spec.ncols >= 16:
        return f"block_c {spec.block_c} must be R*S*K = {spec.ncols} rounded up to 16"
    if spec.win_h * spec.win_w > spec.block_p:
        return f"input window {spec.win_h}x{spec.win_w} > {spec.block_p} GEMM pixels"
    if not tdm:
        # One LDS slot (load, barrier, store, barrier) or two (one barrier).
        if spec.stages not in (1, 2):
            return "stages must be 1 or 2 without TDM (register-staged chunks)"
    elif spec.stages < 2:
        return "stages must be >= 2"
    if tdm and spec.waves_c * spec.waves_p < 2:
        return "needs at least two waves"
    if spec.threads_per_block > target.limits.max_threads_per_block:
        return f"{spec.threads_per_block} threads per block"
    if not target.fits_lds(spec.lds_bytes()):
        return f"LDS {spec.lds_bytes()} B > {target.lds_capacity_bytes}"
    if not tdm:
        vgprs = fwd_smallk_rdna_vgprs(spec, rdna_wmma_atom(arch, p.dtype).frag)
        if vgprs > SMALL_WMMA_RDNA_VGPR_BUDGET:
            return f"~{vgprs} VGPRs of accumulators, fragments and staged loads"
    vgprs = 8 * spec.tiles_c * spec.tiles_p + 8 * (spec.tiles_c + spec.tiles_p) * (
        2 if spec.prefetch else 1
    )
    if tdm and vgprs > SMALL_WMMA_VGPR_BUDGET:
        return f"~{vgprs} VGPRs of accumulators and fragments"
    return scheduler_strategy_reason(spec.sched)


def is_valid_fwd_smallk_spec(
    spec: FwdSmallkWmmaSpec, arch: str = "gfx1250"
) -> tuple[bool, str]:
    why = fwd_smallk_reason(spec, arch)
    return (why is None, why or "ok")


def build_fwd_smallk_wmma(spec: FwdSmallkWmmaSpec, arch: str = "gfx1250") -> KernelDef:
    why = fwd_smallk_reason(spec, arch)
    if why is not None:
        raise ValueError(f"invalid FwdSmallkWmmaSpec for {arch}: {why}")
    if not ArchTarget.from_gfx(arch).memory.has_tdm:
        return _build_fwd_smallk_rdna(spec, arch)

    p = spec.problem
    KH, KW, S, PAD, K = p.KH, p.KW, p.stride, p.PAD, p.kpg
    PAD_W = p.PAD_W
    RS = KH * KW
    io_type = _io_type(p.dtype)
    wmma_op = wmma_fwd_op(p.dtype, arch)

    WAVE = spec.wave_size
    WC = spec.waves_c
    TM, TN = spec.tiles_c, spec.tiles_p
    THREADS = spec.threads_per_block
    BP = spec.block_p
    OH, OW = spec.out_h, spec.out_w
    DH, DW = spec.win_h, spec.win_w
    CK, NS = spec.ck, spec.stages
    XP, WPITCH, ZP = spec.x_pitch, spec.w_pitch, spec.z_pitch
    XE, WEI = spec.x_elems, spec.wei_elems

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    if spec.sched:
        apply_codegen_policy(b.kernel, CodegenPolicy(scheduler_strategy=spec.sched))
    params = emit_direct_params(b, direction="fwd", io_type=io_type)
    A, Bp, D = params["A"], params["B"], params["D"]

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c2 = b.const_i32(2)
    c8 = b.const_i32(8)
    c16 = b.const_i32(16)
    c_C = params["p_total_c"]
    c_H, c_W = params["p_Hi"], params["p_Wi"]
    c_Ho, c_Wo = params["p_Ho"], params["p_Wo"]

    tid = b.thread_id_x()
    c_wave = b.const_i32(WAVE)
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)
    l16 = b.mod(lane, c16)
    lhalf = b.div(lane, c16)
    wave_c = b.mod(wave_id, b.const_i32(WC))
    wave_p = b.div(wave_id, b.const_i32(WC))

    n_ht = b.div(b.add(c_Ho, b.const_i32(OH - 1)), b.const_i32(OH))
    n_wt = b.div(b.add(c_Wo, b.const_i32(OW - 1)), b.const_i32(OW))
    t = b.block_id_x()
    wt = b.mod(t, n_wt)
    t = b.div(t, n_wt)
    ht = b.mod(t, n_ht)
    n_img = b.div(t, n_ht)
    oh0 = b.mul(ht, b.const_i32(OH))
    ow0 = b.mul(wt, b.const_i32(OW))
    c_CK = b.const_i32(CK)
    n_chunks = b.div(b.add(c_C, b.const_i32(CK - 1)), c_CK)

    # The input window starts at (oh0*S - PAD, ow0*S - PAD); a negative start
    # is clipped and the transfer lands shifted (the cells before it zeroed).
    i_lo = b.sub(b.mul(oh0, b.const_i32(S)), b.const_i32(PAD))
    j_lo = b.sub(b.mul(ow0, b.const_i32(S)), b.const_i32(PAD_W))
    hs = b.smax(b.sub(c0, i_lo), c0)
    sw = b.smax(b.sub(c0, j_lo), c0)
    i_start = b.add(i_lo, hs)
    j_start = b.add(j_lo, sw)
    z_elems = b.mul(b.add(b.mul(hs, b.const_i32(DW)), sw), b.const_i32(XP))
    x_w_ext = b.smax(b.smin(b.sub(c_W, j_start), b.sub(b.const_i32(DW), sw)), c0)
    x_h_ext = b.smax(b.sub(c_H, i_start), c0)
    x_tile2 = b.sub(b.const_i32(DH), hs)
    x_base = b.add(
        b.add(
            b.mul(n_img, params["p_A_stride_n"]),
            b.mul(i_start, params["p_A_stride_hi"]),
        ),
        b.mul(j_start, params["p_A_stride_wi"]),
    )
    c_RSC = b.mul(b.const_i32(RS), c_C)

    lds = b.smem_alloc(io_type, [1, spec.lds_bytes() // 2], name_hint="sk_lds")
    lds_addr = b.trunc(b.smem_addr_of(lds), I32)
    WEI0 = NS * XE
    wei_addr = b.add(lds_addr, b.const_i32(WEI0 * 2))

    max_z = (PAD * DW + PAD_W) * XP
    if max_z:
        zero_v = b.zero_vec(io_type, 8)
        z_vecs = b.div(z_elems, c8)
        for j in range(0, ceil_div(max_z, 8), THREADS):
            v = b.add(tid, b.const_i32(j))
            with b.scf_if(b.cmp_lt(v, z_vecs)):
                flat = b.mul(v, c8)
                for st in range(NS):
                    b.smem_store_vN(
                        lds, [c0, b.add(flat, b.const_i32(st * XE))], zero_v, n=8
                    )

    def _issue(chunk: Value) -> None:
        stage = b.mod(chunk, b.const_i32(NS))
        cc0 = b.mul(chunk, c_CK)
        c_ext = b.smax(b.smin(b.sub(c_C, cc0), c_CK), c0)
        with b.scf_if(b.cmp_eq(wave_id, c0)):
            src = b.global_ptr_add(A, b.mul(b.add(x_base, cc0), c2))
            dst = b.add(
                lds_addr,
                b.mul(b.add(b.mul(stage, b.const_i32(XE)), z_elems), c2),
            )
            b.tensor_load_to_lds(
                *_tdm_descriptor_3d(
                    b,
                    src,
                    dst,
                    dims=(c_ext, x_w_ext, x_h_ext),
                    strides=(params["p_A_stride_wi"], params["p_A_stride_hi"]),
                    tile0=XP,
                    tile1=DW,
                    tile2=x_tile2,
                )
            )
        with b.scf_if(b.cmp_eq(wave_id, c1)):
            # Rows (r, s, k) of the chunk: [rs][k][c], c contiguous.
            src = b.global_ptr_add(Bp, b.mul(cc0, c2))
            dst = b.add(wei_addr, b.mul(stage, b.const_i32(WEI * 2)))
            b.tensor_load_to_lds(
                *_tdm_descriptor_3d(
                    b,
                    src,
                    dst,
                    dims=(c_ext, b.const_i32(K), b.const_i32(RS)),
                    strides=(c_RSC, c_C),
                    tile0=WPITCH,
                    tile1=K,
                    tile2=b.const_i32(RS),
                )
            )

    px_off = []
    for tn in range(TN):
        flat = b.add(
            b.mul(b.add(b.mul(wave_p, b.const_i32(TN)), b.const_i32(tn)), c16), l16
        )
        px_off.append(b.add(b.mul(flat, b.const_i32(XP)), b.mul(lhalf, c16)))
    wei_off = []
    for m in range(TM):
        row = b.add(
            b.mul(b.add(b.mul(wave_c, b.const_i32(TM)), b.const_i32(m)), c16), l16
        )
        wei_off.append(
            b.add(
                b.add(b.mul(row, b.const_i32(WPITCH)), b.mul(lhalf, c16)),
                b.const_i32(WEI0),
            )
        )

    def _read(base: Value, off: Value, k_off: int) -> Value:
        return _lds_frag16(b, lds, base, off, k_off, c0=c0, c8=c8, io_type=io_type)

    steps = list(range(CK // WMMA_K))

    def _chunk(kc: Value, accs):
        _tdm_ring_wait(b, kc, NS, n_chunks)
        b.sync_lds_only()
        nxt = b.add(kc, b.const_i32(NS - 1))
        with b.scf_if(b.cmp_lt(nxt, n_chunks)):
            _issue(nxt)
        stage = b.mod(kc, b.const_i32(NS))
        xb = b.mul(stage, b.const_i32(XE))
        wb = b.mul(stage, b.const_i32(WEI))

        def _frags(ks):
            bf = [_read(xb, px_off[tn], ks * WMMA_K) for tn in range(TN)]
            af = [_read(wb, wei_off[m], ks * WMMA_K) for m in range(TM)]
            return af, bf

        accs = list(accs)
        b.s_setprio(1)
        nf = _frags(steps[0]) if spec.prefetch else None
        for j, ks in enumerate(steps):
            if spec.prefetch:
                af, bf = nf
                if j + 1 < len(steps):
                    nf = _frags(steps[j + 1])
            else:
                af, bf = _frags(ks)
            for m in range(TM):
                for tn in range(TN):
                    i = m * TN + tn
                    accs[i] = b.mma(wmma_op, af[m], bf[tn], accs[i])
        b.s_setprio(0)
        return accs

    for st in range(NS - 1):
        with b.scf_if(b.cmp_lt(b.const_i32(st), n_chunks)):
            _issue(b.const_i32(st))
    zero_acc = b.zero_vec_f32(8)
    loop = b.scf_for_iter(
        c0, n_chunks, c1, [(f"acc{i}", zero_acc) for i in range(TM * TN)], iv_name="kc"
    )
    with loop as (kc, carried):
        b.scf_yield(*_chunk(kc, list(carried)))
    accs = list(loop.results)

    # ---- epilogue 1: Z (fp32) to LDS as [window pixel][(r, s, k)].
    b.sync_lds_only()
    for m in range(TM):
        col = b.add(
            b.mul(b.add(b.mul(wave_c, b.const_i32(TM)), b.const_i32(m)), c16),
            b.mul(lhalf, c8),
        )
        for tn in range(TN):
            px = b.add(
                b.mul(b.add(b.mul(wave_p, b.const_i32(TN)), b.const_i32(tn)), c16), l16
            )
            # f32 element i of the shared 2-byte allocation sits at index 2*i.
            zi = b.add(b.mul(px, b.const_i32(ZP)), col)
            b.smem_store_vN(lds, [c0, b.mul(zi, c2)], accs[m * TN + tn], n=8)
    b.sync_lds_only()

    # ---- epilogue 2: overlap-add, one output pixel (all K) per thread.
    E = OH * OW
    for it in range(ceil_div(E, THREADS)):
        e = b.add(tid, b.const_i32(it * THREADS))
        ox = b.mod(e, b.const_i32(OW))
        oy = b.div(e, b.const_i32(OW))
        oh = b.add(oh0, oy)
        ow = b.add(ow0, ox)
        ok = b.land(
            b.cmp_lt(e, b.const_i32(E)),
            b.land(b.cmp_lt(oh, c_Ho), b.cmp_lt(ow, c_Wo)),
        )
        with b.scf_if(ok):
            base = b.mul(
                b.add(
                    b.mul(b.mul(oy, b.const_i32(S)), b.const_i32(DW)),
                    b.mul(ox, b.const_i32(S)),
                ),
                b.const_i32(ZP),
            )
            # Z is read as one vector per tap (K = 3: a 96-bit read) where
            # LDS has the width, else channel by channel; a power-of-two K
            # is written as one vector per pixel, any other K per channel.
            vec_k = K & (K - 1) == 0
            parts = [(0, K)] if vec_k or K == 3 else [(k, 1) for k in range(K)]
            out = None
            for k0, nk in parts:
                acc = None
                for r in range(KH):
                    for s in range(KW):
                        off = (r * DW + s) * ZP + (r * KW + s) * K + k0
                        z = b.smem_load_vN(
                            lds,
                            c0,
                            b.mul(b.add(base, b.const_i32(off)), c2),
                            dtype=F32,
                            n=nk,
                        )
                        acc = z if acc is None else b.vector_add(acc, z)
                if out is None:
                    out = b.add(
                        b.add(
                            b.mul(n_img, params["p_D_stride_n"]),
                            b.mul(oh, params["p_D_stride_ho"]),
                        ),
                        b.mul(ow, params["p_D_stride_wo"]),
                    )
                if vec_k or nk == 1:
                    o = out if k0 == 0 else b.add(out, b.const_i32(k0))
                    b.global_store_vN(
                        D, o, _trunc_f32(b, p.dtype, acc), nk, align=2 * nk
                    )
                else:
                    y = _trunc_f32(b, p.dtype, acc)
                    for k in range(nk):
                        o = out if k0 + k == 0 else b.add(out, b.const_i32(k0 + k))
                        b.global_store(D, o, b.vec_extract(y, k), align=2)
    return b.kernel


def _build_fwd_smallk_rdna(spec: FwdSmallkWmmaSpec, arch: str) -> KernelDef:
    """:func:`build_fwd_smallk_wmma` without TDM (RDNA): the window cells and
    the weight rows of a channel chunk are staged through registers (16-byte
    buffer loads, zeros past the image, the channels and the R*S*K rows;
    chunk ``kc + 1`` is loaded before chunk ``kc`` is multiplied and stored
    after it), and each K step is one 16x16x16 WMMA. The overlap-add
    epilogue is gfx1250's; Z is staged as gfx1250's, with gfx11's
    interleaved accumulator rows stored one by one."""
    p = spec.problem
    KH, KW, S, PAD, K = p.KH, p.KW, p.stride, p.PAD, p.kpg
    PAD_W = p.PAD_W
    RS = KH * KW
    io_type = _io_type(p.dtype)
    atom = rdna_wmma_atom(arch, p.dtype)

    WAVE = spec.wave_size
    WC = spec.waves_c
    TM, TN = spec.tiles_c, spec.tiles_p
    THREADS = spec.threads_per_block
    OH, OW = spec.out_h, spec.out_w
    DH, DW = spec.win_h, spec.win_w
    CK, NS = spec.ck, spec.stages
    XP, WPITCH, ZP = spec.x_pitch, spec.w_pitch, spec.z_pitch
    XE, WEI = spec.x_elems, spec.wei_elems
    BC = spec.block_c

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    if spec.sched:
        apply_codegen_policy(b.kernel, CodegenPolicy(scheduler_strategy=spec.sched))
    params = emit_direct_params(b, direction="fwd", io_type=io_type)
    A, Bp, D = params["A"], params["B"], params["D"]

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c2 = b.const_i32(2)
    c8 = b.const_i32(8)
    c16 = b.const_i32(16)
    c_C = params["p_total_c"]
    c_H, c_W = params["p_Hi"], params["p_Wi"]
    c_Ho, c_Wo = params["p_Ho"], params["p_Wo"]
    oob = b.const_i32(OOB_VOFF)
    x_rsrc = b.buffer_rsrc(A, params["A_bytes"])
    w_rsrc = b.buffer_rsrc(Bp, params["B_bytes"])

    tid = b.thread_id_x()
    c_wave = b.const_i32(WAVE)
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)
    l16 = b.mod(lane, c16)
    lhalf = b.div(lane, c16)
    wave_c = b.mod(wave_id, b.const_i32(WC))
    wave_p = b.div(wave_id, b.const_i32(WC))

    n_ht = b.div(b.add(c_Ho, b.const_i32(OH - 1)), b.const_i32(OH))
    n_wt = b.div(b.add(c_Wo, b.const_i32(OW - 1)), b.const_i32(OW))
    t = b.block_id_x()
    wt = b.mod(t, n_wt)
    t = b.div(t, n_wt)
    ht = b.mod(t, n_ht)
    n_img = b.div(t, n_ht)
    oh0 = b.mul(ht, b.const_i32(OH))
    ow0 = b.mul(wt, b.const_i32(OW))
    c_CK = b.const_i32(CK)
    n_chunks = b.div(b.add(c_C, b.const_i32(CK - 1)), c_CK)
    i_lo = b.sub(b.mul(oh0, b.const_i32(S)), b.const_i32(PAD))
    j_lo = b.sub(b.mul(ow0, b.const_i32(S)), b.const_i32(PAD_W))
    c_RSC = b.mul(b.const_i32(RS), c_C)

    lds = b.smem_alloc(io_type, [1, spec.lds_bytes() // 2], name_hint="sk_lds")
    WEI0 = NS * XE

    # ---- register-staged loads: per lane, fixed cells / rows of 8 channels.
    C8 = CK // 8
    n_x = DH * DW * C8
    x_tasks = []
    for j in range(0, n_x, THREADS):
        v = b.add(tid, b.const_i32(j))
        if j + THREADS > n_x:
            v = b.smin(v, b.const_i32(n_x - 1))  # repeats the last task
        c8i = b.mul(b.mod(v, b.const_i32(C8)), c8)
        cell = b.div(v, b.const_i32(C8))
        hy = b.add(i_lo, b.div(cell, b.const_i32(DW)))
        wy = b.add(j_lo, b.mod(cell, b.const_i32(DW)))
        ok = b.land(
            b.land(b.cmp_ge(hy, c0), b.cmp_lt(hy, c_H)),
            b.land(b.cmp_ge(wy, c0), b.cmp_lt(wy, c_W)),
        )
        g = b.add(
            b.add(
                b.mul(n_img, params["p_A_stride_n"]),
                b.mul(hy, params["p_A_stride_hi"]),
            ),
            b.add(b.mul(wy, params["p_A_stride_wi"]), c8i),
        )
        x_tasks.append(
            (
                b.select(ok, b.mul(g, c2), oob),
                c8i,
                b.add(b.mul(cell, b.const_i32(XP)), c8i),
            )
        )
    n_w = BC * C8
    w_tasks = []
    for j in range(0, n_w, THREADS):
        v = b.add(tid, b.const_i32(j))
        if j + THREADS > n_w:
            v = b.smin(v, b.const_i32(n_w - 1))
        c8i = b.mul(b.mod(v, b.const_i32(C8)), c8)
        row = b.div(v, b.const_i32(C8))  # (r, s, k), k fastest
        rs = b.div(row, b.const_i32(K))
        kk = b.mod(row, b.const_i32(K))
        g = b.add(b.add(b.mul(kk, c_RSC), b.mul(rs, c_C)), c8i)
        ok = b.cmp_lt(row, b.const_i32(RS * K))
        w_tasks.append(
            (
                b.select(ok, b.mul(g, c2), oob),
                c8i,
                b.add(b.mul(row, b.const_i32(WPITCH)), b.add(c8i, b.const_i32(WEI0))),
            )
        )

    def _load_chunk(chunk: Value) -> list:
        cc0 = b.mul(chunk, c_CK)
        c_left = b.sub(c_C, cc0)
        cc0_b = b.mul(cc0, c2)
        vals = []
        for i, (voff, c8i, _) in enumerate(x_tasks + w_tasks):
            vo = b.select(b.cmp_lt(c8i, c_left), voff, oob)
            rsrc = x_rsrc if i < len(x_tasks) else w_rsrc
            vals.append(b.buffer_load_vN(rsrc, vo, cc0_b, io_type, 8))
        return vals

    def _store_chunk(vals: list, stage: Value) -> None:
        x_off = b.mul(stage, b.const_i32(XE))
        w_off = b.mul(stage, b.const_i32(WEI))
        for i, ((_, _, loff), x) in enumerate(zip(x_tasks + w_tasks, vals)):
            off = x_off if i < len(x_tasks) else w_off
            b.smem_store_vN(lds, [c0, b.add(off, loff)], x, n=8)

    # gfx12: the lane halves hold channels 0..7 / 8..15; gfx11: both all 16.
    lane_k = b.mul(lhalf, c8) if atom.split_k else c0
    px_off = []
    for tn in range(TN):
        flat = b.add(
            b.mul(b.add(b.mul(wave_p, b.const_i32(TN)), b.const_i32(tn)), c16), l16
        )
        px_off.append(b.add(b.mul(flat, b.const_i32(XP)), lane_k))
    wei_off = []
    for m in range(TM):
        row = b.add(
            b.mul(b.add(b.mul(wave_c, b.const_i32(TM)), b.const_i32(m)), c16), l16
        )
        wei_off.append(
            b.add(b.add(b.mul(row, b.const_i32(WPITCH)), lane_k), b.const_i32(WEI0))
        )

    def _read(base: Value, off: Value, k_off: int) -> Value:
        addr = b.add(base, b.add(off, b.const_i32(k_off)))
        return read_frag(b, lds, c0, addr, io_type, atom.frag)

    steps = list(range(CK // RDNA_WMMA_K))

    def _multiply(xb, wb, accs):
        def _frags(ks):
            bf = [_read(xb, px_off[tn], ks * RDNA_WMMA_K) for tn in range(TN)]
            af = [_read(wb, wei_off[m], ks * RDNA_WMMA_K) for m in range(TM)]
            return af, bf

        accs = list(accs)
        b.s_setprio(1)
        nf = _frags(steps[0]) if spec.prefetch else None
        for j, ks in enumerate(steps):
            if spec.prefetch:
                af, bf = nf
                if j + 1 < len(steps):
                    nf = _frags(steps[j + 1])
            else:
                af, bf = _frags(ks)
            for m in range(TM):
                for tn in range(TN):
                    i = m * TN + tn
                    accs[i] = b.mma(atom.op, af[m], bf[tn], accs[i])
        b.s_setprio(0)
        return accs

    def _chunk(kc: Value, accs):
        vals = _load_chunk(b.add(kc, c1))
        stage = b.mod(kc, b.const_i32(NS)) if NS > 1 else c0
        accs = _multiply(
            b.mul(stage, b.const_i32(XE)), b.mul(stage, b.const_i32(WEI)), accs
        )
        if NS > 1:
            _store_chunk(vals, b.sub(c1, stage))
        else:
            b.sync_lds_only()
            _store_chunk(vals, c0)
        b.sync_lds_only()
        return accs

    _store_chunk(_load_chunk(c0), c0)
    b.sync_lds_only()
    zero_acc = b.zero_vec_f32(8)
    loop = b.scf_for_iter(
        c0, n_chunks, c1, [(f"acc{i}", zero_acc) for i in range(TM * TN)], iv_name="kc"
    )
    with loop as (kc, carried):
        b.scf_yield(*_chunk(kc, list(carried)))
    accs = list(loop.results)

    # ---- epilogue 1: Z (fp32) to LDS as [window pixel][(r, s, k)].
    b.sync_lds_only()
    for m in range(TM):
        col0 = b.mul(b.add(b.mul(wave_c, b.const_i32(TM)), b.const_i32(m)), c16)
        for tn in range(TN):
            px = b.add(
                b.mul(b.add(b.mul(wave_p, b.const_i32(TN)), b.const_i32(tn)), c16), l16
            )
            # f32 element i of the shared 2-byte allocation sits at index 2*i.
            acc = accs[m * TN + tn]
            if atom.split_k:
                zi = b.add(b.mul(px, b.const_i32(ZP)), b.add(col0, b.mul(lhalf, c8)))
                b.smem_store_vN(lds, [c0, b.mul(zi, c2)], acc, n=8)
                continue
            zb = b.add(b.mul(px, b.const_i32(ZP)), b.add(col0, lhalf))
            for e in range(8):  # gfx11: row 2 * e + lane half
                zi = b.add(zb, b.const_i32(2 * e))
                b.smem_store_vN(lds, [c0, b.mul(zi, c2)], b.vec_extract(acc, e), n=1)
    b.sync_lds_only()

    # ---- epilogue 2: overlap-add, one output pixel (all K) per thread.
    cvt = b.vec_trunc_f32_to_bf16 if p.dtype == "bf16" else b.vec_trunc_f32_to_f16
    E = OH * OW
    for it in range(ceil_div(E, THREADS)):
        e = b.add(tid, b.const_i32(it * THREADS))
        ox = b.mod(e, b.const_i32(OW))
        oy = b.div(e, b.const_i32(OW))
        oh = b.add(oh0, oy)
        ow = b.add(ow0, ox)
        ok = b.land(
            b.cmp_lt(e, b.const_i32(E)),
            b.land(b.cmp_lt(oh, c_Ho), b.cmp_lt(ow, c_Wo)),
        )
        with b.scf_if(ok):
            base = b.mul(
                b.add(
                    b.mul(b.mul(oy, b.const_i32(S)), b.const_i32(DW)),
                    b.mul(ox, b.const_i32(S)),
                ),
                b.const_i32(ZP),
            )
            vec_k = K & (K - 1) == 0
            parts = [(0, K)] if vec_k or K == 3 else [(k, 1) for k in range(K)]
            out = None
            for k0, nk in parts:
                acc = None
                for r in range(KH):
                    for s in range(KW):
                        off = (r * DW + s) * ZP + (r * KW + s) * K + k0
                        z = b.smem_load_vN(
                            lds,
                            c0,
                            b.mul(b.add(base, b.const_i32(off)), c2),
                            dtype=F32,
                            n=nk,
                        )
                        acc = z if acc is None else b.vector_add(acc, z)
                if out is None:
                    out = b.add(
                        b.add(
                            b.mul(n_img, params["p_D_stride_n"]),
                            b.mul(oh, params["p_D_stride_ho"]),
                        ),
                        b.mul(ow, params["p_D_stride_wo"]),
                    )
                if vec_k or nk == 1:
                    o = out if k0 == 0 else b.add(out, b.const_i32(k0))
                    b.global_store_vN(D, o, cvt(acc), nk, align=2 * nk)
                else:
                    y = cvt(acc)
                    for k in range(nk):
                        o = out if k0 + k == 0 else b.add(out, b.const_i32(k0 + k))
                        b.global_store(D, o, b.vec_extract(y, k), align=2)
    return b.kernel
