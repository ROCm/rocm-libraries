# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Small-C dgrad on wave64 MFMA (gfx950), fp32 and TF32: a GEMM over the
flattened filter, then col2im in LDS.

The MFMA sibling of :mod:`kernels.common.conv_dgrad_smallc_wmma`. For a stem
convolution (C <= 4 dX channels) the dgrad's natural GEMM (dX channels x
pixels) fills an MMA tile with C real columns, and a strided stem also
re-gathers every dY element once per tap. This kernel flattens the filter
taps and the dX channels into one GEMM dimension::

    Z[q, (r, s, c)] = sum_k dY[q, k] * W[k, r, s, c]      q = dY pixel
    dX[h, w, c]     = sum_{(r, s) : h = i*S - PAD + r, w = j*S - PAD + s} Z[(i, j), (r, s, c)]

The KRSC weights are the row-major ``[K][R*S*C]`` B operand as stored. A
workgroup owns an ``out_h x out_w`` dX tile (both multiples of S) and
computes Z for the ``dy_h x dy_w`` dY window that reaches it (the tile's dY
footprint plus its halo; neighbouring blocks recompute the halo pixels).

Operands go straight from global memory into MFMA fragments (no LDS ring):
each lane's fragment is 8 consecutive dY channels of one window pixel (two
16-byte loads) against 8 weight rows of one GEMM column, i.e. one logical
16x16 MMA of reduction depth 32 per (pixel tile, column tile, 32 channels) --
eight exact 16x16x4 fp32 atoms, or one TF32 atom. The weights are shared by
every block and stay in L2.

Column passes: the GEMM columns are computed ``waves_c * tiles_c`` column
tiles at a time (the accumulators of one pass only, and an fp32 LDS copy of
one pass's columns). After each pass's K loop the accumulators are staged in
LDS and every thread adds that pass's taps into the dX outputs it owns, held
in registers. A thread's outputs are walked phase by phase (dX row / column
mod S), so the taps contributing to an output, and the pass each lies in, are
compile-time lists. The sums are formed in a fixed order: the kernel is
deterministic.

AOT: batch, extents and the dY channel count are kernargs; the filter,
stride, padding, the dX channel count and the tile geometry are baked.
"""

from __future__ import annotations

from dataclasses import dataclass

from rocke.core.arch import ArchTarget
from rocke.core.ir import F32, IRBuilder, KernelDef, Value
from rocke.helpers.spec import ceil_div

from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    _f32_mma_reason,
    _load_elems,
    _mfma_dtype_flags,
    _mma_f32_logical,
    emit_direct_params,
    one_padding_reason,
    problem_dims_reason,
)

DGRAD_SMALLC_MFMA_MAX_C = 4
# Accumulators + one A and one B fragment set, in VGPRs (AGPRs included).
DGRAD_SMALLC_MFMA_VGPR_BUDGET = 448
_FRAG = 8  # reduction elements per lane of one logical MMA (depth 32)
_DEPTH = 4 * _FRAG
# A masked-out buffer load reads past every buffer (tensors are < 2 GiB).
_OOB_OFFSET = -0x80000000
_I32_MAX = 2**31 - 1


@dataclass(frozen=True)
class DgradSmallcMfmaSpec:
    """One configuration of :func:`build_dgrad_smallc_mfma`."""

    problem: DirectConvProblem
    name: str = "dgrad_smallc_mfma"
    waves_c: int = 2  # waves along GEMM columns (r, s, c)
    waves_p: int = 4  # waves along dY window pixels
    tiles_c: int = 1  # 16-column tiles per wave and column pass
    tiles_p: int = 3  # 16-pixel tiles per wave
    out_h: int = 32  # dX rows per block (multiple of the stride)
    out_w: int = 32  # dX columns per block (multiple of the stride)
    wave_size: int = 64

    @property
    def S(self) -> int:
        return self.problem.stride

    @property
    def ncols(self) -> int:  # real GEMM columns: R*S*C
        p = self.problem
        return p.KH * p.KW * p.cpg

    @property
    def col_tiles(self) -> int:  # 16-column tiles of the GEMM
        return ceil_div(self.ncols, 16)

    @property
    def group_tiles(self) -> int:  # column tiles of one pass
        return self.waves_c * self.tiles_c

    @property
    def passes(self) -> int:
        return ceil_div(self.col_tiles, max(self.group_tiles, 1))

    @property
    def off_h(self) -> int:  # dY rows of halo above the tile's first row / S
        p = self.problem
        return (p.KH - 1 - p.PAD) // self.S

    @property
    def off_w(self) -> int:
        p = self.problem
        return (p.KW - 1 - p.PAD) // self.S

    @property
    def dy_h(self) -> int:
        p = self.problem
        return (self.out_h - 1 + p.PAD) // self.S + self.off_h + 1

    @property
    def dy_w(self) -> int:
        p = self.problem
        return (self.out_w - 1 + p.PAD) // self.S + self.off_w + 1

    @property
    def block_p(self) -> int:
        return self.waves_p * self.tiles_p * 16

    @property
    def threads_per_block(self) -> int:
        return self.waves_c * self.waves_p * self.wave_size

    @property
    def z_pitch(self) -> int:  # fp32 Z row of one group: its columns + 4 skew
        return self.group_tiles * 16 + 4

    def lds_bytes(self) -> int:
        return 4 * self.block_p * self.z_pitch

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            f"f{p.KH}x{p.KW}",
            f"s{p.stride}",
            f"p{p.PAD}",
            f"c{p.cpg}",
            f"wc{self.waves_c}",
            f"wp{self.waves_p}",
            f"tc{self.tiles_c}",
            f"tp{self.tiles_p}",
            f"oh{self.out_h}",
            f"ow{self.out_w}",
            flags=_mfma_dtype_flags(p.dtype),
        )

    def grid(self) -> tuple[int, int, int]:
        p = self.problem
        return (p.N * ceil_div(p.H, self.out_h) * ceil_div(p.W, self.out_w), 1, 1)

    def launch_geometry(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        return self.grid(), (self.threads_per_block, 1, 1)


def dgrad_smallc_mfma_tile_efficiency(spec: DgradSmallcMfmaSpec) -> float:
    """Real dX pixels over the padded tile grid's."""
    p = spec.problem
    oh, ow = spec.out_h, spec.out_w
    return (p.H * p.W) / (ceil_div(p.H, oh) * oh * ceil_div(p.W, ow) * ow)


def dgrad_smallc_mfma_reason(
    spec: DgradSmallcMfmaSpec, arch: str = "gfx950"
) -> str | None:
    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return str(e)
    p = spec.problem
    if target.wave_size != 64 or spec.wave_size != 64:
        return "dgrad_smallc_mfma is a wave64 MFMA kernel"
    if p.dtype not in ("fp32", "tf32"):
        return f"unsupported dtype {p.dtype!r} (fp32 / tf32 storage only)"
    why = _f32_mma_reason(arch, p.dtype, 16, _FRAG)
    if why is not None:
        return why
    why = problem_dims_reason(p)
    if why is not None:
        return why
    if p.groups != 1 or p.is_dilated:
        return "ungrouped, undilated convolutions only"
    why = one_padding_reason(p)
    if why is not None:
        return why
    if p.KH != p.KW:
        return f"square filters only (got {p.KH}x{p.KW})"
    if p.cpg > DGRAD_SMALLC_MFMA_MAX_C:
        return f"C {p.cpg} > {DGRAD_SMALLC_MFMA_MAX_C}"
    if not 0 <= p.PAD <= p.KH - 1:
        return f"PAD {p.PAD} outside 0..K-1"
    if p.stride < 1:
        return f"stride {p.stride} must be >= 1"
    if p.KH < p.stride:
        return f"filter {p.KH} < stride {p.stride} (dX phases without a tap)"
    if p.kpg % _FRAG:
        return f"K {p.kpg} must be a multiple of {_FRAG} (two 16-byte dY loads)"
    if min(spec.waves_c, spec.waves_p, spec.tiles_c, spec.tiles_p) < 1:
        return "waves and tiles must be >= 1"
    if spec.out_h < 1 or spec.out_w < 1 or spec.out_h % spec.S or spec.out_w % spec.S:
        return f"out tile {spec.out_h}x{spec.out_w} must be multiples of S {spec.S}"
    if spec.group_tiles > spec.col_tiles:
        return (
            f"waves_c * tiles_c = {spec.group_tiles} > the {spec.col_tiles} "
            f"column tiles of R*S*C = {spec.ncols}"
        )
    if spec.passes * spec.group_tiles - spec.col_tiles >= spec.tiles_c:
        return (
            f"{spec.passes} passes of {spec.group_tiles} column tiles leave a "
            f"wave's last pass empty"
        )
    if spec.dy_h * spec.dy_w > spec.block_p:
        return f"dY window {spec.dy_h}x{spec.dy_w} > {spec.block_p} GEMM pixels"
    if spec.block_p - spec.dy_h * spec.dy_w >= 16 * spec.waves_p:
        return "a whole row of pixel tiles past the dY window"
    if spec.threads_per_block > target.limits.max_threads_per_block:
        return f"{spec.threads_per_block} threads per block"
    if not target.fits_lds(spec.lds_bytes()):
        return f"LDS {spec.lds_bytes()} B > {target.lds_capacity_bytes}"
    vgprs = 4 * spec.tiles_c * spec.tiles_p + _FRAG * (spec.tiles_c + spec.tiles_p)
    if vgprs > DGRAD_SMALLC_MFMA_VGPR_BUDGET:
        return f"~{vgprs} VGPRs of accumulators and fragments"
    tensor_bytes = (
        4 * p.N * p.Ho * p.Wo * p.total_k,
        4 * p.total_k * p.KH * p.KW * p.cpg,
        4 * p.N * p.H * p.W * p.total_c,
    )
    if max(tensor_bytes) > _I32_MAX:
        return f"tensors of {max(tensor_bytes)} B exceed the i32 byte offsets"
    return None


def is_valid_dgrad_smallc_mfma_spec(
    spec: DgradSmallcMfmaSpec, arch: str = "gfx950"
) -> tuple[bool, str]:
    why = dgrad_smallc_mfma_reason(spec, arch)
    return (why is None, why or "ok")


def _phase_taps(spec: DgradSmallcMfmaSpec, ph: int, pw: int) -> list:
    """``(dh, dw, col)`` of every Z element feeding a phase-``(ph, pw)`` dX
    output's channel 0, in summation order: ``dh, dw`` the window-pixel offset
    from the output's base pixel, ``col`` the GEMM column of channel 0."""
    p = spec.problem
    S, PAD, KW, C = spec.S, p.PAD, p.KW, p.cpg
    taps = []
    for r in range(p.KH):
        if (ph + PAD - r) % S:
            continue
        for s in range(KW):
            if (pw + PAD - s) % S:
                continue
            dh = (ph + PAD - r) // S + spec.off_h
            dw = (pw + PAD - s) // S + spec.off_w
            taps.append((dh, dw, (r * KW + s) * C))
    return taps


def build_dgrad_smallc_mfma(
    spec: DgradSmallcMfmaSpec, arch: str = "gfx950"
) -> KernelDef:
    why = dgrad_smallc_mfma_reason(spec, arch)
    if why is not None:
        raise ValueError(f"invalid DgradSmallcMfmaSpec for {arch}: {why}")

    p = spec.problem
    S, C = spec.S, p.cpg
    NCOL = spec.ncols
    WAVE = spec.wave_size
    WC = spec.waves_c
    TC, TP = spec.tiles_c, spec.tiles_p
    THREADS = spec.threads_per_block
    OH, OW = spec.out_h, spec.out_w
    DH, DW = spec.dy_h, spec.dy_w
    NPIX = DH * DW
    OFFH, OFFW = spec.off_h, spec.off_w
    GT = spec.group_tiles
    ZP = spec.z_pitch

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    params = emit_direct_params(b, direction="dgrad", io_type=F32)
    A, Bp, D = params["A"], params["B"], params["D"]

    c0 = b.const_i32(0)
    c4 = b.const_i32(4)
    c16 = b.const_i32(16)
    c_K = params["p_total_k"]
    c_H, c_W = params["p_Hi"], params["p_Wi"]
    c_Ho, c_Wo = params["p_Ho"], params["p_Wo"]
    c_sent = b.const_i32(_OOB_OFFSET)

    tid = b.thread_id_x()
    c_wave = b.const_i32(WAVE)
    wave_id = b.div(tid, c_wave)
    lane = b.mod(tid, c_wave)
    l16 = b.mod(lane, c16)
    lgrp = b.div(lane, c16)  # 0..3: the lane's 8-deep slice of a step
    k_lane = b.mul(lgrp, b.const_i32(_FRAG))
    wave_c = b.mod(wave_id, b.const_i32(WC))
    wave_p = b.div(wave_id, b.const_i32(WC))

    n_ht = b.div(b.add(c_H, b.const_i32(OH - 1)), b.const_i32(OH))
    n_wt = b.div(b.add(c_W, b.const_i32(OW - 1)), b.const_i32(OW))
    tile = b.block_id_x()
    wt = b.mod(tile, n_wt)
    rest = b.div(tile, n_wt)
    ht = b.mod(rest, n_ht)
    n_img = b.div(rest, n_ht)
    h0 = b.mul(ht, b.const_i32(OH))
    w0 = b.mul(wt, b.const_i32(OW))
    i_lo = b.sub(b.div(h0, b.const_i32(S)), b.const_i32(OFFH))
    j_lo = b.sub(b.div(w0, b.const_i32(S)), b.const_i32(OFFW))
    a_rsrc = b.buffer_rsrc(A, params["A_bytes"])
    b_rsrc = b.buffer_rsrc(Bp, params["B_bytes"])

    # ---- A rows: per pixel tile, whether the lane's window pixel (row l16)
    # lies in dY, and the element offset of its lane's first channel.
    img_off = b.mul(n_img, params["p_dY_stride_n"])
    a_rows = []
    for mt in range(TP):
        q = b.add(
            b.mul(b.add(b.mul(wave_p, b.const_i32(TP)), b.const_i32(mt)), c16), l16
        )
        i = b.add(i_lo, b.div(q, b.const_i32(DW)))
        j = b.add(j_lo, b.mod(q, b.const_i32(DW)))
        ok = b.land(
            b.cmp_lt(q, b.const_i32(NPIX)),
            b.land(
                b.land(b.cmp_ge(i, c0), b.cmp_lt(i, c_Ho)),
                b.land(b.cmp_ge(j, c0), b.cmp_lt(j, c_Wo)),
            ),
        )
        off = b.add(
            img_off,
            b.add(
                b.mul(i, params["p_dY_stride_ho"]), b.mul(j, params["p_dY_stride_wo"])
            ),
        )
        a_rows.append((ok, b.add(off, k_lane)))

    def _b_col(g: int, ct: int):
        """Whether GEMM column (pass ``g``, wave tile ``ct``, lane l16) is
        real, and the element offset of its lane's first weight row."""
        n = b.add(
            b.mul(
                b.add(
                    b.const_i32(g * GT),
                    b.add(b.mul(wave_c, b.const_i32(TC)), b.const_i32(ct)),
                ),
                c16,
            ),
            l16,
        )
        return b.cmp_lt(n, b.const_i32(NCOL)), b.add(
            b.mul(k_lane, b.const_i32(NCOL)), n
        )

    b_cols = [[_b_col(g, ct) for ct in range(TC)] for g in range(spec.passes)]

    def _load_a(row, k0: Value) -> Value:
        ok, base = row
        valid = b.land(ok, b.cmp_lt(b.add(k0, k_lane), c_K))
        voff = b.select(valid, b.mul(b.add(base, k0), c4), c_sent)
        return _load_elems(b, "fp32", a_rsrc, voff, c0, _FRAG)

    def _load_b(col, k0: Value) -> Value:
        ok, base = col
        valid = b.land(ok, b.cmp_lt(b.add(k0, k_lane), c_K))
        at = b.add(base, b.mul(k0, b.const_i32(NCOL)))
        elems = []
        for e in range(_FRAG):
            voff = b.select(valid, b.mul(b.add(at, b.const_i32(e * NCOL)), c4), c_sent)
            elems.append(b.vec_extract(b.buffer_load_vN(b_rsrc, voff, c0, F32, 1), 0))
        return b.vec_pack(elems, F32)

    # ---- the dX outputs each thread owns: phase-major, C channels each.
    out_pos = []  # (ph, pw, arow, bcol, in_range)
    for ph in range(S):
        for pw in range(S):
            na, nb = OH // S, OW // S
            E = na * nb
            for it in range(ceil_div(E, THREADS)):
                e = b.add(tid, b.const_i32(it * THREADS))
                in_range = b.cmp_lt(e, b.const_i32(E))
                # Threads past the phase read its last output's Z (in the
                # copy) and store nothing.
                er = b.smin(e, b.const_i32(E - 1)) if (it + 1) * THREADS > E else e
                out_pos.append(
                    (
                        ph,
                        pw,
                        b.div(er, b.const_i32(nb)),
                        b.mod(er, b.const_i32(nb)),
                        in_range,
                    )
                )

    zl = b.smem_alloc(F32, [1, spec.lds_bytes() // 4], name_hint="z_lds")
    sums = [[None] * C for _ in out_pos]
    for g in range(spec.passes):
        g_lo = g * GT * 16
        g_hi = min((g + 1) * GT * 16, NCOL)
        # ---- this pass's Z columns = dY x W over K, 32 channels per step.
        accs = [b.zero_vec_f32(4) for _ in range(TP * TC)]
        loop = b.scf_for_iter(
            c0,
            c_K,
            b.const_i32(_DEPTH),
            [(f"zacc{i}", a) for i, a in enumerate(accs)],
            iv_name="ks",
        )
        with loop as (ks, carried):
            bf = [_load_b(col, ks) for col in b_cols[g]]
            af = [_load_a(row, ks) for row in a_rows]
            new = list(carried)
            for mt in range(TP):
                for ct in range(TC):
                    i = mt * TC + ct
                    new[i] = _mma_f32_logical(
                        b, arch, p.dtype, 16, af[mt], bf[ct], new[i]
                    )
            b.scf_yield(*new)
        accs = list(loop.results)
        if g:
            b.sync_lds_only()  # the previous pass's reads before the restage
        # ---- Z to LDS: lane holds column l16 and pixel rows lgrp*4 .. +3
        # of each 16x16 accumulator.
        for ct in range(TC):
            col = b.add(
                b.mul(b.add(b.mul(wave_c, b.const_i32(TC)), b.const_i32(ct)), c16), l16
            )
            for mt in range(TP):
                q0 = b.add(
                    b.mul(b.add(b.mul(wave_p, b.const_i32(TP)), b.const_i32(mt)), c16),
                    b.mul(lgrp, c4),
                )
                acc = accs[mt * TC + ct]
                for i in range(4):
                    zi = b.add(b.mul(b.add(q0, b.const_i32(i)), b.const_i32(ZP)), col)
                    b.smem_store_vN(zl, [c0, zi], b.vec_extract(acc, i), n=1)
        b.sync_lds_only()
        # ---- overlap-add this pass's taps.
        for (ph, pw, arow, bcol, _), osum in zip(out_pos, sums):
            base = b.add(b.mul(arow, b.const_i32(DW)), bcol)
            for dh, dw, col0 in _phase_taps(spec, ph, pw):
                for c in range(C):
                    col = col0 + c
                    if not g_lo <= col < g_hi:
                        continue
                    zi = b.add(
                        b.mul(b.add(base, b.const_i32(dh * DW + dw)), b.const_i32(ZP)),
                        b.const_i32(col - g_lo),
                    )
                    v = b.vec_extract(b.smem_load_vN(zl, c0, zi, dtype=F32, n=1), 0)
                    osum[c] = v if osum[c] is None else b.fadd(osum[c], v)

    # ---- dX stores: C consecutive channels per output.
    for (ph, pw, arow, bcol, in_range), osum in zip(out_pos, sums):
        h = b.add(h0, b.add(b.mul(arow, b.const_i32(S)), b.const_i32(ph)))
        w = b.add(w0, b.add(b.mul(bcol, b.const_i32(S)), b.const_i32(pw)))
        ok = b.land(in_range, b.land(b.cmp_lt(h, c_H), b.cmp_lt(w, c_W)))
        off = b.add(
            b.add(
                b.mul(n_img, params["p_dX_stride_n"]),
                b.mul(h, params["p_dX_stride_hi"]),
            ),
            b.mul(w, params["p_dX_stride_wi"]),
        )
        with b.scf_if(ok):
            for c in range(C):
                b.global_store(D, b.add(off, b.const_i32(c)), osum[c], align=4)
    return b.kernel
