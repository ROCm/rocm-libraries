# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Small-C stem wgrad on wave64 MFMA (gfx950), fp32 and TF32.

For a stem convolution (C <= 4 input channels) the weight gradient is one GEMM
over the flattened filter::

    dW[k, (r, s, c)] = sum_{n, i, j} dY[n, i, j, k] * X[n, i*S - PAD + r, j*S - PAD + s, c]

with ``M = K`` (dY channels), ``N = R*S*C`` (147 for a 7x7x3 stem) and the
reduction over every output pixel. Implicit GEMM gathers the im2col X operand
straight from memory once per filter tap; here a block stages the input window
of a ``tile_h x 32`` output tile in LDS once and each lane gathers its X
fragment from it.

Per output row of a tile one reduction step covers its 32 pixels: lane
``(l16, lgrp)`` holds 8 consecutive pixels ``lgrp*8 .. +7``. The dY fragment
(A, rows = dY channels) is 8 scalar loads of channel ``k`` from global memory
(16 lanes read 64 contiguous bytes of a pixel); the X fragment (B, columns =
``(r, s, c)``) is 8 LDS reads at a stride of ``S*C``, from a lane base that is
fixed for the kernel. Each (row tile, column tile) pair is one logical 16x16
MMA of reduction depth 32: eight exact 16x16x4 fp32 atoms or one TF32 atom.

TF32 on an emulated (BF16x3) atom stages the window pre-split: each element
is split once into its bf16 ``big`` and ``small`` halves, stored side by side
in one dword, and the MFMA phase issues the three physical BF16 MMAs itself
(the values and term order of the emulated lowering, so the result is the
emulated kernel's bit for bit); the dY fragment is split in registers.

Every wave owns ``tiles_m`` dY-channel tiles and every column tile, so the
waves never reduce among themselves. A block walks ``tiles_per_block`` output
tiles, keeping its accumulators in registers, and adds them into the fp32 dW
with one atomic per element at the end (the caller zeroes dW): the result is
the sum of fp32 partials in a hardware-dependent order.

AOT: batch, extents and the dY channel count are kernargs; the filter,
stride, padding, the X channel count and the tile geometry are baked.
"""

from __future__ import annotations

from dataclasses import dataclass

from rocke.core.arch import ArchTarget
from rocke.core.ir import BF16, F32, IRBuilder, KernelDef, Value
from rocke.helpers.spec import ceil_div

from kernels.common._conv_implicit_gemm_common import (
    _emit_tf32_presplit_mma,
    _tf32_presplit_elem,
    _tf32_presplit_store,
)
from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    _f32_mma_plan,
    _f32_mma_reason,
    _mfma_dtype_flags,
    _mma_f32_logical,
    emit_direct_params,
    one_padding_reason,
    problem_dims_reason,
)

WGRAD_SMALLC_MFMA_MAX_C = 4
# Accumulators + one A and one B fragment set, in VGPRs (AGPRs included).
WGRAD_SMALLC_MFMA_VGPR_BUDGET = 448
_FRAG = 8  # pixels per lane of one logical MMA (reduction depth 32)
_TILE_W = 4 * _FRAG  # output columns per tile row: one reduction step
# A masked-out buffer load reads past every buffer (tensors are < 2 GiB).
_OOB_OFFSET = -0x80000000
_I32_MAX = 2**31 - 1


@dataclass(frozen=True)
class WgradSmallcMfmaSpec:
    """One configuration of :func:`build_wgrad_smallc_mfma`."""

    problem: DirectConvProblem
    name: str = "wgrad_smallc_mfma"
    waves: int = 4  # waves along dY channels
    tiles_m: int = 1  # 16-channel dY tiles per wave
    tile_h: int = 4  # output rows per tile (32 columns each)
    tiles_per_block: int = 8  # output tiles a block walks
    wave_size: int = 64

    @property
    def ncols(self) -> int:  # GEMM columns: R*S*C
        p = self.problem
        return p.KH * p.KW * p.cpg

    @property
    def col_tiles(self) -> int:
        return ceil_div(self.ncols, 16)

    @property
    def block_k(self) -> int:
        return self.waves * self.tiles_m * 16

    @property
    def win_h(self) -> int:
        return (self.tile_h - 1) * self.problem.stride + self.problem.KH

    @property
    def win_w(self) -> int:
        return (_TILE_W - 1) * self.problem.stride + self.problem.KW

    @property
    def row_pitch(self) -> int:  # LDS elements per window row
        return self.win_w * self.problem.cpg

    @property
    def threads_per_block(self) -> int:
        return self.waves * self.wave_size

    def lds_bytes(self) -> int:
        return 4 * self.win_h * self.row_pitch

    def n_tiles(self) -> int:
        p = self.problem
        return p.N * ceil_div(p.Ho, self.tile_h) * ceil_div(p.Wo, _TILE_W)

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
            f"tm{self.tiles_m}",
            f"th{self.tile_h}",
            f"tb{self.tiles_per_block}",
            flags=_mfma_dtype_flags(p.dtype),
        )

    def grid(self) -> tuple[int, int, int]:
        return (
            ceil_div(self.n_tiles(), self.tiles_per_block),
            ceil_div(self.problem.total_k, self.block_k),
            1,
        )

    def launch_geometry(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        return self.grid(), (self.threads_per_block, 1, 1)


def wgrad_smallc_mfma_tile_efficiency(spec: WgradSmallcMfmaSpec) -> float:
    """Real output pixels over the padded tile grid's."""
    p = spec.problem
    th = spec.tile_h
    return (p.Ho * p.Wo) / (ceil_div(p.Ho, th) * th * ceil_div(p.Wo, _TILE_W) * _TILE_W)


def wgrad_smallc_mfma_reason(
    spec: WgradSmallcMfmaSpec, arch: str = "gfx950"
) -> str | None:
    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return str(e)
    p = spec.problem
    if target.wave_size != 64 or spec.wave_size != 64:
        return "wgrad_smallc_mfma is a wave64 MFMA kernel"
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
    if p.cpg > WGRAD_SMALLC_MFMA_MAX_C:
        return f"C {p.cpg} > {WGRAD_SMALLC_MFMA_MAX_C}"
    if not 0 <= p.PAD <= p.KH - 1:
        return f"PAD {p.PAD} outside 0..K-1"
    if p.stride < 1:
        return f"stride {p.stride} must be >= 1"
    if p.Ho < 1 or p.Wo < 1:
        return f"output {p.Ho}x{p.Wo} is empty"
    if min(spec.waves, spec.tiles_m, spec.tile_h, spec.tiles_per_block) < 1:
        return "waves, tiles_m, tile_h and tiles_per_block must be >= 1"
    if spec.threads_per_block > target.limits.max_threads_per_block:
        return f"{spec.threads_per_block} threads per block"
    if not target.fits_lds(spec.lds_bytes()):
        return f"LDS {spec.lds_bytes()} B > {target.lds_capacity_bytes}"
    vgprs = 4 * spec.tiles_m * spec.col_tiles + _FRAG * (spec.tiles_m + spec.col_tiles)
    if vgprs > WGRAD_SMALLC_MFMA_VGPR_BUDGET:
        return f"~{vgprs} VGPRs of accumulators and fragments"
    tensor_bytes = (
        4 * p.N * p.Ho * p.Wo * p.total_k,
        4 * p.total_k * p.KH * p.KW * p.cpg,
        4 * p.N * p.H * p.W * p.total_c,
    )
    if max(tensor_bytes) > _I32_MAX:
        return f"tensors of {max(tensor_bytes)} B exceed the i32 byte offsets"
    return None


def is_valid_wgrad_smallc_mfma_spec(
    spec: WgradSmallcMfmaSpec, arch: str = "gfx950"
) -> tuple[bool, str]:
    why = wgrad_smallc_mfma_reason(spec, arch)
    return (why is None, why or "ok")


def build_wgrad_smallc_mfma(
    spec: WgradSmallcMfmaSpec, arch: str = "gfx950"
) -> KernelDef:
    why = wgrad_smallc_mfma_reason(spec, arch)
    if why is not None:
        raise ValueError(f"invalid WgradSmallcMfmaSpec for {arch}: {why}")

    p = spec.problem
    KW, S, PAD, C = p.KW, p.stride, p.PAD, p.cpg
    NCOL = spec.ncols
    NT = spec.col_tiles
    TM = spec.tiles_m
    TH = spec.tile_h
    T = spec.tiles_per_block
    WAVE = spec.wave_size
    THREADS = spec.threads_per_block
    WIN_H = spec.win_h
    RP = spec.row_pitch
    WIN = WIN_H * RP

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    params = emit_direct_params(b, direction="wgrad", io_type=F32)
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
    lgrp = b.div(lane, c16)  # 0..3: the lane's 8 pixels of a step
    px_lane = b.mul(lgrp, b.const_i32(_FRAG))

    n_ht = b.div(b.add(c_Ho, b.const_i32(TH - 1)), b.const_i32(TH))
    n_wt = b.div(b.add(c_Wo, b.const_i32(_TILE_W - 1)), b.const_i32(_TILE_W))
    n_tiles = b.mul(b.mul(params["p_N"], n_ht), n_wt)
    t_lo = b.mul(b.block_id_x(), b.const_i32(T))
    t_hi = b.smin(b.add(t_lo, b.const_i32(T)), n_tiles)
    k_blk = b.mul(b.block_id_y(), b.const_i32(spec.block_k))

    a_rsrc = b.buffer_rsrc(A, params["A_bytes"])
    x_rsrc = b.buffer_rsrc(Bp, params["B_bytes"])
    plan = _f32_mma_plan(arch, p.dtype, 16, _FRAG)
    presplit = plan[0].emulation is not None
    if presplit:
        lds = b.smem_alloc(BF16, [1, 2 * WIN], name_hint="x_win")
    else:
        lds = b.smem_alloc(F32, [1, WIN], name_hint="x_win")

    # ---- per lane: the dY channel of each row tile, and the LDS window
    # offset of each column tile's (r, s, c) at the lane's first pixel.
    k_rows = []
    for mt in range(TM):
        k = b.add(
            k_blk,
            b.add(
                b.mul(b.add(b.mul(wave_id, b.const_i32(TM)), b.const_i32(mt)), c16),
                l16,
            ),
        )
        k_rows.append((b.cmp_lt(k, c_K), k))
    c_kwc = b.const_i32(KW * C)
    c_C = b.const_i32(C)
    win_base = []
    for nt in range(NT):
        j = b.smin(b.add(b.const_i32(nt * 16), l16), b.const_i32(NCOL - 1))
        r = b.div(j, c_kwc)
        sc = b.mod(j, c_kwc)  # s*C + c
        win_base.append(
            b.add(
                b.add(b.mul(r, b.const_i32(RP)), sc),
                b.mul(px_lane, b.const_i32(S * C)),
            )
        )

    def _geom(tile: Value):
        wt = b.mod(tile, n_wt)
        rest = b.div(tile, n_wt)
        ht = b.mod(rest, n_ht)
        n_img = b.div(rest, n_ht)
        oh0 = b.mul(ht, b.const_i32(TH))
        ow0 = b.mul(wt, b.const_i32(_TILE_W))
        return n_img, oh0, ow0

    def _stage_window(n_img: Value, oh0: Value, ow0: Value) -> None:
        """X rows oh0*S - PAD .. + WIN_H, columns ow0*S - PAD .. + WIN_W (all
        C channels), zero outside the image, into the LDS window."""
        h_start = b.sub(b.mul(oh0, b.const_i32(S)), b.const_i32(PAD))
        w_start = b.sub(b.mul(ow0, b.const_i32(S)), b.const_i32(PAD))
        img = b.mul(n_img, params["p_X_stride_n"])
        for it in range(ceil_div(WIN, THREADS)):
            e = b.add(tid, b.const_i32(it * THREADS))
            in_win = b.cmp_lt(e, b.const_i32(WIN))
            row = b.div(e, b.const_i32(RP))
            rem = b.mod(e, b.const_i32(RP))
            h = b.add(h_start, row)
            w = b.add(w_start, b.div(rem, c_C))
            ok = b.land(
                in_win,
                b.land(
                    b.land(b.cmp_ge(h, c0), b.cmp_lt(h, c_H)),
                    b.land(b.cmp_ge(w, c0), b.cmp_lt(w, c_W)),
                ),
            )
            off = b.add(
                b.add(img, b.mul(h, params["p_X_stride_hi"])),
                b.add(b.mul(w, params["p_X_stride_wi"]), b.mod(rem, c_C)),
            )
            voff = b.select(ok, b.mul(off, c4), c_sent)
            v = b.vec_extract(b.buffer_load_vN(x_rsrc, voff, c0, F32, 1), 0)
            with b.scf_if(in_win):
                if presplit:
                    _tf32_presplit_store(b, lds, c0, b.mul(e, b.const_i32(2)), v, 1, 1)
                else:
                    b.smem_store_vN(lds, [c0, e], v, n=1)

    def _a_frag(n_img: Value, oh: Value, ow0: Value, krow) -> Value:
        """dY[n, oh, ow0 + lgrp*8 + e, k] for e = 0..7 (zero past the image or K)."""
        k_ok, k = krow
        ow = b.add(ow0, px_lane)
        row_ok = b.land(k_ok, b.cmp_lt(oh, c_Ho))
        base = b.add(
            b.add(
                b.mul(n_img, params["p_dY_stride_n"]),
                b.mul(oh, params["p_dY_stride_ho"]),
            ),
            b.add(b.mul(ow, params["p_dY_stride_wo"]), k),
        )
        elems = []
        for e in range(_FRAG):
            ok = b.land(row_ok, b.cmp_lt(b.add(ow, b.const_i32(e)), c_Wo))
            at = b.add(base, b.mul(b.const_i32(e), params["p_dY_stride_wo"]))
            voff = b.select(ok, b.mul(at, c4), c_sent)
            elems.append(b.vec_extract(b.buffer_load_vN(a_rsrc, voff, c0, F32, 1), 0))
        return b.vec_pack(elems, F32)

    def _b_frag(nt: int, row_off: int):
        """The X fragment of column tile ``nt``: fp32, or (pre-split) the
        ``(big, small)`` bf16 pair."""
        if presplit:
            bigs, smalls = [], []
            for e in range(_FRAG):
                idx = b.add(win_base[nt], b.const_i32(row_off + e * S * C))
                pair = b.smem_load_vN(
                    lds, c0, b.mul(idx, b.const_i32(2)), dtype=BF16, n=2
                )
                bigs.append(b.vec_extract(pair, 0))
                smalls.append(b.vec_extract(pair, 1))
            return b.vec_pack(bigs, BF16), b.vec_pack(smalls, BF16)
        elems = []
        for e in range(_FRAG):
            idx = b.add(win_base[nt], b.const_i32(row_off + e * S * C))
            elems.append(b.vec_extract(b.smem_load_vN(lds, c0, idx, dtype=F32, n=1), 0))
        return b.vec_pack(elems, F32)

    def _split(v: Value):
        """The ``(big, small)`` bf16 halves of an fp32 fragment."""
        bigs, smalls = [], []
        for e in range(_FRAG):
            hi, lo = _tf32_presplit_elem(b, b.vec_extract(v, e))
            bigs.append(hi)
            smalls.append(lo)
        return b.vec_pack(bigs, BF16), b.vec_pack(smalls, BF16)

    # ---- walk the block's output tiles; accumulators stay in registers.
    accs = [b.zero_vec_f32(4) for _ in range(TM * NT)]
    loop = b.scf_for_iter(
        t_lo,
        t_hi,
        b.const_i32(1),
        [(f"wacc{i}", a) for i, a in enumerate(accs)],
        iv_name="tile",
    )
    with loop as (tile, carried):
        n_img, oh0, ow0 = _geom(tile)
        b.sync_lds_only()  # the previous tile's reads before the restage
        _stage_window(n_img, oh0, ow0)
        b.sync_lds_only()
        new = list(carried)
        for oh_l in range(TH):
            oh = b.add(oh0, b.const_i32(oh_l))
            af = [_a_frag(n_img, oh, ow0, krow) for krow in k_rows]
            if presplit:
                af = [_split(v) for v in af]
            bf = [_b_frag(nt, oh_l * S * RP) for nt in range(NT)]
            for mt in range(TM):
                for nt in range(NT):
                    i = mt * NT + nt
                    if presplit:
                        new[i] = _emit_tf32_presplit_mma(
                            b, plan[0], af[mt], bf[nt], new[i]
                        )
                    else:
                        new[i] = _mma_f32_logical(
                            b, arch, p.dtype, 16, af[mt], bf[nt], new[i]
                        )
        b.scf_yield(*new)
    accs = list(loop.results)

    # ---- one atomic add per dW element: lane holds column l16 and dY
    # channels lgrp*4 .. +3 of each 16x16 accumulator.
    for mt in range(TM):
        k0 = b.add(
            k_blk,
            b.add(
                b.mul(b.add(b.mul(wave_id, b.const_i32(TM)), b.const_i32(mt)), c16),
                b.mul(lgrp, c4),
            ),
        )
        for nt in range(NT):
            j = b.add(b.const_i32(nt * 16), l16)
            j_ok = b.cmp_lt(j, b.const_i32(NCOL))
            acc = accs[mt * NT + nt]
            for i in range(4):
                k = b.add(k0, b.const_i32(i))
                ok = b.land(j_ok, b.cmp_lt(k, c_K))
                with b.scf_if(ok):
                    b.global_atomic_add(
                        D, b.add(b.mul(k, b.const_i32(NCOL)), j), b.vec_extract(acc, i)
                    )
    return b.kernel
