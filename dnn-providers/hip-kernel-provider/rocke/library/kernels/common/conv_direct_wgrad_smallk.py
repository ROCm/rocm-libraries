# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Direct wgrad of dense layers with few output channels, on the wave32 VALU.

Computes, for ``groups == 1``, stride 1::

    dW[k, r, s, c] = sum_{n, hi, wi} dY[n, hi + PAD - r, wi + PAD - s, k] * X[n, hi, wi, c]

A small-``K`` wgrad (the 4-channel latent heads of the SD UNets / VAEs) is a
GEMM whose M is a handful of output channels: an implicit GEMM pads K up to a
16-row WMMA tile and gathers X once per filter tap, so it reads X ``KH * KW``
times through L2 for ``2 * K`` FLOPs per byte. Here X is read exactly once:

* A lane owns ``cpl`` consecutive input channels (one 2/4/8/16-byte load per
  pixel), a wave ``32 * cpl`` channels, and keeps ``K * KH * KW * cpl`` fp32
  accumulators.
* A wave streams whole INPUT rows in chunks of ``unroll`` columns: input
  pixel ``(hi, wi)`` meets dY pixel ``(hi + PAD - r, wi + PAD - s)`` at tap
  ``(r, s)``. dY does not depend on the channel, so the wave stages the
  chunk's ``KH x (unroll + KW - 1)`` dY pixels as fp32 in a wave-private LDS
  slot (one element per lane and load, zero outside dY), and every lane reads
  them back with wave-uniform (broadcast) LDS loads. The X vectors and the dY
  elements of the next chunk are loaded before a chunk computes.
* The rows are split over ``waves`` waves of a block and the blocks of the
  ``blockIdx.y`` partitions; the waves of a block meet in LDS and the block
  stores one partial slot ``ws[part][k][r][s][c]`` (dW's KRSC order), which
  ``conv_direct_dw_wgrad.DwWgradFoldSpec`` with ``taps = 1`` sums over the
  partitions into the fp32 dW.

``C`` (runtime) is any multiple of ``cpl``; ``K`` (1..8) is baked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from rocke.core.ir import F16, F32, I16, I32, IRBuilder, KernelDef, Value, VectorType
from rocke.helpers.spec import ceil_div

from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    _io_type,
    dilation_reason,
    emit_direct_params,
)

_WAVE = 32
# Wave32 RDNA target families the kernel is offered on.
WGRAD_SMALLK_FAMILIES = ("gfx12_rdna", "gfx11_rdna")
# fp32 accumulators per lane the validator admits (K * KH * KW * cpl): fp16
# unpacks X and dY with more registers than bf16 (a shift), and spills above
# 108 on gfx1201.
WGRAD_SMALLK_MAX_ACC = {"bf16": 144, "fp16": 108}
# Masked X loads read past the buffer's end (the hardware returns 0).
_OOB = (1 << 31) - 1


@dataclass(frozen=True)
class WgradSmallKSpec:
    problem: DirectConvProblem
    name: str = "wgrad_smallk"
    cpl: int = 2  # input channels per lane
    waves: int = 4  # waves per block, splitting its rows
    unroll: int = 8  # input columns per inner-loop step
    target_blocks: int = 512

    @property
    def threads(self) -> int:
        return self.waves * _WAVE

    @property
    def wave_c(self) -> int:
        return _WAVE * self.cpl

    @property
    def n_acc(self) -> int:
        p = self.problem
        return p.kpg * p.KH * p.KW * self.cpl

    @property
    def stage_cols(self) -> int:
        """dY columns a chunk of ``unroll`` input columns meets."""
        return self.unroll + self.problem.KW - 1

    @property
    def k_slot(self) -> int:
        """fp32 slots per staged dY pixel (K rounded up to a power of two)."""
        k = self.problem.kpg
        return 1 << (k - 1).bit_length()

    @property
    def stage_floats(self) -> int:
        """Per-wave dY stage: the chunk's pixels plus a junk slot per lane."""
        return self.problem.KH * self.stage_cols * self.k_slot + _WAVE

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        flags = {"bf16": True} if p.dtype == "bf16" else {}
        return kernel_name_join(
            self.name,
            f"f{p.KH}x{p.KW}p{p.PAD}s{p.stride}k{p.kpg}",
            f"cpl{self.cpl}",
            f"w{self.waves}",
            f"u{self.unroll}",
            f"tb{self.target_blocks}",
            flags=flags,
        )

    def n_c_blocks(self) -> int:
        return ceil_div(self.problem.cpg, self.wave_c)

    def n_units(self) -> int:
        """Input rows."""
        p = self.problem
        return p.N * p.H

    def n_partitions(self) -> int:
        return max(
            1,
            min(
                ceil_div(self.n_units(), self.waves),
                ceil_div(self.target_blocks, self.n_c_blocks()),
            ),
        )

    def fold_taps(self) -> int:
        return 1

    def fold_channels(self) -> int:
        """dW elements: the fold sums ws[part][o] over the partitions."""
        p = self.problem
        return p.kpg * p.KH * p.KW * p.cpg

    def workspace_bytes(self) -> int:
        return self.n_partitions() * self.fold_channels() * 4

    def launch_geometry(self):
        return (self.n_c_blocks(), self.n_partitions(), 1), (self.threads, 1, 1)

    def lds_bytes(self) -> int:
        """The per-wave dY stages and the block reduction buffer (none for one
        wave)."""
        p = self.problem
        stage = self.waves * self.stage_floats * 4
        if self.waves == 1:
            return stage
        return stage + self.waves * p.kpg * p.KH * p.KW * self.wave_c * 4


def is_valid_wgrad_smallk_spec(
    spec: WgradSmallKSpec, arch: str = "gfx1201"
) -> Tuple[bool, str]:
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)
    if target.target_family not in WGRAD_SMALLK_FAMILIES:
        return False, f"wave32 RDNA only ({', '.join(WGRAD_SMALLK_FAMILIES)})"
    if target.wave_size != _WAVE:
        return False, "wave32 only"
    p = spec.problem
    why = dilation_reason(p)
    if why is not None:
        return False, why
    if p.groups != 1:
        return False, "dense layers only"
    if p.dtype not in ("fp16", "bf16"):
        return False, "fp16/bf16 only"
    if p.stride != 1:
        return False, "stride 1 only"
    if p.PAD_W != p.PAD or p.PAD >= p.KH or p.PAD >= p.KW:
        return False, "one padding below the filter extent"
    if p.kpg < 1 or p.kpg > 8:
        return False, "small K only (1..8)"
    if spec.cpl not in (2, 4, 8):
        return False, "cpl in {2, 4, 8}"
    if p.cpg % spec.cpl:
        return False, f"C={p.cpg} not a multiple of cpl={spec.cpl}"
    max_acc = WGRAD_SMALLK_MAX_ACC[p.dtype]
    if spec.n_acc > max_acc:
        return False, f"{spec.n_acc} accumulators per lane (> {max_acc})"
    if spec.waves < 1 or spec.waves > 8:
        return False, "waves in 1..8"
    if spec.unroll < 1 or spec.unroll > 16:
        return False, "unroll in 1..16"
    if spec.target_blocks < 1:
        return False, "target_blocks >= 1"
    if spec.lds_bytes() > target.lds_capacity_bytes:
        return False, f"LDS {spec.lds_bytes()} B > {target.lds_capacity_bytes} B"
    # Byte offsets of X (buffer loads) and element offsets of dY are i32.
    x_bytes = p.N * p.H * p.W * p.cpg * 2
    if x_bytes >= _OOB:
        return False, "X must stay below 2 GiB"
    return True, "ok"


def build_wgrad_smallk(spec: WgradSmallKSpec, arch: str = "gfx1201") -> KernelDef:
    ok, why = is_valid_wgrad_smallk_spec(spec, arch)
    if not ok:
        raise ValueError(f"invalid WgradSmallKSpec: {why}")
    p = spec.problem
    KH, KW, PAD, K = p.KH, p.KW, p.PAD, p.kpg
    CPL, WPB, U = spec.cpl, spec.waves, spec.unroll
    CW = spec.wave_c
    KT = K * KH * KW
    io_type = _io_type(p.dtype)
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads
    params = emit_direct_params(b, direction="wgrad", io_type=io_type)

    def ci(v: int) -> Value:
        return b.const_i32(v)

    c0, c1 = ci(0), ci(1)
    p_N, p_H, p_W = params["p_N"], params["p_Hi"], params["p_Wi"]
    p_Ho, p_Wo = params["p_Ho"], params["p_Wo"]
    p_C = params["p_total_c"]
    tid = b.thread_id_x()
    lane = b.mod(tid, ci(_WAVE))
    wave = b.readfirstlane(b.div(tid, ci(_WAVE)))
    cb = b.block_id_x()
    part = b.block_id_y()

    # Partition / wave row ranges (the host's n_partitions, recomputed).
    n_units = b.mul(p_N, p_H)
    n_cb = b.div(b.add(p_C, ci(CW - 1)), ci(CW))
    n_part = b.smin(
        b.div(b.add(n_units, ci(WPB - 1)), ci(WPB)),
        b.div(b.add(ci(spec.target_blocks), b.sub(n_cb, c1)), n_cb),
    )
    n_part = b.select(b.cmp_lt(n_part, c1), c1, n_part)
    u_lo = b.div(b.mul(part, n_units), n_part)
    u_hi = b.div(b.mul(b.add(part, c1), n_units), n_part)
    span = b.sub(u_hi, u_lo)
    w_lo = b.add(u_lo, b.div(b.mul(wave, span), ci(WPB)))
    w_hi = b.add(u_lo, b.div(b.mul(b.add(wave, c1), span), ci(WPB)))

    c_lane = b.add(b.mul(cb, ci(CW)), b.mul(lane, ci(CPL)))
    c_ok = b.cmp_lt(c_lane, p_C)
    x_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    dy_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    sx_n, sx_h, sx_w = (
        params["p_X_stride_n"],
        params["p_X_stride_hi"],
        params["p_X_stride_wi"],
    )
    sd_n, sd_h, sd_w = (
        params["p_dY_stride_n"],
        params["p_dY_stride_ho"],
        params["p_dY_stride_wo"],
    )
    zero = b.const_f32(0.0)
    n_steps = b.div(b.add(p_W, ci(U - 1)), ci(U))
    x_dwords = CPL // 2
    QC, KP = spec.stage_cols, spec.k_slot
    E = KH * QC * K  # dY elements staged per chunk
    n_ld = ceil_div(E, _WAVE)
    # Wave-private dY stage: [KH][QC] pixels of KP fp32 slots, then a junk
    # slot per lane for the staging lanes past E.
    stage = b.smem_alloc(F32, [WPB, spec.stage_floats], name_hint="dys")

    def halves(d: Value) -> list:
        """The two 16-bit elements of dword ``d`` as fp32 (low first)."""
        if p.dtype == "bf16":
            lo = b.bitcast(b.shl(d, ci(16)), F32)
            hi = b.bitcast(b.land(d, ci(-65536)), F32)
            return [lo, hi]
        lo = b.bitcast(b.trunc(d, I16), F16)
        hi = b.bitcast(b.trunc(b.lshr(d, ci(16)), I16), F16)
        return [b.cast_to_f32(lo), b.cast_to_f32(hi)]

    def load_x(x_row: Value, wi: Value) -> list:
        """This lane's CPL channels of X pixel (row, wi): CPL / 2 raw dwords."""
        ok = b.land(c_ok, b.cmp_lt(wi, p_W))
        off = b.add(x_row, b.mul(wi, sx_w))
        voff = b.select(ok, b.mul(off, ci(2)), ci(_OOB))
        if p.dtype == "bf16":
            v = b.buffer_load_vN_bf16(x_rsrc, voff, c0, x_dwords)
        else:
            v = b.buffer_load_vN_f16(x_rsrc, voff, c0, x_dwords)
        v = b.vec_bitcast(v, VectorType(I32, x_dwords))
        return [b.vec_extract(v, i) for i in range(x_dwords)]

    # Staging element e = lane + 32 * i of a chunk: (r, q, k), constant per
    # lane and i except for the chunk's first column.
    st_r, st_q, st_k, st_ok, st_dst = [], [], [], [], []
    for i in range(n_ld):
        e = b.add(lane, ci(i * _WAVE))
        st_r.append(b.div(e, ci(QC * K)))
        rem = b.mod(e, ci(QC * K))
        st_q.append(b.div(rem, ci(K)))
        st_k.append(b.mod(rem, ci(K)))
        st_ok.append(b.cmp_lt(e, ci(E)))
        dst = b.add(b.mul(b.add(b.mul(st_r[i], ci(QC)), st_q[i]), ci(KP)), st_k[i])
        st_dst.append(b.select(st_ok[i], dst, b.add(ci(KH * QC * KP), lane)))

    def load_dy(n_img: Value, hi: Value, st: Value) -> list:
        """This lane's raw dY elements of chunk ``st`` (0 outside dY)."""
        wo0 = b.add(b.mul(st, ci(U)), ci(PAD - KW + 1))
        out = []
        for i in range(n_ld):
            ho = b.sub(b.add(hi, ci(PAD)), st_r[i])
            wo = b.add(wo0, st_q[i])
            ok = b.land(
                b.land(st_ok[i], b.land(b.cmp_ge(ho, c0), b.cmp_lt(ho, p_Ho))),
                b.land(b.cmp_ge(wo, c0), b.cmp_lt(wo, p_Wo)),
            )
            off = b.add(
                b.add(b.mul(n_img, sd_n), b.mul(ho, sd_h)),
                b.add(b.mul(wo, sd_w), st_k[i]),
            )
            voff = b.select(ok, b.mul(off, ci(2)), ci(_OOB))
            out.append(b.buffer_load(dy_rsrc, voff, c0, io_type))
        return out

    # Accumulator index: ((k * KH + r) * KW + s) * CPL + j.
    def ai(k, r, s, j):
        return ((k * KH + r) * KW + s) * CPL + j

    n_x = U * x_dwords
    outer = b.scf_for_iter(
        w_lo,
        w_hi,
        c1,
        [(f"acc{i}", zero) for i in range(spec.n_acc)],
        iv_name="row",
        elide_trailing_barrier=False,
    )
    with outer as (u, carried):
        n_img = b.div(u, p_H)
        hi = b.mod(u, p_H)
        x_row = b.add(b.add(b.mul(n_img, sx_n), b.mul(hi, sx_h)), c_lane)

        def load_chunk(st: Value) -> list:
            wi0 = b.mul(st, ci(U))
            xs = []
            for t in range(U):
                xs.extend(load_x(x_row, b.add(wi0, ci(t))))
            return xs + load_dy(n_img, hi, st)

        # Chunk 0 is loaded ahead of the loop; every step loads the next
        # chunk before it computes its own (one chunk in flight).
        pre = load_chunk(c0)
        inner = b.scf_for_iter(
            c0,
            n_steps,
            c1,
            [(f"a{i}", v) for i, v in enumerate(carried)]
            + [(f"p{i}", v) for i, v in enumerate(pre)],
            iv_name="step",
            elide_trailing_barrier=False,
        )
        with inner as (st, vals):
            vals = list(vals)
            acc = vals[: spec.n_acc]
            cur = vals[spec.n_acc :]
            nxt = load_chunk(b.add(st, c1))
            # Publish this chunk's dY block (fp32) in the wave's stage. The
            # wave's LDS accesses complete in order, so the previous chunk's
            # reads are done before these stores land.
            for i in range(n_ld):
                v = b.cast_to_f32(cur[n_x + i])
                b.smem_store_vN_f32(stage, [wave, st_dst[i]], v, 1)
            pix = {}

            def dy_pixel(r: int, q: int) -> list:
                """The K fp32 values of staged pixel (r, q): uniform LDS reads."""
                if (r, q) not in pix:
                    base = (r * QC + q) * KP
                    n = min(KP, 4)
                    got = []
                    for k0 in range(0, KP, n):
                        v = b.smem_load_vN_f32(stage, wave, ci(base + k0), n=n)
                        got.extend(b.vec_extract(v, m) for m in range(n))
                    pix[(r, q)] = got[:K]
                return pix[(r, q)]

            for t in range(U):
                xs = []
                for d in cur[t * x_dwords : (t + 1) * x_dwords]:
                    xs.extend(halves(d))
                for s in range(KW):
                    q = t + KW - 1 - s  # wo = wi + PAD - s
                    for r in range(KH):
                        dys = dy_pixel(r, q)
                        for k in range(K):
                            for j in range(CPL):
                                i = ai(k, r, s, j)
                                acc[i] = b.fma(dys[k], xs[j], acc[i])
            b.scf_yield(*acc, *nxt)
        b.scf_yield(*inner.results[: spec.n_acc])
    accs = list(outer.results)

    # ws[part][kt][c], kt = (k * KH + r) * KW + s.
    ws = params["D"]
    part_base = b.mul(part, b.mul(ci(KT), p_C))
    if WPB == 1:
        for kt in range(KT):
            off0 = b.add(b.add(part_base, b.mul(ci(kt), p_C)), c_lane)
            with b.scf_if(c_ok):
                for j in range(CPL):
                    b.global_store(ws, b.add(off0, ci(j)), accs[kt * CPL + j], align=4)
        return b.kernel

    # Waves meet in LDS: red[wave][kt][lane * CPL + j]; thread t then sums
    # elements t, t + threads, ... over the waves. The buffer may share LDS
    # with the dY stages (disjoint live ranges), so every wave leaves its row
    # loop before any wave stores into it.
    red = b.smem_alloc(F32, [WPB * KT, CW], name_hint="red")
    b.sync()
    lane_c = b.mul(lane, ci(CPL))
    for kt in range(KT):
        row = b.add(b.mul(wave, ci(KT)), ci(kt))
        for j in range(CPL):
            b.smem_store_vN_f32(red, [row, b.add(lane_c, ci(j))], accs[kt * CPL + j], 1)
    b.sync()
    T = spec.threads
    for it in range(ceil_div(KT * CW, T)):
        e = b.add(tid, ci(it * T))
        kt = b.div(e, ci(CW))
        cl = b.mod(e, ci(CW))
        c = b.add(b.mul(cb, ci(CW)), cl)
        with b.scf_if(b.land(b.cmp_lt(e, ci(KT * CW)), b.cmp_lt(c, p_C))):
            tot = None
            for w in range(WPB):
                v = b.vec_extract(
                    b.smem_load_vN_f32(red, b.add(kt, ci(w * KT)), cl, n=1), 0
                )
                tot = v if tot is None else b.fadd(tot, v)
            off = b.add(b.add(part_base, b.mul(kt, p_C)), c)
            b.global_store(ws, off, tot, align=4)
    return b.kernel
