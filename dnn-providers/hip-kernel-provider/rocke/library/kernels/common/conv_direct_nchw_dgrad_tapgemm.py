# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Native-NCHW stride-2 dgrad for a few input channels
(``DirectNchwDgradSpec.tap_gemm``: C, baked, <= 4).

The stem layers' dgrad (C = 3 image channels, stride 2): the stride-phase
kernel puts C on an MFMA dimension and wastes most of every atom. Here a
block owns a ``tile_i x tile_j`` block of the phase grid (a ``2*tile_i x
2*tile_j`` block of ``dX``, every channel); for each ``dY`` pixel ``q`` of
the window that block reads it computes

    Z[q, (r, s, c)] = sum_k dY[k, q] * W[k, c, r, s]

-- a GEMM whose N is the ``KH*KW*C`` (tap, channel) pairs and whose reduction
is K -- then, per stride phase, ``dX[c, 2i+ph, 2j+pw] = sum Z[(i+dr, j+ds),
(r, s, c)]`` over the taps of that phase (``phase_taps``), from an fp32 copy
of Z in LDS.

* dY: per ``ck`` chunk the window is DMA'd as native ``[row][k][run * 8]``
  runs, columns ``j0 - 8 .. j0 + tile_j + 8`` (whole aligned runs, the buffer
  bounds zero the padding), double-buffered by chunk. A GEMM pixel tile is
  16 consecutive native columns of one window row, read as two aligned
  ``ds_read_b64_tr_b16`` per 8-channel fragment.
* W: the dgrad's CYXK repack (``k`` contiguous), DMA'd per chunk into the
  fragment-slot layout.
* Z is kept transposed (``[column][pixel]`` fp32, pitch / 4 odd): each
  lane's 4 accumulator rows are one ``ds_write_b128``, the overlap-add reads
  consecutive pixels per lane. It overlays the dY / W buffers after the
  channel loop. Each thread owns one phase-grid point: its 2x2 block of
  ``dX`` per channel, stored as one dword per row and channel (NCHW).
* ``tg_ng`` (column groups, the 7x7 stems' 147 columns): the ``tg_kchunks``
  dY chunks (``K == ck * tg_kchunks``) are staged one after the other, their
  A fragments kept in registers; then per group of ``tg_ng`` N tiles the
  GEMM, its Z and the overlap-add into per-thread fp32 sums (a small Z).
* ``w_tail`` (``Wo % 8 != 0``, e.g. the 299-wide "valid" stems): each 8-run
  is read as a dword-aligned ``dwordx4`` + ``dword`` and shifted / masked in
  registers before an LDS store; an odd ``W`` takes 16-bit masked stores.

Stride 2, ``tile_j % 16 == 0``, ``K % ck == 0``, ``Wo % 8 == 0`` and ``W``
even (else ``w_tail``). :func:`tapgemm_reason` also holds the kernel to the
envelope the parity configs and GPU cases cover: odd filters of at least 3x3
(every stride phase has taps), ``ck`` 32 (one k-atom per chunk), 4 or 8
waves, and ``tile_i * tile_j`` at most one phase-grid point per thread (one
overlap-add pass).
"""

from __future__ import annotations

from rocke.core.ir import F32, I64, IRBuilder, KernelDef, Value, VectorType
from rocke.helpers.spec import ceil_div

from kernels.common.conv_direct_grouped import (
    _buf_load_vN,
    _buf_store_vN,
    _io_type,
    _trunc_f32,
    emit_direct_params,
)

WAVE = 64
TAPGEMM_MAX_C = 4
LEAD = 16  # slack elements before / after a dY buffer
_OOB = 0x7F000000


def _geo(spec) -> dict:
    p = spec.problem
    nw = spec.waves_n
    dlo_h, dhi_h = spec.d_h
    dh = spec.tile_i + dhi_h - dlo_h
    roww = spec.tile_j + 16  # native column 0 = dY column j0 - 8
    nr = roww // 8
    katoms = spec.ck // 32
    ncol = p.KH * p.KW * spec.tap_gemm
    nt = ceil_div(ncol, 16)
    mtot = dh * (roww // 16)
    mt = ceil_div(mtot, nw)
    threads = nw * WAVE
    qpw = ceil_div(ceil_div(dh * spec.ck * nr, WAVE), nw)
    xb = 2 * LEAD + qpw * nw * WAVE * 8
    w_slots = nt * katoms * WAVE
    wb = ceil_div(w_slots, threads) * threads * 8
    ng = spec.tg_ng
    if ng:
        # Column groups: one dY chunk (K == ck) DMA'd once, the A fragments
        # held in registers, then per group of ng N tiles the GEMM, its Z
        # (over the dY buffer) and the overlap-add. W stays at the front.
        ngrp = ceil_div(nt, ng)
        zp = mtot * 16 + 4  # Z^T: [column][pixel], pitch/4 odd
        zf = ng * 16 * zp
        slot = ceil_div(max(xb, 2 * zf), 8) * 8
        wbt = wb * spec.tg_kchunks  # every K chunk's W fragments stay resident
        lds_elems = wbt + slot
        xbase, wbase = wbt, 0
    else:
        ngrp = 1
        # Z^T: [column][pixel] fp32, pitch / 4 odd: each lane's 4 pixels are
        # one ds_write_b128, 16 lanes on 16 distinct bank quads; the
        # overlap-add reads consecutive pixels per lane.
        zp = mtot * 16 + 4
        zf = nt * 16 * zp  # fp32 Z elements
        lds_elems = max(2 * (xb + wb), 2 * zf)
        xbase, wbase = 0, 2 * xb
        slot = 0
    return dict(
        slot=slot,
        ng=ng,
        ngrp=ngrp,
        xbase=xbase,
        wbase=wbase,
        nw=nw,
        dh=dh,
        roww=roww,
        nr=nr,
        katoms=katoms,
        ncol=ncol,
        nt=nt,
        mtot=mtot,
        mt=mt,
        threads=threads,
        qpw=qpw,
        xb=xb,
        w_slots=w_slots,
        wb=wb,
        zp=zp,
        zf=zf,
        lds_elems=lds_elems,
    )


def tapgemm_lds_bytes(spec) -> int:
    return 2 * _geo(spec)["lds_elems"]


def tapgemm_reason(spec) -> "str | None":
    p = spec.problem
    if p.stride != 2 or p.is_dilated:
        return "tap_gemm: stride 2, no dilation"
    # Every stride phase has taps (an even or 1x1 filter leaves one without):
    # the 3x3 / 5x5 / 7x7 stems the parity configs and GPU cases cover.
    if p.KH < 3 or p.KW < 3 or not p.KH % 2 or not p.KW % 2:
        return "tap_gemm: KH, KW odd and >= 3"
    if not 1 <= spec.tap_gemm <= TAPGEMM_MAX_C:
        return f"tap_gemm: C 1..{TAPGEMM_MAX_C}"
    if p.groups != 1 or spec.grouped:
        return "tap_gemm: groups 1"
    if p.cpg != spec.tap_gemm:
        return f"tap_gemm: binary bakes C {spec.tap_gemm} (problem C {p.cpg})"
    if spec.atom != "16x16x32" or spec.waves_m != 1:
        return "tap_gemm: atom 16x16x32, waves_m 1"
    if spec.waves_n not in (4, 8):
        return "tap_gemm: waves_n 4/8"
    if spec.tile_j < 16 or spec.tile_j % 16:
        return "tap_gemm: tile_j a positive multiple of 16"
    if spec.tile_i < 1:
        return "tap_gemm: tile_i >= 1"
    # One overlap-add pass: each thread owns at most one phase-grid point.
    if spec.tile_i * spec.tile_j > WAVE * spec.waves_n:
        return "tap_gemm: tile_i * tile_j <= 64 * waves_n"
    # One k-atom per chunk.
    if spec.ck != 32 or p.kpg % spec.ck:
        return "tap_gemm: ck 32, K % ck"
    if spec.c_tail or spec.c_mask or spec.row_bands:
        return "tap_gemm: no c_tail / c_mask / row_bands"
    if spec.lds_pad != 8 or spec.stage_group != 8 or spec.tile_c != 64:
        return "tap_gemm: keep lds_pad 8, stage_group 8, tile_c 64"
    if spec.w_tail:
        if not p.Wo % 8:
            return "tap_gemm: w_tail binaries serve Wo % 8 != 0 only"
    elif p.Wo % 8 or p.W % 2:
        return "tap_gemm: Wo % 8, W % 2 (else w_tail)"
    dlo_w, dhi_w = spec.d_w
    if -dlo_w > 8 or dhi_w > 8:
        return "tap_gemm: halo wider than 8 columns"
    g = _geo(spec)
    if spec.tg_ng:
        if spec.tg_ng < 1 or spec.tg_ng > g["nt"]:
            return "tap_gemm: tg_ng 1 .. N tiles"
        if spec.tg_kchunks < 1 or p.kpg != spec.ck * spec.tg_kchunks:
            return "tap_gemm: column groups take K == ck * tg_kchunks"
        regs = 4 * g["mt"] * (spec.tg_ng + g["katoms"] * spec.tg_kchunks)
        if regs > 224:
            return f"tap_gemm: {regs} accumulator / fragment registers"
    elif spec.tg_kchunks != 1:
        return "tap_gemm: tg_kchunks takes tg_ng"
    elif 4 * g["mt"] * g["nt"] > 256:
        return f"tap_gemm: {4 * g['mt'] * g['nt']} accumulator registers"
    return None


def _store_pair(b, dtype, rsrc, wt, ok, elem, w2, p_W, vals, oob) -> None:
    """dX[elem], dX[elem + 1] (columns w2, w2 + 1 of one row): one dword, or
    (w_tail: odd W, unaligned rows) two masked 16-bit stores."""
    eb = b.const_i32(2)
    c0 = b.const_i32(0)
    val = _trunc_f32(b, dtype, b.vec_pack(vals, F32))
    if not wt:
        _buf_store_vN(b, dtype, rsrc, b.select(ok, b.mul(elem, eb), oob), c0, val, 1)
        return
    for e in range(2):
        oke = b.land(ok, b.cmp_lt(b.add(w2, b.const_i32(e)), p_W))
        off = b.select(oke, b.mul(b.add(elem, b.const_i32(e)), eb), oob)
        v = b.vec_extract(val, e)
        if dtype == "bf16":
            b.buffer_store_bf16(rsrc, off, c0, v)
        else:
            b.buffer_store_f16(rsrc, off, c0, v)


def build_nchw_dgrad_tapgemm(spec, arch: str = "gfx950") -> KernelDef:
    """Build the tap-GEMM dgrad of ``spec`` (validated by the caller)."""
    p = spec.problem
    dtype = p.dtype
    io = _io_type(dtype)
    EB = 2
    KH, KW = p.KH, p.KW
    CB = spec.tap_gemm
    TI, TJ, CK = spec.tile_i, spec.tile_j, spec.ck
    TAPS_H, TAPS_W = spec.taps_h, spec.taps_w
    DLO_H = spec.d_h[0]
    g = _geo(spec)
    NW, DH, ROWW, NR = g["nw"], g["dh"], g["roww"], g["nr"]
    KATOMS, NT, MT, MTOT = g["katoms"], g["nt"], g["mt"], g["mtot"]
    THREADS, QPW, XB, WB = g["threads"], g["qpw"], g["xb"], g["wb"]
    W_SLOTS, ZP = g["w_slots"], g["zp"]
    WT = spec.w_tail
    NG, NGRP, XBASE, WBASE = g["ng"], g["ngrp"], g["xbase"], g["wbase"]

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    params = emit_direct_params(b, io_type=io)
    dY, Wt, dX = params["A"], params["B"], params["D"]
    p_H, p_W = params["p_Hi"], params["p_Wi"]
    p_Ho, p_Wo = params["p_Ho"], params["p_Wo"]
    K = params["p_total_k"]

    def ci(v: int) -> Value:
        return b.const_i32(v)

    c0, c1 = ci(0), ci(1)
    c_eb = ci(EB)
    oob = ci(_OOB)
    dy_rsrc = b.buffer_rsrc(dY, params["A_bytes"])
    w_rsrc = b.buffer_rsrc(Wt, params["B_bytes"])
    dx_rsrc = b.buffer_rsrc(dX, params["D_bytes"])
    dy_k_stride = b.mul(p_Ho, p_Wo)
    dx_c_stride = b.mul(p_H, p_W)

    lds = b.smem_alloc(io, [1, g["lds_elems"]], name_hint="lds_tg")
    lds_addr = b.smem_addr_of(lds)

    def lds_at(byte_off: Value) -> Value:
        return b.smem_ptr_add(lds_addr, b.zext(byte_off, I64))

    tid = b.thread_id_x()
    lane = b.mod(tid, ci(WAVE))
    wave_id = b.div(tid, ci(WAVE))
    wave_u = b.readfirstlane(wave_id)
    l16 = b.mod(lane, ci(16))
    gi = b.div(lane, ci(16))

    # ---- grid: one phase-grid tile per block (j fastest), every channel.
    hp = b.div(b.add(p_H, c1), ci(2))
    wp = b.div(b.add(p_W, c1), ci(2))
    n_jt = b.div(b.add(wp, ci(TJ - 1)), ci(TJ))
    n_it = b.div(b.add(hp, ci(TI - 1)), ci(TI))
    wgid = b.block_id_x()

    def tile_coords(t: Value):
        j_tile = b.mod(t, n_jt)
        rest = b.div(t, n_jt)
        i_tile = b.mod(rest, n_it)
        n_img = b.div(rest, n_it)
        return b.mul(i_tile, ci(TI)), b.mul(j_tile, ci(TJ)), n_img

    # ---- dY DMA units: u = (row, k, run), run fastest, at LEAD + 8u.
    n_units = DH * CK * NR

    def make_x_dma(i0: Value, j0: Value, n_img: Value) -> list:
        row0 = b.add(i0, ci(DLO_H))
        dy_img = b.mul(n_img, b.mul(K, dy_k_stride))
        x_dma = []
        for i in range(QPW):
            q = b.add(wave_u, ci(i * NW)) if i else wave_u
            u = b.add(b.mul(q, ci(WAVE)), lane)
            run = b.mod(u, ci(NR))
            r2 = b.div(u, ci(NR))
            kch = b.mod(r2, ci(CK))
            row = b.div(r2, ci(CK))
            h = b.add(row0, row)
            w0 = b.add(j0, b.mul(b.sub(run, c1), ci(8)))
            valid = b.land(
                b.land(b.cmp_ge(h, c0), b.cmp_lt(h, p_Ho)),
                b.land(b.cmp_ge(w0, c0), b.cmp_lt(w0, p_Wo)),
            )
            if QPW * NW * WAVE > n_units:
                valid = b.land(valid, b.cmp_lt(u, ci(n_units)))
            src = b.add(
                b.add(dy_img, b.mul(kch, dy_k_stride)), b.add(b.mul(h, p_Wo), w0)
            )
            off = b.select(valid, b.mul(src, c_eb), oob)
            lo = b.mul(b.add(ci(XBASE + LEAD), b.mul(q, ci(WAVE * 8))), c_eb)
            if WT:
                # Unaligned rows: the dword-aligned 10 elements around the run.
                par = b.mod(src, ci(2))
                off = b.select(valid, b.mul(b.sub(src, par), c_eb), oob)
                x_dma.append((off, lo, b.cmp_eq(par, c1), w0, u))
            else:
                x_dma.append((off, lo))
        return x_dma

    # ---- W DMA slots: slot (nt, katom, lane) holds B fragment column
    # n = nt*16 + lane%16 = (r*KW + s)*C + c, channels katom*32 + (lane/16)*8 ..
    # from the CYXK repack: ((c*KH + r)*KW + s)*K + k.
    RS = KH * KW
    w_dma = []
    for j in range(ceil_div(W_SLOTS, THREADS)):
        gs = b.add(tid, ci(j * THREADS))
        g_lane = b.mod(gs, ci(WAVE))
        r2 = b.div(gs, ci(WAVE))
        katom = b.mod(r2, ci(KATOMS))
        nt = b.div(r2, ci(KATOMS))
        n = b.add(b.mul(nt, ci(16)), b.mod(g_lane, ci(16)))
        rs = b.div(n, ci(CB))
        cc = b.mod(n, ci(CB))
        k_in = b.add(b.mul(katom, ci(32)), b.mul(b.div(g_lane, ci(16)), ci(8)))
        valid = b.cmp_lt(n, ci(g["ncol"]))
        if W_SLOTS % THREADS:
            valid = b.land(valid, b.cmp_lt(gs, ci(W_SLOTS)))
        elems = b.add(b.mul(b.add(b.mul(cc, ci(RS)), rs), K), k_in)
        slot0 = b.add(ci(j * THREADS), b.mul(wave_u, ci(WAVE)))
        lo = b.mul(b.add(ci(WBASE), b.mul(slot0, ci(8))), c_eb)
        w_dma.append((b.select(valid, b.mul(elems, c_eb), oob), lo))

    x_chunk_bytes = b.mul(b.mul(ci(CK), dy_k_stride), c_eb)

    def issue_x(x_dma: list, c_idx: Value, xo_: Value):
        """dY chunk ``c_idx`` of a tile into the X buffer at element offset ``xo_``."""
        cx = b.mul(c_idx, x_chunk_bytes)
        xb = b.mul(xo_, c_eb)
        if WT:
            zh = b.vec_extract(b.zero_vec(io, 2), 0)
            for off, lo, odd, w0, u in x_dma:
                a = b.add(off, cx)
                v8 = _buf_load_vN(b, dtype, dy_rsrc, a, c0, 4)
                v2 = _buf_load_vN(b, dtype, dy_rsrc, b.add(a, ci(16)), c0, 1)
                xs = [b.vec_extract(v8, e) for e in range(8)]
                xs += [b.vec_extract(v2, e) for e in range(2)]
                els = []
                for e in range(8):
                    v = b.select(odd, xs[e + 1], xs[e])
                    els.append(b.select(b.cmp_lt(b.add(w0, ci(e)), p_Wo), v, zh))
                idx = b.add(ci(XBASE + LEAD), b.add(b.mul(u, ci(8)), xo_))
                b.smem_store_vN(lds, [c0, idx], b.vec_pack(els, io), n=8)
        else:
            for off, lo in x_dma:
                b.async_buffer_load_lds(
                    dy_rsrc, lds_at(b.add(xb, lo)), b.add(off, cx), c0, 4
                )

    def issue_w(c_idx: Value, buf: Value):
        cw = b.mul(c_idx, ci(CK * EB))
        wb = b.mul(buf, ci(WB * EB))
        for off, lo in w_dma:
            b.async_buffer_load_lds(
                w_rsrc, lds_at(b.add(wb, lo)), b.add(off, cw), c0, 4
            )

    # ---- per-lane operand offsets. GEMM pixel tile t = wave*MT + mt covers
    # window row t // NCB, native columns (t % NCB)*16 .. +15 (tiles past MTOT
    # recompute the last one; their Z rows are never read).
    NCB = ROWW // 16
    x_lane = b.add(
        b.mul(b.add(b.mul(gi, ci(8)), b.div(l16, ci(4))), ci(ROWW)),
        b.add(b.mul(b.mod(l16, ci(4)), ci(4)), ci(XBASE + LEAD)),
    )
    x_tile, t_tile = [], []
    for mt in range(MT):
        t = b.smin(b.add(b.mul(wave_id, ci(MT)), ci(mt)), ci(MTOT - 1))
        t_tile.append(t)
        trow = b.div(t, ci(NCB))
        tcb = b.mod(t, ci(NCB))
        x_tile.append(
            b.add(x_lane, b.add(b.mul(trow, ci(CK * ROWW)), b.mul(tcb, ci(16))))
        )
    w_lane = b.add(ci(WBASE), b.mul(lane, ci(8)))

    def _mfma(a: Value, bv: Value, acc: Value) -> Value:
        fn = getattr(b, f"mfma_f32_16x16x32_{'bf16' if dtype == 'bf16' else 'f16'}")
        return fn(a, bv, acc)

    if NG:
        return _grouped_tail(b, spec, g, locals())

    i0, j0, n_img = tile_coords(wgid)
    x_dma = make_x_dma(i0, j0, n_img)

    def issue_dma(c_idx: Value, buf: Value):
        issue_x(x_dma, c_idx, b.mul(buf, ci(XB)))
        issue_w(c_idx, buf)

    n_acc = MT * NT
    n_chunks = b.div(K, ci(CK))
    issue_dma(c0, c0)
    zero = b.zero_vec_f32(4)
    loop = b.scf_for_iter(
        c0,
        n_chunks,
        c1,
        [(f"acc{i}", zero) for i in range(n_acc)],
        iv_name="k_iter",
        elide_trailing_barrier=False,
    )
    with loop as (c_iv, carried):
        accs = list(carried)
        buf = b.mod(c_iv, ci(2))
        b.s_waitcnt(vmcnt=0)
        b.sync(fence="workgroup")
        b.sched_barrier(0)
        c_nx = b.add(c_iv, c1)
        with b.scf_if(b.cmp_lt(c_nx, n_chunks)):
            issue_dma(c_nx, b.sub(c1, buf))
        b.sched_barrier(0)
        xo = b.mul(buf, ci(XB))
        wo = b.add(w_lane, b.mul(buf, ci(WB)))
        for katom in range(KATOMS):
            wf = [
                b.smem_load_vN(
                    lds,
                    c0,
                    b.add(wo, ci((nt * KATOMS + katom) * WAVE * 8)),
                    dtype=io,
                    n=8,
                )
                for nt in range(NT)
            ]
            for mt in range(MT):
                base = b.add(x_tile[mt], b.add(xo, ci(katom * 32 * ROWW)))
                r0 = b.ds_read_tr16_b64(lds, c0, base, dtype=io)
                r1 = b.ds_read_tr16_b64(lds, c0, b.add(base, ci(4 * ROWW)), dtype=io)
                xf = b.vec_concat(r0, r1)
                for nt in range(NT):
                    ix = mt * NT + nt
                    accs[ix] = _mfma(xf, wf[nt], accs[ix])
        b.scf_yield(*accs)
    accs = list(loop.results[:n_acc])

    # ---- Z to LDS (over the dY / W buffers): lane holds column l16, pixel
    # rows gi*4 .. +3 of tile t (a clamped duplicate stores the same values);
    # fp32 z at elements 2z, 2z+1.
    b.sync_lds_only()
    v8 = VectorType(io, 8)
    for mt in range(MT):
        q0 = b.add(b.mul(t_tile[mt], ci(16)), b.mul(gi, ci(4)))
        for nt in range(NT):
            col = b.add(ci(nt * 16), l16)
            zi = b.add(b.mul(col, ci(ZP)), q0)
            val = b.bitcast(accs[mt * NT + nt], v8)
            b.smem_store_vN(lds, [c0, b.mul(zi, ci(2))], val, n=8)
    b.sync_lds_only()

    # ---- overlap-add: one phase-grid point (its 2x2 dX block, all C) per
    # thread and pass. Window pixel (row, native col) is Z row row*ROWW + col.
    PTS = TI * TJ
    dx_img = b.mul(n_img, b.mul(ci(CB), dx_c_stride))
    fc = VectorType(F32, CB)
    for it in range(ceil_div(PTS, THREADS)):
        pt = b.add(tid, ci(it * THREADS))
        ptc = b.smin(pt, ci(PTS - 1)) if (it + 1) * THREADS > PTS else pt
        ii = b.div(ptc, ci(TJ))
        jj = b.mod(ptc, ci(TJ))
        h2 = b.mul(b.add(i0, ii), ci(2))
        w2 = b.mul(b.add(j0, jj), ci(2))
        ok = b.land(b.cmp_lt(pt, ci(PTS)), b.cmp_lt(w2, p_W))
        zbase = b.add(b.mul(ii, ci(ROWW)), jj)
        zcache = {}

        def zload(dr: int, ds: int, rs: int):
            key = (dr, ds, rs)
            if key not in zcache:
                zq = b.add(zbase, ci((dr - DLO_H) * ROWW + ds + 8))
                vs = [
                    b.bitcast(
                        b.smem_load_vN(
                            lds,
                            c0,
                            b.mul(b.add(zq, ci((rs * CB + c) * ZP)), ci(2)),
                            dtype=io,
                            n=2,
                        ),
                        F32,
                    )
                    for c in range(CB)
                ]
                zcache[key] = vs
            return zcache[key]

        for ph in range(2):
            sums = [[None] * CB for _ in range(2)]
            for pw in range(2):
                for r, dr in TAPS_H[ph]:
                    for s, ds in TAPS_W[pw]:
                        vs = zload(dr, ds, r * KW + s)
                        for c in range(CB):
                            a = sums[pw][c]
                            sums[pw][c] = vs[c] if a is None else b.fadd(a, vs[c])
            h = b.add(h2, ci(ph))
            okh = b.land(ok, b.cmp_lt(h, p_H))
            pix = b.add(dx_img, b.add(b.mul(h, p_W), w2))
            for c in range(CB):
                vals = []
                for pw in range(2):
                    v = sums[pw][c]
                    vals.append(b.const_f32(0.0) if v is None else v)
                _store_pair(
                    b,
                    dtype,
                    dx_rsrc,
                    WT,
                    okh,
                    b.add(pix, b.mul(ci(c), dx_c_stride)),
                    w2,
                    p_W,
                    vals,
                    oob,
                )
    return b.kernel


def _grouped_tail(b, spec, g, env) -> KernelDef:
    """The column-group form (``tg_ng``): the dY window's ``tg_kchunks``
    chunks staged one after the other into one slot, their A fragments kept
    in registers, then per group of ``tg_ng`` N tiles GEMM -> Z (over the
    slot) -> overlap-add into per-thread fp32 sums; one NCHW store."""
    ci, c0, c1, oob = env["ci"], env["c0"], env["c1"], env["oob"]
    lds, io, dtype, _mfma = env["lds"], env["io"], env["dtype"], env["_mfma"]
    tid, l16, gi = env["tid"], env["l16"], env["gi"]
    x_tile, t_tile, w_lane = env["x_tile"], env["t_tile"], env["w_lane"]
    tile_coords, make_x_dma = env["tile_coords"], env["make_x_dma"]
    issue_x, issue_w, wgid = env["issue_x"], env["issue_w"], env["wgid"]
    p_H, p_W = env["p_H"], env["p_W"]
    dx_c_stride, dx_rsrc = env["dx_c_stride"], env["dx_rsrc"]
    KW, CB, TI, TJ = env["KW"], env["CB"], env["TI"], env["TJ"]
    TAPS_H, TAPS_W, DLO_H = env["TAPS_H"], env["TAPS_W"], env["DLO_H"]
    MT, NT, KATOMS, ROWW = g["mt"], g["nt"], g["katoms"], g["roww"]
    THREADS, NG, NGRP, ZP = g["threads"], g["ng"], g["ngrp"], g["zp"]
    XBASE = g["xbase"]
    WT = env["WT"]
    KC = spec.tg_kchunks
    WB = g["wb"]
    PTS = TI * TJ
    NPASS = ceil_div(PTS, THREADS)
    v2 = VectorType(io, 2)
    GW = NG * 16
    pts = []
    for it in range(NPASS):
        pt = b.add(tid, ci(it * THREADS))
        ptc = b.smin(pt, ci(PTS - 1)) if (it + 1) * THREADS > PTS else pt
        ii = b.div(ptc, ci(TJ))
        jj = b.mod(ptc, ci(TJ))
        pts.append((pt, ii, jj, b.add(b.mul(ii, ci(ROWW)), jj)))

    def body(i0, j0, n_img, so, x_dma):
        """The A fragments of the tile staged at slot offset ``so``: chunk
        c > 0 is DMA'd into the slot after chunk c - 1's fragments are read."""
        xf = [[] for _ in range(MT)]
        for kc in range(KC):
            if kc:
                b.sync(fence="workgroup")
                issue_x(x_dma, ci(kc), so)
            b.s_waitcnt(vmcnt=0)
            b.sync(fence="workgroup")
            for mt in range(MT):
                for katom in range(KATOMS):
                    base = b.add(b.add(x_tile[mt], so), ci(katom * 32 * ROWW))
                    r0 = b.ds_read_tr16_b64(lds, c0, base, dtype=io)
                    r1 = b.ds_read_tr16_b64(
                        lds, c0, b.add(base, ci(4 * ROWW)), dtype=io
                    )
                    xf[mt].append(b.vec_concat(r0, r1))
        return xf

    def groups(xf, i0, j0, n_img, so):
        zoff = b.add(so, ci(XBASE))
        sums = [
            [[[None] * CB for _ in range(2)] for _ in range(2)] for _ in range(NPASS)
        ]
        for grp in range(NGRP):
            nts = list(range(grp * NG, min(NT, (grp + 1) * NG)))
            zero = b.zero_vec_f32(4)
            accs = {}
            for katom in range(KATOMS * KC):
                kc, ka = divmod(katom, KATOMS)
                wf = {
                    nt: b.smem_load_vN(
                        lds,
                        c0,
                        b.add(w_lane, ci(kc * WB + (nt * KATOMS + ka) * WAVE * 8)),
                        dtype=io,
                        n=8,
                    )
                    for nt in nts
                }
                for mt in range(MT):
                    for nt in nts:
                        a = accs.get((mt, nt), zero)
                        accs[(mt, nt)] = _mfma(xf[mt][katom], wf[nt], a)
            # The previous group's overlap-add (or the fragment reads) is done.
            b.sync_lds_only()
            for mt in range(MT):
                q0 = b.add(b.mul(t_tile[mt], ci(16)), b.mul(gi, ci(4)))
                for nt in nts:
                    col = b.add(ci((nt - grp * NG) * 16), l16)
                    zi = b.add(b.mul(col, ci(ZP)), q0)
                    b.smem_store_vN(
                        lds,
                        [c0, b.add(b.mul(zi, ci(2)), zoff)],
                        b.bitcast(accs[(mt, nt)], VectorType(io, 8)),
                        n=8,
                    )
            b.sync_lds_only()
            lo_n, hi_n = grp * GW, (grp + 1) * GW
            for it, (pt, ii, jj, zbase) in enumerate(pts):
                zcache = {}
                for ph in range(2):
                    for pw in range(2):
                        for r, dr in TAPS_H[ph]:
                            for s_, ds in TAPS_W[pw]:
                                n0 = (r * KW + s_) * CB
                                cs = [c for c in range(CB) if lo_n <= n0 + c < hi_n]
                                if not cs:
                                    continue
                                key = (dr, ds, n0)
                                if key not in zcache:
                                    zq = b.add(zbase, ci((dr - DLO_H) * ROWW + ds + 8))
                                    zh = b.add(b.mul(zq, ci(2)), zoff)
                                    vals = {}
                                    for c in cs:
                                        vals[c] = b.bitcast(
                                            b.smem_load_vN(
                                                lds,
                                                c0,
                                                b.add(zh, ci(2 * (n0 + c - lo_n) * ZP)),
                                                dtype=io,
                                                n=2,
                                            ),
                                            F32,
                                        )
                                    zcache[key] = vals
                                for c, v in zcache[key].items():
                                    a = sums[it][ph][pw][c]
                                    sums[it][ph][pw][c] = (
                                        v if a is None else b.fadd(a, v)
                                    )

        dx_img = b.mul(n_img, b.mul(ci(CB), dx_c_stride))
        for it, (pt, ii, jj, _) in enumerate(pts):
            h2 = b.mul(b.add(i0, ii), ci(2))
            w2 = b.mul(b.add(j0, jj), ci(2))
            ok = b.land(b.cmp_lt(pt, ci(PTS)), b.cmp_lt(w2, p_W))
            for ph in range(2):
                h = b.add(h2, ci(ph))
                okh = b.land(ok, b.cmp_lt(h, p_H))
                pix = b.add(dx_img, b.add(b.mul(h, p_W), w2))
                for c in range(CB):
                    vals = []
                    for pw in range(2):
                        v = sums[it][ph][pw][c]
                        vals.append(b.const_f32(0.0) if v is None else v)
                    _store_pair(
                        b,
                        dtype,
                        dx_rsrc,
                        WT,
                        okh,
                        b.add(pix, b.mul(ci(c), dx_c_stride)),
                        w2,
                        p_W,
                        vals,
                        oob,
                    )

    for kc in range(KC):
        issue_w(ci(kc), ci(kc))
    i0, j0, n_img = tile_coords(wgid)
    x_dma = make_x_dma(i0, j0, n_img)
    issue_x(x_dma, c0, c0)
    xf = body(i0, j0, n_img, c0, x_dma)
    groups(xf, i0, j0, n_img, c0)
    return b.kernel


__all__ = ["build_nchw_dgrad_tapgemm", "tapgemm_lds_bytes", "tapgemm_reason"]
