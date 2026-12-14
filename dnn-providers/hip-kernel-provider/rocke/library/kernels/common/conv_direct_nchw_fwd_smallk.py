# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Native-NCHW small-K forward (``DirectNchwFwdSpec.smallk``).

The scheme of :func:`kernels.common.conv_fwd_small_mfma.build_fwd_smallk_mfma`
(few output channels, K <= 8) over native operands. A block owns a
``tile_i x tile_j`` output tile and every output channel; for each input pixel
``q`` of the tile's window it computes

    Z[q, (r, s, k)] = sum_c X[c, q] * W[k, r, s, c]

-- a GEMM whose N is the ``KH*KW*K`` (tap, channel) pairs and whose reduction
is C -- then ``Y[k, p] = sum_{r,s} Z[p + (r, s) - pad, (r, s, k)]`` from an
fp32 copy of Z in LDS.

* X: per ``ck`` chunk the window is DMA'd as native ``[row][c][run * 8]``
  runs, input columns ``ow0 - 8 .. ow0 + tile_j + 8`` (whole aligned runs, the
  buffer bounds zero the padding), double-buffered by chunk. A GEMM pixel tile
  is 16 consecutive native columns of one window row, read as two aligned
  ``ds_read_b64_tr_b16`` per 8-channel fragment (no tap shift, so every read is 8-byte aligned).
  The 8-column margins cost ``16 / tile_j`` extra GEMM rows.
* W: KRSC (repacked), DMA'd per chunk into the fragment-slot layout.
* Z overlays the X / W buffers after the channel loop (fp32 stored as two
  16-bit elements). The overlap-add writes 2 consecutive ``wo`` per thread and
  channel (one dword NKHW store).

Stride 1, ``tile_j % 16 == 0``, ``C % ck == 0``, ``W % 8 == 0`` only.
"""

from __future__ import annotations

from rocke.core.ir import F32, I64, IRBuilder, KernelDef, Value, VectorType
from rocke.helpers.spec import ceil_div

from kernels.common.conv_direct_grouped import (
    _buf_store_vN,
    _io_type,
    _trunc_f32,
    emit_direct_params,
)

WAVE = 64
SMALLK_MAX_K = 8
LEAD = 16  # slack elements before / after an X buffer
_OOB = 0x7F000000


def _geo(spec) -> dict:
    p = spec.problem
    nw = spec.waves_n
    dh = spec.tile_i + p.KH - 1
    roww = spec.tile_j + 16  # native column 0 = input column ow0 - 8
    nr = roww // 8
    katoms = spec.ck // 32
    ncol = p.KH * p.KW * p.kpg
    nt = ceil_div(ncol, 16)
    mtot = dh * (roww // 16)
    mt = ceil_div(mtot, nw)
    threads = nw * WAVE
    qpw = ceil_div(ceil_div(dh * spec.ck * nr, WAVE), nw)
    xb = 2 * LEAD + qpw * nw * WAVE * 8
    w_slots = nt * katoms * WAVE
    wb = ceil_div(w_slots, threads) * threads * 8
    zp = nt * 16 + 4
    zf = nw * mt * 16 * zp  # fp32 Z elements
    lds_elems = max(2 * (xb + wb), 2 * zf)
    return dict(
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


def smallk_lds_bytes(spec) -> int:
    return 2 * _geo(spec)["lds_elems"]


def smallk_reason(spec) -> "str | None":
    p = spec.problem
    if p.stride != 1:
        return "smallk: stride 1 only"
    if p.kpg > SMALLK_MAX_K:
        return f"smallk: K {p.kpg} > {SMALLK_MAX_K}"
    if spec.atom != "16x16x32" or spec.waves_m != 1 or spec.tile_k != 16:
        return "smallk: atom 16x16x32, waves_m 1, tile_k 16"
    if spec.waves_n not in (2, 4, 8):
        return "smallk: waves_n 2/4/8"
    if spec.tile_j % 16 or spec.tile_i < 1:
        return "smallk: tile_j % 16"
    if spec.ck % 32:
        return "smallk: ck % 32"
    # Preconditions of the channel and column loads, which are not masked: a
    # tail chunk would read the next image's planes, a ragged row the next
    # row's columns.
    if p.cpg % spec.ck:
        return f"smallk: C {p.cpg} not divisible by ck {spec.ck}"
    if p.W % 8:
        return f"smallk: W {p.W} must be a multiple of 8"
    if spec.split_c != 1 or spec.col_split or spec.whole_halo:
        return "smallk: no split_c/col_split/whole_halo"
    if spec.commit_skew or spec.load_spread:
        return "smallk: no commit_skew/load_spread"
    if spec.persist or spec.persist_ep:
        return "smallk: no persist/persist_ep"
    if spec.lds_pad or spec.lds_wpad or spec.stage_group != 4 or spec.pin_prefetch:
        return "smallk: keep lds_pad/lds_wpad 0, stage_group 4, no pin_prefetch"
    if not (0 <= p.PAD_W <= 8) or p.KW - 1 - p.PAD_W > 8:
        return "smallk: halo wider than 8 columns"
    if p.Wo % 2:
        return "smallk: Wo % 2"
    g = _geo(spec)
    if 4 * g["mt"] * g["nt"] > 256:
        return f"smallk: {4 * g['mt'] * g['nt']} accumulator registers"
    return None


def build_nchw_fwd_smallk(spec, arch: str = "gfx950") -> KernelDef:
    """Build the small-K kernel of ``spec`` (validated by the caller for ``arch``)."""
    p = spec.problem
    dtype = p.dtype
    io = _io_type(dtype)
    EB = 2
    KH, KW, Kc = p.KH, p.KW, p.kpg
    RS = KH * KW
    OH, OW, CK = spec.tile_i, spec.tile_j, spec.ck
    g = _geo(spec)
    NW, DH, ROWW, NR = g["nw"], g["dh"], g["roww"], g["nr"]
    KATOMS, NT, MT, MTOT = g["katoms"], g["nt"], g["mt"], g["mtot"]
    THREADS, QPW, XB, WB = g["threads"], g["qpw"], g["xb"], g["wb"]
    W_SLOTS, ZP = g["w_slots"], g["zp"]

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    if spec.waves_per_eu:
        b.kernel.attrs["waves_per_eu"] = (spec.waves_per_eu, 8)
    params = emit_direct_params(b, io_type=io)
    X, Wt, Y = params["A"], params["B"], params["D"]
    p_Hi, p_Wi = params["p_Hi"], params["p_Wi"]
    p_Ho, p_Wo = params["p_Ho"], params["p_Wo"]
    C, K = params["p_total_c"], params["p_total_k"]

    def ci(v: int) -> Value:
        return b.const_i32(v)

    c0, c1 = ci(0), ci(1)
    c_eb = ci(EB)
    oob = ci(_OOB)
    x_rsrc = b.buffer_rsrc(X, params["A_bytes"])
    w_rsrc = b.buffer_rsrc(Wt, params["B_bytes"])
    y_rsrc = b.buffer_rsrc(Y, params["D_bytes"])
    x_c_stride = b.mul(p_Hi, p_Wi)
    y_k_stride = b.mul(p_Ho, p_Wo)

    lds = b.smem_alloc(io, [1, g["lds_elems"]], name_hint="lds_skn")
    lds_addr = b.smem_addr_of(lds)

    def lds_at(byte_off: Value) -> Value:
        return b.smem_ptr_add(lds_addr, b.zext(byte_off, I64))

    tid = b.thread_id_x()
    lane = b.mod(tid, ci(WAVE))
    wave_id = b.div(tid, ci(WAVE))
    wave_u = b.readfirstlane(wave_id)
    l16 = b.mod(lane, ci(16))
    gi = b.div(lane, ci(16))

    # ---- grid: one output tile per block, all K.
    n_jt = b.div(b.add(p_Wo, ci(OW - 1)), ci(OW))
    n_it = b.div(b.add(p_Ho, ci(OH - 1)), ci(OH))
    wgid = b.block_id_x()
    if spec.chiplet_swizzle:
        from rocke.helpers.grid import chiplet_transform_chunked_dynamic

        # Consecutive tiles (j fastest) on one XCD: neighbours share halo
        # rows and partial 128-byte lines in its L2.
        wgid = chiplet_transform_chunked_dynamic(
            b,
            wgid,
            num_wgs=b.mul(b.mul(n_jt, n_it), params["p_N"]),
            num_xcds=spec.num_xcds,
            chunk_size=spec.chiplet_chunk,
        )
    j_tile = b.mod(wgid, n_jt)
    rest = b.div(wgid, n_jt)
    i_tile = b.mod(rest, n_it)
    n_img = b.div(rest, n_it)
    oh0 = b.mul(i_tile, ci(OH))
    ow0 = b.mul(j_tile, ci(OW))
    row0 = b.sub(oh0, ci(p.PAD))
    x_img = b.mul(n_img, b.mul(C, x_c_stride))

    # ---- X DMA units: u = (row, c, run), run fastest, at LEAD + 8u.
    n_units = DH * CK * NR
    x_dma = []
    for i in range(QPW):
        q = b.add(wave_u, ci(i * NW)) if i else wave_u
        u = b.add(b.mul(q, ci(WAVE)), lane)
        run = b.mod(u, ci(NR))
        r2 = b.div(u, ci(NR))
        cch = b.mod(r2, ci(CK))
        row = b.div(r2, ci(CK))
        h = b.add(row0, row)
        w0 = b.add(ow0, b.mul(b.sub(run, c1), ci(8)))
        valid = b.land(
            b.land(b.cmp_ge(h, c0), b.cmp_lt(h, p_Hi)),
            b.land(b.cmp_ge(w0, c0), b.cmp_lt(w0, p_Wi)),
        )
        if QPW * NW * WAVE > n_units:
            valid = b.land(valid, b.cmp_lt(u, ci(n_units)))
        src = b.add(b.add(x_img, b.mul(cch, x_c_stride)), b.add(b.mul(h, p_Wi), w0))
        off = b.select(valid, b.mul(src, c_eb), oob)
        lo = b.mul(b.add(ci(LEAD), b.mul(q, ci(WAVE * 8))), c_eb)
        x_dma.append((off, lo))

    # ---- W DMA slots: slot (nt, katom, lane) holds B fragment column
    # n = nt*16 + lane%16 = (r*KW + s)*K + k, channels katom*32 + (lane/16)*8 ..
    w_dma = []
    for j in range(ceil_div(W_SLOTS, THREADS)):
        gs = b.add(tid, ci(j * THREADS))
        g_lane = b.mod(gs, ci(WAVE))
        r2 = b.div(gs, ci(WAVE))
        katom = b.mod(r2, ci(KATOMS))
        nt = b.div(r2, ci(KATOMS))
        n = b.add(b.mul(nt, ci(16)), b.mod(g_lane, ci(16)))
        rs = b.div(n, ci(Kc))
        kk = b.mod(n, ci(Kc))
        c_in = b.add(b.mul(katom, ci(32)), b.mul(b.div(g_lane, ci(16)), ci(8)))
        valid = b.cmp_lt(n, ci(g["ncol"]))
        if W_SLOTS % THREADS:
            valid = b.land(valid, b.cmp_lt(gs, ci(W_SLOTS)))
        elems = b.add(b.mul(b.add(b.mul(kk, ci(RS)), rs), C), c_in)
        slot0 = b.add(ci(j * THREADS), b.mul(wave_u, ci(WAVE)))
        lo = b.mul(b.add(ci(2 * XB), b.mul(slot0, ci(8))), c_eb)
        w_dma.append((b.select(valid, b.mul(elems, c_eb), oob), lo))

    x_chunk_bytes = b.mul(b.mul(ci(CK), x_c_stride), c_eb)

    def issue_dma(c_idx: Value, buf: Value):
        cx = b.mul(c_idx, x_chunk_bytes)
        cw = b.mul(c_idx, ci(CK * EB))
        xb = b.mul(buf, ci(XB * EB))
        wb = b.mul(buf, ci(WB * EB))
        for off, lo in x_dma:
            b.async_buffer_load_lds(
                x_rsrc, lds_at(b.add(xb, lo)), b.add(off, cx), c0, 4
            )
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
        b.add(b.mul(b.mod(l16, ci(4)), ci(4)), ci(LEAD)),
    )
    x_tile = []
    for mt in range(MT):
        t = b.smin(b.add(b.mul(wave_id, ci(MT)), ci(mt)), ci(MTOT - 1))
        trow = b.div(t, ci(NCB))
        tcb = b.mod(t, ci(NCB))
        x_tile.append(
            b.add(x_lane, b.add(b.mul(trow, ci(CK * ROWW)), b.mul(tcb, ci(16))))
        )
    w_lane = b.add(ci(2 * XB), b.mul(lane, ci(8)))

    def _mfma(a: Value, bv: Value, acc: Value) -> Value:
        fn = getattr(b, f"mfma_f32_16x16x32_{'bf16' if dtype == 'bf16' else 'f16'}")
        return fn(a, bv, acc)

    n_acc = MT * NT
    n_chunks = b.div(C, ci(CK))
    issue_dma(c0, c0)
    zero = b.zero_vec_f32(4)
    loop = b.scf_for_iter(
        c0,
        n_chunks,
        c1,
        [(f"acc{i}", zero) for i in range(n_acc)],
        iv_name="c_iter",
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

    # ---- Z to LDS (over the X / W buffers): lane holds column l16, pixel
    # rows gi*4 .. +3 of tile slot wave*MT + mt; fp32 z at elements 2z, 2z+1.
    b.sync_lds_only()
    v2 = VectorType(io, 2)
    for mt in range(MT):
        q0 = b.add(
            b.mul(b.add(b.mul(wave_id, ci(MT)), ci(mt)), ci(16)), b.mul(gi, ci(4))
        )
        for nt in range(NT):
            col = b.add(ci(nt * 16), l16)
            for i in range(4):
                zi = b.add(b.mul(b.add(q0, ci(i)), ci(ZP)), col)
                val = b.bitcast(b.vec_extract(accs[mt * NT + nt], i), F32)
                b.smem_store_vN(lds, [c0, b.mul(zi, ci(2))], b.bitcast(val, v2), n=2)
    b.sync_lds_only()

    # ---- overlap-add: 2 consecutive wo (all K) per thread and pass. Window
    # pixel (row, native col) is Z row row*ROWW + col.
    PAIRS = OH * OW // 2
    y_img = b.mul(n_img, b.mul(K, y_k_stride))
    zk = VectorType(io, 2 * Kc)
    fk = VectorType(F32, Kc)
    for it in range(ceil_div(PAIRS, THREADS)):
        pr = b.add(tid, ci(it * THREADS))
        prc = b.smin(pr, ci(PAIRS - 1)) if (it + 1) * THREADS > PAIRS else pr
        oy = b.div(prc, ci(OW // 2))
        ox = b.mul(b.mod(prc, ci(OW // 2)), ci(2))
        oh = b.add(oh0, oy)
        ow = b.add(ow0, ox)
        ok = b.land(
            b.cmp_lt(pr, ci(PAIRS)), b.land(b.cmp_lt(oh, p_Ho), b.cmp_lt(ow, p_Wo))
        )
        sums = [[None] * Kc for _ in range(2)]
        for e in range(2):
            for r in range(KH):
                for s in range(KW):
                    zq = b.add(
                        b.mul(b.add(oy, ci(r)), ci(ROWW)),
                        b.add(ox, ci(e + 8 - p.PAD_W + s)),
                    )
                    zi = b.add(b.mul(zq, ci(ZP)), ci((r * KW + s) * Kc))
                    if Kc == 1:
                        vs = [
                            b.bitcast(
                                b.smem_load_vN(
                                    lds, c0, b.mul(zi, ci(2)), dtype=io, n=2
                                ),
                                F32,
                            )
                        ]
                    else:
                        vv = b.bitcast(
                            b.smem_load_vN(
                                lds, c0, b.mul(zi, ci(2)), dtype=io, n=2 * Kc
                            ),
                            fk,
                        )
                        vs = [b.vec_extract(vv, k) for k in range(Kc)]
                    for k in range(Kc):
                        a = sums[e][k]
                        sums[e][k] = vs[k] if a is None else b.fadd(a, vs[k])
        pix = b.add(y_img, b.add(b.mul(oh, p_Wo), ow))
        for k in range(Kc):
            voff = b.select(ok, b.mul(b.add(pix, b.mul(ci(k), y_k_stride)), c_eb), oob)
            val = _trunc_f32(b, dtype, b.vec_pack([sums[0][k], sums[1][k]], F32))
            _buf_store_vN(b, dtype, y_rsrc, voff, c0, val, 1)
    return b.kernel


__all__ = ["build_nchw_fwd_smallk", "smallk_lds_bytes", "smallk_reason"]
