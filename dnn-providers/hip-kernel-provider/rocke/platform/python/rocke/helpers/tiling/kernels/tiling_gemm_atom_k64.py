# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`atom_k64`: the slice kernel of the atom POC (AICK-3607).

A copy of `build_gfx942_gemm_k64` (`tiling_gemm_gfx942`). Each work package replaces one part of the
copy with atoms. The hand-written kernel stays unchanged as the control.

State:

| WP  | Replaced                                                           |
|-----|--------------------------------------------------------------------|
| 0   | nothing: the copy must give the same IR as the control             |
| 2b  | swizzle formula and LDS index math: `LdsTile` (`rocke.tiling.lds_tile`) |
| 4   | barriers and scheduling fences: `barrier`, `fence` (`rocke.tiling.sync`). The kernel has no |
|     | hand-written `s_waitcnt`: its loads write registers, so LLVM inserts the waits.            |
"""

from __future__ import annotations

from rocke.tiling.budget import checked_budget
from rocke.tiling.swizzle import XorSwizzle
from rocke.tiling.lds_tile import LdsTile, make_lds_tile
from rocke.tiling.sync import barrier, fence as sched_fence

from .tiling_gemm_gfx942 import _atom_operand_type, _make_mma


@checked_budget
def build_atom_k64(
    M_LEN: int,
    N_LEN: int,
    K_LEN: int,
    *,
    arch: str = "gfx942",
    tile_m: int = 256,
    tile_n: int = 224,
    waves_m: int = 2,
    waves_n: int = 2,
    group_m: int = 8,
    xcds: int = 8,
    split: int = 0,
    dsw_at: int = 2,
    barrier2_at: int = 0,
    fence: bool = True,
    ablate: str = "",
    ld_span: float = 0.0,
    epilogue: str = "lds",
    depth: int = 1,
    tile_k: int = 64,
    f8: bool = False,
):
    """Single-buffer `tile_k=64` kernel. A global row segment is 128 B, one cache line.

    One LDS buffer holds the whole 64-K slab. Per trip, with F0 = K-half-0 fragments in registers:

        top      : issue the global loads of slab s+1 into registers
        phase A  : read K-half-1 fragments of slab s  | MFMA K-half 0
        barrier 1: every wave finished reading slab s
        phase B1 : MFMA K-half 1 (first part)          | ds_write slab s+1
        barrier 2: slab s+1 is in LDS
        phase B2 : MFMA K-half 1 (rest)                | read K-half-0 fragments of slab s+1
    """
    from rocke.core.ir import F16, F32, I32, IRBuilder, PtrType, VectorType, I64

    if tile_k not in (64, 128):
        raise ValueError(f"tile_k must be 64 or 128 -- {tile_k}")
    nh = tile_k // 32  # K halves of 32 per slab
    cpr = tile_k // 8  # 16-byte chunks per slab row
    n_waves = waves_m * waves_n
    warp_m, warp_n = tile_m // waves_m, tile_n // waves_n
    if tile_m % waves_m or tile_n % waves_n or warp_m % 16 or warp_n % 16:
        raise ValueError(f"bad tile/wave split {tile_m}x{tile_n} / {waves_m}x{waves_n}")
    if K_LEN % tile_k or K_LEN < 2 * tile_k:
        raise ValueError(
            f"K must be a multiple of {tile_k} and >= {2 * tile_k} -- K={K_LEN}"
        )
    if M_LEN % 16 or N_LEN % 16:
        raise ValueError("M and N must be multiples of 16")
    ragged = bool(M_LEN % tile_m or N_LEN % tile_n)
    n_thr = 64 * n_waves
    rows_per_pass = n_thr // cpr  # `cpr` lanes of 16 B cover one slab row
    if rows_per_pass % 8:
        raise ValueError("rows per load pass must be a multiple of 8")
    n_ld_a, n_ld_b = -(-tile_m // rows_per_pass), -(-tile_n // rows_per_pass)
    # Idle lanes of a partial last pass write to scratch rows behind the slab.
    scratch_a = (n_ld_a * rows_per_pass - tile_m) * tile_k
    scratch_b = (n_ld_b * rows_per_pass - tile_n) * tile_k
    if ((tile_m + tile_n) * tile_k + scratch_a + scratch_b) * 2 > 64 * 1024:
        raise ValueError("LDS slab exceeds 64 KiB")
    m_sub, n_sub = warp_m // 16, warp_n // 16

    mma, op = _make_mma(warp_m, warp_n, arch, f8)
    b = IRBuilder(f"tiling_atom_k64_{tile_m}x{tile_n}_w{waves_m}x{waves_n}_{arch}")
    b.kernel.attrs["max_workgroup_size"] = n_thr
    a_ptr = b.param("A", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    b_ptr = b.param("B", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    c_ptr = b.param("C", PtrType(F16, "global"), noalias=True, writeonly=True, align=16)
    b.param("M", I32)
    b.param("N", I32)
    k_param = b.param("K", I32)

    c = b.const_i32
    tid = b.thread_id_x()
    wave = b.div(tid, c(64))
    lane = b.mod(tid, c(64))
    wm = b.div(wave, c(waves_n))
    wn = b.mod(wave, c(waves_n))

    tiles_n, tiles_m = -(-N_LEN // tile_n), -(-M_LEN // tile_m)
    if group_m:
        total = tiles_n * tiles_m
        pid = b.add(b.mul(b.block_id_y(), c(tiles_n)), b.block_id_x())
        if xcds > 1 and total % xcds == 0:
            pid = b.add(
                b.mul(b.mod(pid, c(xcds)), c(total // xcds)), b.div(pid, c(xcds))
            )
        width = group_m * tiles_n
        first_m = b.mul(b.div(pid, c(width)), c(group_m))
        group_rows = b.smin(b.sub(c(tiles_m), first_m), c(group_m))
        within = b.mod(pid, c(width))
        tile_m_idx = b.add(first_m, b.mod(within, group_rows))
        tile_n_idx = b.div(within, group_rows)
    else:
        tile_m_idx, tile_n_idx = b.block_id_y(), b.block_id_x()
    m_macro = b.mul(tile_m_idx, c(tile_m))
    n_macro = b.mul(tile_n_idx, c(tile_n))

    # LDS: one buffer, rows of 64 f16 (128 B). Chunk `ch` (16 B) of row `r` sits at chunk `ch ^ (r & 7)`.
    a_elems = tile_m * tile_k + scratch_a
    b_base = a_elems
    lds_elems = a_elems + tile_n * tile_k + scratch_b
    lds = b.smem_alloc(F16, [lds_elems], name_hint="lds")
    lds_a = lds_b = lds

    # The slab is one LdsTile per operand: rows of `tile_k` f16, chunk `ch` of row `r` at chunk `ch ^ (r & 7)`.
    # The swizzle is data: `f(r) = r & 7`, for 8 chunks (tile_k = 64) and for 16 chunks (tile_k = 128).
    # The tile makes every index.
    swizzle = XorSwizzle(tile_k * 2, 0, 0, limit=8)
    tile_a = make_lds_tile(tile_m, tile_k, F16, swizzle)
    tile_b = make_lds_tile(tile_n, tile_k, F16, swizzle)

    lrow = b.div(tid, c(cpr))
    c8 = b.mod(tid, c(cpr))
    rsrc_a = b.buffer_rsrc(a_ptr, c(M_LEN * K_LEN * 2))
    rsrc_b = b.buffer_rsrc(b_ptr, c(N_LEN * K_LEN * 2))
    st_lane = tile_a.index(b, lrow, c8)
    ld_plan = []  # (rsrc, voff, which, pass, store_index)
    big = c(0x7FFFF000)  # out-of-bounds buffer offset: the load returns zeros
    for rsrc, macro, n_ld, rows_tile, which in (
        (rsrc_a, m_macro, n_ld_a, tile_m, 0),
        (rsrc_b, n_macro, n_ld_b, tile_n, 1),
    ):
        base = b.add(b.mul(b.add(macro, lrow), c(K_LEN * 2)), b.mul(c8, c(16)))
        for p in range(n_ld):
            voff = b.add(base, c(p * rows_per_pass * K_LEN * 2))
            idx = b.add(st_lane, c(tile_a.row_offset(p * rows_per_pass)))
            rem = rows_tile - p * rows_per_pass
            if rem < rows_per_pass:
                active = b.cmp_lt(lrow, c(rem))
                voff = b.select(active, voff, big)
                scratch = b.add(b.mul(b.sub(lrow, c(rem)), c(tile_k)), b.mul(c8, c(8)))
                idx = b.select(active, idx, b.add(scratch, c(rows_tile * tile_k)))
            ld_plan.append((rsrc, voff, which, p, idx))

    def global_load(kb):
        soffset = b.mul(kb, c(2))
        return [
            b.buffer_load_vN(r, voff, soffset, F16, 8)
            for r, voff, _w, _p, _i in ld_plan
        ]

    def global_load_thunks(kb, out):
        soffset = b.mul(kb, c(2))
        thunks = []
        for j, (r, voff, _w, _p, _i) in enumerate(ld_plan):
            out.append(None)

            def run(j=j, r=r, voff=voff):
                out[j] = b.buffer_load_vN(r, voff, soffset, F16, 8)

            thunks.append(run)
        return thunks

    def store_thunks(vals):
        out = []
        for (_r, _v, which, _p, idx), v in zip(ld_plan, vals):

            def run(which=which, idx=idx, v=v):
                b.smem_store_vN(
                    lds, [idx if which == 0 else b.add(idx, c(b_base))], v, 8
                )

            out.append(run)
        return out

    # Read plan: lane l reads row l % 16, chunk 4 * half + l // 16 of every 16-row block.
    r16 = b.mod(lane, c(16))
    g = b.div(lane, c(16))
    rd = []
    for half in range(nh):
        lane_off = tile_a.index(b, r16, b.add(g, c(4 * half)))
        rd.append(
            (
                b.add(lane_off, b.mul(b.mul(wm, c(warp_m)), c(tile_k))),
                b.add(lane_off, b.mul(b.mul(wn, c(warp_n)), c(tile_k))),
            )
        )

    def read_thunks(half, out_a, out_b):
        """Thunks that fill `out_a` / `out_b` with the K-half fragments, ordered by first use."""
        order = []
        for i in range(max(m_sub, n_sub)):
            if i < m_sub:
                order.append(("a", i))
            if i < n_sub:
                order.append(("b", i))
        thunks = []
        for kind, i in order:

            def run(kind=kind, i=i):
                if kind == "a":
                    out_a[i] = b.smem_load_vN(
                        lds_a,
                        b.add(rd[half][0], c(tile_a.row_offset(i * 16))),
                        dtype=F16,
                        n=8,
                    )
                else:
                    out_b[i] = b.smem_load_vN(
                        lds,
                        b.add(rd[half][1], c(b_base + tile_b.row_offset(i * 16))),
                        dtype=F16,
                        n=8,
                    )

            thunks.append(run)
        return thunks

    v4 = _atom_operand_type(f8)
    v2x64 = VectorType(I64, 2)

    def halves(v):
        w = b.vec_bitcast(v, v2x64)
        return b.vec_bitcast(b.vec_extract(w, 0), v4), b.vec_bitcast(
            b.vec_extract(w, 1), v4
        )

    def fence_():
        if fence:
            sched_fence(b)

    def spread(mfmas, others, first, last):
        slots = {}
        if others:
            step = max(1, (last - first) // len(others))
            for j, o in enumerate(others):
                slots.setdefault(min(first + j * step, len(mfmas) - 1), []).append(o)
        for n, m in enumerate(mfmas):
            m()
            for o in slots.get(n, []):
                fence_()
                o()
                fence_()
        if not mfmas:
            for o in others:
                o()

    n_tiles = K_LEN // tile_k
    zero = c(0)
    last_k = c(K_LEN - tile_k)
    zero_acc = b.zero_vec(F32, 4)
    acc_init = [(f"acc{i}", zero_acc) for i in range(m_sub * n_sub)]
    n_acc = m_sub * n_sub
    tk_c = c(tile_k)

    # Prologue: slab 0 -> LDS, K-half-0 fragments of slab 0 -> registers.
    for run in store_thunks(global_load(zero)):
        run()
    barrier(b)
    f0a, f0b = [None] * m_sub, [None] * n_sub
    for run in read_thunks(0, f0a, f0b):
        run()
    carried = [(f"fa{i}", v) for i, v in enumerate(f0a)] + [
        (f"fb{j}", v) for j, v in enumerate(f0b)
    ]
    if depth == 2:
        first_pf = global_load(tk_c)
        carried += [(f"pf{i}", v) for i, v in enumerate(first_pf)]
    outer = b.scf_for_iter(
        zero, c(n_tiles * tile_k), tk_c, acc_init + carried, iv_name="k"
    )
    with outer as (kiv, state):
        accs = list(state[:n_acc])
        fa0 = list(state[n_acc : n_acc + m_sub])
        fb0 = list(state[n_acc + m_sub : n_acc + m_sub + n_sub])
        carried_pf = list(
            state[n_acc + m_sub + n_sub :]
        )  # depth 2: slab s+1 loaded one trip ago
        kb_next = (
            zero if "kfix" in ablate else b.smin(b.add(kiv, c(depth * tile_k)), last_k)
        )
        pf = []
        ld_thunks = []
        if "noldg" in ablate:
            pf = [b.zero_vec(F16, 8) for _ in ld_plan]
        elif "mfmaonly" in ablate or "nodsw" in ablate:
            pass
        elif ld_span:
            ld_thunks = global_load_thunks(kb_next, pf)
        else:
            pf = global_load(kb_next)
        fence_()

        def stream(fa, fb):
            ha = [halves(v) for v in fa]
            hb = [halves(v) for v in fb]
            out = []
            for sub in range(2):
                for mi in range(m_sub):
                    for nj in range(n_sub):

                        def run(sub=sub, mi=mi, nj=nj):
                            if "nomfma" in ablate and mi > 0:
                                return
                            i = mi * n_sub + nj
                            accs[i] = b.mma(op, ha[mi][sub], hb[nj][sub], accs[i])

                        out.append(run)
            return out

        ablate_reads = "mfmaonly" in ablate or "nords" in ablate
        cur = (fa0, fb0)
        n_a = nh - 1  # phase A streams: K halves 0 .. nh-2
        per_stream = -(-len(ld_thunks) // n_a) if ld_thunks else 0
        for h in range(n_a):
            s_h = stream(*cur)
            nxt_a, nxt_b = [None] * m_sub, [None] * n_sub
            reads_h = [] if ablate_reads else read_thunks(h + 1, nxt_a, nxt_b)
            if ablate_reads:
                nxt_a, nxt_b = list(fa0), list(fb0)
            my_loads = (
                ld_thunks[h * per_stream : (h + 1) * per_stream] if ld_thunks else []
            )
            slots = {}
            span = 0
            if my_loads:
                # Loads spread over the first `ld_span` of the stream; reads after them.
                span = max(len(my_loads), int(len(s_h) * ld_span))
                step = max(1, span // len(my_loads))
                for j, t in enumerate(my_loads):
                    slots.setdefault(min(j * step, len(s_h) - 1), []).append(t)
            first = span // 2 + 1 if my_loads else 1
            rstep = max(1, (len(s_h) - 8 - first + 1) // max(1, len(reads_h)))
            for j, t in enumerate(reads_h):
                slots.setdefault(min(first + j * rstep, len(s_h) - 1), []).append(t)
            for n, m in enumerate(s_h):
                m()
                for o in slots.get(n, []):
                    fence_()
                    o()
                    fence_()
            cur = (nxt_a, nxt_b)
        fence_()
        if "nobar1" not in ablate:
            barrier(b)  # barrier 1: slab s fully read
        fence_()
        s1 = stream(*cur)
        split_at = split or (len(s1) * 5 // 8)
        stores = (
            []
            if ("mfmaonly" in ablate or "nodsw" in ablate)
            else store_thunks(carried_pf if depth == 2 else pf)
        )
        spread(
            s1[:split_at], stores, dsw_at, max(dsw_at + 1, split_at * 3 // 4)
        )  # phase B1
        fence_()
        if "nobar2" not in ablate:
            barrier(b)  # barrier 2: slab s+1 in LDS
        fence_()
        fa0n, fb0n = [None] * m_sub, [None] * n_sub
        reads0 = read_thunks(0, fa0n, fb0n)
        if "mfmaonly" in ablate or "nords" in ablate:
            fa0n, fb0n, reads0 = list(fa0), list(fb0), []
        rest = s1[split_at:]
        spread(rest, reads0, 0, max(1, len(rest) - 4))  # phase B2
        b.scf_yield(*accs, *fa0n, *fb0n, *(pf if depth == 2 else []))

    res = list(outer.results)
    if epilogue == "lds":
        # Transpose through LDS. Row `n` of the C tile is M-contiguous: tile_m * 2 bytes.
        pitch = tile_m + 8  # elements; 16 B pad against bank conflicts
        chunks = tile_m // 8
        pn = min(tile_n, (lds_elems // pitch) // 16 * 16)  # tile columns per pass
        if pn < 16:
            raise ValueError("epilogue: LDS too small for one 16-column pass")
        n_pass = -(-tile_n // pn)
        for ps in range(n_pass):
            p0 = ps * pn
            rows_p = min(pn, tile_n - p0)
            barrier(b)  # the previous reads of LDS are done
            if "nostore" not in ablate or n_pass == 1:
                for mi in range(m_sub):
                    for nj in range(n_sub):

                        def write(mi=mi, nj=nj):
                            row = b.add(
                                b.add(b.mul(wn, c(warp_n)), c(nj * 16 - p0)), r16
                            )
                            col = b.add(
                                b.add(b.mul(wm, c(warp_m)), b.mul(g, c(4))), c(mi * 16)
                            )
                            v = b.vec_cast_f32_to(res[mi * n_sub + nj], F16)
                            b.smem_store_vN(
                                lds, [b.add(b.mul(row, c(pitch)), col)], v, 4
                            )

                        if n_pass == 1:
                            write()
                            continue
                        base_n = b.add(b.mul(wn, c(warp_n)), c(nj * 16))
                        with b.scf_if(b.cmp_ge(base_n, c(p0))):
                            with b.scf_if(b.cmp_lt(base_n, c(p0 + rows_p))):
                                write()
            barrier(b)
            if "nostore" in ablate:
                continue
            total = rows_p * chunks  # 16-byte pieces in this pass
            for it in range(-(-total // n_thr)):
                flat = b.add(tid, c(it * n_thr))
                row = b.div(flat, c(chunks))
                cchunk = b.mod(flat, c(chunks))
                n_g = b.add(b.add(n_macro, c(p0)), row)
                m_g = b.add(m_macro, b.mul(cchunk, c(8)))

                def read_store(row=row, cchunk=cchunk, n_g=n_g, m_g=m_g):
                    v = b.smem_load_vN(
                        lds,
                        b.add(b.mul(row, c(pitch)), b.mul(cchunk, c(8))),
                        dtype=F16,
                        n=8,
                    )
                    idx = b.add(b.mul(n_g, c(M_LEN)), m_g)
                    b.global_store_vN(c_ptr, idx, v, 8, align=16)

                conds = []
                if (it + 1) * n_thr > total:
                    conds.append(b.cmp_lt(flat, c(total)))
                if ragged:
                    conds += [b.cmp_lt(n_g, c(N_LEN)), b.cmp_lt(m_g, c(M_LEN))]
                if not conds:
                    read_store()
                elif len(conds) == 1:
                    with b.scf_if(conds[0]):
                        read_store()
                elif len(conds) == 2:
                    with b.scf_if(conds[0]):
                        with b.scf_if(conds[1]):
                            read_store()
                else:
                    with b.scf_if(conds[0]):
                        with b.scf_if(conds[1]):
                            with b.scf_if(conds[2]):
                                read_store()
        b.ret()
        return b.kernel, mma
    m_lane = b.add(b.add(m_macro, b.mul(wm, c(warp_m))), b.mul(g, c(4)))
    n_lane = b.add(b.add(n_macro, b.mul(wn, c(warp_n))), r16)
    base = b.add(b.mul(n_lane, c(M_LEN)), m_lane)
    for mi in range(m_sub):
        for nj in range(n_sub):

            def store(mi=mi, nj=nj):
                v = b.vec_cast_f32_to(res[mi * n_sub + nj], F16)
                b.global_store_vN(
                    c_ptr, b.add(base, c(nj * 16 * M_LEN + mi * 16)), v, 4, align=8
                )

            if "nostore" in ablate:
                with b.scf_if(b.cmp_eq(k_param, c(-1))):
                    store()
                continue
            if not ragged:
                store()
                continue
            m0 = b.add(b.add(m_macro, b.mul(wm, c(warp_m))), c(mi * 16))
            n0 = b.add(b.add(n_macro, b.mul(wn, c(warp_n))), c(nj * 16))
            with b.scf_if(b.cmp_lt(m0, c(M_LEN))):
                with b.scf_if(b.cmp_lt(n0, c(N_LEN))):
                    store()
    b.ret()
    return b.kernel, mma
