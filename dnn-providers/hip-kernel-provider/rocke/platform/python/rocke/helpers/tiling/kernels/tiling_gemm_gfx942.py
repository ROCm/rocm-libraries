# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""f16 -> f32 -> f16 GEMM for gfx942 (AICK-3463, gfx942 round).

Kernel convention is the same as `tiling_gemm_general`: A `(M, K)` and B `(N, K)` are both
K-contiguous. C `(M, N)` is M-contiguous. Swap A and B to get a row-major C.

gfx942 differences from gfx950:
  * LDS is 64 KB per CU. The `buffer_load ... lds` op moves 4 bytes per lane, not 16.
    The kernel stages the global data through VGPRs and writes it with `ds_write_b128`.
  * The f16 MFMA atom is 16x16x16. A lane reads 8 contiguous K values with one `ds_read_b128`
    and feeds two MFMAs. The K order inside a slab is permuted the same way for A and B,
    so the sum is unchanged.
"""

from __future__ import annotations

from rocke.tiling.budget import checked_budget

from .. import TileMma, Tiling

SLAB_K = 32  # one ds_read_b128 per lane per atom row covers the whole slab


def _make_mma(warp_m: int, warp_n: int, arch: str, f8: bool):
    """Return `(TileMma, op)`. The f8 atom is `mfma_f32_16x16x32_fp8` (8 bytes per lane)."""
    from rocke.core.ir import F16, F32, FP8E4M3

    if f8:
        mma = TileMma(
            (warp_m, warp_n, 32),
            a=FP8E4M3,
            b=FP8E4M3,
            c=F32,
            target=arch,
            tiling=Tiling(atom_shape=(16, 16, 32)),
        )
    else:
        mma = TileMma(
            (warp_m, warp_n, 16),
            a=F16,
            b=F16,
            c=F32,
            target=arch,
            tiling=Tiling(atom_shape=(16, 16, 16)),
        )
    return mma, mma.emit_op()


def _atom_operand_type(f8: bool):
    """Type of one 8-byte MFMA operand."""
    from rocke.core.ir import F16, FP8E4M3, VectorType

    return VectorType(FP8E4M3, 8) if f8 else VectorType(F16, 4)


@checked_budget
def build_gfx942_gemm(
    M_LEN: int,
    N_LEN: int,
    K_LEN: int,
    *,
    arch: str = "gfx942",
    tile_m: int = 256,
    tile_n: int = 256,
    waves_m: int = 2,
    waves_n: int = 2,
    group_m: int = 8,
    xcds: int = 8,
    prio: int = 0,
    fence: bool = True,
    ablate: str = "",
    schedule: str = "simple",
    depth: int = 1,
    f8: bool = False,
):
    """Build the kernel. Returns `(kernel, mma)`. `tile_k` is fixed to 32."""
    from rocke.core.ir import F16, F32, I32, IRBuilder, PtrType, VectorType, I64

    tile_k = SLAB_K
    n_waves = waves_m * waves_n
    warp_m, warp_n = tile_m // waves_m, tile_n // waves_n
    if tile_m % waves_m or tile_n % waves_n or warp_m % 16 or warp_n % 16:
        raise ValueError(f"bad tile/wave split {tile_m}x{tile_n} / {waves_m}x{waves_n}")
    if K_LEN % tile_k:
        raise ValueError(f"K must be a multiple of {tile_k} -- K={K_LEN}")
    if M_LEN % 16 or N_LEN % 16:
        raise ValueError("M and N must be multiples of 16")
    ragged = bool(M_LEN % tile_m or N_LEN % tile_n)
    n_thr = 64 * n_waves
    rows_per_pass = n_thr // 4  # 4 lanes of 16 B cover one 64 B slab row
    if rows_per_pass % 8:
        raise ValueError("rows per load pass must be a multiple of 8")
    n_ld_a, n_ld_b = -(-tile_m // rows_per_pass), -(-tile_n // rows_per_pass)
    # A partial last pass writes its idle lanes to scratch rows after the two stages.
    scratch_a = (n_ld_a * rows_per_pass - tile_m) * tile_k
    scratch_b = (n_ld_b * rows_per_pass - tile_n) * tile_k
    lds_bytes = (2 * (tile_m + tile_n) * tile_k + scratch_a + scratch_b) * 2
    if lds_bytes > 64 * 1024:
        raise ValueError(f"LDS ring needs {lds_bytes} B (> 64 KiB)")
    m_sub, n_sub = warp_m // 16, warp_n // 16

    mma, op = _make_mma(warp_m, warp_n, arch, f8)
    b = IRBuilder(
        f"tiling_gemm_gfx942_{tile_m}x{tile_n}x{tile_k}_w{waves_m}x{waves_n}_{arch}"
    )
    b.kernel.attrs["max_workgroup_size"] = n_thr

    a_ptr = b.param("A", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    b_ptr = b.param("B", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    c_ptr = b.param("C", PtrType(F16, "global"), noalias=True, writeonly=True, align=16)
    b.param("M", I32)
    b.param("N", I32)
    b.param("K", I32)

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

    # LDS: [stage][row][32 f16]. 16-byte chunk `ch` of row `r` sits at chunk `ch ^ ((r >> 1) & 3)`.
    a_stage, b_stage = tile_m * tile_k, tile_n * tile_k  # elements per stage
    lds_a = b.smem_alloc(F16, [2 * a_stage + scratch_a], name_hint="lds_a")
    lds_b = b.smem_alloc(F16, [2 * b_stage + scratch_b], name_hint="lds_b")

    # Global -> register load plan. Thread t owns chunk t % 4 of row t // 4 (+ pass * rows_per_pass).
    lrow = b.div(tid, c(4))
    chunk = b.mod(tid, c(4))
    swz_chunk = b.xor(chunk, b.mod(b.div(lrow, c(2)), c(4)))  # rows_per_pass % 8 == 0
    rsrc_a = b.buffer_rsrc(a_ptr, c(M_LEN * K_LEN * 2))
    rsrc_b = b.buffer_rsrc(b_ptr, c(N_LEN * K_LEN * 2))
    ld_plan = (
        []
    )  # (rsrc, voff, which, pass, active_lane_or_None, scratch_index_or_None)
    big = c(0x7FFFF000)  # out-of-bounds buffer offset: the load returns zeros
    for rsrc, macro, n_ld, rows_tile, which, rows_total_stage, scratch in (
        (rsrc_a, m_macro, n_ld_a, tile_m, 0, a_stage, scratch_a),
        (rsrc_b, n_macro, n_ld_b, tile_n, 1, b_stage, scratch_b),
    ):
        base = b.add(b.mul(b.add(macro, lrow), c(K_LEN * 2)), b.mul(chunk, c(16)))
        for p in range(n_ld):
            voff = b.add(base, c(p * rows_per_pass * K_LEN * 2))
            active = scratch_idx = None
            rem = rows_tile - p * rows_per_pass
            if rem < rows_per_pass:
                active = b.cmp_lt(lrow, c(rem))
                voff = b.select(active, voff, big)
                scratch_idx = b.add(
                    b.mul(b.sub(lrow, c(rem)), c(tile_k)), b.mul(chunk, c(8))
                )
                scratch_idx = b.add(scratch_idx, c(2 * rows_total_stage))
            ld_plan.append((rsrc, voff, which, p, active, scratch_idx))
    st_lane = b.add(
        b.mul(lrow, c(tile_k)), b.mul(swz_chunk, c(8))
    )  # element index in a stage

    def global_load(kb):
        soffset = b.mul(kb, c(2))
        return [b.buffer_load_vN(e[0], e[1], soffset, F16, 8) for e in ld_plan]

    def store_index(entry, stage_off):
        _r, _v, _which, p, active, scratch_idx = entry
        idx = b.add(b.add(st_lane, stage_off), c(p * rows_per_pass * tile_k))
        return idx if active is None else b.select(active, idx, scratch_idx)

    def lds_store(vals, stage):
        a_off = b.mul(stage, c(a_stage))
        b_off = b.mul(stage, c(b_stage))
        for entry, v in zip(ld_plan, vals):
            which = entry[2]
            b.smem_store_vN(
                lds_a if which == 0 else lds_b,
                [store_index(entry, a_off if which == 0 else b_off)],
                v,
                8,
            )

    # LDS -> register read plan. Lane l reads row l % 16, chunk l // 16 of every 16-row atom block.
    r16 = b.mod(lane, c(16))
    g = b.div(lane, c(16))
    rd_lane = b.add(
        b.mul(r16, c(tile_k)), b.mul(b.xor(g, b.mod(b.div(r16, c(2)), c(4))), c(8))
    )
    rd_a = b.add(rd_lane, b.mul(b.mul(wm, c(warp_m)), c(tile_k)))
    rd_b = b.add(rd_lane, b.mul(b.mul(wn, c(warp_n)), c(tile_k)))

    def lds_read(stage):
        a_off = b.add(rd_a, b.mul(stage, c(a_stage)))
        b_off = b.add(rd_b, b.mul(stage, c(b_stage)))
        fa = [
            b.smem_load_vN(lds_a, b.add(a_off, c(mi * 16 * tile_k)), dtype=F16, n=8)
            for mi in range(m_sub)
        ]
        fb = [
            b.smem_load_vN(lds_b, b.add(b_off, c(nj * 16 * tile_k)), dtype=F16, n=8)
            for nj in range(n_sub)
        ]
        return fa, fb

    v4 = _atom_operand_type(f8)
    v2x64 = VectorType(I64, 2)

    def halves(v):
        w = b.vec_bitcast(v, v2x64)
        return b.vec_bitcast(b.vec_extract(w, 0), v4), b.vec_bitcast(
            b.vec_extract(w, 1), v4
        )

    def mma_slab(frags, accs):
        fa, fb = frags
        ha = [halves(v) for v in fa]
        hb = [halves(v) for v in fb]
        for half in range(2):
            for mi in range(m_sub):
                for nj in range(n_sub):
                    i = mi * n_sub + nj
                    accs[i] = b.mma(op, ha[mi][half], hb[nj][half], accs[i])

    n_tiles = K_LEN // tile_k
    zero = c(0)
    tk_c = c(tile_k)
    last_k = c(K_LEN - tile_k)
    zero_acc = b.zero_vec(F32, 4)
    acc_init = [(f"acc{i}", zero_acc) for i in range(m_sub * n_sub)]
    n_acc = m_sub * n_sub
    n_frag = m_sub + n_sub

    if schedule == "simple":
        lds_store(global_load(zero), zero)
        b.sync_lds_only()
        outer = b.scf_for_iter(zero, c(n_tiles * tile_k), tk_c, acc_init, iv_name="k")
        with outer as (kiv, acc_vals):
            ki = b.div(kiv, tk_c)
            cur = b.mod(ki, c(2))
            oth = b.sub(c(1), cur)
            pf = global_load(
                zero if "kfix" in ablate else b.smin(b.add(kiv, tk_c), last_k)
            )
            if fence:
                b.sched_barrier(0)
            frags = lds_read(cur)
            accs = list(acc_vals)
            if prio:
                b.s_setprio(prio)
            mma_slab(frags, accs)
            if prio:
                b.s_setprio(0)
            if fence:
                b.sched_barrier(0)
            lds_store(pf, oth)
            b.sync_lds_only()
            b.scf_yield(*accs)
    elif schedule == "pipe":
        if n_tiles < 2:
            raise ValueError("schedule='pipe' needs K >= 64")

        def fence_():
            b.sched_barrier(0)

        def spread(mfmas, others, first, last):
            """Run `mfmas` (thunks) and place each of `others` evenly in MFMA slots first..last."""
            slots = {}
            if others:
                step = max(1, (last - first) // len(others))
                for j, o in enumerate(others):
                    slots.setdefault(min(first + j * step, len(mfmas) - 1), []).append(
                        o
                    )
            for n, m in enumerate(mfmas):
                m()
                for o in slots.get(n, []):
                    fence_()
                    o()
                    fence_()

        # Prologue: slab 0 -> LDS 0, slab 1 in registers, K group 0 frags of slab 0 in registers.
        depth_ = depth
        lds_store(global_load(zero), zero)
        queue = [
            global_load(b.smin(c((d + 1) * tile_k), last_k)) for d in range(depth_)
        ]
        b.sync_lds_only()
        f0 = lds_read(zero)
        carried = (
            [(f"fa{i}", v) for i, v in enumerate(f0[0])]
            + [(f"fb{j}", v) for j, v in enumerate(f0[1])]
            + [(f"r{d}_{i}", v) for d, r in enumerate(queue) for i, v in enumerate(r)]
        )
        outer = b.scf_for_iter(
            zero, c(n_tiles * tile_k), tk_c, acc_init + carried, iv_name="k"
        )
        with outer as (kiv, state):
            accs = list(state[:n_acc])
            fa = list(state[n_acc : n_acc + m_sub])
            fb = list(state[n_acc + m_sub : n_acc + n_frag])
            flat = list(state[n_acc + n_frag :])
            n_r = len(ld_plan)
            queue = [flat[d * n_r : (d + 1) * n_r] for d in range(depth_)]
            r1 = queue[0]
            ki = b.div(kiv, tk_c)
            cur = b.mod(ki, c(2))
            oth = b.sub(c(1), cur)
            pf2 = global_load(
                zero
                if "kfix" in ablate
                else b.smin(b.add(kiv, c((depth_ + 1) * tile_k)), last_k)
            )
            fence_()
            ha = [halves(v) for v in fa]
            hb = [halves(v) for v in fb]

            def mfma_thunks(half):
                def mk(mi, nj):
                    def run():
                        if "nomfma" in ablate and mi > 0:
                            return
                        i = mi * n_sub + nj
                        accs[i] = b.mma(op, ha[mi][half], hb[nj][half], accs[i])

                    return run

                return [mk(mi, nj) for mi in range(m_sub) for nj in range(n_sub)]

            part1, part2 = mfma_thunks(0), mfma_thunks(1)
            # Part 1: MFMAs of K half 0 while the registers of slab ki+1 go to the other LDS slot.
            stores = []
            a_off = b.mul(oth, c(a_stage))
            b_off = b.mul(oth, c(b_stage))
            for entry, v in zip(ld_plan, r1):

                def mk_store(entry=entry, v=v):
                    def run():
                        which = entry[2]
                        b.smem_store_vN(
                            lds_a if which == 0 else lds_b,
                            [store_index(entry, a_off if which == 0 else b_off)],
                            v,
                            8,
                        )

                    return run

                stores.append(mk_store())
            spread(part1, stores, 1, max(2, len(part1) // 2))
            fence_()
            b.sync_lds_only()
            fence_()
            # Part 2: MFMAs of K half 1 while the next slab's fragments are read from the other slot.
            nxt = {}
            reads = []
            ra = b.add(rd_a, b.mul(oth, c(a_stage)))
            rb = b.add(rd_b, b.mul(oth, c(b_stage)))
            nxt_a = [None] * m_sub
            nxt_b = [None] * n_sub
            order = []
            for i in range(max(m_sub, n_sub)):
                if i < m_sub:
                    order.append(("a", i))
                if i < n_sub:
                    order.append(("b", i))
            for kind, i in order:

                def mk_read(kind=kind, i=i):
                    def run():
                        if kind == "a":
                            nxt_a[i] = b.smem_load_vN(
                                lds_a, b.add(ra, c(i * 16 * tile_k)), dtype=F16, n=8
                            )
                        else:
                            nxt_b[i] = b.smem_load_vN(
                                lds_b, b.add(rb, c(i * 16 * tile_k)), dtype=F16, n=8
                            )

                    return run

                reads.append(mk_read())
            spread(part2, reads, 0, max(1, len(part2) - 4))
            b.scf_yield(
                *accs, *nxt_a, *nxt_b, *[v for r in queue[1:] + [pf2] for v in r]
            )
    else:
        raise ValueError(f"unknown schedule {schedule!r}")

    # Epilogue: lane holds rows 4*(l//16)..+3 of column l%16 of each 16x16 atom. C is M-contiguous.
    from rocke.core.ir import TemporalHint  # noqa: F401

    m_lane = b.add(b.add(m_macro, b.mul(wm, c(warp_m))), b.mul(g, c(4)))
    n_lane = b.add(b.add(n_macro, b.mul(wn, c(warp_n))), r16)
    base = b.add(b.mul(n_lane, c(M_LEN)), m_lane)
    res = list(outer.results)
    for mi in range(m_sub):
        for nj in range(n_sub):

            def store(mi=mi, nj=nj):
                v = b.vec_cast_f32_to(res[mi * n_sub + nj], F16)
                b.global_store_vN(
                    c_ptr, b.add(base, c(nj * 16 * M_LEN + mi * 16)), v, 4, align=8
                )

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


@checked_budget
def build_gfx942_gemm_k64(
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
    b = IRBuilder(
        f"tiling_gemm_gfx942_k64_{tile_m}x{tile_n}_w{waves_m}x{waves_n}_{arch}"
    )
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

    lrow = b.div(tid, c(cpr))
    c8 = b.mod(tid, c(cpr))
    swz = b.xor(c8, b.mod(lrow, c(8)))
    rsrc_a = b.buffer_rsrc(a_ptr, c(M_LEN * K_LEN * 2))
    rsrc_b = b.buffer_rsrc(b_ptr, c(N_LEN * K_LEN * 2))
    st_lane = b.add(b.mul(lrow, c(tile_k)), b.mul(swz, c(8)))
    ld_plan = []  # (rsrc, voff, which, pass, store_index)
    big = c(0x7FFFF000)  # out-of-bounds buffer offset: the load returns zeros
    for rsrc, macro, n_ld, rows_tile, which in (
        (rsrc_a, m_macro, n_ld_a, tile_m, 0),
        (rsrc_b, n_macro, n_ld_b, tile_n, 1),
    ):
        base = b.add(b.mul(b.add(macro, lrow), c(K_LEN * 2)), b.mul(c8, c(16)))
        for p in range(n_ld):
            voff = b.add(base, c(p * rows_per_pass * K_LEN * 2))
            idx = b.add(st_lane, c(p * rows_per_pass * tile_k))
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
        phys = b.xor(b.add(g, c(4 * half)), b.mod(r16, c(8)))
        lane_off = b.add(b.mul(r16, c(tile_k)), b.mul(phys, c(8)))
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
                        lds_a, b.add(rd[half][0], c(i * 16 * tile_k)), dtype=F16, n=8
                    )
                else:
                    out_b[i] = b.smem_load_vN(
                        lds,
                        b.add(rd[half][1], c(b_base + i * 16 * tile_k)),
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
            b.sched_barrier(0)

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
    b.sync_lds_only()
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
            b.sync_lds_only()  # barrier 1: slab s fully read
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
            b.sync_lds_only()  # barrier 2: slab s+1 in LDS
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
            b.sync_lds_only()  # the previous reads of LDS are done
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
            b.sync_lds_only()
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


# (tile_m, tile_n, waves_m, waves_n, tile_k, depth, min_k, TFLOPS with every CU busy). The numbers
# come from 4096^3 (256x224), 5120^3 (256x192), 6144^3 (256x256), 4608x4608x4096 (192x192), 3072^3
# (256x128), 2560^3 (192x128, 128x192), 2048^3 (128x128, 128x112, 128x64), 1536^3 (128x64 tk128),
# 1024^3 and 1024x1024x4096 (64x64) on MI300X, divided by the CU utilization of
# that shape. `tile_k=128` needs K % 128 == 0. rocBLAS picks the same tile shapes.
_GFX942_TILES = (
    (256, 256, 4, 2, 64, 1, 0, 665.0),
    (256, 224, 4, 2, 64, 1, 0, 625.0),
    (256, 192, 4, 2, 64, 1, 0, 613.0),
    (192, 192, 4, 2, 64, 2, 0, 586.0),
    (256, 128, 4, 2, 64, 2, 0, 530.0),
    (192, 128, 4, 2, 64, 2, 0, 517.0),
    (128, 192, 2, 2, 64, 2, 0, 492.0),
    (128, 128, 4, 2, 64, 2, 0, 455.0),
    (128, 112, 4, 1, 128, 1, 0, 435.0),
    (128, 112, 4, 1, 64, 2, 0, 385.0),
    (128, 64, 2, 2, 64, 2, 0, 300.0),
    (128, 64, 2, 2, 128, 1, 0, 359.0),
    (64, 64, 2, 2, 128, 2, 2048, 314.0),
    (64, 64, 2, 2, 128, 1, 0, 282.0),
    (64, 64, 2, 2, 64, 1, 0, 270.0),
)
_GFX942_CUS = 304


def select_config_gfx942(M: int, N: int, K: int) -> dict:
    """Pick builder options for a row-major `C[M, N] = A[M, K] @ B[N, K]^T` on gfx942.

    The returned dict feeds `run_general(..., **cfg)`. The tile sizes follow the kernel convention:
    `tile_m` tiles the original N axis and `tile_n` tiles the original M axis (operands are swapped).
    Each candidate tile scores `base TFLOPS * CU utilization`. The utilization is the share of the
    CU slots that hold work after rounding the tile count up to whole rounds of 304 CTAs, times the
    share of the padded tile area that holds real outputs.
    """
    if M % 16 or N % 16 or K % 64 or K < 128:
        # Ragged edges: the register-staged general kernel (no 16 B row alignment needed).
        return {
            "tile_m": 256,
            "tile_n": 128,
            "tile_k": 32,
            "waves_m": 4,
            "waves_n": 2,
            "atom": (16, 16, 16),
        }
    best = None
    for tile_m, tile_n, waves_m, waves_n, tile_k, depth, min_k, base in _GFX942_TILES:
        if K < min_k or K % tile_k or K < 2 * tile_k:
            continue
        tiles = -(-N // tile_m) * -(-M // tile_n)
        rounds = -(-tiles // _GFX942_CUS)
        util = tiles / (rounds * _GFX942_CUS) * (M * N) / (tiles * tile_m * tile_n)
        score = base * util
        if best is None or score > best[0]:
            best = (score, tile_m, tile_n, waves_m, waves_n, tile_k, depth)
    _, tile_m, tile_n, waves_m, waves_n, tile_k, depth = best
    group_m = (
        2
        if (tile_m, tile_n) == (256, 224) and M * N <= 5120 * 5120
        else 4 if tile_m >= 256 else 8
    )
    if (tile_m, tile_n) == (256, 192):
        group_m = 8
    return {
        "k64": True,
        "ld_span": 0.9,
        "epilogue": "lds",
        "tile_m": tile_m,
        "tile_n": tile_n,
        "waves_m": waves_m,
        "waves_n": waves_n,
        "tile_k": tile_k,
        "depth": depth,
        "group_m": group_m,
    }


def build_gfx942_gemm_f8(
    M_LEN: int, N_LEN: int, K_LEN: int, *, k64: bool = True, tile_k: int = 128, **cfg
):
    """f8 GEMM for gfx942 (`v_mfma_f32_16x16x32_fp8_fp8`, E4M3 FNUZ data, f16 output).

    `K_LEN` and `tile_k` count f8 elements. An f8 element is one byte, so the f16 kernels see
    `K_LEN / 2` and `tile_k / 2` view elements. The byte layout, the XOR swizzle and the LDS
    reads are the f16 ones. One `ds_read_b128` feeds two f8 MFMAs of K = 32, as in f16.
    `tile_k = 64` is the f8 size of the 32-element f16 slab (`k64=False`).
    """
    if K_LEN % 2 or tile_k % 2:
        raise ValueError("K and tile_k must be even")
    if k64:
        return build_gfx942_gemm_k64(
            M_LEN, N_LEN, K_LEN // 2, tile_k=tile_k // 2, f8=True, **cfg
        )
    if tile_k != 2 * SLAB_K:
        raise ValueError(f"tile_k must be {2 * SLAB_K} when k64=False -- {tile_k}")
    return build_gfx942_gemm(M_LEN, N_LEN, K_LEN // 2, f8=True, **cfg)


def e4m3fnuz_table():
    """Value of each E4M3 FNUZ byte (bias 8, no infinity, 0x80 is NaN)."""
    import numpy as np

    t = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign, exp, man = code >> 7, (code >> 3) & 15, code & 7
        if exp == 0:
            val = man / 8.0 * 2.0**-7
        else:
            val = (1 + man / 8.0) * 2.0 ** (exp - 8)
        t[code] = -val if sign else val
    t[0x80] = np.nan
    return t


def encode_e4m3fnuz(values):
    """Encode exactly representable float values as E4M3 FNUZ bytes (nearest code)."""
    import numpy as np

    t = e4m3fnuz_table()
    ok = np.where(np.isnan(t), np.inf, t)
    flat = values.reshape(-1).astype(np.float32)
    idx = np.abs(flat[:, None] - ok[None, :]).argmin(axis=1)
    return idx.astype(np.uint8).reshape(values.shape)


def run_gfx942_f8(
    M: int,
    N: int,
    K: int,
    *,
    verify: bool = True,
    bench: bool = False,
    seed: int = 0,
    auto: bool = False,
    **cfg,
) -> dict:
    """Row-major `C[M, N] = A[M, K] @ B[N, K]^T` (E4M3 FNUZ in, f16 out) through the swapped-operand kernel."""
    import numpy as np
    from rocke.helpers.compile import compile_kernel
    from rocke.helpers.spec import SignatureBuilder
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.host_buffers import as_u8_buffer
    from rocke.runtime.launcher import (
        DeviceMem,
        KernelLauncher,
        LaunchConfig,
        StreamConfig,
        launch_kernel,
        make_kernel,
        synchronize_and_release,
        wait_stream_and_release,
    )

    if auto:
        cfg = {**select_config_gfx942_f8(M, N, K), **cfg}
    tile_m, tile_n = cfg.get("tile_m", 256), cfg.get("tile_n", 224)
    waves_m, waves_n = cfg.get("waves_m", 2), cfg.get("waves_n", 2)
    kernel, mma = build_gfx942_gemm_f8(N, M, K, **cfg)
    art = compile_kernel(kernel, arch="gfx942")
    sig = (
        SignatureBuilder()
        .ptr("A", "f16")
        .ptr("B", "f16")
        .ptr("C", "f16")
        .scalar("M", "i32")
        .scalar("N", "i32")
        .scalar("K", "i32")
        .build()
    )
    launcher = KernelLauncher(
        hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig
    )
    rng = np.random.default_rng(seed)
    if verify == "random":
        # Random finite codes: the f32 sum order differs from numpy, so the check has a tolerance.
        t = e4m3fnuz_table()
        good = np.array(
            [i for i in range(256) if i != 0x80 and abs(t[i]) <= 1.0], dtype=np.uint8
        )
        a = rng.choice(good, size=(M, K))
        bm = rng.choice(good, size=(N, K))
    elif verify:
        a = encode_e4m3fnuz(rng.integers(-3, 4, size=(M, K)).astype(np.float32))
        bm = encode_e4m3fnuz(rng.integers(-3, 4, size=(N, K)).astype(np.float32))
    else:
        a = rng.integers(0, 120, size=(M, K)).astype(np.uint8)
        bm = rng.integers(0, 120, size=(N, K)).astype(np.uint8)
    c = np.zeros((M, N), dtype=np.float16)
    rt = Runtime()
    a_dev, b_dev, c_dev = (DeviceMem(x.nbytes) for x in (a, bm, c))
    for dev, host in ((a_dev, a), (b_dev, bm), (c_dev, c)):
        rt.memcpy_h2d(dev.ptr(), as_u8_buffer(host), host.nbytes)
    values = {"A": b_dev, "B": a_dev, "C": c_dev, "M": N, "N": M, "K": K}
    grid = (-(-M // tile_n), -(-N // tile_m), 1)
    block = (mma.wave_size * waves_m * waves_n, 1, 1)
    out: dict = {"shape": (M, N, K), "cfg": cfg}
    if verify:
        launcher(values, config=LaunchConfig(grid=grid, block=block))
        synchronize_and_release()
        rt.memcpy_d2h(as_u8_buffer(c), c_dev.ptr(), c.nbytes)
        t = e4m3fnuz_table()
        ref = t[a].astype(np.float64) @ t[bm].astype(np.float64).T
        diff = np.abs(c.astype(np.float64) - ref)
        out["max_abs_diff"] = float(diff.max())
        out["max_rel_diff"] = float((diff / np.maximum(np.abs(ref), 1e-3)).max())
    if bench:
        est_ms = 2.0 * M * N * K / 1.0e15 * 1e3
        cold = int(min(20000, max(10, 800 / est_ms)))
        rep = int(min(5000, max(20, 300 / est_ms)))
        closure = make_kernel(launcher, values, grid, block)
        ms = launch_kernel(
            StreamConfig(
                time_kernel=True, cold_niters=cold, nrepeat=rep, is_gpu_timer=True
            ),
            closure,
        )
        wait_stream_and_release()
        out["ms"] = ms
        out["tflops"] = 2.0 * M * N * K / (ms * 1e-3) / 1e12
    return out


def select_config_gfx942_f8(M: int, N: int, K: int) -> dict:
    """Builder options for a row-major f8 `C[M, N] = A[M, K] @ B[N, K]^T` on gfx942.

    The f8 kernel is the f16 kernel on a byte view (`K / 2` view elements), so the f16 tile table
    applies. `tile_k` doubles because it counts f8 elements. K must be a multiple of 128.
    """
    if M % 16 or N % 16 or K % 128 or K < 256:
        raise ValueError(
            f"f8 kernel needs M, N % 16 == 0 and K % 128 == 0, K >= 256 -- {(M, N, K)}"
        )
    cfg = select_config_gfx942(M, N, K // 2)
    if not cfg.get("k64"):
        raise ValueError(f"no f8 config for {(M, N, K)}")
    cfg.pop("k64")
    cfg["tile_k"] *= 2
    return cfg
