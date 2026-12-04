# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""General f16 -> f32 -> f16 GEMM built from the tiling primitives (AICK-3463).

Kernel convention: A `(M, K)` K-contiguous, B `(N, K)` K-contiguous, C `(M, N)` M-contiguous.
To produce a row-major `C[m, n]` (N-contiguous), call the kernel with the operands swapped:
kernel-A = original B, kernel-B = original A. The kernel then writes `C^T`, which is the
row-major original C.

Design:
  * The wave tile uses `TileMma` descriptors, so the atom shape is a parameter (`atom`).
  * A CTA of `waves_m x waves_n` waves loads one `tile_m x tile_n x tile_k` slab per step.
  * Global -> register -> LDS (K-contiguous, padded rows) -> register -> MFMA.
  * LDS holds two buffers. The next slab goes to the buffer that the MFMA does not read.
  * M, N and K may be ragged. Windows clip against the tensor lengths (zero-pad load, drop store).
"""

from __future__ import annotations

from rocke.tiling.budget import checked_budget

import numpy as np

from .. import (
    TileMma,
    Tiling,
    fill_fragment,
    lds_element_span,
    load_fragment,
    make_fragment,
    make_tensor_desc,
    make_tile_desc,
    make_window,
    store_fragment,
)
from ..scheduling import InstrClass

VECTOR_ELEMS = 8  # f16 elements per 16-byte global/LDS access


def _coop_load_desc(tile_free: int, tile_k: int, n_waves: int):
    """Block-wide cooperative load descriptor: K-contiguous, 16 bytes per lane."""
    band = tile_free // n_waves
    k_lanes = tile_k // VECTOR_ELEMS
    free_lanes = 64 // k_lanes
    repeat = band // free_lanes
    if band % free_lanes or repeat < 1:
        raise ValueError(
            f"cooperative band does not fit the wave -- tile_free={tile_free}, "
            f"tile_k={tile_k}, n_waves={n_waves}, expected band % {free_lanes} == 0"
        )
    return make_tile_desc(
        shape=[tile_free, tile_k],
        thread_tile=[1, VECTOR_ELEMS],
        thread_dist=[free_lanes, k_lanes],
        thread_order=[0, 1],
        block_repeat=[repeat, 1],
        wave_dist=[n_waves, 1],
        wave_size=64,
    )


@checked_budget
def build_general_gemm(
    M_LEN: int,
    N_LEN: int,
    K_LEN: int,
    *,
    arch: str = "gfx950",
    tile_m: int = 128,
    tile_n: int = 128,
    tile_k: int = 64,
    waves_m: int = 2,
    waves_n: int = 2,
    atom: tuple[int, int, int] = (16, 16, 32),
    lds_pad: int = 8,
    k_chunk: int | None = None,
    sched: str = "none",
    mac_prio: int = 0,
    lds_swizzle: bool = False,
    lda: int | None = None,
    ldb: int | None = None,
    ldc: int | None = None,
):
    """Build the kernel. Returns `(kernel, mma)`."""
    from rocke.core.ir import F16, F32, I32, IRBuilder, PtrType

    n_waves = waves_m * waves_n
    if tile_m % waves_m or tile_n % waves_n:
        raise ValueError(
            f"macro tile must divide by the wave grid -- {tile_m}x{tile_n} / {waves_m}x{waves_n}"
        )
    warp_m, warp_n = tile_m // waves_m, tile_n // waves_n
    if tile_m % n_waves or tile_n % n_waves:
        raise ValueError(f"tile must divide by n_waves={n_waves}")

    # The MFMA consumes the slab in K chunks. The reads of chunk c+1 overlap the MFMAs of chunk c.
    k_chunk = k_chunk if k_chunk is not None else atom[2]
    if tile_k % k_chunk or k_chunk % atom[2]:
        raise ValueError(
            f"k_chunk must divide tile_k and be a multiple of atom K -- {k_chunk=}"
        )
    n_chunks = tile_k // k_chunk
    mma = TileMma(
        (warp_m, warp_n, k_chunk),
        a=F16,
        b=F16,
        c=F32,
        target=arch,
        tiling=Tiling(atom_shape=atom),
    )

    b = IRBuilder(
        f"tiling_gemm_general_{tile_m}x{tile_n}x{tile_k}_w{waves_m}x{waves_n}"
        f"_a{atom[0]}x{atom[1]}x{atom[2]}_{arch}"
    )
    b.kernel.attrs["max_workgroup_size"] = mma.wave_size * n_waves

    a_ptr = b.param("A", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    b_ptr = b.param("B", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    c_ptr = b.param("C", PtrType(F16, "global"), noalias=True, writeonly=True, align=16)
    b.param("M", I32)
    b.param("N", I32)
    b.param("K", I32)

    tid = b.thread_id_x()
    wave = b.div(tid, b.const_i32(64))
    wm = b.div(wave, b.const_i32(waves_n))
    wn = b.mod(wave, b.const_i32(waves_n))
    m_macro = b.mul(b.block_id_y(), b.const_i32(tile_m))
    n_macro = b.mul(b.block_id_x(), b.const_i32(tile_n))

    lda = lda if lda is not None else K_LEN
    ldb = ldb if ldb is not None else K_LEN
    ldc = ldc if ldc is not None else M_LEN
    a_td = make_tensor_desc((M_LEN, K_LEN), (lda, 1), F16)
    b_td = make_tensor_desc((N_LEN, K_LEN), (ldb, 1), F16)
    c_td = make_tensor_desc((N_LEN, M_LEN), (ldc, 1), F16).permute([1, 0])  # (M, N)

    a_desc, b_desc, c_desc = mma.a_desc, mma.b_desc, mma.c_desc
    a_coop = _coop_load_desc(tile_m, tile_k, n_waves)
    b_coop = _coop_load_desc(tile_n, tile_k, n_waves)

    # LDS: two K-contiguous buffers per operand, rows padded to de-alias banks.
    row_stride = tile_k + lds_pad
    lds_a_td = make_tensor_desc((2 * tile_m, tile_k), (row_stride, 1), F16)
    lds_b_td = make_tensor_desc((2 * tile_n, tile_k), (row_stride, 1), F16)
    lds_a = b.smem_alloc(
        lds_a_td.dtype, [lds_element_span(lds_a_td, lds_swizzle)], name_hint="lds_a"
    )
    lds_b = b.smem_alloc(
        lds_b_td.dtype, [lds_element_span(lds_b_td, lds_swizzle)], name_hint="lds_b"
    )

    zero = b.const_i32(0)
    tile_m_c, tile_n_c = b.const_i32(tile_m), b.const_i32(tile_n)
    warp_m_c, warp_n_c = b.const_i32(warp_m), b.const_i32(warp_n)
    tk_c = b.const_i32(tile_k)

    def global_load(kb):
        return (
            load_fragment(b, a_ptr, make_window(a_td, (m_macro, kb)), a_coop, tid),
            load_fragment(b, b_ptr, make_window(b_td, (n_macro, kb)), b_coop, tid),
        )

    def lds_store(frags, row_a, row_b):
        store_fragment(
            b,
            lds_a,
            make_window(lds_a_td, (row_a, zero)),
            frags[0],
            tid,
            lds_swizzle=lds_swizzle,
        )
        store_fragment(
            b,
            lds_b,
            make_window(lds_b_td, (row_b, zero)),
            frags[1],
            tid,
            lds_swizzle=lds_swizzle,
        )

    def lds_read(row_a, row_b, chunk):
        k0 = b.const_i32(chunk * k_chunk)
        fa = load_fragment(
            b,
            lds_a,
            make_window(lds_a_td, (b.add(row_a, b.mul(wm, warp_m_c)), k0)),
            a_desc,
            tid,
            lds_swizzle=lds_swizzle,
        )
        fb = load_fragment(
            b,
            lds_b,
            make_window(lds_b_td, (b.add(row_b, b.mul(wn, warp_n_c)), k0)),
            b_desc,
            tid,
            lds_swizzle=lds_swizzle,
        )
        return fa, fb

    def mma_slab(row_a, row_b, acc):
        """MFMA over one LDS slab; read chunk c+1 before the MFMAs of chunk c."""
        cur = lds_read(row_a, row_b, 0)
        for chunk in range(n_chunks):
            nxt = lds_read(row_a, row_b, chunk + 1) if chunk + 1 < n_chunks else None
            acc = mma(b, cur[0], cur[1], acc)
            cur = nxt
        return acc

    n_mfma = (warp_m // atom[0]) * (warp_n // atom[1]) * (tile_k // atom[2])
    n_dsr = (warp_m + warp_n) * tile_k // 64 // VECTOR_ELEMS
    n_vmem = (tile_m + tile_n) * tile_k // (64 * n_waves) // VECTOR_ELEMS
    n_dsw = n_vmem

    def pin_schedule():
        """Interleave MFMA with DS read, global load and DS write (sched_group_barrier)."""
        if sched == "none":
            return
        if sched.startswith("iglp"):
            b.iglp_opt(int(sched[4:]))
            return
        slots = [InstrClass.DS_READ] * n_dsr + [InstrClass.VMEM_READ] * n_vmem
        if sched == "cadence_w":  # DS writes spread too
            slots += [InstrClass.DS_WRITE] * n_dsw
        per = max(1, n_mfma // max(1, len(slots)))
        left = n_mfma
        for cls in slots:
            b.sched_group_barrier(int(cls), 1, 0)
            take = min(per, left)
            if take:
                b.sched_group_barrier(int(InstrClass.MFMA), take, 0)
                left -= take
        if left:
            b.sched_group_barrier(int(InstrClass.MFMA), left, 0)
        if sched != "cadence_w":
            b.sched_group_barrier(int(InstrClass.DS_WRITE), n_dsw, 0)

    n_tiles = -(-K_LEN // tile_k)
    accumulator = make_fragment(c_desc, F32)
    fill_fragment(b, accumulator, 0)

    lds_store(global_load(zero), zero, zero)  # prologue: slab 0 -> buffer 0
    b.sync_lds_only()

    if n_tiles > 1:
        outer = b.scf_for_iter(
            b.const_i32(0),
            b.const_i32((n_tiles - 1) * tile_k),
            tk_c,
            [("acc", accumulator.value)],
            iv_name="k",
        )
        with outer as (kiv, (acc_val,)):
            ki = b.div(kiv, tk_c)
            cur = b.mod(ki, b.const_i32(2))
            oth = b.sub(b.const_i32(1), cur)
            pf = global_load(b.add(kiv, tk_c))  # slab ki+1 in flight
            if mac_prio:
                b.s_setprio(mac_prio)
            acc = mma_slab(
                b.mul(cur, tile_m_c),
                b.mul(cur, tile_n_c),
                make_fragment(c_desc, F32, acc_val),
            )
            if mac_prio:
                b.s_setprio(0)
            lds_store(pf, b.mul(oth, tile_m_c), b.mul(oth, tile_n_c))
            pin_schedule()
            b.sync_lds_only()
            b.scf_yield(acc.value)
        accumulator = make_fragment(c_desc, F32, outer.results[0])

    last = (n_tiles - 1) % 2
    accumulator = mma_slab(
        b.const_i32(last * tile_m), b.const_i32(last * tile_n), accumulator
    )

    c_win = make_window(
        c_td,
        (
            b.add(m_macro, b.mul(wm, warp_m_c)),
            b.add(n_macro, b.mul(wn, warp_n_c)),
        ),
    )
    store_fragment(b, c_ptr, c_win, accumulator, tid)
    b.ret()
    return b.kernel, mma


def _swizzled_lds_reader(
    b,
    lds,
    desc,
    tid,
    *,
    row_elems: int,
    row_shift: int = 0,
    row_mod: int = 8,
    perm_rows: bool = False,
    group_k: int = 0,
    group_stride: int = 0,
    swz_mul: int = 1,
):
    """Reader for an XOR-swizzled, K-contiguous LDS tile. Returns `read(origin_elems, k_offset)`.

    Element `(row, k)` lives at `row * row_elems + (k ^ (((row >> row_shift) % row_mod) << 3))`
    (16-byte blocks move). Register row deltas are multiples of 8, so every register run of a
    lane shares the swizzle. The lane-only index parts are emitted once. Each run then adds a
    compile-time offset. `read` returns `{(row_delta, k_delta): <8 x f16>}`, one ds_read_b128 each.
    `origin_elems` is the uniform `origin_row * row_elems` term; the origin row is a multiple of 16.
    """
    from rocke.core.ir import F16

    from ..emit import (
        _register_coord_offsets,
        emit_coordinates_for_register,
        emit_lane_contributors,
    )

    layout = desc.layout
    row0, k0 = emit_coordinates_for_register(
        b, layout, emit_lane_contributors(b, layout, tid), 0
    )
    if perm_rows:
        # Swap bits 2 and 3 of the row inside each 16-row atom. The C rows of an atom then come
        # out so that one permlane32_swap gives each lane 8 consecutive rows (see `_wide_store`).
        r16 = b.mod(row0, b.const_i32(16))
        r16p = b.add(
            b.add(
                b.mod(r16, b.const_i32(4)),
                b.mul(b.div(r16, b.const_i32(8)), b.const_i32(4)),
            ),
            b.mul(b.mod(b.div(r16, b.const_i32(4)), b.const_i32(2)), b.const_i32(8)),
        )
        row0 = b.add(b.sub(row0, r16), r16p)
    low = b.div(row0, b.const_i32(1 << row_shift)) if row_shift else row0
    swz = b.shl(
        b.mul(b.mod(low, b.const_i32(row_mod)), b.const_i32(swz_mul)), b.const_i32(3)
    )
    runs = []
    for register in range(0, desc.register_count, VECTOR_ELEMS):
        drow, dk = _register_coord_offsets(layout, register)
        if drow % 8:
            raise ValueError(f"register row delta must be a multiple of 8 -- {drow=}")
        for i in range(1, VECTOR_ELEMS):
            if _register_coord_offsets(layout, register + i) != (drow, dk + i):
                raise ValueError("register run is not 8 contiguous K elements")
        runs.append((drow, dk))
    lane_base = {}
    for _, dk in runs:
        if dk not in lane_base:
            if group_k:
                # K-grouped layout: K group g = dk // group_k is its own [rows][group_k] region.
                k_swz = b.xor(b.add(k0, b.const_i32(dk % group_k)), swz)
                lane_base[dk] = b.add(
                    b.add(b.mul(row0, b.const_i32(row_elems)), k_swz),
                    b.const_i32((dk // group_k) * group_stride),
                )
            else:
                k_swz = b.xor(b.add(k0, b.const_i32(dk)), swz)
                lane_base[dk] = b.add(b.mul(row0, b.const_i32(row_elems)), k_swz)

    def read(origin_elems, select=None):
        """ds_read the runs `select(row_delta, k_delta)` accepts (all runs when None)."""
        pieces = {}
        for drow, dk in runs:
            if select is not None and not select(drow, dk):
                continue
            index = b.add(
                b.add(lane_base[dk], origin_elems), b.const_i32(drow * row_elems)
            )
            pieces[(drow, dk)] = b.smem_load_vN(lds, index, dtype=F16, n=VECTOR_ELEMS)
        return pieces

    return read


def _concat_all(b, pieces):
    """Balanced `vec_concat` of a list of vectors."""
    pieces = list(pieces)
    while len(pieces) > 1:
        pieces = [
            b.vec_concat(pieces[i], pieces[i + 1]) if i + 1 < len(pieces) else pieces[i]
            for i in range(0, len(pieces), 2)
        ]
    return pieces[0]


@checked_budget
def build_dma_gemm(
    M_LEN: int,
    N_LEN: int,
    K_LEN: int,
    *,
    arch: str = "gfx950",
    tile_m: int = 256,
    tile_n: int = 256,
    tile_k: int = 64,
    waves_m: int = 2,
    waves_n: int = 2,
    atom: tuple[int, int, int] = (16, 16, 32),
    stages: int = 2,
    group_m: int = 0,
    xcds: int = 8,
    mac_prio: int = 0,
    plr: bool = False,
    ablate: str = "",
    pace: str = "",
    strategy: str | None = None,
    coherency: int = 0,
    dma_waves: int = 0,
    pin: bool = False,
    warp_m_dma: int = 0,
    waves_per_eu: int | None = None,
    staging: str = "dma",
    order: str = "kmn",
    vgpr_form: bool = False,
    epilogue: str = "frag",
    timing_probe: bool = False,
    pingpong: bool = False,
    pp_order: str = "dma_first",
    dma_spread: float = 0.0,
    pp_dma: str = "both",
    schedule: str = "",
    agpr_alloc: tuple[int, int] | None = None,
    peel: bool = False,
):
    """Direct-to-LDS GEMM. Buffer loads (16 B per lane) fill an XOR-swizzled LDS ring.

    K must be a multiple of `tile_k`. M and N may be ragged: rows past the tensor read as 0
    (buffer bounds) and the C store drops them. Kernel convention as in `build_general_gemm`.

    Loop trip `ki`: wait for slab `ki`, barrier, issue the DMA for slab `ki + stages - 1`, read the
    slab from LDS, run every MFMA of the slab. Each atom keeps its own accumulator value.
    """
    from rocke.core.ir import F16, F32, I32, I64, IRBuilder, PtrType

    if K_LEN % tile_k:
        raise ValueError(
            f"build_dma_gemm needs K % tile_k == 0 -- K={K_LEN}, tile_k={tile_k}"
        )
    if tile_k not in (32, 64):
        raise ValueError(f"tile_k must be 32 or 64 -- tile_k={tile_k}")
    if stages < 2:
        raise ValueError(f"stages must be >= 2 -- stages={stages}")
    n_waves = waves_m * waves_n
    warp_m, warp_n = tile_m // waves_m, tile_n // waves_n
    atom_m, atom_n, atom_k = atom
    if warp_m % atom_m or warp_n % atom_n or tile_k % atom_k:
        raise ValueError(
            f"wave tile must be a multiple of the atom -- {warp_m}x{warp_n}x{tile_k}"
        )
    row_bytes = tile_k * 2
    rows_per_dma = 64 * 16 // row_bytes  # rows one wave-wide DMA covers (8 or 16)
    chunks_per_row = row_bytes // 16
    for tile in (tile_m, tile_n):
        if tile % (rows_per_dma * n_waves):
            raise ValueError(
                f"tile must divide by {rows_per_dma * n_waves} -- tile={tile}"
            )
    dma_waves = dma_waves or n_waves  # waves that issue the DMA ops
    if tile_m % (rows_per_dma * dma_waves) or tile_n % (rows_per_dma * dma_waves):
        raise ValueError(f"dma_waves={dma_waves} does not divide the tile rows")
    dma_a = tile_m // rows_per_dma // dma_waves  # DMA ops per issuing wave per slab
    dma_b = tile_n // rows_per_dma // dma_waves
    dma_per_slab = dma_a + dma_b
    if stages * (tile_m + tile_n) * row_bytes > 160 * 1024:
        raise ValueError("LDS ring exceeds 160 KiB")
    if M_LEN * K_LEN * 2 >= 2**31 or N_LEN * K_LEN * 2 >= 2**31:
        raise ValueError("operand larger than 2 GiB")

    mma = TileMma(
        (warp_m, warp_n, tile_k),
        a=F16,
        b=F16,
        c=F32,
        target=arch,
        tiling=Tiling(atom_shape=atom),
    )
    b = IRBuilder(
        f"tiling_gemm_dma_{tile_m}x{tile_n}x{tile_k}_s{stages}_w{waves_m}x{waves_n}"
        f"_a{atom_m}x{atom_n}x{atom_k}_{arch}"
    )
    b.kernel.attrs["max_workgroup_size"] = mma.wave_size * n_waves
    if waves_per_eu is not None:
        b.kernel.attrs["waves_per_eu"] = waves_per_eu
    if strategy:
        b.kernel.attrs["scheduler_strategy"] = strategy
    if vgpr_form:
        b.kernel.attrs["mfma_vgpr_form"] = True
    if agpr_alloc is not None:
        b.kernel.attrs["agpr_alloc"] = tuple(agpr_alloc)
    a_ptr = b.param("A", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    b_ptr = b.param("B", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    c_ptr = b.param("C", PtrType(F16, "global"), noalias=True, writeonly=True, align=16)
    b.param("M", I32)
    b.param("N", I32)
    k_param = b.param("K", I32)

    tid = b.thread_id_x()
    stamps = []

    def stamp():
        if timing_probe:
            clk = b.inline_asm(
                "s_memtime $0\ns_waitcnt lgkmcnt(0)", "=s", [], I64, convergent=True
            )
            real = b.inline_asm(
                "s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s", [], I64, convergent=True
            )
            stamps.append((clk, real))

    stamp()
    wave = b.div(tid, b.const_i32(64))
    lane = b.mod(tid, b.const_i32(64))
    wm = b.div(wave, b.const_i32(waves_n))
    wn = b.mod(wave, b.const_i32(waves_n))

    tiles_n = -(-N_LEN // tile_n)
    tiles_m = -(-M_LEN // tile_m)
    if group_m:
        # Workgroup remap. Hardware deals workgroup ids to the XCDs round-robin. Give each XCD a
        # compact block of output tiles so its L2 is reused.
        total = tiles_n * tiles_m
        pid = b.add(b.mul(b.block_id_y(), b.const_i32(tiles_n)), b.block_id_x())
        if xcds > 1 and total % xcds == 0:
            pid = b.add(
                b.mul(b.mod(pid, b.const_i32(xcds)), b.const_i32(total // xcds)),
                b.div(pid, b.const_i32(xcds)),
            )
        width = group_m * tiles_n
        first_m = b.mul(b.div(pid, b.const_i32(width)), b.const_i32(group_m))
        group_rows = b.smin(b.sub(b.const_i32(tiles_m), first_m), b.const_i32(group_m))
        within = b.mod(pid, b.const_i32(width))
        tile_m_idx = b.add(first_m, b.mod(within, group_rows))
        tile_n_idx = b.div(within, group_rows)
    else:
        tile_m_idx, tile_n_idx = b.block_id_y(), b.block_id_x()
    m_macro = b.mul(tile_m_idx, b.const_i32(tile_m))
    n_macro = b.mul(tile_n_idx, b.const_i32(tile_n))

    c_td = make_tensor_desc((N_LEN, M_LEN), (M_LEN, 1), F16).permute([1, 0])
    lds_a_td = make_tensor_desc((stages * tile_m, tile_k), (tile_k, 1), F16)
    lds_b_td = make_tensor_desc((stages * tile_n, tile_k), (tile_k, 1), F16)
    lds_a = b.smem_alloc(
        lds_a_td.dtype, [lds_element_span(lds_a_td, False)], name_hint="lds_a"
    )
    lds_b = b.smem_alloc(
        lds_b_td.dtype, [lds_element_span(lds_b_td, False)], name_hint="lds_b"
    )
    a_base = b.smem_addr_of(lds_a)
    b_base = b.smem_addr_of(lds_b)

    # DMA source geometry. The slab row `r` stores logical chunk `c` at physical chunk `c ^ swz(r)`.
    row_shift, row_mod = (0, 8) if tile_k == 64 else (1, 4)
    lrow = b.div(lane, b.const_i32(chunks_per_row))
    pchunk = b.mod(lane, b.const_i32(chunks_per_row))
    low_row = b.div(lrow, b.const_i32(1 << row_shift)) if row_shift else lrow
    lchunk = b.xor(pchunk, b.mod(low_row, b.const_i32(row_mod)))
    wave_u = b.readfirstlane(wave)

    # Loop-invariant DMA plan: one buffer descriptor per operand, one per-lane byte offset and one
    # LDS destination part per DMA op. A trip adds only the K byte offset and the ring slot.
    rsrc_a = b.buffer_rsrc(a_ptr, b.const_i32(M_LEN * K_LEN * 2))
    rsrc_b = b.buffer_rsrc(b_ptr, b.const_i32(N_LEN * K_LEN * 2))
    dma_plan = []
    reg_plan = []
    for rsrc, base, macro, rows_tile, n_dma in (
        (rsrc_a, a_base, m_macro, tile_m, dma_a),
        (rsrc_b, b_base, n_macro, tile_n, dma_b),
    ):
        for j in range(n_dma):
            first_row = b.add(
                b.mul(wave, b.const_i32(n_dma * rows_per_dma)),
                b.const_i32(j * rows_per_dma),
            )
            grow = b.add(b.add(macro, first_row), lrow)
            voff = b.add(
                b.mul(grow, b.const_i32(K_LEN * 2)), b.mul(lchunk, b.const_i32(16))
            )
            lds_const = b.add(
                b.mul(wave_u, b.const_i32(n_dma * 1024)), b.const_i32(j * 1024)
            )
            dma_plan.append((rsrc, base, voff, lds_const, rows_tile))
            lds_elem = b.add(
                b.mul(b.add(first_row, lrow), b.const_i32(tile_k)),
                b.mul(pchunk, b.const_i32(8)),
            )
            reg_plan.append(
                (
                    rsrc,
                    voff,
                    lds_elem,
                    rows_tile,
                    lds_a if rows_tile == tile_m and macro is m_macro else lds_b,
                )
            )

    def dma_ops(buf, kb):
        """One closure per DMA op of this wave for the slab at K offset `kb` into ring slot `buf`."""
        soffset = b.mul(kb, b.const_i32(2))

        def make(rsrc, base, voff, lds_const, rows_tile):
            def issue():
                lds_off = b.add(
                    b.mul(buf, b.const_i32(rows_tile * row_bytes)), lds_const
                )
                dst = b.smem_ptr_add(base, b.sext(b.readfirstlane(lds_off), I64))
                b.async_buffer_load_lds(rsrc, dst, voff, soffset, 4, coherency)

            return issue

        return [make(*entry) for entry in dma_plan]

    def issue_dma(buf, kb):
        """Issue every DMA op of this wave for the slab at K offset `kb` into ring slot `buf`."""
        if dma_waves == n_waves:
            for issue in dma_ops(buf, kb):
                issue()
            return
        with b.scf_if(b.cmp_lt(wave_u, b.const_i32(dma_waves))):
            for issue in dma_ops(buf, kb):
                issue()

    zero = b.const_i32(0)
    tile_m_c, tile_n_c = b.const_i32(tile_m), b.const_i32(tile_n)
    warp_m_c, warp_n_c = b.const_i32(warp_m), b.const_i32(warp_n)
    tk_c = b.const_i32(tile_k)
    stages_c = b.const_i32(stages)
    n_tiles = K_LEN // tile_k
    last_k = b.const_i32(K_LEN - tile_k)

    if warp_m_dma:
        # Uneven split: the DMA waves own `warp_m_dma` rows each, the other waves own the rest.
        if dma_waves == n_waves or dma_waves % waves_n:
            raise ValueError(
                "warp_m_dma needs dma_waves < n_waves and a multiple of waves_n"
            )
        rows_dma, rows_cmp = dma_waves // waves_n, (n_waves - dma_waves) // waves_n
        rest = tile_m - rows_dma * warp_m_dma
        if rest % rows_cmp or (rest // rows_cmp) % atom_m or warp_m_dma % atom_m:
            raise ValueError(
                f"uneven split does not fit -- warp_m_dma={warp_m_dma}, tile_m={tile_m}"
            )
        warp_m_cmp = rest // rows_cmp

        def emit_body(warp_m_w, row_base, does_dma):
            mma_w = TileMma(
                (warp_m_w, warp_n, tile_k),
                a=F16,
                b=F16,
                c=F32,
                target=arch,
                tiling=Tiling(atom_shape=atom),
            )
            op_w = mma_w.emit_op()
            m_sub_w, n_sub_w, k_sub_w = (
                warp_m_w // atom_m,
                warp_n // atom_n,
                tile_k // atom_k,
            )
            wide_w = (
                epilogue in ("wide", "wide_nt")
                and atom == (16, 16, 32)
                and M_LEN % tile_m == 0
                and N_LEN % tile_n == 0
                and m_sub_w % 2 == 0
            )
            ra = _swizzled_lds_reader(
                b,
                lds_a,
                mma_w.a_desc,
                tid,
                row_elems=tile_k,
                row_shift=row_shift,
                row_mod=row_mod,
                perm_rows=wide_w,
            )
            rb = _swizzled_lds_reader(
                b,
                lds_b,
                mma_w.b_desc,
                tid,
                row_elems=tile_k,
                row_shift=row_shift,
                row_mod=row_mod,
            )
            tile_m_c_, tile_n_c_ = b.const_i32(tile_m), b.const_i32(tile_n)
            wn_ = b.mod(wave, b.const_i32(waves_n))
            zero_ = b.const_i32(0)
            tk_ = b.const_i32(tile_k)
            zacc = b.zero_vec(F32, atom_m * atom_n // 64)
            outer_ = b.scf_for_iter(
                zero_,
                b.const_i32(n_tiles * tile_k),
                tk_,
                [
                    (f"acc{"d" if does_dma else "c"}{i}", zacc)
                    for i in range(m_sub_w * n_sub_w)
                ],
                iv_name="kd" if does_dma else "kc",
            )
            with outer_ as (kiv, acc_vals):
                ki = b.div(kiv, tk_)
                cur = b.mod(ki, b.const_i32(stages))
                b.s_waitcnt(vmcnt=(stages - 2) * dma_per_slab)
                b.sync_lds_only()
                pending = []
                if does_dma:
                    nxt_slot = b.mod(
                        b.add(ki, b.const_i32(stages - 1)), b.const_i32(stages)
                    )
                    pending = dma_ops(
                        nxt_slot,
                        b.smin(b.add(kiv, b.const_i32((stages - 1) * tile_k)), last_k),
                    )
                    if not dma_spread:
                        for issue in pending:
                            issue()
                        pending = []
                row_a = b.mul(b.add(b.mul(cur, tile_m_c_), row_base), tk_)
                row_b = b.mul(
                    b.add(b.mul(cur, tile_n_c_), b.mul(wn_, b.const_i32(warp_n))), tk_
                )
                groups = []
                for kk in range(k_sub_w):
                    sel = lambda _d, dk, kk=kk: dk // atom_k == kk
                    pa = {d // atom_m: v for (d, _), v in ra(row_a, sel).items()}
                    pb = {d // atom_n: v for (d, _), v in rb(row_b, sel).items()}
                    groups.append(
                        (
                            [pa[i] for i in range(m_sub_w)],
                            [pb[j] for j in range(n_sub_w)],
                        )
                    )
                if mac_prio:
                    b.s_setprio(mac_prio)
                accs = list(acc_vals)
                n_mfma_w = k_sub_w * m_sub_w * n_sub_w
                per = (
                    max(1, int(n_mfma_w * dma_spread) // max(1, len(pending)))
                    if pending
                    else 0
                )
                count = 0
                for pa, pb in groups:
                    for mi in range(m_sub_w):
                        for nj in range(n_sub_w):
                            if pending and count % per == 0:
                                if pin:
                                    b.sched_barrier(0)
                                pending.pop(0)()
                                if pin:
                                    b.sched_barrier(0)
                            i = mi * n_sub_w + nj
                            accs[i] = b.mma(op_w, pa[mi], pb[nj], accs[i])
                            count += 1
                while pending:
                    pending.pop(0)()
                if mac_prio:
                    b.s_setprio(0)
                b.scf_yield(*accs)
            b.s_waitcnt(vmcnt=0)
            m0_ = b.add(m_macro, row_base)
            n0_ = b.add(n_macro, b.mul(wn_, b.const_i32(warp_n)))
            if wide_w:
                _wide_store(
                    b,
                    list(outer_.results),
                    c_ptr,
                    lane,
                    m0=m0_,
                    n0=n0_,
                    m_sub=m_sub_w,
                    n_sub=n_sub_w,
                    ld=M_LEN,
                    streaming=epilogue == "wide_nt",
                    probe="nostore" in ablate,
                    k_param=k_param,
                )
            else:
                acc_frag = make_fragment(
                    mma_w.c_desc, F32, _concat_all(b, list(outer_.results))
                )
                store_fragment(b, c_ptr, make_window(c_td, (m0_, n0_)), acc_frag, tid)

        for slot in range(min(stages - 1, n_tiles)):
            issue_dma(b.const_i32(slot), b.const_i32(slot * tile_k))
        is_dma_wave = b.cmp_lt(wave_u, b.const_i32(dma_waves))
        dma_row = b.mul(b.div(wave, b.const_i32(waves_n)), b.const_i32(warp_m_dma))
        cmp_row = b.add(
            b.const_i32(rows_dma * warp_m_dma),
            b.mul(
                b.div(b.sub(wave, b.const_i32(dma_waves)), b.const_i32(waves_n)),
                b.const_i32(warp_m_cmp),
            ),
        )
        with b.scf_if_else(is_dma_wave) as (then_ctx, else_ctx):
            with then_ctx:
                emit_body(warp_m_dma, dma_row, True)
            with else_ctx:
                emit_body(warp_m_cmp, cmp_row, False)
        b.ret()
        return b.kernel, mma

    wide = (
        epilogue in ("wide", "wide_nt")
        and atom == (16, 16, 32)
        and M_LEN % tile_m == 0
        and N_LEN % tile_n == 0
        and (warp_m // atom_m) % 2 == 0
        and not warp_m_dma
    )
    read_a = _swizzled_lds_reader(
        b,
        lds_a,
        mma.a_desc,
        tid,
        row_elems=tile_k,
        row_shift=row_shift,
        row_mod=row_mod,
        perm_rows=wide,
    )
    read_b = _swizzled_lds_reader(
        b,
        lds_b,
        mma.b_desc,
        tid,
        row_elems=tile_k,
        row_shift=row_shift,
        row_mod=row_mod,
    )
    op = mma.emit_op()
    m_sub, n_sub, k_sub = warp_m // atom_m, warp_n // atom_n, tile_k // atom_k

    def read_group(slot, kk):
        """ds_read the A and B pieces of K-group `kk` of ring slot `slot`: ordered lists by atom."""
        row_a = b.mul(b.add(b.mul(slot, tile_m_c), b.mul(wm, warp_m_c)), tk_c)
        row_b = b.mul(b.add(b.mul(slot, tile_n_c), b.mul(wn, warp_n_c)), tk_c)
        in_group = lambda _drow, dk: dk // atom_k == kk
        if "halfa" in ablate:  # timing probe: half of the A reads, wrong result
            half_a = lambda _drow, dk: dk // atom_k == kk and _drow < warp_m // 2
            a = {d // atom_m: v for (d, _), v in read_a(row_a, half_a).items()}
            a = {i: a[i % len(a)] for i in range(m_sub)}
        else:
            a = {d // atom_m: v for (d, _), v in read_a(row_a, in_group).items()}
        if "halfb" in ablate:  # timing probe: half of the B reads, wrong result
            half_group = lambda _drow, dk: dk // atom_k == kk and _drow < warp_n // 2
            bb = {d // atom_n: v for (d, _), v in read_b(row_b, half_group).items()}
            bb = {j: bb[j % len(bb)] for j in range(n_sub)}
        else:
            bb = {d // atom_n: v for (d, _), v in read_b(row_b, in_group).items()}
        return [a[i] for i in range(m_sub)], [bb[j] for j in range(n_sub)]

    def mma_group(group, accs):
        pa, pb = group
        for mi in range(m_sub):
            for nj in range(n_sub):
                i = mi * n_sub + nj
                accs[i] = b.mma(op, pa[mi], pb[nj], accs[i])

    stamp()
    zero_acc = b.zero_vec(F32, atom_m * atom_n // 64)
    acc_init = [(f"acc{i}", zero_acc) for i in range(m_sub * n_sub)]
    if schedule == "plr2":
        # Mid-trip barrier with register prefetch (rocBLAS PLR=1 shape). Trip t, with K group 0 of
        # slab t already in registers:
        #   ds_read group 1 of slab t | MFMA group 0 | wait DMA | barrier
        #   ds_read group 0 of slab t+1 | MFMA group 1 interleaved with the DMA of slab t+2
        # Both sides of the barrier have MFMA work, and each DMA has one trip to land.
        if stages != 2 or k_sub != 2 or n_tiles < 2:
            raise ValueError(
                "schedule='plr2' needs stages=2, two K groups per slab and >= 2 slabs"
            )
        n_acc = m_sub * n_sub

        def read_one(slot, kk):
            pa, pb = read_group(slot, kk)
            return list(pa) + list(pb)

        def mfma_on(values, accs, dma=None):
            pa, pb = values[:m_sub], values[m_sub:]
            pending = list(dma or [])
            n_total = m_sub * n_sub
            window = int(n_total * (dma_spread or 1.0))
            per = max(1, window // len(pending)) if pending else 0
            count = 0
            for mi in range(m_sub):
                for nj in range(n_sub):
                    i = mi * n_sub + nj
                    accs[i] = b.mma(op, pa[mi], pb[nj], accs[i])
                    count += 1
                    if pending and count % per == 0:
                        if pin:
                            b.sched_barrier(0)
                        pending.pop(0)()
                        if pin:
                            b.sched_barrier(0)
            for issue in pending:
                issue()

        issue_dma(zero, zero)  # slab 0 -> slot 0
        b.s_waitcnt(vmcnt=0)
        b.sync_lds_only()
        issue_dma(b.const_i32(1), tk_c)  # slab 1 -> slot 1
        g0 = read_one(zero, 0)

        def trip(kiv, accs, g0, with_dma, read_next):
            """One trip; returns group 0 of the next slab (or None)."""
            ki = b.div(kiv, tk_c)
            cur = b.mod(ki, stages_c)
            nxt = b.sub(b.const_i32(1), cur)
            g1 = read_one(cur, 1)  # group 1 of slab t
            if mac_prio:
                b.s_setprio(mac_prio)
            mfma_on(g0, accs)  # MFMA group 0 of slab t
            if mac_prio:
                b.s_setprio(0)
            g0n = None
            if read_next:
                b.s_waitcnt(vmcnt=0)  # slab t+1 landed (own DMA ops)
                b.sync_lds_only()  # B_t
                g0n = read_one(nxt, 0)  # group 0 of slab t+1
            dma = (
                dma_ops(cur, b.smin(b.add(kiv, b.const_i32(2 * tile_k)), last_k))
                if with_dma
                else []
            )
            if mac_prio:
                b.s_setprio(mac_prio)
            if not dma or dma_waves == n_waves:
                mfma_on(g1, accs, dma)  # MFMA group 1 of slab t (+ DMA)
            else:
                # Only waves [0, dma_waves) issue DMA; the branch returns the accumulators.
                acc_types = [v.type for v in accs]
                branch = b.scf_if_else(
                    b.cmp_lt(wave_u, b.const_i32(dma_waves)), result_types=acc_types
                )
                with branch as (then_ctx, else_ctx):
                    with then_ctx:
                        acc_d = list(accs)
                        mfma_on(g1, acc_d, dma)
                        b.scf_yield(*acc_d)
                    with else_ctx:
                        acc_c = list(accs)
                        mfma_on(g1, acc_c)
                        b.scf_yield(*acc_c)
                accs[:] = list(branch.results)
            if mac_prio:
                b.s_setprio(0)
            return g0n

        accs = None
        if not peel:
            # Every trip issues the (clamped) DMA of slab t+2; drain it after the loop.
            loop = b.scf_for_iter(
                zero,
                b.const_i32(n_tiles * tile_k),
                tk_c,
                acc_init + [(f"g{j}", v) for j, v in enumerate(g0)],
                iv_name="kq",
            )
            with loop as (kiv, state):
                accs = list(state[:n_acc])
                g0n = trip(kiv, accs, list(state[n_acc:]), True, True)
                b.scf_yield(*accs, *g0n)
            accs = list(loop.results[:n_acc])
            b.s_waitcnt(vmcnt=0)
        elif n_tiles > 2:
            # Steady state: every trip issues the DMA of slab t+2. The last two trips are peeled
            # so no DMA is in flight when the epilogue starts.
            loop = b.scf_for_iter(
                zero,
                b.const_i32((n_tiles - 2) * tile_k),
                tk_c,
                acc_init + [(f"g{j}", v) for j, v in enumerate(g0)],
                iv_name="kq",
            )
            with loop as (kiv, state):
                accs = list(state[:n_acc])
                g0n = trip(kiv, accs, list(state[n_acc:]), True, True)
                b.scf_yield(*accs, *g0n)
            accs = list(loop.results[:n_acc])
            g0 = list(loop.results[n_acc:])
        else:
            accs = [zero_acc] * n_acc
        if peel:
            g0 = trip(b.const_i32((n_tiles - 2) * tile_k), accs, g0, False, True)
            trip(b.const_i32((n_tiles - 1) * tile_k), accs, g0, False, False)
        res = accs
        m0 = b.add(m_macro, b.mul(wm, warp_m_c))
        n0 = b.add(n_macro, b.mul(wn, warp_n_c))
        stamp()
        if wide:
            _wide_store(
                b,
                res,
                c_ptr,
                lane,
                m0=m0,
                n0=n0,
                m_sub=m_sub,
                n_sub=n_sub,
                ld=M_LEN,
                streaming=epilogue == "wide_nt",
                probe="nostore" in ablate,
                k_param=k_param,
            )
        else:
            frag = make_fragment(mma.c_desc, F32, _concat_all(b, res))
            store_fragment(b, c_ptr, make_window(c_td, (m0, n0)), frag, tid)
        stamp()
        if timing_probe:
            _write_stamps(
                b,
                c_ptr,
                stamps[:4],
                tid,
                b.add(b.mul(b.block_id_y(), b.const_i32(tiles_n)), b.block_id_x()),
                M_LEN * N_LEN,
            )
        b.ret()
        return b.kernel, mma
    if pingpong:
        # Two wave groups, half a trip apart. One group reads LDS while the other runs MFMAs, so
        # every SIMD always has one wave with MFMA work. Group 0 = waves [0, n/2), group 1 = rest;
        # wave w runs on SIMD w % 4, so each SIMD holds one wave of each group.
        # Slab s lives in slot s % stages. Group 0 reads it in phase 2s, group 1 in phase 2s + 1.
        # At phase 2t both groups issue the DMA of slab t + stages - 1 into the slot of slab t - 1.
        half = n_waves // 2
        if n_waves % 8 or n_tiles < 2:
            raise ValueError("pingpong needs 8 waves and >= 2 K slabs")
        if dma_waves != (n_waves if pp_dma == "both" else half):
            raise ValueError(
                f"pp_dma={pp_dma!r} needs dma_waves={n_waves if pp_dma == 'both' else half}"
            )
        n_acc = m_sub * n_sub
        ahead = stages - 1
        keep = (
            stages - 2
        ) * dma_per_slab  # DMA ops of later slabs that may stay in flight

        def store_result(acc_values):
            m0 = b.add(m_macro, b.mul(wm, warp_m_c))
            n0 = b.add(n_macro, b.mul(wn, warp_n_c))
            if wide:
                _wide_store(
                    b,
                    acc_values,
                    c_ptr,
                    lane,
                    m0=m0,
                    n0=n0,
                    m_sub=m_sub,
                    n_sub=n_sub,
                    ld=M_LEN,
                    streaming=epilogue == "wide_nt",
                    probe="nostore" in ablate,
                    k_param=k_param,
                )
            else:
                frag = make_fragment(mma.c_desc, F32, _concat_all(b, acc_values))
                store_fragment(b, c_ptr, make_window(c_td, (m0, n0)), frag, tid)

        def dma_ahead(kiv):
            """DMA of slab t + stages - 1 (clamped to the last slab) into the slot of slab t - 1."""
            ki = b.div(kiv, tk_c)
            slot = b.mod(b.add(ki, b.const_i32(ahead)), stages_c)
            issue_dma(slot, b.smin(b.add(kiv, b.const_i32(ahead * tile_k)), last_k))

        def mma_all(groups, accs):
            if mac_prio:
                b.s_setprio(mac_prio)
            for group in groups:
                mma_group(group, accs)
            if mac_prio:
                b.s_setprio(0)

        def flat(groups):
            return [v for pa, pb in groups for v in (*pa, *pb)]

        def unflat(values):
            groups, pos = [], 0
            for _ in range(k_sub):
                pa = list(values[pos : pos + m_sub])
                pos += m_sub
                pb = list(values[pos : pos + n_sub])
                pos += n_sub
                groups.append((pa, pb))
            return groups

        def read_slab(kiv):
            slot = b.mod(b.div(kiv, tk_c), stages_c)
            return [read_group(slot, kk) for kk in range(k_sub)]

        for slot in range(ahead):  # prologue: slabs 0 .. stages-2, all waves
            issue_dma(b.const_i32(slot), b.const_i32(min(slot, n_tiles - 1) * tile_k))
        b.s_waitcnt(vmcnt=keep)
        b.sync_lds_only()
        with b.scf_if_else(b.cmp_lt(wave_u, b.const_i32(half))) as (g0_ctx, g1_ctx):
            with g0_ctx:
                loop0 = b.scf_for_iter(
                    zero,
                    b.const_i32(K_LEN),
                    tk_c,
                    [(f"pa{i}", zero_acc) for i in range(n_acc)],
                    iv_name="kp0",
                )
                with loop0 as (kiv, acc_vals):
                    if pp_order == "dma_first":  # phase A: DMA ahead, ds_read this slab
                        dma_ahead(kiv)
                        groups = read_slab(kiv)
                    else:
                        groups = read_slab(kiv)
                        dma_ahead(kiv)
                    b.sync_lds_only()  # B_2t
                    accs = list(acc_vals)
                    mma_all(groups, accs)  # phase B: MFMA
                    b.s_waitcnt(vmcnt=keep)  # slab t + 1 has landed
                    b.sync_lds_only()  # B_2t+1
                    b.scf_yield(*accs)
                b.s_waitcnt(vmcnt=0)
                stamp()
                store_result(list(loop0.results))
                stamp()
                if timing_probe:
                    _write_stamps(
                        b,
                        c_ptr,
                        stamps[:4],
                        tid,
                        b.add(
                            b.mul(b.block_id_y(), b.const_i32(tiles_n)), b.block_id_x()
                        ),
                        M_LEN * N_LEN,
                    )
            with g1_ctx:
                if pp_dma == "both":
                    dma_ahead(zero)  # phase A of t = 0: DMA only
                b.sync_lds_only()  # B_0
                first = read_slab(zero)  # mem(0)
                b.s_waitcnt(vmcnt=keep)
                b.sync_lds_only()  # B_1
                loop1 = b.scf_for_iter(
                    tk_c,
                    b.const_i32(K_LEN),
                    tk_c,
                    [(f"pb{i}", zero_acc) for i in range(n_acc)]
                    + [(f"op{j}", v) for j, v in enumerate(flat(first))],
                    iv_name="kp1",
                )
                with loop1 as (kiv, state):
                    accs = list(state[:n_acc])
                    carried = unflat(state[n_acc:])
                    if pp_dma == "both":
                        dma_ahead(kiv)  # phase A: DMA ahead ...
                    mma_all(carried, accs)  # ... and MFMA on slab t - 1
                    b.sync_lds_only()  # B_2t
                    groups = read_slab(kiv)  # phase B: mem(t)
                    b.s_waitcnt(vmcnt=keep)
                    b.sync_lds_only()  # B_2t+1
                    b.scf_yield(*accs, *flat(groups))
                res = list(loop1.results)
                accs = res[:n_acc]
                mma_all(unflat(res[n_acc:]), accs)  # last slab
                b.s_waitcnt(vmcnt=0)
                store_result(accs)
        b.ret()
        return b.kernel, mma
    if plr:
        if stages != 2 or n_tiles < 2 or k_sub < 2:
            raise ValueError(
                "plr needs stages=2, >= 2 K slabs and >= 2 K groups per slab"
            )
        issue_dma(b.const_i32(0), b.const_i32(0))
        issue_dma(b.const_i32(1), b.const_i32(tile_k))
        b.s_waitcnt(vmcnt=dma_per_slab)  # slab 0 landed, slab 1 in flight
        b.sync_lds_only()
        first = read_group(zero, 0)
        carried = [(f"a{i}", v) for i, v in enumerate(first[0])] + [
            (f"b{j}", v) for j, v in enumerate(first[1])
        ]
        outer = b.scf_for_iter(
            zero, b.const_i32(n_tiles * tile_k), tk_c, acc_init + carried, iv_name="k"
        )
        with outer as (kiv, state):
            n_acc = m_sub * n_sub
            accs = list(state[:n_acc])
            group = (list(state[n_acc : n_acc + m_sub]), list(state[n_acc + m_sub :]))
            ki = b.div(kiv, tk_c)
            cur = b.mod(ki, stages_c)
            oth = b.sub(b.const_i32(1), cur)
            if mac_prio:
                b.s_setprio(mac_prio)
            for kk in range(k_sub - 1):
                nxt = read_group(cur, kk + 1)
                mma_group(group, accs)
                group = nxt
            b.s_waitcnt(vmcnt=0)  # slab ki+1 landed
            b.sync_lds_only()  # ... for every wave, and every wave is done reading slab ki
            issue_dma(cur, b.smin(b.add(kiv, b.const_i32(2 * tile_k)), last_k))
            nxt0 = read_group(oth, 0)  # first group of slab ki+1
            mma_group(group, accs)
            if mac_prio:
                b.s_setprio(0)
            b.scf_yield(*accs, *nxt0[0], *nxt0[1])
    elif staging == "reg":
        # Register staging: buffer_load to VGPRs, then ds_write_b128 into the other ring slot.
        def load_slab(kb):
            soffset = b.mul(kb, b.const_i32(2))
            return [
                b.buffer_load_vN(rsrc, voff, soffset, F16, 8)
                for rsrc, voff, _e, _r, _l in reg_plan
            ]

        def store_slab(vals, slot):
            for (rsrc, voff, lds_elem, rows_tile, lds), v in zip(reg_plan, vals):
                idx = b.add(b.mul(slot, b.const_i32(rows_tile * tile_k)), lds_elem)
                b.smem_store_vN(lds, [idx], v, 8)

        store_slab(load_slab(zero), zero)
        b.sync_lds_only()
        outer = b.scf_for_iter(
            zero, b.const_i32(n_tiles * tile_k), tk_c, acc_init, iv_name="k"
        )
        with outer as (kiv, acc_vals):
            ki = b.div(kiv, tk_c)
            cur = b.mod(ki, stages_c)
            oth = b.sub(b.const_i32(1), cur)
            pf = load_slab(b.smin(b.add(kiv, tk_c), last_k))
            groups = [read_group(cur, kk) for kk in range(k_sub)]
            if mac_prio:
                b.s_setprio(mac_prio)
            accs = list(acc_vals)
            for group in groups:
                mma_group(group, accs)
            if mac_prio:
                b.s_setprio(0)
            store_slab(pf, oth)
            b.sync_lds_only()
            b.scf_yield(*accs)
    else:
        for slot in range(min(stages - 1, n_tiles)):  # prologue: slabs 0 .. stages-2
            issue_dma(b.const_i32(slot), b.const_i32(slot * tile_k))
        outer = b.scf_for_iter(
            zero, b.const_i32(n_tiles * tile_k), tk_c, acc_init, iv_name="k"
        )
        with outer as (kiv, acc_vals):
            ki = b.div(kiv, tk_c)
            cur = b.mod(ki, stages_c)
            if "nowait" not in ablate:
                b.s_waitcnt(vmcnt=(stages - 2) * dma_per_slab)
            b.sync_lds_only()
            nxt_slot = b.mod(b.add(ki, b.const_i32(stages - 1)), stages_c)
            pending = dma_ops(
                nxt_slot, b.smin(b.add(kiv, b.const_i32((stages - 1) * tile_k)), last_k)
            )
            if "nodma" in ablate:
                pending = []
            if pace not in ("mix", "late", "end"):
                if dma_waves == n_waves:
                    for issue in pending:
                        issue()
                else:
                    with b.scf_if(b.cmp_lt(wave_u, b.const_i32(dma_waves))):
                        for issue in pending:
                            issue()
                pending = []
            groups = [
                read_group(cur if "nolds" not in ablate else zero, kk)
                for kk in range(k_sub)
            ]
            if pace == "late":  # DMA after the ds_reads, before the MFMAs
                for issue in pending:
                    issue()
                pending = []
            if mac_prio:
                b.s_setprio(mac_prio)
            accs = list(acc_vals)

            def emit_pending(issue):
                if dma_waves == n_waves:
                    issue()
                else:
                    with b.scf_if(b.cmp_lt(wave_u, b.const_i32(dma_waves))):
                        issue()

            if pace == "mix":
                # DMA ops spread through the MFMAs: one op after each slice of the MFMA stream.
                slices = []
                for group in groups:
                    pa, pb = group
                    slices += [
                        (mi, nj, pa, pb) for mi in range(m_sub) for nj in range(n_sub)
                    ]
                window = int(len(slices) * dma_spread) if dma_spread else len(slices)
                per = max(1, window // max(1, len(pending)))
                for n, (mi, nj, pa, pb) in enumerate(slices):
                    i = mi * n_sub + nj
                    accs[i] = b.mma(op, pa[mi], pb[nj], accs[i])
                    if pending and (n + 1) % per == 0:
                        if pin:
                            b.sched_barrier(0)
                        emit_pending(pending.pop(0))
                        if pin:
                            b.sched_barrier(0)
                while pending:
                    emit_pending(pending.pop(0))
            elif order == "kmn":
                for group in groups:
                    mma_group(group, accs)
            else:
                ranges = {"k": range(k_sub), "m": range(m_sub), "n": range(n_sub)}
                for x0 in ranges[order[0]]:
                    for x1 in ranges[order[1]]:
                        for x2 in ranges[order[2]]:
                            ax = {order[0]: x0, order[1]: x1, order[2]: x2}
                            pa, pb = groups[ax["k"]]
                            i = ax["m"] * n_sub + ax["n"]
                            accs[i] = b.mma(op, pa[ax["m"]], pb[ax["n"]], accs[i])
            if mac_prio:
                b.s_setprio(0)
            if pace == "end":  # DMA after all MFMAs
                for issue in pending:
                    issue()
            if pace in ("even", "half"):
                n_dsr = k_sub * (m_sub + n_sub)
                n_mfma = k_sub * m_sub * n_sub
                n_dma = len(dma_plan)
                b.sched_group_barrier(int(InstrClass.DS_READ), n_dsr, 0)
                if pace == "even":
                    per = n_mfma // n_dma
                    for _ in range(n_dma):
                        b.sched_group_barrier(0x10, 1, 0)
                        b.sched_group_barrier(int(InstrClass.MFMA), per, 0)
                elif pace == "half":  # DMA ops spread over the first half of the MFMAs
                    per = max(1, (n_mfma // 2) // n_dma)
                    for _ in range(n_dma):
                        b.sched_group_barrier(0x10, 1, 0)
                        b.sched_group_barrier(int(InstrClass.MFMA), per, 0)
            b.scf_yield(*accs)

    b.s_waitcnt(
        vmcnt=0
    )  # the last trip issues a clamped DMA; drain it before the CTA ends
    stamp()
    if wide:
        _wide_store(
            b,
            list(outer.results)[: m_sub * n_sub],
            c_ptr,
            lane,
            m0=b.add(m_macro, b.mul(wm, warp_m_c)),
            n0=b.add(n_macro, b.mul(wn, warp_n_c)),
            m_sub=m_sub,
            n_sub=n_sub,
            ld=M_LEN,
            streaming=epilogue == "wide_nt",
            probe="nostore" in ablate,
            k_param=k_param,
        )
        stamp()
        if timing_probe:
            _write_stamps(
                b,
                c_ptr,
                stamps,
                tid,
                b.add(b.mul(b.block_id_y(), b.const_i32(tiles_n)), b.block_id_x()),
                M_LEN * N_LEN,
            )
        b.ret()
        return b.kernel, mma
    accumulator = make_fragment(
        mma.c_desc, F32, _concat_all(b, list(outer.results)[: m_sub * n_sub])
    )
    c_win = make_window(
        c_td, (b.add(m_macro, b.mul(wm, warp_m_c)), b.add(n_macro, b.mul(wn, warp_n_c)))
    )
    if "nostore" in ablate:  # timing probe: the store never runs
        with b.scf_if(b.cmp_eq(k_param, b.const_i32(-1))):
            store_fragment(b, c_ptr, c_win, accumulator, tid)
    else:
        store_fragment(b, c_ptr, c_win, accumulator, tid)
    b.ret()
    return b.kernel, mma


def _wide_store(
    b, accs, c_ptr, lane, *, m0, n0, m_sub, n_sub, ld, streaming, probe, k_param
):
    """Store 16x16 accumulators as 16-byte rows. Needs the A rows permuted by `perm_rows`.

    `accs[mi * n_sub + nj]` is the `<4 x f32>` of atom `(mi, nj)`: lane `l` holds rows
    `4 * (l // 16) .. + 3` of column `l % 16`. With the permuted A rows, one `permlane32_swap` of
    atoms `2p` and `2p + 1` gives lane `l` the rows `32p + 8 * (l // 16) .. + 7`. C is
    M-contiguous with leading dimension `ld`.
    """
    from rocke.core.ir import F16, I32, TemporalHint, VectorType

    hint = TemporalHint.STREAMING if streaming else TemporalHint.DEFAULT
    m_lane = b.add(m0, b.mul(b.div(lane, b.const_i32(16)), b.const_i32(8)))
    n_lane = b.add(n0, b.mod(lane, b.const_i32(16)))
    base = b.add(b.mul(n_lane, b.const_i32(ld)), m_lane)

    def dwords(acc):
        packed = b.vec_bitcast(b.vec_cast_f32_to(acc, F16), VectorType(I32, 2))
        return b.vec_extract(packed, 0), b.vec_extract(packed, 1)

    def emit():
        for p in range(m_sub // 2):
            for nj in range(n_sub):
                x0, x1 = dwords(accs[(2 * p) * n_sub + nj])
                y0, y1 = dwords(accs[(2 * p + 1) * n_sub + nj])
                x0, y0 = b.permlane32_swap(x0, y0)
                x1, y1 = b.permlane32_swap(x1, y1)
                value = b.vec_bitcast(
                    b.vec_pack([x0, x1, y0, y1], I32), VectorType(F16, 8)
                )
                index = b.add(base, b.const_i32(nj * 16 * ld + 32 * p))
                b.global_store_vN(c_ptr, index, value, 8, align=16, temporal_hint=hint)

    if probe:  # timing probe: the store never runs
        with b.scf_if(b.cmp_eq(k_param, b.const_i32(-1))):
            emit()
    else:
        emit()


def _write_stamps(b, c_ptr, stamps, tid, cta, offset):
    """Timing probe: thread 0 writes its (clock, realtime) pairs past the end of C."""
    from rocke.core.ir import F16, I64, VectorType

    with b.scf_if(b.cmp_eq(tid, b.const_i32(0))):
        base = b.add(b.const_i32(offset), b.mul(cta, b.const_i32(4 * len(stamps) * 2)))
        for n, (clk, real) in enumerate(stamps):
            pair = b.vec_bitcast(b.vec_pack([clk, real], I64), VectorType(F16, 8))
            b.global_store_vN(c_ptr, b.add(base, b.const_i32(8 * n)), pair, 8, align=16)


@checked_budget
def build_plr3_gemm(
    M_LEN: int,
    N_LEN: int,
    K_LEN: int,
    *,
    arch: str = "gfx950",
    tile_m: int = 256,
    tile_n: int = 256,
    waves_m: int = 2,
    waves_n: int = 2,
    group_m: int = 8,
    xcds: int = 8,
    mac_prio: int = 0,
    pin: bool = True,
    dma_spread: float = 1.0,
    epilogue: str = "wide",
    timing_probe: bool = False,
    swz: tuple[int, int, int] = (2, 2, 2),
    agpr_alloc: tuple[int, int] | None = None,
):
    """Direct-to-LDS GEMM with a K-split LDS ring and two barriers per K slab (AICK-3463).

    Each 64-K slab is two 32-K chunks. A chunk of A or B lives in its own LDS region
    `[rows][32]` (64-byte rows, 16-byte blocks XOR-swizzled by `(row >> 2) & 3`). A chunk is
    free as soon as every wave has read it, so the DMA of the chunk two slabs ahead can be
    spread over the MFMAs of a half-trip and still has more than one trip to land.

    Trip t (group 0 of slab t already in registers):
      phase 1: ds_read group 1 of slab t | MFMA group 0, DMA chunk (t+2, 0) between MFMAs | barrier
      phase 2: ds_read group 0 of slab t+1 | MFMA group 1, DMA chunk (t+2, 1) between MFMAs | barrier
    K must be a multiple of 64. M and N may be ragged. Kernel convention as `build_general_gemm`.
    """
    from rocke.core.ir import F16, F32, I32, I64, IRBuilder, PtrType

    tile_k, chunk_k = 64, 32
    atom_m, atom_n, atom_k = atom = (16, 16, 32)
    if K_LEN % tile_k:
        raise ValueError(f"build_plr3_gemm needs K % 64 == 0 -- K={K_LEN}")
    n_waves = waves_m * waves_n
    warp_m, warp_n = tile_m // waves_m, tile_n // waves_n
    if warp_m % atom_m or warp_n % atom_n:
        raise ValueError(f"wave tile must be a multiple of 16 -- {warp_m}x{warp_n}")
    ops_a, ops_b = tile_m // 16, tile_n // 16  # DMA ops per chunk (16 rows x 64 B each)
    if ops_a % n_waves or ops_b % n_waves:
        raise ValueError(
            f"DMA ops do not divide over {n_waves} waves -- {ops_a}, {ops_b}"
        )
    ca, cb = ops_a // n_waves, ops_b // n_waves
    per_chunk = ca + cb  # DMA ops per wave per chunk
    if M_LEN * K_LEN * 2 >= 2**31 or N_LEN * K_LEN * 2 >= 2**31:
        raise ValueError("operand larger than 2 GiB")
    n_tiles = K_LEN // tile_k

    mma = TileMma(
        (warp_m, warp_n, tile_k),
        a=F16,
        b=F16,
        c=F32,
        target=arch,
        tiling=Tiling(atom_shape=atom),
    )
    op = mma.emit_op()
    m_sub, n_sub = warp_m // atom_m, warp_n // atom_n
    b = IRBuilder(f"tiling_gemm_plr3_{tile_m}x{tile_n}x64_w{waves_m}x{waves_n}_{arch}")
    b.kernel.attrs["max_workgroup_size"] = 64 * n_waves
    if agpr_alloc is not None:
        b.kernel.attrs["agpr_alloc"] = tuple(agpr_alloc)
    a_ptr = b.param("A", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    b_ptr = b.param("B", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    c_ptr = b.param("C", PtrType(F16, "global"), noalias=True, writeonly=True, align=16)
    b.param("M", I32)
    b.param("N", I32)
    k_param = b.param("K", I32)

    tid = b.thread_id_x()
    stamps = []

    def stamp():
        if timing_probe:
            clk = b.inline_asm(
                "s_memtime $0\ns_waitcnt lgkmcnt(0)", "=s", [], I64, convergent=True
            )
            real = b.inline_asm(
                "s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s", [], I64, convergent=True
            )
            stamps.append((clk, real))

    stamp()
    wave = b.div(tid, b.const_i32(64))
    lane = b.mod(tid, b.const_i32(64))
    wm = b.div(wave, b.const_i32(waves_n))
    wn = b.mod(wave, b.const_i32(waves_n))
    wave_u = b.readfirstlane(wave)

    tiles_n = -(-N_LEN // tile_n)
    tiles_m = -(-M_LEN // tile_m)
    pid = b.add(b.mul(b.block_id_y(), b.const_i32(tiles_n)), b.block_id_x())
    if group_m:
        total = tiles_n * tiles_m
        gid = pid
        if xcds > 1 and total % xcds == 0:
            gid = b.add(
                b.mul(b.mod(pid, b.const_i32(xcds)), b.const_i32(total // xcds)),
                b.div(pid, b.const_i32(xcds)),
            )
        width = group_m * tiles_n
        first_m = b.mul(b.div(gid, b.const_i32(width)), b.const_i32(group_m))
        group_rows = b.smin(b.sub(b.const_i32(tiles_m), first_m), b.const_i32(group_m))
        within = b.mod(gid, b.const_i32(width))
        tile_m_idx = b.add(first_m, b.mod(within, group_rows))
        tile_n_idx = b.div(within, group_rows)
    else:
        tile_m_idx, tile_n_idx = b.block_id_y(), b.block_id_x()
    m_macro = b.mul(tile_m_idx, b.const_i32(tile_m))
    n_macro = b.mul(tile_n_idx, b.const_i32(tile_n))
    c_td = make_tensor_desc((N_LEN, M_LEN), (M_LEN, 1), F16).permute([1, 0])

    # LDS: per operand [slot 0..1][group 0..1][rows][32] f16.
    lds_a = b.smem_alloc(F16, [4 * tile_m * chunk_k], name_hint="lds_a")
    lds_b = b.smem_alloc(F16, [4 * tile_n * chunk_k], name_hint="lds_b")
    a_base, b_base = b.smem_addr_of(lds_a), b.smem_addr_of(lds_b)

    # DMA lane map: lane L writes LDS row L // 4, physical block L % 4 of its op; it loads the
    # logical block (L % 4) ^ ((row >> 2) & 3) = (L % 4) ^ (L // 16).
    # swz = (shift, mod, mul): 16-byte block index XOR ((row >> shift) % mod) * mul.
    sw_shift, sw_mod, sw_mul = swz
    if sw_shift + (sw_mod - 1).bit_length() > 4 or (sw_mod - 1) * sw_mul > 3:
        raise ValueError(
            f"swizzle must use row bits below 16 and stay in 4 blocks -- swz={swz}"
        )
    lrow = b.div(lane, b.const_i32(4))
    lsw = b.mul(
        b.mod(b.div(lrow, b.const_i32(1 << sw_shift)), b.const_i32(sw_mod)),
        b.const_i32(sw_mul),
    )
    lblk = b.xor(b.mod(lane, b.const_i32(4)), lsw)
    rsrc_a = b.buffer_rsrc(a_ptr, b.const_i32(M_LEN * K_LEN * 2))
    rsrc_b = b.buffer_rsrc(b_ptr, b.const_i32(N_LEN * K_LEN * 2))
    plan = []
    for rsrc, base, macro, rows, cnt in (
        (rsrc_a, a_base, m_macro, tile_m, ca),
        (rsrc_b, b_base, n_macro, tile_n, cb),
    ):
        for j in range(cnt):
            op_idx = b.add(b.mul(wave, b.const_i32(cnt)), b.const_i32(j))
            row = b.add(b.add(macro, b.mul(op_idx, b.const_i32(16))), lrow)
            voff = b.add(
                b.mul(row, b.const_i32(K_LEN * 2)), b.mul(lblk, b.const_i32(16))
            )
            lds_off = b.add(
                b.mul(wave_u, b.const_i32(cnt * 1024)), b.const_i32(j * 1024)
            )
            plan.append((rsrc, base, voff, lds_off, rows))

    def chunk_ops(slot, g, kb):
        """Closures for this wave's DMA ops of chunk (slab at K `kb`, group `g`) into `slot`."""
        soffset = b.mul(b.add(kb, b.const_i32(chunk_k * g)), b.const_i32(2))

        def make(rsrc, base, voff, lds_off, rows):
            def issue():
                region = b.mul(
                    b.add(b.mul(slot, b.const_i32(2)), b.const_i32(g)),
                    b.const_i32(rows * chunk_k * 2),
                )
                dst = b.smem_ptr_add(
                    base, b.sext(b.readfirstlane(b.add(region, lds_off)), I64)
                )
                b.async_buffer_load_lds(rsrc, dst, voff, soffset, 4, 0)

            return issue

        return [make(*e) for e in plan]

    wide = (
        epilogue in ("wide", "wide_nt")
        and M_LEN % tile_m == 0
        and N_LEN % tile_n == 0
        and m_sub % 2 == 0
    )
    read_a = _swizzled_lds_reader(
        b,
        lds_a,
        mma.a_desc,
        tid,
        row_elems=chunk_k,
        row_shift=sw_shift,
        row_mod=sw_mod,
        perm_rows=wide,
        group_k=chunk_k,
        group_stride=tile_m * chunk_k,
        swz_mul=sw_mul,
    )
    read_b = _swizzled_lds_reader(
        b,
        lds_b,
        mma.b_desc,
        tid,
        row_elems=chunk_k,
        row_shift=sw_shift,
        row_mod=sw_mod,
        group_k=chunk_k,
        group_stride=tile_n * chunk_k,
        swz_mul=sw_mul,
    )
    a_wave = b.mul(b.mul(wm, b.const_i32(warp_m)), b.const_i32(chunk_k))
    b_wave = b.mul(b.mul(wn, b.const_i32(warp_n)), b.const_i32(chunk_k))

    def read_chunk(slot, g):
        """ds_read K group `g` of the slab in `slot`: [A pieces by mi] + [B pieces by nj]."""
        sel = lambda _d, dk: dk // atom_k == g
        oa = b.add(b.mul(slot, b.const_i32(2 * tile_m * chunk_k)), a_wave)
        ob = b.add(b.mul(slot, b.const_i32(2 * tile_n * chunk_k)), b_wave)
        pa = {d // atom_m: v for (d, _), v in read_a(oa, sel).items()}
        pb = {d // atom_n: v for (d, _), v in read_b(ob, sel).items()}
        return [pa[i] for i in range(m_sub)] + [pb[j] for j in range(n_sub)]

    def mfma(values, accs, dma):
        pa, pb = values[:m_sub], values[m_sub:]
        pending = list(dma)
        window = max(1, int(m_sub * n_sub * dma_spread))
        per = max(1, window // max(1, len(pending)))
        count = 0
        if mac_prio:
            b.s_setprio(mac_prio)
        for mi in range(m_sub):
            for nj in range(n_sub):
                i = mi * n_sub + nj
                accs[i] = b.mma(op, pa[mi], pb[nj], accs[i])
                count += 1
                if pending and count % per == 0:
                    if pin:
                        b.sched_barrier(0)
                    pending.pop(0)()
                    if pin:
                        b.sched_barrier(0)
        for issue in pending:
            issue()
        if mac_prio:
            b.s_setprio(0)

    zero = b.const_i32(0)
    one = b.const_i32(1)
    tk_c = b.const_i32(tile_k)
    last_k = b.const_i32(K_LEN - tile_k)
    keep = 2 * per_chunk
    stamp()
    for slot in range(2):  # prologue: slabs 0 and 1, both groups
        kb = b.const_i32(min(slot, n_tiles - 1) * tile_k)
        for g in range(2):
            for issue in chunk_ops(b.const_i32(slot), g, kb):
                issue()
    b.s_waitcnt(vmcnt=keep)  # slab 0 landed
    b.sync_lds_only()
    g0 = read_chunk(zero, 0)
    b.sync_lds_only()  # every wave has read chunk (0, 0)
    n_acc = m_sub * n_sub
    zero_acc = b.zero_vec(F32, 4)
    loop = b.scf_for_iter(
        zero,
        b.const_i32(K_LEN),
        tk_c,
        [(f"acc{i}", zero_acc) for i in range(n_acc)]
        + [(f"g{j}", v) for j, v in enumerate(g0)],
        iv_name="kr",
    )
    with loop as (kiv, state):
        accs = list(state[:n_acc])
        g0 = list(state[n_acc:])
        cur = b.mod(b.div(kiv, tk_c), b.const_i32(2))
        nxt = b.sub(one, cur)
        k2 = b.smin(b.add(kiv, b.const_i32(2 * tile_k)), last_k)
        g1 = read_chunk(cur, 1)  # group 1 of slab t
        mfma(g0, accs, chunk_ops(cur, 0, k2))  # MFMA group 0 + DMA chunk (t+2, 0)
        b.s_waitcnt(vmcnt=keep)  # chunk (t+1, 0) landed
        b.sync_lds_only()
        g0n = read_chunk(nxt, 0)  # group 0 of slab t+1
        mfma(g1, accs, chunk_ops(cur, 1, k2))  # MFMA group 1 + DMA chunk (t+2, 1)
        b.s_waitcnt(vmcnt=keep)  # chunk (t+1, 1) landed
        b.sync_lds_only()
        b.scf_yield(*accs, *g0n)
    b.s_waitcnt(vmcnt=0)
    res = list(loop.results)[:n_acc]
    stamp()
    m0 = b.add(m_macro, b.mul(wm, b.const_i32(warp_m)))
    n0 = b.add(n_macro, b.mul(wn, b.const_i32(warp_n)))
    if wide:
        _wide_store(
            b,
            res,
            c_ptr,
            lane,
            m0=m0,
            n0=n0,
            m_sub=m_sub,
            n_sub=n_sub,
            ld=M_LEN,
            streaming=epilogue == "wide_nt",
            probe=False,
            k_param=k_param,
        )
    else:
        frag = make_fragment(mma.c_desc, F32, _concat_all(b, res))
        store_fragment(b, c_ptr, make_window(c_td, (m0, n0)), frag, tid)
    stamp()
    if timing_probe:
        _write_stamps(b, c_ptr, stamps[:4], tid, pid, M_LEN * N_LEN)
    b.ret()
    return b.kernel, mma


def select_config(M: int, N: int, K: int) -> dict:
    """Pick builder options for a row-major `C[M, N] = A[M, K] @ B[N, K]^T` on gfx950.

    Measured on MI350X (f16, random data, hipGraph-timed, power-capped clocks). K must be a
    multiple of 64 for the direct-to-LDS kernels. Other K values use the register-staged kernel.
    """
    if K % 64:
        return {
            "dma": False,
            "tile_m": 256,
            "tile_n": 256,
            "tile_k": 64,
            "atom": (16, 16, 32),
        }
    big = {
        "dma": True,
        "tile_m": 256,
        "tile_n": 256,
        "tile_k": 64,
        "waves_m": 4,
        "waves_n": 2,
        "epilogue": "wide",
    }
    tiles_256 = -(-M // 256) * -(-N // 256)
    if tiles_256 >= 192:
        if tiles_256 <= 256 and K >= 2048:
            # One wave of CTAs: the mid-trip barrier schedule hides the LDS read bubble.
            return {**big, "group_m": 4, "schedule": "plr2"}
        # Several waves of CTAs, or short K: half of the waves issue the DMA.
        return {**big, "group_m": 4 if K >= 2048 else 8, "dma_waves": 4}
    if M * N >= 2048 * 2048:
        return {
            "dma": True,
            "tile_m": 128,
            "tile_n": 64,
            "tile_k": 64,
            "waves_m": 2,
            "waves_n": 2,
            "group_m": 8,
            "epilogue": "wide",
        }
    return {
        "dma": True,
        "tile_m": 64,
        "tile_n": 64,
        "tile_k": 64,
        "waves_m": 2,
        "waves_n": 2,
        "group_m": 0,
        "epilogue": "wide",
    }


def _launcher(kernel, arch: str):
    from rocke.helpers.compile import compile_kernel
    from rocke.helpers.spec import SignatureBuilder
    from rocke.runtime.launcher import KernelLauncher

    artifact = compile_kernel(kernel, arch=arch)
    signature = (
        SignatureBuilder()
        .ptr("A", "f16")
        .ptr("B", "f16")
        .ptr("C", "f16")
        .scalar("M", "i32")
        .scalar("N", "i32")
        .scalar("K", "i32")
        .build()
    )
    return KernelLauncher(
        hsaco=artifact.hsaco, kernel_name=artifact.kernel_name, signature=signature
    )


def run_general(
    M: int,
    N: int,
    K: int,
    *,
    verify: bool = True,
    bench: bool = True,
    seed: int = 0,
    **cfg,
) -> dict:
    """Row-major `C[M, N] = A[M, K] @ B[N, K]^T` through the swapped-operand kernel."""
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.host_buffers import as_u8_buffer
    from rocke.runtime.launcher import (
        DeviceMem,
        LaunchConfig,
        StreamConfig,
        launch_kernel,
        make_kernel,
        synchronize_and_release,
        wait_stream_and_release,
    )

    if cfg.pop("auto", False):
        if cfg.get("arch", "gfx950") == "gfx942":
            from .tiling_gemm_gfx942 import select_config_gfx942

            cfg = {**select_config_gfx942(M, N, K), **cfg}
        else:
            cfg = {**select_config(M, N, K), **cfg}
    arch = cfg.get("arch", "gfx950")
    tile_m, tile_n = cfg.get("tile_m", 128), cfg.get("tile_n", 128)
    waves_m, waves_n = cfg.get("waves_m", 2), cfg.get("waves_n", 2)
    # kernel M = original N, kernel N = original M (operands swapped).
    atom_k32 = cfg.pop("atom_k32", False)
    if atom_k32 or cfg.pop("atom_k64", False):
        if atom_k32:
            from rocke.kernels.gemm.atom_k32 import build_atom_k32 as builder
        else:
            from rocke.kernels.gemm.atom_k64 import build_atom_k64 as builder

        if "device" not in cfg:
            # The profile describes the device the kernel runs on, so it takes the device's arch,
            # not the compile target (run_general's arch defaults to gfx950).
            from rocke.dispatch.device_profile import device_profile
            from rocke.runtime.hip_module import get_device_arch

            cfg["device"] = device_profile(get_device_arch(0) or arch)
    elif cfg.pop("atom_dma", False):
        from rocke.kernels.gemm.atom_dma import build_atom_dma as builder

        if not cfg.pop("dma", True):
            # select_config picks the register-staged kernel: K is not a multiple of 64.
            raise ValueError(
                f"atom_dma is the LDS-DMA kernel: K must be a multiple of 64 -- K={K}"
            )
        if "device" not in cfg:
            from rocke.dispatch.device_profile import device_profile
            from rocke.runtime.hip_module import get_device_arch

            cfg["device"] = device_profile(get_device_arch(0) or arch)
        # The atom kernel takes the die count from the device profile.
        xcds = cfg.pop("xcds", None)
        if xcds is not None and xcds != cfg["device"].xcd_count:
            raise ValueError(
                f"atom_dma takes the die count from device= ({cfg['device'].xcd_count}), "
                f"not xcds={xcds}"
            )
    elif cfg.pop("k64", False):
        from .tiling_gemm_gfx942 import build_gfx942_gemm_k64 as builder
    elif cfg.pop("gfx942", False):
        from .tiling_gemm_gfx942 import build_gfx942_gemm as builder
    elif cfg.pop("plr3", False):
        builder = build_plr3_gemm
    else:
        builder = build_dma_gemm if cfg.pop("dma", False) else build_general_gemm
    kernel, mma = builder(N, M, K, **cfg)
    launcher = _launcher(kernel, arch)
    rng = np.random.default_rng(seed)
    if verify:
        a = rng.integers(-3, 4, size=(M, K)).astype(np.float16)
        bm = rng.integers(-3, 4, size=(N, K)).astype(np.float16)
    else:
        a = (rng.random((M, K), dtype=np.float32) - 0.5).astype(np.float16)
        bm = (rng.random((N, K), dtype=np.float32) - 0.5).astype(np.float16)
    c = np.zeros(
        (M, N), dtype=np.float16
    )  # row-major == kernel C (N_orig, M_orig) M-contiguous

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
        ref = a.astype(np.float32) @ bm.astype(np.float32).T
        out["max_abs_diff"] = float(np.abs(c.astype(np.float32) - ref).max())
    if bench:
        est_ms = (
            2.0 * M * N * K / 8e14 * 1e3
        )  # steady-state warm-up: lets the clocks settle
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


if __name__ == "__main__":
    print(run_general(512, 512, 512))
