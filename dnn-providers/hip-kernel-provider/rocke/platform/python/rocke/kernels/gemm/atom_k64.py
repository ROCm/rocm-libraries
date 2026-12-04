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
| 3   | global loads, LDS writes and reads, the K split of a read, the MFMA call: `RegStagedTileCopy`, |
|     | `MmaOperandReader` (`rocke.tiling.copy`), `KPack`, `MmaAtom` (`rocke.tiling.mma_atom`)       |
| 5   | the loop body placement: `SlabPipeline`, `Placement` (`rocke.tiling.pipeline`)              |
| 6   | tile order and wave layout: `BlockMap`, `WaveGrid` (`rocke.tiling.grid`); the die count comes |
|     | from `DeviceProfile`. Epilogue: `LdsStagedStore`, `DirectStore` (`rocke.tiling.epilogue`)   |
"""

from __future__ import annotations

from rocke.tiling.budget import checked_budget
from rocke.tiling.swizzle import XorSwizzle
from rocke.tiling.lds_tile import LdsTile, lds_buffer, make_lds_tile
from rocke.tiling.sync import barrier
from rocke.tiling.copy import GlobalMatrix, MmaOperandReader, RegStagedTileCopy
from rocke.tiling.mma_atom import KPack, MmaAtom
from rocke.tiling.pipeline import KLoop, Placement, SlabPipeline
from rocke.tiling.device import DeviceProfile
from rocke.tiling.epilogue import AccLayout, DirectStore, LdsStagedStore, Wave
from rocke.tiling.grid import BlockMap, WaveGrid

# Tuning table: the LDS swizzle per `tile_k`. Chunk `ch` (16 B) of row `r` sits at chunk `ch ^ (r & 7)`,
# for 8 chunks (tile_k = 64) and for 16 chunks (tile_k = 128, XOR range capped at 8).
SWIZZLE = {tk: XorSwizzle(2 * tk, 0, 0, limit=8) for tk in (64, 128)}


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
    device: DeviceProfile | None = None,
    split: int = 0,
    dsw_at: int = 2,
    fence: bool = True,
    ld_span: float = 0.0,
    epilogue: str = "lds",
    depth: int = 1,
    tile_k: int = 64,
    f8: bool = False,
    placement: Placement | None = None,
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
    from rocke.core.ir import F16, F32, FP8E4M3, I32, IRBuilder, PtrType

    if device is None:
        raise ValueError(
            "build_atom_k64 needs device=DeviceProfile(...): the tile order reads its die count"
        )
    if tile_k not in (64, 128):
        raise ValueError(f"tile_k must be 64 or 128 -- {tile_k}")
    nh = tile_k // 32  # K halves of 32 per slab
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
    m_sub, n_sub = warp_m // 16, warp_n // 16

    atom = MmaAtom(
        arch,
        FP8E4M3 if f8 else F16,
        FP8E4M3 if f8 else F16,
        F32,
        (16, 16, 32 if f8 else 16),
        (warp_m, warp_n),
    )
    mma = atom.tile_mma
    b = IRBuilder(f"tiling_atom_k64_{tile_m}x{tile_n}_w{waves_m}x{waves_n}_{arch}")
    b.kernel.attrs["max_workgroup_size"] = n_thr
    a_ptr = b.param("A", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    b_ptr = b.param("B", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    c_ptr = b.param("C", PtrType(F16, "global"), noalias=True, writeonly=True, align=16)
    b.param("M", I32)
    b.param("N", I32)
    b.param("K", I32)

    tid = b.thread_id_x()
    wave, lane, wm, wn = WaveGrid(waves_m, waves_n).emit(b, tid)
    block_map = BlockMap.for_problem(M_LEN, N_LEN, tile_m, tile_n, group_m, device)
    m_macro, n_macro = block_map.origin(b, tile_m, tile_n)

    # The slab is one LdsTile per operand: rows of `tile_k` f16, swizzled by `SWIZZLE[tile_k]`.
    # The tile makes every index.
    tile_a = make_lds_tile(tile_m, tile_k, F16, SWIZZLE[tile_k])
    tile_b = make_lds_tile(tile_n, tile_k, F16, SWIZZLE[tile_k])

    # Global -> LDS: one register-staged mover per operand (G2R + R2L). The mover owns the lane
    # layout, the address split, the idle lanes of a partial pass (scratch rows behind the tile)
    # and the swizzled LDS index. LDS: one buffer, the A slab, then the B slab.
    copy_a = RegStagedTileCopy(tile_a, K_LEN, n_thr, arch)
    copy_b = RegStagedTileCopy(tile_b, K_LEN, n_thr, arch)
    b_base = copy_a.lds_elems
    lds_elems = copy_a.lds_elems + copy_b.lds_elems
    lds = lds_buffer(b, F16, elems=lds_elems, name="lds")
    n_ld_a = copy_a.passes
    lanes = copy_a.lane_coords(b, tid)
    rsrc_a = GlobalMatrix(M_LEN, K_LEN, F16).resource(b, a_ptr)
    rsrc_b = GlobalMatrix(N_LEN, K_LEN, F16).resource(b, b_ptr)
    st_lane = tile_a.index(b, *lanes)
    bound_a = copy_a.bind(b, lanes, rsrc_a, m_macro, lds, lds_index=st_lane)
    bound_b = copy_b.bind(b, lanes, rsrc_b, n_macro, lds, b_base, lds_index=st_lane)

    def global_load_thunks(kb, out):
        return bound_a.load_ops(b, kb, out) + bound_b.load_ops(b, kb, out, n_ld_a)

    def global_load(kb):
        out = []
        for run in global_load_thunks(kb, out):
            run()
        return out

    def store_thunks(vals):
        return bound_a.store_ops(b, vals[:n_ld_a]) + bound_b.store_ops(b, vals[n_ld_a:])

    # LDS -> registers: lane l reads row l % 16, chunk 4 * part + l // 16 of every 16-row block.
    r16, g = AccLayout(m_sub, n_sub).lane_coords(
        b, lane
    )  # the epilogue's lane coordinates
    reader_a, reader_b = MmaOperandReader(tile_a), MmaOperandReader(tile_b)
    lane_offs = reader_a.lane_offsets(b, lane)
    rd = [
        (
            reader_a.base(b, off, WaveGrid.offset(b, wm, warp_m)),
            reader_b.base(b, off, WaveGrid.offset(b, wn, warp_n)),
        )
        for off in lane_offs
    ]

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
                    out_a[i] = reader_a.read(b, lds, rd[half][0], i)
                else:
                    out_b[i] = reader_b.read(b, lds, rd[half][1], i, b_base)

            thunks.append(run)
        return thunks

    pipe = SlabPipeline(
        b,
        placement
        or Placement(ld_span=ld_span, dsw_at=dsw_at, split=split, fence=fence),
    )

    # One 16-byte read feeds two 8-byte MFMA operands.
    kpack = KPack(16, atom.operand_bytes)
    piece = atom.operand_type()

    def halves(v):
        return kpack.split(b, v, piece)

    loop = KLoop(b, K_LEN, tile_k)
    zero = loop.k(0)
    zero_acc = atom.zero(b)
    acc_init = [(f"acc{i}", zero_acc) for i in range(m_sub * n_sub)]
    n_acc = m_sub * n_sub
    tk_c = loop.step_value()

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
    outer = loop.run(acc_init + carried)
    with outer as (kiv, state):
        accs = list(state[:n_acc])
        fa0 = list(state[n_acc : n_acc + m_sub])
        fb0 = list(state[n_acc + m_sub : n_acc + m_sub + n_sub])
        carried_pf = list(
            state[n_acc + m_sub + n_sub :]
        )  # depth 2: slab s+1 loaded one trip ago
        kb_next = loop.ahead(kiv, depth)
        pf, ld_thunks = [], []
        if pipe.placement.ld_span:
            ld_thunks = global_load_thunks(kb_next, pf)
        else:
            pf = global_load(kb_next)
        pipe.fence()

        def stream(fa, fb):
            ha = [halves(v) for v in fa]
            hb = [halves(v) for v in fb]
            out = []
            for sub in range(2):
                for mi in range(m_sub):
                    for nj in range(n_sub):

                        def run(sub=sub, mi=mi, nj=nj):
                            i = mi * n_sub + nj
                            accs[i] = atom(b, ha[mi][sub], hb[nj][sub], accs[i])

                        out.append(run)
            return out

        cur = (fa0, fb0)
        n_a = nh - 1  # phase A streams: K halves 0 .. nh-2
        for h, my_loads in enumerate(pipe.split_loads(ld_thunks, n_a)):
            s_h = stream(*cur)
            nxt_a, nxt_b = [None] * m_sub, [None] * n_sub
            reads_h = read_thunks(h + 1, nxt_a, nxt_b)
            pipe.phase_a(s_h, my_loads, reads_h)
            cur = (nxt_a, nxt_b)
        pipe.barrier()  # barrier 1: slab s fully read
        s1 = stream(*cur)
        stores = store_thunks(carried_pf if depth == 2 else pf)
        rest = pipe.phase_b1(s1, stores)
        pipe.barrier()  # barrier 2: slab s+1 in LDS
        fa0n, fb0n = [None] * m_sub, [None] * n_sub
        pipe.phase_b2(rest, read_thunks(0, fa0n, fb0n))
        loop.carry(*accs, *fa0n, *fb0n, *(pf if depth == 2 else []))

    res = list(outer.results)
    acc = AccLayout(m_sub, n_sub)
    w = Wave(wm, wn, warp_m, warp_n, r16, g)
    if epilogue == "lds":
        LdsStagedStore(
            acc, M_LEN, N_LEN, F16, ragged, tile_m, tile_n, lds_elems, n_thr
        ).emit(b, c_ptr, lds, res, m_macro, n_macro, tid, w)
    else:
        DirectStore(acc, M_LEN, N_LEN, F16, ragged).emit(
            b, c_ptr, res, m_macro, n_macro, w
        )
    b.ret()
    return b.kernel, mma
