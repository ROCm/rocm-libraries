# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`atom_dma_f8`: the gfx950 f8 LDS-DMA GEMM written with atoms (AICK-3607, WP7).

The control is `build_dma_gemm_f8` (`tiling_gemm_general_f8`), unchanged. This file expresses the
same kernel with atoms only:

| Part                         | Atom                                                         |
|------------------------------|--------------------------------------------------------------|
| tile order, wave layout      | `BlockMap`, `WaveGrid` (`rocke.tiling.grid`)                 |
| LDS slot and its swizzle     | `LdsTile`, `XorSwizzle` (`rocke.tiling.lds_tile`, `swizzle`) |
| global -> LDS                | `AsyncLdsTileCopy` (G2L mover `async_lds`, `rocke.tiling.copy`) |
| ring, waits, barrier         | `RingPipeline` + `SyncLedger` (`rocke.tiling.pipeline`, `sync`) |
| LDS -> registers             | `MmaOperandReader` (`rocke.tiling.copy`), `KPack.join`       |
| MFMA                         | `MmaAtom` (f8 16x16x128, `rocke.tiling.mma_atom`)            |
| epilogue                     | `select_c_store`: `PermlaneWideStore` or `FragmentStore` (`rocke.tiling.epilogue`) |
| K loop, buffers              | `KLoop`, `GlobalMatrix`, `lds_buffer`, `lds_addresses`       |

The f8 data move as an f16 view (WP2 `reinterpret`): an f8 row of `tile_k` bytes is `tile_k / 2`
view elements. Only `MmaAtom` sees f8.

Not ported from the control: the `lds` epilogue, the `ablate` and `timing_probe` probes.
"""

from __future__ import annotations

from rocke.tiling.budget import checked_budget
from rocke.tiling.copy import AsyncLdsTileCopy, GlobalMatrix, MmaOperandReader
from rocke.tiling.device import DeviceProfile
from rocke.tiling.epilogue import (
    AccLayout,
    FragmentStore,
    PermlaneWideStore,
    select_c_store,
)
from rocke.tiling.grid import BlockMap, WaveGrid
from rocke.tiling.lds_tile import lds_addresses, lds_buffer, make_lds_tile
from rocke.tiling.mma_atom import KPack, MmaAtom
from rocke.tiling.pipeline import KLoop, RingPipeline, RingPlacement
from rocke.tiling.swizzle import XorSwizzle
from rocke.tiling.sync import priority

# Tuning table: the LDS swizzle of a ring slot row (tile_k = 128 bytes): chunk c of row r at c ^ (r % 8).
SWIZZLE = XorSwizzle(128, 0, 0)


@checked_budget
def build_atom_dma_f8(
    M_LEN: int,
    N_LEN: int,
    K_LEN: int,
    *,
    arch: str = "gfx950",
    tile_m: int = 256,
    tile_n: int = 256,
    tile_k: int = 128,
    waves_m: int = 4,
    waves_n: int = 2,
    stages: int = 2,
    group_m: int = 0,
    device: DeviceProfile | None = None,
    dma_waves: int = 0,
    epilogue: str = "wide",
    mac_prio: int = 0,
    dma_spread: float = 0.0,
    dma_pos: str = "pre",
    waves_per_eu: int | None = None,
    strategy: str | None = None,
    placement: RingPlacement | None = None,
):
    """Direct-to-LDS f8 GEMM from atoms. K must be a multiple of `tile_k` (128). Returns
    `(kernel, mma)`. Kernel convention as in `build_dma_gemm_f8`."""
    from rocke.core.ir import F16, F32, FP8E4M3, I32, IRBuilder, PtrType

    if device is None:
        raise ValueError("build_atom_dma_f8 needs device=DeviceProfile(...)")
    if epilogue not in ("wide", "wide_nt", "frag"):
        raise ValueError(f"epilogue must be wide, wide_nt or frag -- {epilogue!r}")
    if tile_k != 128:
        raise ValueError(f"tile_k must be 128 -- tile_k={tile_k}")
    if K_LEN % tile_k:
        raise ValueError(
            f"K must be a multiple of tile_k -- K={K_LEN}, tile_k={tile_k}"
        )
    mat_a, mat_b = GlobalMatrix(M_LEN, K_LEN, FP8E4M3), GlobalMatrix(
        N_LEN, K_LEN, FP8E4M3
    )
    tkv, kv = tile_k // 2, K_LEN // 2  # in f16 view elements
    n_waves = waves_m * waves_n
    warp_m, warp_n = tile_m // waves_m, tile_n // waves_n
    atom = MmaAtom(arch, FP8E4M3, FP8E4M3, F32, (16, 16, tile_k), (warp_m, warp_n))
    m_sub, n_sub = warp_m // 16, warp_n // 16
    if warp_m % 16 or warp_n % 16:
        raise ValueError(
            f"wave tile must be a multiple of the atom -- {warp_m}x{warp_n}"
        )
    dma_waves = dma_waves or n_waves
    if not 1 <= dma_waves <= n_waves:
        # The control builds dma_waves > n_waves; then no wave loads the upper rows of a slot.
        raise ValueError(
            f"dma_waves must be in [1, {n_waves}] -- dma_waves={dma_waves}"
        )
    if placement is not None and (dma_pos, dma_spread) != ("pre", 0.0):
        raise ValueError(
            "pass the DMA placement either as placement= or as dma_pos/dma_spread"
        )

    # One ring slot per operand: rows of tile_k bytes, swizzled by `SWIZZLE`.
    tile_a = make_lds_tile(tile_m, tkv, F16, SWIZZLE)
    tile_b = make_lds_tile(tile_n, tkv, F16, SWIZZLE)
    copy_a = AsyncLdsTileCopy(tile_a, mat_a.row_bytes, dma_waves, arch, stages)
    copy_b = AsyncLdsTileCopy(tile_b, mat_b.row_bytes, dma_waves, arch, stages)
    for tile in (
        tile_m,
        tile_n,
    ):  # the control's rule: every wave owns whole DMA blocks
        if tile % (copy_a.rows_per_op * n_waves):
            raise ValueError(
                f"tile must divide by {copy_a.rows_per_op * n_waves} -- tile={tile}"
            )
    lds_bytes = copy_a.ring_bytes + copy_b.ring_bytes

    b = IRBuilder(
        f"tiling_atom_dma_f8_{tile_m}x{tile_n}x{tile_k}_s{stages}_w{waves_m}x{waves_n}_{arch}"
    )
    b.kernel.attrs["max_workgroup_size"] = 64 * n_waves
    if waves_per_eu is not None:
        b.kernel.attrs["waves_per_eu"] = waves_per_eu
    if strategy:
        b.kernel.attrs["scheduler_strategy"] = strategy
    # The pointers keep the F16 element type: the data are bytes; the type sets the C store stride.
    a_ptr = b.param("A", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    b_ptr = b.param("B", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    c_ptr = b.param("C", PtrType(F16, "global"), noalias=True, writeonly=True, align=16)
    b.param("M", I32)
    b.param("N", I32)
    b.param("K", I32)

    c = b.const_i32
    tid = b.thread_id_x()
    grid = WaveGrid(waves_m, waves_n)
    wave, lane, wm, wn = grid.emit(b, tid)
    m_macro, n_macro = BlockMap.for_problem(
        M_LEN, N_LEN, tile_m, tile_n, group_m, device
    ).origin(b, tile_m, tile_n)

    lds = lds_buffer(b, F16, nbytes=lds_bytes, name="lds")
    a_base, b_base = lds_addresses(b, lds, (0, copy_a.ring_bytes))
    if (
        tile_a.swizzle != tile_b.swizzle
    ):  # A and B share the lane coordinates of the DMA ops
        raise ValueError("A and B slots must use the same swizzle")
    lanes = copy_a.lane_coords(b, lane)
    wave_u = grid.uniform(b, wave)
    bound_a = copy_a.bind(
        b,
        lanes,
        mat_a.resource(b, a_ptr),
        m_macro,
        wave,
        a_base,
    )
    bound_b = copy_b.bind(
        b,
        lanes,
        mat_b.resource(b, b_ptr),
        n_macro,
        wave,
        b_base,
    )

    def slab_ops(slot, k_view):
        return bound_a.ops(b, slot, k_view) + bound_b.ops(b, slot, k_view)

    acc_layout = AccLayout(m_sub, n_sub)
    wide = (
        select_c_store(epilogue, arch, M_LEN, N_LEN, tile_m, tile_n, acc_layout)
        == "permlane_wide"
    )
    reader_a = MmaOperandReader(
        tile_a, row_perm=PermlaneWideStore.row_permutation if wide else None
    )
    reader_b = MmaOperandReader(tile_b)
    offs_a, offs_b = reader_a.lane_offsets(b, lane), reader_b.lane_offsets(b, lane)
    kpack = KPack(
        reader_a.width, atom.operand_bytes
    )  # two 16-byte reads per 32-byte operand

    def read_slab(slot):
        row_a = grid.offset(b, wm, warp_m, base=reader_a.slot_row(b, slot))
        row_b = grid.offset(b, wn, warp_n, base=reader_b.slot_row(b, slot))
        base_a = [reader_a.base(b, off, row_a) for off in offs_a]
        base_b = [reader_b.base(b, off, row_b, copy_a.ring_elems) for off in offs_b]
        pa = [
            kpack.join(b, [reader_a.read(b, lds, base, i) for base in base_a])
            for i in range(m_sub)
        ]
        pb = [
            kpack.join(b, [reader_b.read(b, lds, base, j) for base in base_b])
            for j in range(n_sub)
        ]
        return pa, pb

    def mfma_stream(group):
        pa, pb = group

        def stream(accs):
            out = []
            for mi in range(m_sub):
                for nj in range(n_sub):

                    def run(mi=mi, nj=nj):
                        i = mi * n_sub + nj
                        accs[i] = atom(b, pa[mi], pb[nj], accs[i])

                    out.append(run)
            return out

        return stream

    role = grid.role_test(b, wave_u, dma_waves)
    ring = RingPipeline(
        b,
        arch,
        stages,
        copy_a.ops_per_wave + copy_b.ops_per_wave,
        placement or RingPlacement(dma_pos, dma_spread),
        role_test=role,
    )
    loop = KLoop(b, kv, tkv)
    ring.prologue(lambda slot: slab_ops(c(slot), loop.k(slot)))
    acc_init = [(f"acc{i}", atom.zero(b)) for i in range(m_sub * n_sub)]
    outer = loop.run(acc_init)
    with outer as (kiv, acc_vals):
        cur, nxt = ring.begin_trip(kiv, loop.step_value())
        pending = ring.place_dma(slab_ops(nxt, ring.next_k(kiv, tkv, loop.last())))
        group = read_slab(cur)
        if mac_prio:
            priority(b, mac_prio)
        accs = ring.run_trip(pending, mfma_stream(group), list(acc_vals))
        if mac_prio:
            priority(b, 0)
        loop.carry(*accs)
    ring.drain()

    res = list(outer.results)[: m_sub * n_sub]
    m0 = grid.offset(b, wm, warp_m, base=m_macro)
    n0 = grid.offset(b, wn, warp_n, base=n_macro)
    if wide:
        PermlaneWideStore(acc_layout, M_LEN, F16, streaming=epilogue == "wide_nt").emit(
            b, c_ptr, res, m0, n0, lane
        )
    else:
        FragmentStore(atom.tile_mma.c_desc, M_LEN, N_LEN, F16, F32).emit(
            b, c_ptr, res, m0, n0, tid
        )
    b.ret()
    return b.kernel, atom.tile_mma
