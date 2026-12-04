# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`atom_dma`: the gfx950 f16 LDS-DMA GEMM written with atoms (AICK-3607, WP7 part 2).

The control is `build_dma_gemm` (`tiling_gemm_general`), unchanged. This file expresses two of its
loop forms with atoms only. The first two cover every `select_config` shape.

| Loop form (`schedule=`) | Pipeline         | Control path                                    |
|-------------------------|------------------|-------------------------------------------------|
| `""` (ring)             | `RingPipeline`   | default path (`pace` "", "mix", "end")          |
| `"plr2"`                | `MidBarrierRing` | `schedule="plr2"` (with and without `peel`)     |
| `"pingpong"`            | `PingPongRing`   | `pingpong=True` (`pp_order`, `pp_dma`)          |

| Part                         | Atom                                                         |
|------------------------------|--------------------------------------------------------------|
| tile order, wave layout      | `BlockMap`, `WaveGrid` (`rocke.tiling.grid`)                 |
| LDS slot and its swizzle     | `LdsTile`, `XorSwizzle` (`rocke.tiling.lds_tile`, `swizzle`) |
| global -> LDS                | `AsyncLdsTileCopy` (G2L mover `async_lds`, `rocke.tiling.copy`) |
| ring, waits, barrier         | `RingPipeline` / `MidBarrierRing` / `PingPongRing` + `SyncLedger` |
| LDS -> registers             | `MmaOperandReader` (`rocke.tiling.copy`)                     |
| MFMA                         | `MmaAtom` (f16 16x16x32, `rocke.tiling.mma_atom`)            |
| epilogue                     | `select_c_store`: `PermlaneWideStore` or `FragmentStore` (`rocke.tiling.epilogue`) |
| K loop, buffers              | `KLoop`, `GlobalMatrix`, `lds_buffer`, `lds_addresses`       |

Not ported from the control: `plr`, `staging="reg"`, `warp_m_dma`, the `pace` values
"late", "even" and "half", `order`, other MFMA atoms, and the probes (`ablate`, `timing_probe`).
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
from rocke.tiling.mma_atom import MmaAtom
from rocke.tiling.pipeline import (
    KLoop,
    MidBarrierRing,
    PingPongPlacement,
    PingPongRing,
    RingPipeline,
    RingPlacement,
)
from rocke.tiling.swizzle import XorSwizzle
from rocke.tiling.sync import priority

# Tuning table: the swizzle of one slot row per `tile_k` (the control's choice): 128-byte rows
# `chunk ^ (row % 8)`, 64-byte rows `chunk ^ ((row >> 1) % 4)`.
SWIZZLE = {64: XorSwizzle(128, 0, 0), 32: XorSwizzle(64, 1, 0)}


@checked_budget
def build_atom_dma(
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
    stages: int = 2,
    group_m: int = 0,
    device: DeviceProfile | None = None,
    dma_waves: int = 0,
    epilogue: str = "wide",
    mac_prio: int = 0,
    schedule: str = "",
    peel: bool = False,
    dma_pos: str = "",
    dma_spread: float = 0.0,
    waves_per_eu: int | None = None,
    strategy: str | None = None,
    pp_order: str = "dma_first",
    block_align: int | None = None,
    placement: RingPlacement | PingPongPlacement | None = None,
):
    """Direct-to-LDS f16 GEMM from atoms. K must be a multiple of `tile_k` (32 or 64). M and N
    may be ragged (the `frag` epilogue clips). Returns `(kernel, mma)`. Kernel convention as in
    `build_dma_gemm`.

    **dma_pos** defaults to `pre` for the ring and to `mix` for `plr2` (the control's placements).
    **block_align**: start every basic block (so the hot loop) at this byte alignment
    (`-align-all-blocks`, see `rocke.helpers.compile`). `None`: 8 for `plr2` when every wave issues
    DMA (a one-block loop), else 0 (off). gfx9 does
    not align loops; with `plr2` the loop start offset moved throughput by 1 % (4096^3: 0.990 at an
    offset of 4 mod 8, 1.001 aligned).
    **pp_order** (`pingpong` only): `dma_first` or `read_first`, the lead group's DMA before or after
    its LDS reads. With `pingpong`, `dma_waves` is all waves (both groups issue DMA) or half of them
    (only the lead group issues DMA; the control's `pp_dma` other than `both`).
    **epilogue** defaults to `wide` (the control defaults to `frag`; `select_config` always passes
    `wide`). `wide` falls back to `frag` when the grid has partial tiles.
    """
    from rocke.core.ir import F16, F32, I32, IRBuilder, PtrType

    if device is None:
        raise ValueError("build_atom_dma needs device=DeviceProfile(...)")
    if epilogue not in ("wide", "wide_nt", "frag"):
        raise ValueError(f"epilogue must be wide, wide_nt or frag -- {epilogue!r}")
    if schedule not in ("", "plr2", "pingpong"):
        raise ValueError(f"schedule must be '', 'plr2' or 'pingpong' -- {schedule!r}")
    if tile_k not in SWIZZLE:
        raise ValueError(f"tile_k must be 32 or 64 -- tile_k={tile_k}")
    if K_LEN % tile_k:
        raise ValueError(
            f"K must be a multiple of tile_k -- K={K_LEN}, tile_k={tile_k}"
        )
    mat_a, mat_b = GlobalMatrix(M_LEN, K_LEN, F16), GlobalMatrix(N_LEN, K_LEN, F16)
    if schedule == "pingpong":
        if (dma_pos, dma_spread) != ("", 0.0):
            raise ValueError("pingpong takes pp_order, not dma_pos/dma_spread")
        if pp_order not in ("dma_first", "read_first"):
            raise ValueError(
                f"pp_order must be dma_first or read_first -- {pp_order!r}"
            )
        if placement is not None and (
            not isinstance(placement, PingPongPlacement) or pp_order != "dma_first"
        ):
            raise ValueError("pingpong takes a PingPongPlacement or pp_order, not both")
        placement = placement or PingPongPlacement(pp_order == "dma_first")
    else:
        if pp_order != "dma_first":
            raise ValueError("pp_order applies to schedule='pingpong' only")
        if placement is not None and (
            not isinstance(placement, RingPlacement)
            or (dma_pos, dma_spread) != ("", 0.0)
        ):
            raise ValueError(
                "pass a RingPlacement either as placement= or as dma_pos/dma_spread"
            )
        if placement is None:
            # The control's ring guards each DMA op of a DMA wave; plr2 branches the whole stream.
            placement = RingPlacement(
                dma_pos or ("mix" if schedule == "plr2" else "pre"),
                dma_spread,
                "stream" if schedule == "plr2" else "op",
            )
    if peel and schedule != "plr2":
        raise ValueError("peel applies to schedule='plr2' only")
    n_waves = waves_m * waves_n
    warp_m, warp_n = tile_m // waves_m, tile_n // waves_n
    if warp_m % 16 or warp_n % 16:
        raise ValueError(
            f"wave tile must be a multiple of the atom -- {warp_m}x{warp_n}"
        )
    atom = MmaAtom(arch, F16, F16, F32, (16, 16, 32), (warp_m, warp_n))
    m_sub, n_sub, k_sub = warp_m // 16, warp_n // 16, tile_k // 32
    n_tiles = K_LEN // tile_k
    dma_waves = dma_waves or n_waves
    if not 1 <= dma_waves <= n_waves:
        raise ValueError(
            f"dma_waves must be in [1, {n_waves}] -- dma_waves={dma_waves}"
        )
    if schedule == "plr2":
        if stages != MidBarrierRing.stages or k_sub != MidBarrierRing.k_groups:
            raise ValueError(
                "schedule='plr2' needs stages=2 and tile_k=64 (two K groups per slab)"
            )
        if n_tiles < 2:
            raise ValueError("schedule='plr2' needs >= 2 K slabs")
    if schedule == "pingpong":
        # Wave w runs on SIMD w % 4: with 8 waves each SIMD holds one wave of each group.
        if n_waves % 8 or n_tiles < 2:
            raise ValueError("schedule='pingpong' needs 8k waves and >= 2 K slabs")
        if dma_waves not in (n_waves, n_waves // 2):
            raise ValueError(
                f"pingpong needs dma_waves = {n_waves} (both groups) or {n_waves // 2} (lead)"
            )

    tile_a = make_lds_tile(tile_m, tile_k, F16, SWIZZLE[tile_k])
    tile_b = make_lds_tile(tile_n, tile_k, F16, SWIZZLE[tile_k])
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

    b = IRBuilder(
        f"tiling_atom_dma_{tile_m}x{tile_n}x{tile_k}_s{stages}_w{waves_m}x{waves_n}"
        f"{'_' + schedule if schedule else ''}_{arch}"
    )
    b.kernel.attrs["max_workgroup_size"] = 64 * n_waves
    if block_align is None:
        # Only a one-block loop: with DMA waves the loop has branches, and aligning every block
        # changes the block layout inside the loop.
        block_align = 8 if schedule == "plr2" and dma_waves == n_waves else 0
    if block_align:
        b.kernel.attrs["block_align"] = block_align
    if waves_per_eu is not None:
        b.kernel.attrs["waves_per_eu"] = waves_per_eu
    if strategy:
        b.kernel.attrs["scheduler_strategy"] = strategy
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

    # Two LDS buffers, as in the control: the A ring and the B ring.
    lds_a = lds_buffer(b, F16, nbytes=copy_a.ring_bytes, name="lds_a")
    lds_b = lds_buffer(b, F16, nbytes=copy_b.ring_bytes, name="lds_b")
    (a_base,), (b_base,) = lds_addresses(b, lds_a), lds_addresses(b, lds_b)
    # A and B slots share the swizzle and the row size, so they share the lane coordinates.
    lanes = copy_a.lane_coords(b, lane)
    wave_u = grid.uniform(b, wave)
    bound_a = copy_a.bind(b, lanes, mat_a.resource(b, a_ptr), m_macro, wave, a_base)
    bound_b = copy_b.bind(b, lanes, mat_b.resource(b, b_ptr), n_macro, wave, b_base)

    def slab_ops(slot, k_elem):
        return bound_a.ops(b, slot, k_elem) + bound_b.ops(b, slot, k_elem)

    acc_layout = AccLayout(m_sub, n_sub)
    wide = (
        select_c_store(epilogue, arch, M_LEN, N_LEN, tile_m, tile_n, acc_layout)
        == "permlane_wide"
    )
    # `xor_on="element"`: the control's index form. With the other form LLVM does not fold the B ring
    # base into the loop-invariant address under `plr2` (see `LdsTile.index`).
    reader_a = MmaOperandReader(
        tile_a,
        row_perm=PermlaneWideStore.row_permutation if wide else None,
        xor_on="element",
    )
    reader_b = MmaOperandReader(tile_b, xor_on="element")
    offs_a, offs_b = reader_a.lane_offsets(b, lane), reader_b.lane_offsets(b, lane)

    def read_group(slot, kk):
        """K group `kk` of ring slot `slot`: [A pieces by mi] + [B pieces by nj]. One 16-byte
        read is one atom operand (part `kk` of the row)."""
        row_a = grid.offset(b, wm, warp_m, base=reader_a.slot_row(b, slot))
        row_b = grid.offset(b, wn, warp_n, base=reader_b.slot_row(b, slot))
        base_a = reader_a.base(b, offs_a[kk], row_a)
        base_b = reader_b.base(b, offs_b[kk], row_b)
        pa = [reader_a.read(b, lds_a, base_a, i) for i in range(m_sub)]
        pb = [reader_b.read(b, lds_b, base_b, j) for j in range(n_sub)]
        return pa + pb

    def mfma_stream(groups):
        """MFMA thunks over K groups `groups` (each [A pieces] + [B pieces]), order k, m, n."""

        def stream(accs):
            out = []
            for values in groups:
                pa, pb = values[:m_sub], values[m_sub:]
                for mi in range(m_sub):
                    for nj in range(n_sub):

                        def run(pa=pa, pb=pb, mi=mi, nj=nj):
                            i = mi * n_sub + nj
                            accs[i] = atom(b, pa[mi], pb[nj], accs[i])

                        out.append(run)
            return out

        return stream

    role = grid.role_test(b, wave_u, dma_waves)
    ops_per_slab = copy_a.ops_per_wave + copy_b.ops_per_wave
    loop = KLoop(b, K_LEN, tile_k)
    acc_init = [(f"acc{i}", atom.zero(b)) for i in range(m_sub * n_sub)]
    n_acc = m_sub * n_sub

    def store(res):
        m0 = grid.offset(b, wm, warp_m, base=m_macro)
        n0 = grid.offset(b, wn, warp_n, base=n_macro)
        if wide:
            PermlaneWideStore(
                acc_layout, M_LEN, F16, streaming=epilogue == "wide_nt"
            ).emit(b, c_ptr, res, m0, n0, lane)
        else:
            FragmentStore(atom.tile_mma.c_desc, M_LEN, N_LEN, F16, F32).emit(
                b, c_ptr, res, m0, n0, tid
            )

    if schedule == "pingpong":
        half = n_waves // 2
        ring = PingPongRing(
            b,
            arch,
            stages,
            ops_per_slab,
            lag_issues=dma_waves == n_waves,
            placement=placement,
            role_test=role,
            prio=mac_prio,
        )
        ring.prologue(lambda slab: slab_ops(c(slab), loop.k(slab)))
        n_ops = k_sub * (m_sub + n_sub)

        def read_slab(kiv):
            slot = ring.slot(kiv, loop.step_value())
            return [v for kk in range(k_sub) for v in read_group(slot, kk)]

        def groups_of(flat):
            per = m_sub + n_sub
            return [flat[kk * per : (kk + 1) * per] for kk in range(k_sub)]

        all_groups = lambda flat: mfma_stream(groups_of(flat))  # noqa: E731

        def dma_ahead(kiv):
            slot, k = ring.ahead_slab(kiv, tile_k, loop.last())
            return slab_ops(slot, k)

        with ring.groups(grid.role_test(b, wave_u, half)) as (lead_ctx, lag_ctx):
            with lead_ctx:
                lead = loop.run(acc_init, iv_name="kp0")
                with lead as (kiv, acc_vals), ring.steady("lead"):
                    accs = ring.lead_trip(
                        list(acc_vals),
                        lambda kiv=kiv: read_slab(kiv),
                        all_groups,
                        lambda kiv=kiv: dma_ahead(kiv),
                    )
                    loop.carry(*accs)
                ring.drain("lead")
                store(list(lead.results))
            with lag_ctx:
                first = ring.lag_head(
                    lambda: read_slab(loop.k(0)), lambda: dma_ahead(loop.k(0))
                )
                lag = loop.run(
                    acc_init + [(f"op{j}", v) for j, v in enumerate(first)],
                    first=1,
                    iv_name="kp1",
                )
                with lag as (kiv, state), ring.steady("lag"):
                    accs, ops = ring.lag_trip(
                        list(state[:n_acc]),
                        list(state[n_acc:]),
                        lambda kiv=kiv: read_slab(kiv),
                        all_groups,
                        lambda kiv=kiv: dma_ahead(kiv),
                    )
                    loop.carry(*accs, *ops)
                res = list(lag.results)
                accs = ring.lag_tail(
                    res[:n_acc], res[n_acc : n_acc + n_ops], all_groups
                )
                ring.drain("lag")
                store(accs)
        b.ret()
        return b.kernel, atom.tile_mma

    if schedule == "plr2":
        ring = MidBarrierRing(b, arch, ops_per_slab, placement, role, mac_prio)
        first = ring.prologue(lambda s: slab_ops(c(s), loop.k(s)), read_group)
        one = lambda vals: mfma_stream([vals])  # noqa: E731
        trips = n_tiles - 2 if peel else n_tiles
        accs = [acc for _, acc in acc_init]
        if trips:
            body = loop.run(
                acc_init + [(f"g{j}", v) for j, v in enumerate(first)],
                trips=trips,
                iv_name="kq",
            )
            with body as (kiv, state), ring.steady():
                accs, first_next = ring.trip(
                    kiv,
                    loop.step_value(),
                    list(state[:n_acc]),
                    list(state[n_acc:]),
                    read_group,
                    one,
                    lambda slot, kiv=kiv: slab_ops(
                        slot, ring.next_k(kiv, tile_k, loop.last())
                    ),
                )
                loop.carry(*accs, *first_next)
            accs = list(body.results[:n_acc])
            first = list(body.results[n_acc:])
        for t in range(
            n_tiles - trips
        ):  # peeled trips: no DMA; the last one reads nothing more
            accs, first = ring.trip(
                loop.k(trips + t),
                loop.step_value(),
                accs,
                first,
                read_group,
                one,
                None,
                read_next=t == 0,
            )
        ring.drain()
        res = accs
    else:
        ring = RingPipeline(b, arch, stages, ops_per_slab, placement, role_test=role)
        ring.prologue(lambda slot: slab_ops(c(slot), loop.k(slot)))
        outer = loop.run(acc_init)
        with outer as (kiv, acc_vals):
            cur, nxt = ring.begin_trip(kiv, loop.step_value())
            pending = ring.place_dma(
                slab_ops(nxt, ring.next_k(kiv, tile_k, loop.last()))
            )
            groups = [read_group(cur, kk) for kk in range(k_sub)]
            if mac_prio:
                priority(b, mac_prio)
            post = placement.dma_pos == "post"
            accs = ring.run_trip(
                [] if post else pending, mfma_stream(groups), list(acc_vals)
            )
            if mac_prio:
                priority(b, 0)
            if post:  # after the priority drops, as the control's pace="end"
                ring.issue(pending)
            loop.carry(*accs)
        ring.drain()
        res = list(outer.results)[:n_acc]

    store(res)
    b.ret()
    return b.kernel, atom.tile_mma
