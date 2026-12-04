# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`atom_k32`: the gfx942 K32 kernel from atoms (AICK-3607, WP7).

Re-expresses `build_gfx942_gemm` (`tiling_gemm_gfx942`), which stays unchanged as the control.
Two LDS slots of 32-K slabs, filled through registers; schedules `simple` and `pipe`.

| Part                      | Atom                                                              |
|---------------------------|-------------------------------------------------------------------|
| tile order, wave layout   | `BlockMap` (die count from `DeviceProfile`), `WaveGrid`           |
| LDS slab and swizzle      | `LdsTile` with `XorSwizzle(64, 1)`: chunk `ch ^ ((r >> 1) & 3)`    |
| global -> LDS             | `RegStagedTileCopy` with 2 slots                                  |
| LDS -> registers          | `MmaOperandReader` (`at_slot`)                                    |
| one read -> two operands  | `KPack(16, 8)`                                                    |
| MFMA                      | `MmaAtom` (f16 16x16x16, f8 16x16x32)                             |
| trip placement            | `TwoSlotPipeline`, `TwoSlotPlacement`                             |
| epilogue                  | `DirectStore`                                                     |

Not ported: the `ablate` probes of the control.
"""

from __future__ import annotations

from rocke.tiling.budget import checked_budget
from rocke.tiling.copy import MmaOperandReader, RegStagedTileCopy
from rocke.tiling.device import DeviceProfile
from rocke.tiling.epilogue import AccLayout, DirectStore, Wave
from rocke.tiling.grid import BlockMap, WaveGrid
from rocke.tiling.lds_tile import make_lds_tile
from rocke.tiling.mma_atom import KPack, MmaAtom
from rocke.tiling.pipeline import TwoSlotPipeline, TwoSlotPlacement
from rocke.tiling.swizzle import XorSwizzle
from rocke.tiling.sync import barrier

SLAB_K = 32  # one 16-byte read per lane per atom row covers the whole slab


@checked_budget
def build_atom_k32(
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
    device: DeviceProfile | None = None,
    prio: int = 0,
    fence: bool = True,
    schedule: str = "simple",
    depth: int = 1,
    f8: bool = False,
    placement: TwoSlotPlacement | None = None,
):
    """Build the kernel. Returns `(kernel, mma)`. `tile_k` is fixed to 32 (f16 view elements)."""
    from rocke.core.ir import F16, F32, FP8E4M3, I32, IRBuilder, PtrType

    if device is None:
        raise ValueError(
            "build_atom_k32 needs device=DeviceProfile(...): the tile order reads its die count"
        )
    placement = placement or TwoSlotPlacement(schedule, depth, prio, fence)
    tile_k = SLAB_K
    n_waves = waves_m * waves_n
    warp_m, warp_n = tile_m // waves_m, tile_n // waves_n
    if tile_m % waves_m or tile_n % waves_n or warp_m % 16 or warp_n % 16:
        raise ValueError(f"bad tile/wave split {tile_m}x{tile_n} / {waves_m}x{waves_n}")
    if K_LEN % tile_k:
        raise ValueError(f"K must be a multiple of {tile_k} -- K={K_LEN}")
    n_tiles = K_LEN // tile_k
    if placement.schedule == "pipe" and n_tiles < 2:
        raise ValueError("schedule='pipe' needs K >= 64")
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
    b = IRBuilder(f"tiling_atom_k32_{tile_m}x{tile_n}_w{waves_m}x{waves_n}_{arch}")
    b.kernel.attrs["max_workgroup_size"] = n_thr
    a_ptr = b.param("A", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    b_ptr = b.param("B", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    c_ptr = b.param("C", PtrType(F16, "global"), noalias=True, writeonly=True, align=16)
    b.param("M", I32)
    b.param("N", I32)
    b.param("K", I32)

    c = b.const_i32
    tid = b.thread_id_x()
    wave, lane, wm, wn = WaveGrid(waves_m, waves_n).emit(b, tid)
    block_map = BlockMap.for_problem(M_LEN, N_LEN, tile_m, tile_n, group_m, device)
    m_macro, n_macro = block_map.origin(b, tile_m, tile_n)

    # LDS: per operand two slots of rows of 32 f16 (64 B); chunk `ch` of row `r` at `ch ^ ((r >> 1) & 3)`.
    swizzle = XorSwizzle(tile_k * 2, 1)
    tile_a = make_lds_tile(tile_m, tile_k, F16, swizzle)
    tile_b = make_lds_tile(tile_n, tile_k, F16, swizzle)
    copy_a = RegStagedTileCopy(tile_a, K_LEN, n_thr, arch, slots=2)
    copy_b = RegStagedTileCopy(tile_b, K_LEN, n_thr, arch, slots=2)
    if (copy_a.lds_elems + copy_b.lds_elems) * 2 > 64 * 1024:
        raise ValueError(
            f"LDS ring needs {(copy_a.lds_elems + copy_b.lds_elems) * 2} B (> 64 KiB)"
        )
    lds_a = b.smem_alloc(F16, [copy_a.lds_elems], name_hint="lds_a")
    lds_b = b.smem_alloc(F16, [copy_b.lds_elems], name_hint="lds_b")

    lanes = copy_a.lane_coords(b, tid)
    rsrc_a = b.buffer_rsrc(a_ptr, c(M_LEN * K_LEN * 2))
    rsrc_b = b.buffer_rsrc(b_ptr, c(N_LEN * K_LEN * 2))
    bound_a = copy_a.bind(b, lanes, rsrc_a, m_macro, lds_a)
    bound_b = copy_b.bind(b, lanes, rsrc_b, n_macro, lds_b)
    bound_a.emit_lane_index(b, bound_b)
    n_ld_a = copy_a.passes

    def load_thunks(kb, out):
        return bound_a.load_ops(b, kb, out) + bound_b.load_ops(b, kb, out, n_ld_a)

    def load(kb):
        out = []
        for run in load_thunks(kb, out):
            run()
        return out

    def write_thunks(vals, slot):
        return bound_a.store_ops(b, vals[:n_ld_a], slot) + bound_b.store_ops(
            b, vals[n_ld_a:], slot
        )

    # LDS -> registers: lane l reads row l % 16, chunk l // 16 of every 16-row block (one part).
    r16, g = AccLayout(m_sub, n_sub).lane_coords(b, lane)
    reader_a, reader_b = MmaOperandReader(tile_a), MmaOperandReader(tile_b)
    (lane_off,) = reader_a.lane_offsets(b, lane)
    rd_a = reader_a.base(b, lane_off, b.mul(wm, c(warp_m)))
    rd_b = reader_b.base(b, lane_off, b.mul(wn, c(warp_n)))

    def read_thunks(slot, out_a, out_b, interleave):
        """Thunks that fill `out_a` / `out_b` from `slot`: A then B, or A and B interleaved."""
        base_a = reader_a.at_slot(b, rd_a, slot)
        base_b = reader_b.at_slot(b, rd_b, slot)
        order = [("a", i) for i in range(m_sub)] + [("b", j) for j in range(n_sub)]
        if interleave:
            order = sorted(order, key=lambda o: (o[1], o[0]))
        thunks = []
        for kind, i in order:

            def run(kind=kind, i=i):
                if kind == "a":
                    out_a[i] = reader_a.read(b, lds_a, base_a, i)
                else:
                    out_b[i] = reader_b.read(b, lds_b, base_b, i)

            thunks.append(run)
        return thunks

    def read(slot, interleave=False):
        fa, fb = [None] * m_sub, [None] * n_sub
        for run in read_thunks(slot, fa, fb, interleave):
            run()
        return fa, fb

    kpack = KPack(16, atom.operand_bytes)
    piece = atom.operand_type()

    def streams(fa, fb, accs):
        """MFMA thunks of K half 0 and K half 1 of a slab."""
        ha = [kpack.split(b, v, piece) for v in fa]
        hb = [kpack.split(b, v, piece) for v in fb]
        out = ([], [])
        for half in range(2):
            for mi in range(m_sub):
                for nj in range(n_sub):

                    def run(half=half, mi=mi, nj=nj):
                        i = mi * n_sub + nj
                        accs[i] = atom(b, ha[mi][half], hb[nj][half], accs[i])

                    out[half].append(run)
        return out

    pipe = TwoSlotPipeline(b, placement)
    zero = c(0)
    tk_c = c(tile_k)
    last_k = c(K_LEN - tile_k)
    n_acc = m_sub * n_sub
    acc_init = [(f"acc{i}", atom.zero(b)) for i in range(n_acc)]

    if placement.schedule == "simple":
        for run in write_thunks(load(zero), zero):
            run()
        barrier(b)
        outer = b.scf_for_iter(zero, c(n_tiles * tile_k), tk_c, acc_init, iv_name="k")
        with outer as (kiv, acc_vals):
            cur, oth = pipe.slots(kiv, tk_c)
            accs = list(acc_vals)
            pf = []
            fa, fb = [None] * m_sub, [None] * n_sub
            pipe.simple_trip(
                load_thunks(pipe.ahead(kiv, tile_k, last_k), pf),
                lambda: read_thunks(cur, fa, fb, interleave=False),
                lambda: sum(streams(fa, fb, accs), []),
                lambda: write_thunks(pf, oth),
            )
            b.scf_yield(*accs)
    else:
        # Prologue: slab 0 -> slot 0, slabs 1 .. depth in registers, fragments of slab 0 in registers.
        for run in write_thunks(load(zero), zero):
            run()
        queue = [load(k) for k in pipe.prologue_ahead(tile_k, last_k)]
        barrier(b)
        f0a, f0b = read(zero)
        carried = (
            [(f"fa{i}", v) for i, v in enumerate(f0a)]
            + [(f"fb{j}", v) for j, v in enumerate(f0b)]
            + [(f"r{d}_{i}", v) for d, r in enumerate(queue) for i, v in enumerate(r)]
        )
        n_r = len(queue[0])
        outer = b.scf_for_iter(
            zero, c(n_tiles * tile_k), tk_c, acc_init + carried, iv_name="k"
        )
        with outer as (kiv, state):
            accs = list(state[:n_acc])
            fa = list(state[n_acc : n_acc + m_sub])
            fb = list(state[n_acc + m_sub : n_acc + m_sub + n_sub])
            flat = list(state[n_acc + m_sub + n_sub :])
            queue = [flat[d * n_r : (d + 1) * n_r] for d in range(placement.depth)]
            _cur, oth = pipe.slots(kiv, tk_c)
            pf = []
            nxt_a, nxt_b = [None] * m_sub, [None] * n_sub
            pipe.pipe_trip(
                load_thunks(pipe.ahead(kiv, tile_k, last_k), pf),
                lambda: streams(fa, fb, accs),
                lambda: write_thunks(queue[0], oth),
                lambda: read_thunks(oth, nxt_a, nxt_b, interleave=True),
            )
            b.scf_yield(
                *accs, *nxt_a, *nxt_b, *[v for r in queue[1:] + [pf] for v in r]
            )

    res = list(outer.results)
    w = Wave(wm, wn, warp_m, warp_n, r16, g)
    DirectStore(AccLayout(m_sub, n_sub), M_LEN, N_LEN, F16, ragged).emit(
        b, c_ptr, res, m_macro, n_macro, w
    )
    b.ret()
    return b.kernel, atom.tile_mma
