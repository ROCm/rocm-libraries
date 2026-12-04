# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`atom_gemm_bias_act`: the WP8 held-out kernel (AICK-3607). gfx950, f16.

`D = act(op(W) op(X) + bias)` in hipBLASLt terms: any of the four layouts `TN`, `NT`, `NN`, `TT`, a
bias along the output features, and the activations `none`, `relu`, `gelu` (tanh form). It is written
only with the atom API frozen at the WP7 exit, plus the additions that WP8 records (plan, WP8 status).

Kernel convention (as the other GEMM kernels): kernel A is `(M, K)` and kernel B is `(N, K)`, C is
`(N, M)` with M contiguous. An operand is K-major (`"k"`: stored `(rows, K)`) or MN-major (`"mn"`:
stored `(K, rows)`). For a row-major `C[m, n] = act(X[m, :] . W[n, :] + bias[n])`, kernel A is `W`
(kernel M = output features), kernel B is `X`.

| Part                         | Atom                                                              |
|------------------------------|-------------------------------------------------------------------|
| tile order, wave layout      | `BlockMap`, `WaveGrid`                                            |
| K-major operand              | `AsyncLdsTileCopy`, `MmaOperandReader` (as `atom_dma`)            |
| MN-major operand             | `AsyncLdsKRowCopy`, `MmaOperandTrReader` (`L2RT`), `KPack.join`    |
| ring, waits, barrier         | `RingPipeline` or `MidBarrierRing` (`plr2`) + `SyncLedger`, `KLoop` |
| MFMA                         | `MmaAtom` (f16 16x16x32)                                          |
| bias + activation            | `BiasActivation`                                                  |
| C store                      | `select_c_store`: `PermlaneWideStore` or `FragmentStore`          |
"""

from __future__ import annotations

from rocke.tiling.budget import checked_budget
from rocke.tiling.copy import (
    AsyncLdsKRowCopy,
    AsyncLdsTileCopy,
    GlobalMatrix,
    MmaOperandReader,
    MmaOperandTrReader,
)
from rocke.tiling.device import DeviceProfile
from rocke.tiling.epilogue import (
    AccLayout,
    BiasActivation,
    FragmentStore,
    PermlaneWideStore,
    select_c_store,
)
from rocke.tiling.grid import BlockMap, WaveGrid
from rocke.tiling.lds_tile import lds_addresses, lds_buffer, make_lds_tile
from rocke.tiling.mma_atom import KPack, MmaAtom
from rocke.tiling.pipeline import KLoop, MidBarrierRing, RingPipeline, RingPlacement
from rocke.tiling.swizzle import XorSwizzle
from rocke.tiling.sync import priority

# Tuning tables. K-major slot rows (tile_k = 64, 128 B): chunk ^ (row % 8), as atom_dma.
SWIZZLE_K = {64: XorSwizzle(128, 0, 0)}
# MN-major slot rows (tile_mn f16). A half-wave of transposed reads takes 8 K rows of 32 B. For 128
# and 256 columns the K rows are stored in k_swap23 order, so these are 8 consecutive LDS rows, and
# chunk ^ 2 * (row % 8) puts them in 8 different 32-byte bank groups. For 64 columns (128-byte rows,
# 8 rows per DMA op) chunk ^ 2 * (row % 4), no swap.
SWIZZLE_MN = {
    64: XorSwizzle(128, 0, 1, limit=8),
    128: XorSwizzle(256, 0, 1, limit=16),
    256: XorSwizzle(512, 0, 1, limit=16),
}
K_SWAP = {64: False, 128: True, 256: True}
# hipBLASLt layout (op(W), op(X)) -> (kernel A major, kernel B major)
LAYOUTS = {"TN": ("k", "k"), "NT": ("mn", "mn"), "NN": ("mn", "k"), "TT": ("k", "mn")}


class _Operand:
    """One operand: its LDS ring, DMA mover and reader, K-major or MN-major. Only atom calls."""

    def __init__(
        self,
        major,
        rows,
        K_LEN,
        tile_rows,
        tile_k,
        dma_waves,
        arch,
        stages,
        row_perm,
        F16,
    ):
        self.major = major
        self.mat = (
            GlobalMatrix(rows, K_LEN, F16)
            if major == "k"
            else GlobalMatrix(K_LEN, rows, F16)
        )
        if major == "k":
            self.tile = make_lds_tile(tile_rows, tile_k, F16, SWIZZLE_K[tile_k])
            self.copy = AsyncLdsTileCopy(
                self.tile, self.mat.row_bytes, dma_waves, arch, stages
            )
            self.reader = MmaOperandReader(
                self.tile, row_perm=row_perm, xor_on="element"
            )
        else:
            self.tile = make_lds_tile(tile_k, tile_rows, F16, SWIZZLE_MN[tile_rows])
            swap = K_SWAP[tile_rows]
            self.reader = MmaOperandTrReader(
                self.tile, row_perm=row_perm, k_swap=swap, target=arch
            )
            self.copy = AsyncLdsKRowCopy(
                self.tile, self.mat.row_bytes, dma_waves, arch, stages, k_swap=swap
            )
        self.kpack = KPack(8, 16)

    def bind(self, b, lane, ptr, macro, wave, name):
        self.lds = lds_buffer(
            b, self.tile.desc.dtype, nbytes=self.copy.ring_bytes, name=name
        )
        (base,) = lds_addresses(b, self.lds)
        lanes = self.copy.lane_coords(b, lane)
        self.bound = self.copy.bind(
            b, lanes, self.mat.resource(b, ptr), macro, wave, base
        )

    def lane_setup(self, b, lane, wave_row, blocks):
        self.blocks = blocks
        self.wave_row = wave_row
        if self.major == "k":
            self.offs = self.reader.lane_offsets(b, lane)
        else:
            self.offs = self.reader.lane_offsets(b, lane, wave_row(b), blocks)

    def read_group(self, b, slot, kk, grid):
        """Operand pieces of K group `kk` from ring slot `slot`, one per atom block."""
        if self.major == "k":
            row = self.wave_row(b, base=self.reader.slot_row(b, slot))
            base = self.reader.base(b, self.offs[kk], row)
            return [self.reader.read(b, self.lds, base, i) for i in range(self.blocks)]
        out = []
        for i in range(self.blocks):
            base = self.reader.slot_base(b, self.offs[i], slot)
            pair = [self.reader.read(b, self.lds, base, kk, h) for h in range(2)]
            out.append(self.kpack.join(b, pair))
        return out


@checked_budget
def build_atom_gemm_bias_act(
    M_LEN: int,
    N_LEN: int,
    K_LEN: int,
    *,
    arch: str = "gfx950",
    a_major: str = "k",
    b_major: str = "k",
    act: str = "none",
    bias: bool = True,
    tile_m: int = 256,
    tile_n: int = 256,
    tile_k: int = 64,
    waves_m: int = 4,
    waves_n: int = 2,
    stages: int = 2,
    group_m: int = 0,
    device: DeviceProfile | None = None,
    dma_waves: int = 0,
    epilogue: str = "wide",
    mac_prio: int = 0,
    schedule: str = "",
    block_align: int | None = None,
    placement: RingPlacement | None = None,
):
    """Build the kernel. Returns `(kernel, mma)`. Parameters `A`, `B`, `C`, `Bias` (kernel M f16
    values; ignored when `bias=False`), `M`, `N`, `K`. K must be a multiple of `tile_k` (64).
    """
    from rocke.core.ir import F16, F32, I32, IRBuilder, PtrType

    if device is None:
        raise ValueError("build_atom_gemm_bias_act needs device=DeviceProfile(...)")
    if a_major not in ("k", "mn") or b_major not in ("k", "mn"):
        raise ValueError(
            f"a_major and b_major must be 'k' or 'mn' -- {a_major}, {b_major}"
        )
    if schedule not in ("", "plr2"):
        raise ValueError(f"schedule must be '' or 'plr2' -- {schedule!r}")
    if schedule == "plr2" and (stages != 2 or K_LEN < 2 * tile_k):
        raise ValueError("schedule='plr2' needs stages=2 and >= 2 K slabs")
    if epilogue not in ("wide", "wide_nt", "frag"):
        raise ValueError(f"epilogue must be wide, wide_nt or frag -- {epilogue!r}")
    if tile_k not in SWIZZLE_K or K_LEN % tile_k:
        raise ValueError(
            f"tile_k must be 64 and divide K -- tile_k={tile_k}, K={K_LEN}"
        )
    for major, t in ((a_major, tile_m), (b_major, tile_n)):
        if major == "mn" and t not in SWIZZLE_MN:
            raise ValueError(
                f"an MN-major operand needs a tile of 64, 128 or 256 -- {t}"
            )
    n_waves = waves_m * waves_n
    warp_m, warp_n = tile_m // waves_m, tile_n // waves_n
    if warp_m % 16 or warp_n % 16:
        raise ValueError(
            f"wave tile must be a multiple of the atom -- {warp_m}x{warp_n}"
        )
    atom = MmaAtom(arch, F16, F16, F32, (16, 16, 32), (warp_m, warp_n))
    m_sub, n_sub, k_sub = warp_m // 16, warp_n // 16, tile_k // 32
    dma_waves = dma_waves or n_waves
    acc_layout = AccLayout(m_sub, n_sub)
    wide = (
        select_c_store(epilogue, arch, M_LEN, N_LEN, tile_m, tile_n, acc_layout)
        == "permlane_wide"
    )
    row_perm = PermlaneWideStore.row_permutation if wide else None
    op_a = _Operand(
        a_major, M_LEN, K_LEN, tile_m, tile_k, dma_waves, arch, stages, row_perm, F16
    )
    op_b = _Operand(
        b_major, N_LEN, K_LEN, tile_n, tile_k, dma_waves, arch, stages, None, F16
    )
    epi = BiasActivation(acc_layout, M_LEN, F16, act, bias, row_perm)

    b = IRBuilder(
        f"tiling_atom_gemm_{a_major}{b_major}_{act}{'_bias' if bias else ''}_"
        f"{tile_m}x{tile_n}x{tile_k}_s{stages}_w{waves_m}x{waves_n}_{arch}"
    )
    b.kernel.attrs["max_workgroup_size"] = 64 * n_waves
    if block_align is None:
        # atom_dma: align the one-block plr2 loop (no DMA-wave branches)
        block_align = 8 if schedule == "plr2" and dma_waves == n_waves else 0
    if block_align:
        b.kernel.attrs["block_align"] = block_align
    a_ptr = b.param("A", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    b_ptr = b.param("B", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    c_ptr = b.param("C", PtrType(F16, "global"), noalias=True, writeonly=True, align=16)
    bias_ptr = b.param(
        "Bias", PtrType(F16, "global"), noalias=True, readonly=True, align=8
    )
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

    op_a.bind(b, lane, a_ptr, m_macro, wave, "lds_a")
    op_b.bind(b, lane, b_ptr, n_macro, wave, "lds_b")
    wave_u = grid.uniform(b, wave)
    op_a.lane_setup(
        b, lane, lambda b, base=None: grid.offset(b, wm, warp_m, base=base), m_sub
    )
    op_b.lane_setup(
        b, lane, lambda b, base=None: grid.offset(b, wn, warp_n, base=base), n_sub
    )

    def slab_ops(slot, k):
        return op_a.bound.ops(b, slot, k) + op_b.bound.ops(b, slot, k)

    def mfma_stream(groups):
        def stream(accs):
            out = []
            for pa, pb in groups:
                for mi in range(m_sub):
                    for nj in range(n_sub):

                        def run(pa=pa, pb=pb, mi=mi, nj=nj):
                            i = mi * n_sub + nj
                            accs[i] = atom(b, pa[mi], pb[nj], accs[i])

                        out.append(run)
            return out

        return stream

    ops_per_slab = op_a.copy.ops_per_wave + op_b.copy.ops_per_wave
    role = grid.role_test(b, wave_u, dma_waves)
    loop = KLoop(b, K_LEN, tile_k)
    acc_init = [(f"acc{i}", atom.zero(b)) for i in range(m_sub * n_sub)]
    n_acc = m_sub * n_sub
    if schedule == "plr2":

        def read_group(slot, kk):
            return op_a.read_group(b, slot, kk, grid) + op_b.read_group(
                b, slot, kk, grid
            )

        def one(vals):
            return mfma_stream([(vals[:m_sub], vals[m_sub:])])

        ring = MidBarrierRing(
            b,
            arch,
            ops_per_slab,
            placement or RingPlacement("mix", 0.0, "stream"),
            role,
            mac_prio,
        )
        first = ring.prologue(lambda s: slab_ops(c(s), loop.k(s)), read_group)
        body = loop.run(
            acc_init + [(f"g{j}", v) for j, v in enumerate(first)], iv_name="kq"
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
        ring.drain()
        res = list(body.results)[:n_acc]
        return _store(
            b,
            epi,
            wide,
            res,
            grid,
            wm,
            wn,
            warp_m,
            warp_n,
            m_macro,
            n_macro,
            bias_ptr,
            c_ptr,
            lane,
            tid,
            acc_layout,
            atom,
            M_LEN,
            N_LEN,
            epilogue,
            F16,
            F32,
        )
    ring = RingPipeline(
        b,
        arch,
        stages,
        ops_per_slab,
        placement or RingPlacement("pre", 0.0, "op"),
        role_test=role,
    )
    ring.prologue(lambda slot: slab_ops(c(slot), loop.k(slot)))
    outer = loop.run(acc_init)
    with outer as (kiv, acc_vals):
        cur, nxt = ring.begin_trip(kiv, loop.step_value())
        pending = ring.place_dma(slab_ops(nxt, ring.next_k(kiv, tile_k, loop.last())))
        groups = [
            (op_a.read_group(b, cur, kk, grid), op_b.read_group(b, cur, kk, grid))
            for kk in range(k_sub)
        ]
        if mac_prio:
            priority(b, mac_prio)
        post = ring.placement.dma_pos == "post"
        accs = ring.run_trip(
            [] if post else pending, mfma_stream(groups), list(acc_vals)
        )
        if mac_prio:
            priority(b, 0)
        if post:
            ring.issue(pending)
        loop.carry(*accs)
    ring.drain()

    res = list(outer.results)[:n_acc]
    return _store(
        b,
        epi,
        wide,
        res,
        grid,
        wm,
        wn,
        warp_m,
        warp_n,
        m_macro,
        n_macro,
        bias_ptr,
        c_ptr,
        lane,
        tid,
        acc_layout,
        atom,
        M_LEN,
        N_LEN,
        epilogue,
        F16,
        F32,
    )


def _store(
    b,
    epi,
    wide,
    res,
    grid,
    wm,
    wn,
    warp_m,
    warp_n,
    m_macro,
    n_macro,
    bias_ptr,
    c_ptr,
    lane,
    tid,
    acc_layout,
    atom,
    M_LEN,
    N_LEN,
    epilogue,
    F16,
    F32,
):
    """Bias + activation, then the C mover. Returns `(kernel, mma)`."""
    m0 = grid.offset(b, wm, warp_m, base=m_macro)
    n0 = grid.offset(b, wn, warp_n, base=n_macro)
    res = epi.apply(b, res, bias_ptr, m0, lane)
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


def config_for(M: int, N: int, K: int) -> dict:
    """Tile options for a row-major problem `C[M, N]` (kernel M = N, kernel N = M): the rows of
    `select_config` (gfx950 f16), without `pingpong`."""
    tiles = -(-M // 256) * -(-N // 256)
    big = dict(tile_m=256, tile_n=256, waves_m=4, waves_n=2)
    if tiles >= 192:
        if tiles <= 256 and K >= 2048:
            return dict(big, group_m=4, schedule="plr2")
        return dict(big, group_m=4 if K >= 2048 else 8, dma_waves=4)
    if M * N >= 2048 * 2048:
        return dict(tile_m=128, tile_n=64, waves_m=2, waves_n=2, group_m=8)
    return dict(tile_m=64, tile_n=64, waves_m=2, waves_n=2, group_m=0)


def run_atom_gemm_bias_act(
    M: int,
    N: int,
    K: int,
    *,
    layout: str = "TN",
    act: str = "none",
    bias: bool = True,
    verify: bool = True,
    bench: bool = False,
    seed: int = 0,
    device: DeviceProfile | None = None,
    **cfg,
) -> dict:
    """Row-major `C[M, N] = act(X[M, K] W[N, K]^T + bias[N])` on the local GPU, with `X` and `W`
    stored as `layout` says (hipBLASLt `(op(W), op(X))` of the column-major `D = C^T`): `W` is
    `(N, K)` for `T` and `(K, N)` for `N`; `X` is `(M, K)` for `N` and `(K, M)` for `T`.
    `verify` uses integer data and an f32 reference (exact for `none` and `relu`)."""
    import numpy as np
    from rocke.helpers.compile import compile_kernel
    from rocke.helpers.spec import SignatureBuilder
    from rocke.runtime.hip_module import Runtime, get_device_arch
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

    a_major, b_major = LAYOUTS[layout]
    if device is None:
        from rocke.dispatch.device_profile import device_profile

        device = device_profile(get_device_arch(0))
    cfg = {**config_for(M, N, K), **cfg}
    kernel, mma = build_atom_gemm_bias_act(
        N,
        M,
        K,
        a_major=a_major,
        b_major=b_major,
        act=act,
        bias=bias,
        device=device,
        **cfg,
    )
    art = compile_kernel(kernel, arch="gfx950")
    sig = (
        SignatureBuilder()
        .ptr("A", "f16")
        .ptr("B", "f16")
        .ptr("C", "f16")
        .ptr("Bias", "f16")
        .scalar("M", "i32")
        .scalar("N", "i32")
        .scalar("K", "i32")
        .build()
    )
    launcher = KernelLauncher(
        hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig
    )
    rng = np.random.default_rng(seed)
    if verify:
        x = rng.integers(-3, 4, size=(M, K)).astype(np.float16)
        w = rng.integers(-3, 4, size=(N, K)).astype(np.float16)
        bv = rng.integers(-8, 9, size=(N,)).astype(np.float16)
    else:
        x = (rng.random((M, K), dtype=np.float32) - 0.5).astype(np.float16)
        w = (rng.random((N, K), dtype=np.float32) - 0.5).astype(np.float16)
        bv = (rng.random((N,), dtype=np.float32) - 0.5).astype(np.float16)
    a_host = np.ascontiguousarray(w if a_major == "k" else w.T)
    b_host = np.ascontiguousarray(x if b_major == "k" else x.T)
    c = np.zeros((M, N), dtype=np.float16)
    rt = Runtime()
    bufs = {}
    for name, host in (("A", a_host), ("B", b_host), ("C", c), ("Bias", bv)):
        bufs[name] = DeviceMem(host.nbytes)
        rt.memcpy_h2d(bufs[name].ptr(), as_u8_buffer(host), host.nbytes)
    values = {**bufs, "M": N, "N": M, "K": K}
    grid = (-(-M // cfg["tile_n"]), -(-N // cfg["tile_m"]), 1)
    block = (mma.wave_size * cfg["waves_m"] * cfg["waves_n"], 1, 1)
    out: dict = {"shape": (M, N, K), "layout": layout, "act": act, "cfg": cfg}
    if verify:
        launcher(values, config=LaunchConfig(grid=grid, block=block))
        synchronize_and_release()
        rt.memcpy_d2h(as_u8_buffer(c), bufs["C"].ptr(), c.nbytes)
        ref = x.astype(np.float32) @ w.astype(np.float32).T
        if bias:
            ref = ref + bv.astype(np.float32)[None, :]
        if act == "relu":
            ref = np.maximum(ref, 0)
        elif act == "gelu":
            ref = (
                0.5
                * ref
                * (1 + np.tanh(0.7978845608028654 * (ref + 0.044715 * ref**3)))
            )
        ref16 = ref.astype(np.float16).astype(np.float32)
        out["max_abs_diff"] = float(np.abs(c.astype(np.float32) - ref16).max())
        out["max_rel_diff"] = float(
            (np.abs(c.astype(np.float32) - ref16) / np.maximum(np.abs(ref16), 1)).max()
        )
    if bench:
        est_ms = 2.0 * M * N * K / 8e14 * 1e3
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
