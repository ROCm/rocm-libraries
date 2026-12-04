# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""General f8 (E4M3) -> f32 -> f16 GEMM on gfx950 (AICK-3463, f8 round).

Kernel convention is the same as `tiling_gemm_general.py`: A `(M, K)` and B `(N, K)`, both
K-contiguous, C `(M, N)` M-contiguous. Call with swapped operands for a row-major C.

Design. The kernel reuses the f16 DMA kernel structure through a "view":
  * One f8 element is one byte. Two f8 elements form one "view element" (an f16 slot).
  * `K_LEN` and `tile_k` of this file count f8 elements. The tiling helpers see `K_LEN / 2`
    and `tile_k / 2` f16 elements. The row bytes, the DMA plan, the XOR swizzle and the
    `ds_read_b128` pieces are the same as in the f16 kernel with `tile_k_view = 64`.
  * One `mfma_f32_16x16x128` takes 32 bytes per lane. The kernel builds that operand from the
    two 16-byte pieces that the f16 view reads for its K groups 0 and 1. Lane `q = lane // 16`
    holds K chunks `q` and `q + 4` of the 128-byte row. A and B use the same K order, so the
    dot product is unchanged.
The f16 module is not modified. Helpers are imported from it.
"""

from __future__ import annotations

from rocke.tiling.budget import checked_budget

import numpy as np

from .. import (
    TileMma,
    Tiling,
    lds_element_span,
    make_fragment,
    make_tensor_desc,
    make_window,
    store_fragment,
)
from .tiling_gemm_general import (
    _concat_all,
    _swizzled_lds_reader,
    _wide_store,
    _write_stamps,
)


@checked_budget
def build_dma_gemm_f8(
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
    xcds: int = 8,
    dma_waves: int = 0,
    epilogue: str = "wide",
    schedule: str = "",
    mac_prio: int = 0,
    dma_spread: float = 0.0,
    dma_pos: str = "pre",
    waves_per_eu: int | None = None,
    strategy: str | None = None,
    timing_probe: bool = False,
    ablate: str = "",
):
    """Direct-to-LDS f8 GEMM. K must be a multiple of `tile_k` (128). Returns `(kernel, mma)`."""
    from rocke.core.ir import F16, F32, I32, I64, IRBuilder, PtrType, VectorType

    if tile_k != 128:
        raise ValueError(f"tile_k must be 128 -- tile_k={tile_k}")
    if K_LEN % tile_k:
        raise ValueError(
            f"K must be a multiple of tile_k -- K={K_LEN}, tile_k={tile_k}"
        )
    if stages < 2:
        raise ValueError(f"stages must be >= 2 -- stages={stages}")
    tkv = tile_k // 2  # tile_k in view (f16) elements
    kv = K_LEN // 2
    n_waves = waves_m * waves_n
    warp_m, warp_n = tile_m // waves_m, tile_n // waves_n
    atom = (16, 16, 32)  # view atom: one f8 MFMA = two view K groups
    atom_m, atom_n, _ = atom
    if warp_m % atom_m or warp_n % atom_n:
        raise ValueError(
            f"wave tile must be a multiple of the atom -- {warp_m}x{warp_n}"
        )
    row_bytes = tile_k  # one byte per f8 element
    rows_per_dma = 64 * 16 // row_bytes  # 8
    chunks_per_row = row_bytes // 16  # 8
    for tile in (tile_m, tile_n):
        if tile % (rows_per_dma * n_waves):
            raise ValueError(
                f"tile must divide by {rows_per_dma * n_waves} -- tile={tile}"
            )
    dma_waves = dma_waves or n_waves
    if tile_m % (rows_per_dma * dma_waves) or tile_n % (rows_per_dma * dma_waves):
        raise ValueError(f"dma_waves={dma_waves} does not divide the tile rows")
    dma_a = tile_m // rows_per_dma // dma_waves
    dma_b = tile_n // rows_per_dma // dma_waves
    dma_per_slab = dma_a + dma_b
    if stages * (tile_m + tile_n) * row_bytes > 160 * 1024:
        raise ValueError("LDS ring exceeds 160 KiB")
    if M_LEN * K_LEN >= 2**31 or N_LEN * K_LEN >= 2**31:
        raise ValueError("operand larger than 2 GiB")

    mma = TileMma(
        (warp_m, warp_n, tkv),
        a=F16,
        b=F16,
        c=F32,
        target=arch,
        tiling=Tiling(atom_shape=atom),
    )
    b = IRBuilder(
        f"tiling_gemm_f8_{tile_m}x{tile_n}x{tile_k}_s{stages}_w{waves_m}x{waves_n}_{arch}"
    )
    b.kernel.attrs["max_workgroup_size"] = mma.wave_size * n_waves
    if waves_per_eu is not None:
        b.kernel.attrs["waves_per_eu"] = waves_per_eu
    if strategy:
        b.kernel.attrs["scheduler_strategy"] = strategy
    # The pointers keep the F16 element type. The data are raw bytes, so the type only sets the
    # element stride of the C store.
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
    # One LDS buffer: A ring, then B ring. The "lds" epilogue reuses it for the C tile.
    ring_a = stages * tile_m * tkv  # view elements (2 bytes)
    ring_b = stages * tile_n * tkv
    c_pitch = (
        tile_m + 8
    )  # C staging row (one kernel-N column, tile_m f16) plus 16 B of padding
    lds_epi = epilogue == "lds"
    total_elems = max(ring_a + ring_b, tile_n * c_pitch if lds_epi else 0)
    if total_elems * 2 > 160 * 1024:
        raise ValueError("LDS buffer exceeds 160 KiB")
    lds = b.smem_alloc(F16, [total_elems], name_hint="lds")
    lds_a = lds_b = lds
    a_base = b.smem_addr_of(lds)
    b_base = b.smem_ptr_add(a_base, b.sext(b.const_i32(ring_a * 2), I64))

    # 128-byte rows: 8 chunks of 16 bytes, swizzle `chunk ^ (row % 8)` (same as f16 tile_k=64).
    row_shift, row_mod = 0, 8
    lrow = b.div(lane, b.const_i32(chunks_per_row))
    pchunk = b.mod(lane, b.const_i32(chunks_per_row))
    lchunk = b.xor(pchunk, b.mod(lrow, b.const_i32(row_mod)))
    wave_u = b.readfirstlane(wave)

    rsrc_a = b.buffer_rsrc(a_ptr, b.const_i32(M_LEN * K_LEN))
    rsrc_b = b.buffer_rsrc(b_ptr, b.const_i32(N_LEN * K_LEN))
    dma_plan = []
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
                b.mul(grow, b.const_i32(K_LEN)), b.mul(lchunk, b.const_i32(16))
            )
            lds_const = b.add(
                b.mul(b.readfirstlane(wave), b.const_i32(n_dma * 1024)),
                b.const_i32(j * 1024),
            )
            dma_plan.append((rsrc, base, voff, lds_const, rows_tile))

    def dma_ops(buf, kb):
        """Closures for the DMA ops of this wave. `kb` is the slab K offset in view elements."""
        soffset = b.mul(kb, b.const_i32(2))  # bytes == f8 elements

        def make(rsrc, base, voff, lds_const, rows_tile):
            def issue():
                lds_off = b.add(
                    b.mul(buf, b.const_i32(rows_tile * row_bytes)), lds_const
                )
                dst = b.smem_ptr_add(base, b.sext(b.readfirstlane(lds_off), I64))
                b.async_buffer_load_lds(rsrc, dst, voff, soffset, 4, 0)

            return issue

        return [make(*entry) for entry in dma_plan]

    def issue_dma(buf, kb):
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
    tk_c = b.const_i32(tkv)  # loop step in view elements
    stages_c = b.const_i32(stages)
    n_tiles = K_LEN // tile_k
    last_k = b.const_i32(kv - tkv)

    wide = (
        epilogue in ("wide", "wide_nt", "lds")
        and M_LEN % tile_m == 0
        and N_LEN % tile_n == 0
        and (warp_m // atom_m) % 2 == 0
    )
    read_a = _swizzled_lds_reader(
        b,
        lds_a,
        mma.a_desc,
        tid,
        row_elems=tkv,
        row_shift=row_shift,
        row_mod=row_mod,
        perm_rows=wide,
    )
    read_b = _swizzled_lds_reader(
        b, lds_b, mma.b_desc, tid, row_elems=tkv, row_shift=row_shift, row_mod=row_mod
    )
    m_sub, n_sub = warp_m // atom_m, warp_n // atom_n

    def read_slab_pieces(slot):
        """ds_read the whole slab of ring slot `slot`: 32-byte operands per atom row / column."""
        row_a = b.mul(b.add(b.mul(slot, tile_m_c), b.mul(wm, warp_m_c)), tk_c)
        row_b = b.add(
            b.mul(b.add(b.mul(slot, tile_n_c), b.mul(wn, warp_n_c)), tk_c),
            b.const_i32(ring_a),
        )
        pa = read_a(row_a)
        pb = read_b(row_b)
        a = [
            b.vec_concat(pa[(i * atom_m, 0)], pa[(i * atom_m, 32)])
            for i in range(m_sub)
        ]
        bb = [
            b.vec_concat(pb[(j * atom_n, 0)], pb[(j * atom_n, 32)])
            for j in range(n_sub)
        ]
        return a, bb

    def mfma_slab(group, accs, dma=None, spread=0.0):
        pa, pb = group
        pending = list(dma or [])
        per = (
            max(1, int(m_sub * n_sub * (spread or 1.0)) // len(pending))
            if pending
            else 0
        )
        count = 0
        for mi in range(m_sub):
            for nj in range(n_sub):
                i = mi * n_sub + nj
                accs[i] = b.mfma_f32_16x16x128_fp4fp6fp8(pa[mi], pb[nj], accs[i])
                count += 1
                if pending and count % per == 0:
                    pending.pop(0)()
        for issue in pending:
            issue()

    stamp()
    zero_acc = b.zero_vec(F32, atom_m * atom_n // 64)
    acc_init = [(f"acc{i}", zero_acc) for i in range(m_sub * n_sub)]
    n_acc = m_sub * n_sub

    # Always issue stages - 1 slabs, so the `vmcnt` wait of trip 0 counts them. Slabs past the end
    # repeat the last slab. No trip reads them.
    for slot in range(stages - 1):
        issue_dma(b.const_i32(slot), b.const_i32(min(slot, n_tiles - 1) * tkv))
    outer = b.scf_for_iter(zero, b.const_i32(kv), tk_c, acc_init, iv_name="k")
    with outer as (kiv, acc_vals):
        ki = b.div(kiv, tk_c)
        cur = b.mod(ki, stages_c)
        if "nowait" not in ablate:
            b.s_waitcnt(vmcnt=(stages - 2) * dma_per_slab)
        b.sync_lds_only()
        nxt_slot = b.mod(b.add(ki, b.const_i32(stages - 1)), stages_c)
        pending = dma_ops(
            nxt_slot, b.smin(b.add(kiv, b.const_i32((stages - 1) * tkv)), last_k)
        )
        if "nodma" in ablate:
            pending = []
        if dma_pos == "pre":
            if dma_waves == n_waves:
                for issue in pending:
                    issue()
            else:
                with b.scf_if(b.cmp_lt(wave_u, b.const_i32(dma_waves))):
                    for issue in pending:
                        issue()
            pending = []
        group = read_slab_pieces(cur if "nolds" not in ablate else zero)
        accs = list(acc_vals)
        if mac_prio:
            b.s_setprio(mac_prio)
        if not pending:
            mfma_slab(group, accs)
        else:
            # dma_pos "mix": the DMA ops sit between MFMAs. "post": after the last MFMA.
            spread = dma_spread if dma_pos == "mix" else 0.0001

            def body(acc_list):
                if dma_pos == "post":
                    mfma_slab(group, acc_list)
                    for issue in pending:
                        issue()
                else:
                    mfma_slab(group, acc_list, pending, spread)

            if dma_waves == n_waves:
                body(accs)
            else:
                acc_types = [v.type for v in accs]
                branch = b.scf_if_else(
                    b.cmp_lt(wave_u, b.const_i32(dma_waves)), result_types=acc_types
                )
                with branch as (then_ctx, else_ctx):
                    with then_ctx:
                        acc_d = list(accs)
                        body(acc_d)
                        b.scf_yield(*acc_d)
                    with else_ctx:
                        acc_c = list(accs)
                        mfma_slab(group, acc_c)
                        b.scf_yield(*acc_c)
                accs = list(branch.results)
        if mac_prio:
            b.s_setprio(0)
        b.scf_yield(*accs)

    b.s_waitcnt(vmcnt=0)
    stamp()
    res = list(outer.results)[:n_acc]
    m0 = b.add(m_macro, b.mul(wm, warp_m_c))
    n0 = b.add(n_macro, b.mul(wn, warp_n_c))
    if lds_epi:
        if not wide:
            raise ValueError(
                "epilogue='lds' needs M, N multiples of the tile and an even m_sub"
            )
        _lds_store(
            b,
            res,
            c_ptr,
            lds,
            tid,
            wave,
            lane,
            wm,
            wn,
            m_macro=m_macro,
            n_macro=n_macro,
            m_sub=m_sub,
            n_sub=n_sub,
            warp_m=warp_m,
            warp_n=warp_n,
            tile_m=tile_m,
            tile_n=tile_n,
            n_waves=n_waves,
            c_pitch=c_pitch,
            ld=M_LEN,
        )
    elif wide:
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


def _lds_store(
    b,
    accs,
    c_ptr,
    lds,
    tid,
    wave,
    lane,
    wm,
    wn,
    *,
    m_macro,
    n_macro,
    m_sub,
    n_sub,
    warp_m,
    warp_n,
    tile_m,
    tile_n,
    n_waves,
    c_pitch,
    ld,
):
    """Store the C tile through LDS so that one wave store covers 2 x (tile_m * 2) contiguous bytes.

    Stage: lane `l` of atom pair `p` writes 8 f16 (16 B) to `[n_local][m_local]` (row pitch
    `c_pitch`). Needs the A rows permuted (`perm_rows`), as in `_wide_store`.
    """
    from rocke.core.ir import F16, I32, VectorType

    b.sync_lds_only()  # every wave has finished reading the last slab
    m_lane = b.add(
        b.mul(wm, b.const_i32(warp_m)),
        b.mul(b.div(lane, b.const_i32(16)), b.const_i32(8)),
    )
    n_lane = b.add(b.mul(wn, b.const_i32(warp_n)), b.mod(lane, b.const_i32(16)))
    base = b.add(b.mul(n_lane, b.const_i32(c_pitch)), m_lane)

    def dwords(acc):
        packed = b.vec_bitcast(b.vec_cast_f32_to(acc, F16), VectorType(I32, 2))
        return b.vec_extract(packed, 0), b.vec_extract(packed, 1)

    for p in range(m_sub // 2):
        for nj in range(n_sub):
            x0, x1 = dwords(accs[(2 * p) * n_sub + nj])
            y0, y1 = dwords(accs[(2 * p + 1) * n_sub + nj])
            x0, y0 = b.permlane32_swap(x0, y0)
            x1, y1 = b.permlane32_swap(x1, y1)
            value = b.vec_bitcast(b.vec_pack([x0, x1, y0, y1], I32), VectorType(F16, 8))
            b.smem_store_vN(
                lds, [b.add(base, b.const_i32(nj * 16 * c_pitch + 32 * p))], value, 8
            )
    b.sync_lds_only()
    # Read out. One wave instruction covers two C columns: lanes 0..31 column c, 32..63 column c + 1.
    lanes_per_col = tile_m // 8
    cols_per_instr = 64 // lanes_per_col
    n_instr = tile_n // cols_per_instr // n_waves
    col_in = b.div(lane, b.const_i32(lanes_per_col))
    m_off = b.mul(b.mod(lane, b.const_i32(lanes_per_col)), b.const_i32(8))
    for i in range(n_instr):
        n_local = b.add(
            b.const_i32(i * cols_per_instr * n_waves),
            b.add(b.mul(wave, b.const_i32(cols_per_instr)), col_in),
        )
        value = b.smem_load_vN(
            lds, b.add(b.mul(n_local, b.const_i32(c_pitch)), m_off), dtype=F16, n=8
        )
        index = b.add(
            b.mul(b.add(n_macro, n_local), b.const_i32(ld)), b.add(m_macro, m_off)
        )
        b.global_store_vN(c_ptr, index, value, 8, align=16)


def e4m3_table() -> np.ndarray:
    """Decode table: code (0..255) -> float32 for OCP E4M3 (bias 7, no inf, NaN = 0x7f/0xff)."""
    t = np.zeros(256, dtype=np.float32)
    for code in range(256):
        s = -1.0 if code & 0x80 else 1.0
        e, m = (code >> 3) & 15, code & 7
        if e == 15 and m == 7:
            t[code] = np.nan
        elif e == 0:
            t[code] = s * (m / 8.0) * 2.0**-6
        else:
            t[code] = s * (1 + m / 8.0) * 2.0 ** (e - 7)
    return t


def encode_e4m3(values: np.ndarray) -> np.ndarray:
    """Encode exactly representable float values as E4M3 bytes (nearest code)."""
    t = e4m3_table()
    ok = np.where(np.isnan(t), np.inf, t)
    codes = np.arange(256)[np.isfinite(ok)]
    flat = values.reshape(-1).astype(np.float32)
    idx = np.abs(flat[:, None] - ok[codes][None, :]).argmin(axis=1)
    return codes[idx].astype(np.uint8).reshape(values.shape)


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


def select_config(M: int, N: int, K: int) -> dict:
    """Builder options for a row-major `C[M, N] = A[M, K] @ B[N, K]^T` (f8) on gfx950.

    Measured on MI350X (E4M3 random data, hipGraph-timed). K must be a multiple of 128.
    """
    if K % 128:
        raise ValueError(f"the f8 kernel needs K % 128 == 0 -- K={K}")
    tiles_256 = -(-M // 256) * -(-N // 256)
    if tiles_256 >= 192:
        # 256x256 tiles. Half of the waves issue the DMA. Short K: fewer DMA waves.
        return {
            "tile_m": 256,
            "tile_n": 256,
            "waves_m": 4,
            "waves_n": 2,
            "epilogue": "wide",
            "group_m": 4 if K >= 2048 else 8,
            "dma_waves": 4 if K >= 2048 else 2,
        }
    if M * N >= 2048 * 2048:
        return {
            "tile_m": 128,
            "tile_n": 128,
            "waves_m": 2,
            "waves_n": 4,
            "epilogue": "wide",
            "group_m": 8,
        }
    return {
        "tile_m": 64,
        "tile_n": 64,
        "waves_m": 2,
        "waves_n": 2,
        "epilogue": "wide",
        "stages": 3,
        "dma_waves": 2,
    }


def run_general_f8(
    M: int,
    N: int,
    K: int,
    *,
    verify: bool = True,
    bench: bool = False,
    seed: int = 0,
    **cfg,
) -> dict:
    """Row-major `C[M, N] = A[M, K] @ B[N, K]^T` through the swapped-operand f8 kernel."""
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
        cfg = {**select_config(M, N, K), **cfg}
    arch = cfg.get("arch", "gfx950")
    tile_m, tile_n = cfg.get("tile_m", 256), cfg.get("tile_n", 256)
    waves_m, waves_n = cfg.get("waves_m", 4), cfg.get("waves_n", 2)
    builder = build_dma_gemm_f8
    if cfg.pop("atom", False):
        from rocke.kernels.gemm.atom_dma_f8 import build_atom_dma_f8 as builder

        # The die count comes from the device profile; `schedule` is unused by both builders.
        cfg.pop("xcds", None)
        cfg.pop("schedule", None)
        if "device" not in cfg:
            from rocke.dispatch.device_profile import device_profile
            from rocke.runtime.hip_module import get_device_arch

            cfg["device"] = device_profile(get_device_arch(0) or arch)
    kernel, mma = builder(N, M, K, **cfg)
    launcher = _launcher(kernel, arch)
    rng = np.random.default_rng(seed)
    if verify:
        af = rng.integers(-3, 4, size=(M, K)).astype(np.float32)
        bf = rng.integers(-3, 4, size=(N, K)).astype(np.float32)
    else:
        af = rng.random((M, K), dtype=np.float32) - 0.5
        bf = rng.random((N, K), dtype=np.float32) - 0.5
    a, bm = encode_e4m3(af), encode_e4m3(bf)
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
        t = e4m3_table()
        ref = t[a].astype(np.float32) @ t[bm].astype(np.float32).T
        out["max_abs_diff"] = float(np.abs(c.astype(np.float32) - ref).max())
    if bench:
        est_ms = 2.0 * M * N * K / 1.6e15 * 1e3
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
