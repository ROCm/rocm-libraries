# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The fold of a split backward-data launch (``DgradConvSpec.pp_box_det`` 1, ``pp_box_ws``).

The first kernel stores the f32 accumulators of every slice of a split box, as its lanes
hold them (the MFMA register layout, 16 bytes per lane per accumulator), into the
workspace slot of its workgroup: ``tile_m * tile_n`` f32 at slot ``block id``. Unsplit
boxes store dX themselves. This kernel runs one workgroup per split tile with the *same*
wave grid: each lane adds its accumulators of the tile's slots in slice order and the tile
is rounded and stored once, at the dX pixels of its rows.

Table (i32 words, from ``tab_word`` of the record table)::

    8 words per split tile: slot0, S, slot_step, rows_word, n_off, m_valid, 0, 0
    tile_m row words per split tile

The slot of slice ``s`` is ``slot0 + s * slot_step``; row ``r`` of the tile is the dX pixel
``(n*Di + d)*Hi*Wi + h*Wi + w`` at word ``rows_word + r``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace as dc_replace

from kernels.conv3d_wan.epilogues import CShuffleEpilogue
from rocke.core.ir import BF16, F32, I32, IRBuilder, KernelDef, PtrType
from rocke.helpers.atoms import mfma_atom
from rocke.helpers.geometry import WarpGrid
from rocke.helpers.spec import kernel_name_join
from rocke.helpers.tensor_view import make_buffer_resource

ENTRY_WORDS = 8
_WAVE = 64


@dataclass(frozen=True)
class DgradBoxFoldSpec:
    """The tile and wave grid of the first kernel, and the epilogue's store."""

    tile_m: int
    tile_n: int
    warp_m: int
    warp_n: int
    store_vec: int = 8
    m_chunks: int = 1

    @property
    def block_size(self) -> int:
        return self.warp_m * self.warp_n * _WAVE

    def kernel_name(self) -> str:
        return kernel_name_join(
            "conv_dgrad_box_fold",
            f"t{self.tile_m}x{self.tile_n}",
            f"w{self.warp_m}x{self.warp_n}",
            f"v{self.store_vec}",
            f"mch{self.m_chunks}",
        )


def fold_spec_for(spec) -> DgradBoxFoldSpec:
    """The fold of a ``DgradConvSpec`` with ``pp_box_det`` 1."""
    if spec.pp_box_det != 1 or not spec.pp_box_ws:
        raise ValueError("a box fold needs pp_box_det 1 and pp_box_ws 1")
    return DgradBoxFoldSpec(
        tile_m=spec.tile_m,
        tile_n=spec.tile_n,
        warp_m=spec.warp_m,
        warp_n=spec.warp_n,
        store_vec=spec.vector_size_c or 8,
        m_chunks=max(1, spec.cshuffle_m_chunks),
    )


def build_dgrad_box_fold(spec: DgradBoxFoldSpec) -> KernelDef:
    """One workgroup per split tile (grid x); see the module docstring."""
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.block_size
    tab = b.param("tab", PtrType(I32, "global"), noalias=True, readonly=True, align=4)
    ws_ptr = b.param(
        "ws_ptr", PtrType(F32, "global"), noalias=True, readonly=True, align=16
    )
    dx_ptr = b.param(
        "dX", PtrType(BF16, "global"), noalias=True, writeonly=True, align=16
    )
    tab_word = b.param("tab_word", I32)
    c_C = b.param("p_C", I32)
    dx_bytes = b.param("dX_bytes", I32)
    atom = mfma_atom("bf16", 16, 16, 16)
    grid = WarpGrid.from_atom(
        atom,
        tile_m=spec.tile_m,
        tile_n=spec.tile_n,
        tile_k=16,
        warp_m=spec.warp_m,
        warp_n=spec.warp_n,
        wave_size=_WAVE,
    ).bind(b, block_m_axis="y", block_n_axis="x")
    tid, lane = grid.tid, grid.lane
    c0 = b.const_i32(0)
    entry = b.add(tab_word, b.mul(b.block_id_x(), b.const_i32(ENTRY_WORDS)))

    def _word(i):
        return b.readfirstlane(b.global_load_i32(tab, b.add(entry, b.const_i32(i))))

    slot0, slices, step, rows_word, n_off, m_valid = (_word(i) for i in range(6))
    ws = make_buffer_resource(b, ws_ptr, num_bytes=b.const_i32(0x7FFFFFF0))
    dx = make_buffer_resource(b, dx_ptr, num_bytes=dx_bytes)
    n_accs = grid.mfmas_per_warp_m * grid.mfmas_per_warp_n
    wave = b.readfirstlane(b.div(tid, b.const_i32(_WAVE)))
    lane_off = b.mul(b.add(b.mul(wave, b.const_i32(_WAVE)), lane), b.const_i32(16))
    acc_stride = spec.block_size * 16
    slot_bytes = b.const_i32(spec.tile_m * spec.tile_n * 4)
    grid = dc_replace(grid, block_m_off=c0, block_n_off=n_off)
    epi = dc_replace(
        CShuffleEpilogue.from_grid(
            atom=atom, grid=grid, max_store_vec=spec.store_vec, out_dtype="bf16"
        ),
        war_barriers=1,
        m_chunks=spec.m_chunks,
    )
    init = [(f"acc{j}", b.zero_vec_f32(4)) for j in range(n_accs)]
    loop = b.scf_for_iter(c0, slices, b.const_i32(1), init, iv_name="s")
    with loop as (s, accs):
        slot = b.add(slot0, b.mul(s, step))
        base = b.add(b.mul(slot, slot_bytes), lane_off)
        parts = [
            b.buffer_load_vN(
                ws.rsrc, b.add(base, b.const_i32(j * acc_stride)), c0, F32, 4
            )
            for j in range(n_accs)
        ]
        b.scf_yield(*[b.fadd(a, v) for a, v in zip(accs, parts)])

    def _dx_addr(b_: IRBuilder, m_val, n_val):
        pixel = b_.global_load_i32(tab, b_.add(rows_word, m_val))
        return b_.add(b_.mul(pixel, c_C), n_val), None

    epi.store(
        b,
        accs=list(loop.results),
        addr_fn=_dx_addr,
        d_rsrc=dx.rsrc,
        bounds=(m_valid, c_C),
    )
    return b.kernel
