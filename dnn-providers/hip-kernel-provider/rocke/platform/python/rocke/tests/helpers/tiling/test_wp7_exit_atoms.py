# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""WP7 exit atoms: `GlobalMatrix`, LDS buffers, `WaveGrid.offset` and roles, `KLoop`,
`select_c_store`, `PingPongRing.groups`, and the exposure gate of the atom kernels. CPU only.
"""

from __future__ import annotations

import pathlib

import pytest

from rocke.analysis.exposure import exposure
from rocke.core.ir import F16, FP8E4M3
from rocke.tiling.copy import AsyncLdsTileCopy, GlobalMatrix, MmaOperandReader
from rocke.tiling.epilogue import AccLayout, select_c_store
from rocke.tiling.grid import WaveGrid
from rocke.tiling.lds_conflict import NumBuilder
from rocke.tiling.lds_tile import lds_addresses, lds_buffer, make_lds_tile
from rocke.tiling.pipeline import KLoop, PingPongRing
from rocke.tiling.swizzle import XorSwizzle


class Rec(NumBuilder):
    """NumBuilder that also records the calls the new atoms make."""

    def __init__(self):
        super().__init__(0)
        self.log = []

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.log.append((name, args, kwargs))
            return (name, args)

        return call

    def smin(self, a, b):
        return min(a, b)

    def cmp_lt(self, a, b):
        self.log.append(("cmp_lt", (a, b), {}))
        return a < b


def test_global_matrix_resource_covers_the_matrix():
    b = Rec()
    m = GlobalMatrix(4096, 1024, F16)
    assert (m.row_bytes, m.nbytes) == (2048, 4096 * 2048)
    assert GlobalMatrix(4096, 1024, FP8E4M3).row_bytes == 1024
    m.resource(b, "ptr")
    assert b.log == [("buffer_rsrc", ("ptr", 4096 * 2048), {})]
    with pytest.raises(ValueError, match="2 GiB"):
        GlobalMatrix(65536, 16384, F16)


def test_lds_buffer_and_addresses():
    b = Rec()
    lds_buffer(b, F16, nbytes=4096, name="x")
    lds_buffer(b, F16, elems=100, name="y")
    assert [e[1][1] for e in b.log] == [[2048], [100]]
    with pytest.raises(ValueError):
        lds_buffer(b, F16, elems=1, nbytes=2)
    with pytest.raises(ValueError):
        lds_buffer(b, F16, nbytes=3)
    b.log.clear()
    out = lds_addresses(b, "buf", (0, 1024))
    names = [e[0] for e in b.log]
    assert names.count("smem_addr_of") == 1 and names.count("smem_ptr_add") == 1
    assert len(out) == 2 and out[0] == ("smem_addr_of", ("buf",))


def test_wave_offset_and_roles():
    b = Rec()
    assert WaveGrid.offset(b, 3, 64) == 192
    assert WaveGrid.offset(b, 3, 64, base=1000) == 1192
    grid = WaveGrid(4, 2)
    assert grid.role_test(b, 5, 8) is None
    test = grid.role_test(b, 5, 4)
    assert test() is False and grid.role_test(b, 3, 4)() is True
    with pytest.raises(ValueError):
        grid.role_test(b, 0, 9)
    with pytest.raises(ValueError):
        grid.role_test(b, 0, 0)


def test_kloop_offsets_and_bounds():
    b = Rec()
    loop = KLoop(b, 1024, 64)
    assert loop.slabs == 16
    assert (loop.k(0), loop.k(3), loop.k(40)) == (0, 192, 960)
    assert loop.last() == 960 and loop.step_value() == 64
    assert loop.ahead(900, 2) == 960 and loop.ahead(64, 2) == 192
    loop.run([("a", 1)], first=1, iv_name="kp1")
    loop.run([("a", 1)], trips=14)
    runs = [e for e in b.log if e[0] == "scf_for_iter"]
    assert [r[1][:3] for r in runs] == [(64, 1024, 64), (0, 896, 64)]
    with pytest.raises(ValueError):
        loop.run([], first=2, trips=15)
    with pytest.raises(ValueError):
        KLoop(b, 1000, 64)
    loop.carry(1, 2)
    assert b.log[-1] == ("scf_yield", (1, 2), {})


@pytest.mark.parametrize(
    "kind,target,shape,m_sub,expect",
    [
        ("wide", "gfx950", (4096, 4096), 4, "permlane_wide"),
        ("wide_nt", "gfx950", (4096, 4096), 4, "permlane_wide"),
        ("frag", "gfx950", (4096, 4096), 4, "fragment"),
        ("wide", "gfx950", (2000, 4096), 4, "fragment"),
        ("wide", "gfx950", (4096, 4096), 3, "fragment"),
        ("wide", "gfx942", (4096, 4096), 4, "fragment"),
    ],
)
def test_select_c_store(kind, target, shape, m_sub, expect):
    M, N = shape
    got = select_c_store(kind, target, M, N, 256, 256, AccLayout(m_sub, 4))
    assert got == expect


def test_pingpong_groups_branch_on_the_lead_test():
    b = Rec()
    ring = PingPongRing(b, "gfx950", 2, 4)
    ring.groups(lambda: "lead?")
    assert b.log[-1] == ("scf_if_else", ("lead?",), {})


def test_ring_elems_and_slot_row():
    tile = make_lds_tile(128, 64, F16, XorSwizzle(128, 0, 0))
    mover = AsyncLdsTileCopy(tile, 4096, 2, "gfx950", stages=3)
    assert mover.ring_elems * 2 == mover.ring_bytes == 3 * 128 * 128
    assert MmaOperandReader(tile).slot_row(Rec(), 2) == 256


# -- the exposure gate (plan section 2.1, WP7 exit) ------------------------------------------------
KERNELS = pathlib.Path(__file__).resolve().parents[3] / "kernels" / "gemm"


@pytest.mark.parametrize("name", ["atom_k64", "atom_k32", "atom_dma", "atom_dma_f8"])
def test_atom_kernels_expose_no_instruction_detail(name):
    """E1 (raw builder calls), E2 (wait literals), E3 (address literals) and E4 (arch branches) are
    0 for every atom kernel."""
    m = exposure((KERNELS / f"{name}.py").read_text())
    assert (m.e1, m.e2, m.e3, m.e4) == (0, 0, 0, 0), m.where


def test_exposure_counts_each_metric():
    src = """
SWIZZLE = XorSwizzle(128, 0, 0)
def k(b, arch, M, K):
    c = b.const_i32
    x = b.add(c(M * K * 2), c(4))
    b.s_waitcnt(vmcnt=3)
    sw = XorSwizzle(64, 1)
    if arch == "gfx950":
        pass
    ok = PermlaneWideStore.supported(arch)
    b.ret()
"""
    m = exposure(src)
    assert (m.e1, m.e2, m.e3, m.e4) == (2, 1, 2, 2)
