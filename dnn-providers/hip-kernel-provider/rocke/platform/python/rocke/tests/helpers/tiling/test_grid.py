# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`rocke.tiling.grid` and `rocke.tiling.epilogue`: tile order, wave layout, epilogue passes. CPU only."""

from __future__ import annotations

import pytest

from rocke.core.ir import F16
from rocke.tiling.device import DeviceProfile
from rocke.tiling.epilogue import AccLayout, LdsStagedStore
from rocke.tiling.grid import BlockMap, WaveGrid
from rocke.tiling.lds_conflict import NumBuilder

GFX942 = DeviceProfile(304, 8)
ONE_DIE = DeviceProfile(38, 1)


class Num(NumBuilder):
    def __init__(self, x=0, y=0, thread=0):
        super().__init__(thread)
        self.x, self.y = x, y

    def block_id_x(self):
        return self.x

    def block_id_y(self):
        return self.y

    def sub(self, a, b):
        return int(a) - int(b)

    def smin(self, a, b):
        return min(int(a), int(b))


KERNELS = (
    "tiling_gemm_gfx942.py",
    "tiling_gemm_general.py",
    "tiling_gemm_general_f8.py",
)


def _control_blocks():
    """The tile-order blocks of the hand-written kernels, as source: `if group_m:` ... `else:`."""
    import pathlib
    import re
    import textwrap

    root = (
        pathlib.Path(__file__).resolve().parents[3] / "helpers" / "tiling" / "kernels"
    )
    pattern = (
        r"\n( +)if group_m:\n(.*?)\n\1else:\n\1    tile_m_idx, tile_n_idx = "
        r"b\.block_id_y\(\), b\.block_id_x\(\)"
    )
    blocks = []
    for name in KERNELS:
        text = (root / name).read_text()
        for m in re.finditer(pattern, text, re.S):
            line = text[: m.start()].count("\n") + 2
            blocks.append((f"{name}:{line}", textwrap.dedent(m.group(2))))
    return blocks


CONTROL_BLOCKS = _control_blocks()


def run_control_block(code, tiles_m, tiles_n, group_m, xcds, x, y):
    """Run the kernel's own tile-order source with a numeric builder."""
    b = Num(x, y)
    scope = dict(
        b=b, c=b.const_i32, tiles_m=tiles_m, tiles_n=tiles_n, group_m=group_m, xcds=xcds
    )
    # build_plr3_gemm computes the launch pid one line before its block
    scope["pid"] = y * tiles_n + x
    exec(code, scope)  # noqa: S102 - the source is a file of this repository
    return scope["tile_m_idx"], scope["tile_n_idx"]


def test_the_control_kernels_have_five_tile_order_blocks():
    assert len(CONTROL_BLOCKS) == 5, [where for where, _ in CONTROL_BLOCKS]


GRIDS = [
    (16, 16, 8),
    (16, 18, 4),
    (13, 7, 4),
    (32, 32, 2),
    (5, 5, 8),
    (12, 12, 3),
    (3, 64, 8),
]
DEVICES = {
    "8 dies": GFX942,
    "1 die": ONE_DIE,
    "4 dies (DPX)": DeviceProfile(152, 4),
    "6 dies (MI300A)": DeviceProfile(228, 6),
}


@pytest.mark.parametrize(
    "where,code", CONTROL_BLOCKS, ids=[w for w, _ in CONTROL_BLOCKS]
)
@pytest.mark.parametrize("dev", sorted(DEVICES))
@pytest.mark.parametrize("tiles_m,tiles_n,group_m", GRIDS)
def test_block_map_is_the_order_of_every_control_kernel(
    where, code, dev, tiles_m, tiles_n, group_m
):
    device = DEVICES[dev]
    bm = BlockMap(tiles_m, tiles_n, group_m, device)
    for y in range(tiles_m):
        for x in range(tiles_n):
            expect = run_control_block(
                code, tiles_m, tiles_n, group_m, device.xcd_count, x, y
            )
            assert bm.tile_of(x, y) == expect
            assert bm.emit(Num(x, y)) == expect


@pytest.mark.parametrize("dev", sorted(DEVICES))
@pytest.mark.parametrize("tiles_m,tiles_n,group_m", GRIDS + [(8, 8, 0)])
def test_block_map_is_a_permutation(dev, tiles_m, tiles_n, group_m):
    bm = BlockMap(tiles_m, tiles_n, group_m, DEVICES[dev])
    seen = {bm.tile_of(x, y) for y in range(tiles_m) for x in range(tiles_n)}
    assert seen == {(m, n) for m in range(tiles_m) for n in range(tiles_n)}


def test_launch_order_without_groups():
    bm = BlockMap(4, 5, 0, GFX942)
    assert bm.tile_of(3, 2) == (2, 3)
    assert bm.emit(Num(3, 2)) == (2, 3)


def test_the_remap_gives_each_die_a_contiguous_range():
    # hardware deals workgroup ids round-robin: workgroup p runs on die p % xcds
    bm = BlockMap(16, 16, 8, GFX942)
    total, xcds = bm.total, GFX942.xcd_count
    for die in range(xcds):
        pids = sorted(
            (p % xcds) * (total // xcds) + p // xcds
            for p in range(total)
            if p % xcds == die
        )
        assert pids == list(range(die * total // xcds, (die + 1) * total // xcds))


def test_the_remap_needs_a_tile_count_the_dies_divide():
    assert BlockMap(16, 16, 8, GFX942).xcd_remap
    assert not BlockMap(13, 7, 8, GFX942).xcd_remap  # 91 tiles
    assert not BlockMap(16, 16, 8, ONE_DIE).xcd_remap
    assert not BlockMap(16, 16, 0, GFX942).xcd_remap


def test_for_problem_rounds_up():
    bm = BlockMap.for_problem(1000, 4096, 128, 224, 4, GFX942)
    assert (bm.tiles_m, bm.tiles_n) == (8, 19)
    assert bm.grid() == (19, 8)


def test_wave_grid():
    wg = WaveGrid(4, 2)
    assert wg.threads == 512
    for tid in (0, 63, 64, 130, 511):
        assert wg.emit(Num(thread=tid), tid) == wg.coords(tid)
    assert wg.coords(130) == (2, 2, 1, 0)


@pytest.mark.parametrize(
    "tile_m,tile_n,lds_elems,passes",
    [
        (256, 256, 32768, 3),
        (256, 224, 30720, 2),
        (128, 128, 16384, 2),
        (128, 128, 32768, 1),
        (64, 64, 8192, 1),
    ],
)
def test_lds_staged_store_passes(tile_m, tile_n, lds_elems, passes):
    epi = LdsStagedStore(
        AccLayout(4, 4), 4096, 4096, F16, False, tile_m, tile_n, lds_elems, 256
    )
    assert epi.passes == passes
    assert epi.columns_per_pass * epi.pitch <= lds_elems
    assert epi.columns_per_pass % 16 == 0


def test_lds_staged_store_refuses_a_small_buffer():
    epi = LdsStagedStore(AccLayout(1, 1), 64, 64, F16, False, 256, 64, 1000, 256)
    with pytest.raises(ValueError, match="too small"):
        epi.passes
