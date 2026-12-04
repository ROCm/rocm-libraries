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


def control_tile_order(tiles_m, tiles_n, group_m, xcds, x, y):
    """The tile-order code of the four baseline kernels (tiling_gemm_gfx942 K32 and K64,
    tiling_gemm_general build_dma_gemm, tiling_gemm_general_f8), transcribed."""
    if not group_m:
        return y, x
    total = tiles_n * tiles_m
    pid = y * tiles_n + x
    if xcds > 1 and total % xcds == 0:
        pid = (pid % xcds) * (total // xcds) + pid // xcds
    width = group_m * tiles_n
    first_m = (pid // width) * group_m
    group_rows = min(tiles_m - first_m, group_m)
    within = pid % width
    return first_m + within % group_rows, within // group_rows


GRIDS = [
    (16, 16, 8),
    (16, 18, 4),
    (13, 7, 4),
    (32, 32, 2),
    (5, 5, 8),
    (8, 8, 0),
    (3, 64, 8),
]


@pytest.mark.parametrize("device", [GFX942, ONE_DIE], ids=["8 dies", "1 die"])
@pytest.mark.parametrize("tiles_m,tiles_n,group_m", GRIDS)
def test_block_map_is_the_control_order_and_a_permutation(
    tiles_m, tiles_n, group_m, device
):
    bm = BlockMap(tiles_m, tiles_n, group_m, device)
    seen = set()
    for y in range(tiles_m):
        for x in range(tiles_n):
            host = bm.tile_of(x, y)
            assert host == control_tile_order(
                tiles_m, tiles_n, group_m, device.xcd_count, x, y
            )
            assert bm.emit(Num(x, y)) == host
            seen.add(host)
    assert seen == {(m, n) for m in range(tiles_m) for n in range(tiles_n)}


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
