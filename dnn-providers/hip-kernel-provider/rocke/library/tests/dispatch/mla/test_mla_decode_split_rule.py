# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Properties of the MLA decode split rule and the merge launch rule (CPU only).

The rule is a formula (``dispatch/mla/decode_rule.py``); these tests pin what any tuning of
its constants must keep: the grid never exceeds one wave of resident workgroups, no split is
empty, more rows never get more splits and longer sequences never get fewer (on the
``BATCHES`` x ``LENS`` grid below: between grid points the saturation branch of the rule can flip
on the rounding of a tile count, so the property is not exact on a dense grid), and the merge
workgroup shape follows the split count. The constants that define behaviour (``ARCH_SPLIT_K``,
``SAT_FRACTION``, ``SAT_CHUNK_GAIN``, ``STREAM_NARROW_MAX_TILES``, the merge wave cap) are pinned
at literal launches, so a changed constant is a reviewed change of these values.
"""

from __future__ import annotations

from itertools import product
from math import ceil

import pytest

from dispatch.mla import decode_rule as R
from dispatch.mla import mla_decode_plan
from dispatch.mla.decode import default_decode_spec

ARCHS = ("gfx942", "gfx950")
CUS = {"gfx942": 304, "gfx950": 256}
BN = {"gfx942": 16, "gfx950": 32}
BATCHES = (1, 2, 3, 5, 8, 13, 32, 64, 100, 304, 1000)
LENS = (1, 17, 512, 2048, 5000, 8192, 32768, 131072)


def _s(arch, B, L, HG=1, cus=None, **kw):
    return R.split_count(arch, B, HG, L, BN[arch], cus or CUS[arch], **kw)


@pytest.mark.parametrize("arch", ARCHS)
def test_never_more_than_one_wave_and_never_an_empty_split(arch):
    target = CUS[arch] * R.ARCH_WG_PER_CU[arch]
    for B, L, HG in product(BATCHES, LENS, (1, 2)):
        S = _s(arch, B, L, HG)
        tiles = max(1, ceil(L / BN[arch]))
        assert 1 <= S <= tiles
        if B * HG <= target:
            assert B * HG * S <= target
        else:
            assert S == 1


@pytest.mark.parametrize("arch", ARCHS)
def test_monotone_in_rows_and_length(arch):
    for L in LENS:
        by_b = [_s(arch, B, L) for B in BATCHES]
        assert by_b == sorted(by_b, reverse=True), (L, by_b)
    for B in BATCHES:
        by_l = [_s(arch, B, L) for L in LENS]
        assert by_l == sorted(by_l), (B, by_l)


@pytest.mark.parametrize("arch", ARCHS)
def test_square_root_regime(arch):
    # Away from the fill and tile caps the split count follows sqrt(K * tiles / B): four times
    # the length doubles it (+-1 for rounding), four times the rows halves it.
    big = 10**6
    for B in (1, 2, 4):
        a, b = _s(arch, B, 4096, cus=big), _s(arch, B, 4 * 4096, cus=big)
        assert abs(b - 2 * a) <= 1, (B, a, b)
    a, b = _s(arch, 4, 65536, cus=big), _s(arch, 16, 65536, cus=big)
    assert abs(a - 2 * b) <= 1, (a, b)


@pytest.mark.parametrize(
    "arch,B,L,S",
    [
        # sqrt(K * T / R) with the resource caps out of the way: K = 32 on gfx942, 18 on gfx950
        ("gfx942", 1, 1024, 45),  # T = 64:   sqrt(32 * 64)   = 45.3
        ("gfx942", 4, 4096, 45),  # T = 256, R = 4: sqrt(32 * 64) = 45.3
        ("gfx950", 1, 32768, 136),  # T = 1024: sqrt(18 * 1024) = 135.8
        ("gfx950", 2, 8192, 48),  # T = 256, R = 2: sqrt(18 * 128) = 48
    ],
)
def test_split_constant_of_each_arch(arch, B, L, S):
    assert _s(arch, B, L, cus=10**6) == S


@pytest.mark.parametrize(
    "L,S",
    [
        # sqrt(K * T) = 256 is past 0.8 of the 304 workgroups (cap 243), and the longest split
        # only shrinks from 9 tiles to 8 (8 > 0.8 * 9): saturated, the grid falls back to the cap
        (32768, 243),
        # sqrt(K * T) = 512 is capped by the fill (304) and the longest split shrinks from 34
        # tiles to 27 (27 <= 0.8 * 34): the full grid is rebalanced, not saturated
        (131072, 304),
    ],
)
def test_saturation_cap_and_chunk_gain_of_gfx942(L, S):
    assert _s("gfx942", 1, L) == S


@pytest.mark.parametrize("arch,bn", [("gfx942", 16), ("gfx950", 32)])
def test_streamk_narrow_layout_ends_at_4096_total_tiles(arch, bn):
    rows = 4096 // 32  # 32 tiles per row of 32 * bn tokens
    assert R.stream_narrow(arch, rows, 32 * bn, bn)
    assert not R.stream_narrow(arch, rows + 1, 32 * bn, bn)


def test_merge_wave_cap_is_four_unless_the_grid_underfills_the_device():
    assert R.merge_slot_waves(600, 8 * 304, 304) == 4
    assert R.merge_slot_waves(600, 304 // 2, 304) == 8


def test_narrow_waves_only_on_gfx950_and_only_for_a_single_wave_grid():
    assert R.narrow_waves("gfx942", 8, 38, 2, 304) and R.narrow_waves(
        "gfx942", 19, 5, 2, 304
    )
    assert not R.narrow_waves("gfx942", 32, 9, 2, 304)
    assert R.narrow_waves("gfx950", 8, 16, 2, 256)
    assert not R.narrow_waves("gfx950", 8, 17, 2, 256)
    for B, S in product(BATCHES, (1, 2, 4, 16, 64, 256)):
        if R.narrow_waves("gfx950", B, S, 2, 256):
            assert 2 * B * S <= 256


def test_constants_cover_every_arch():
    assert set(R.ARCH_SPLIT_K) == set(R.ARCH_WG_PER_CU) == set(ARCHS)
    assert all(k > 0 for k in R.ARCH_SPLIT_K.values())


def test_partial_extent_cap():
    # 32-bit part_o offsets: B * S * H * 512 f32 elements never overflow, whatever the length
    S = _s("gfx950", 4000, 10**7, cus=10**7, num_heads=128)
    assert 4000 * S * 128 * 512 <= (1 << 31) - 1


@pytest.mark.parametrize("cus", (64, 256, 304))
def test_merge_waves_follow_the_split_count(cus):
    prev = 0
    for S in range(2, 600):
        for wgs in (cus // 2, cus, 8 * cus):
            w = R.merge_slot_waves(S, wgs, cus)
            assert w in (1, 2, 4, 8)
            assert w <= (4 if wgs >= cus else 8)
            assert S >= 8 * w or w == 1  # at least 8 slots per extra wave
        w = R.merge_slot_waves(S, 8 * cus, cus)
        assert w >= prev
        prev = w
    assert R.merge_slot_waves(2, 8 * cus, cus) == 1


@pytest.mark.parametrize("arch,H", [(a, h) for a in ARCHS for h in (64, 128)])
def test_plan_applies_the_rule(arch, H):
    for B, L in product((1, 8, 32, 400), (512, 8192, 32768)):
        plan = mla_decode_plan(arch, H, B, L, CUS[arch], "split")
        # the split count is that of the default spec's grid; a narrow gfx950 spec keeps it
        default = (
            plan.spec
            if not R.narrow_keeps_splits(arch)
            else default_decode_spec(arch, H)
        )
        want = R.split_count(
            arch, B, default.head_groups(), L, default.bn(), CUS[arch], H
        )
        assert plan.num_splits == want
        if plan.merge:
            assert plan.merge_slot_waves == R.merge_slot_waves(
                want, H * B * 2, CUS[arch]
            )
            assert plan.merge_block == (64 * plan.merge_slot_waves, 1, 1)
