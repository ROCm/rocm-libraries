# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest

from tensilelite.Common.LdsReadPlan import iu4_bank_slot, wide_local_read_split


@pytest.mark.parametrize("bpe,miInput,coalesced,blockWidth,umlds,iu,expected", [
    # gfx11 int8 WMMA: 16 B per MI fills a b128, LRVW=32 / IU=2 needs two reads per tile.
    (1, 16, 2, 4, True, 2, 2),
    (1, 16, 4, 4, True, 4, 4),
    # gfx9 int8 MFMA: 8 B per MI, one b128 covers two MIs.
    (1, 8, 2, 4, True, 2, 1),
    # fp16 gfx11: 32 B per MI is already two b128 reads; LRVW=2x MI doubles them.
    (2, 16, 2, 4, True, 2, 2),
    # Not a coalesced read.
    (1, 16, 1, 4, True, 1, 1),
    # PLR-based wider read (IU < coalesced) and tile-major LDS are untouched.
    (1, 16, 2, 4, True, 1, 1),
    (1, 16, 2, 4, False, 2, 1),
])
def test_wide_local_read_split(bpe, miInput, coalesced, blockWidth, umlds, iu, expected):
    assert wide_local_read_split(bpe, miInput, coalesced, blockWidth, umlds, iu) == expected


@pytest.mark.parametrize("valuStart,accStart,isA", [
    (102, 0, True), (139, 0, False), (138, 0, False), (103, 2, True), (100, 1, False)])
def test_iu4_bank_slot(valuStart, accStart, isA):
    want = (accStart + (2 if isA else 3)) % 4
    phys = [iu4_bank_slot(l, valuStart, accStart, isA) for l in range(24)]
    for l in range(0, 24, 2):
        # every operand half starts in the wanted bank and stays contiguous
        assert (valuStart + phys[l]) % 4 == want
        assert phys[l + 1] == phys[l] + 1
    # halves never overlap and fit in twice the logical size plus the bank offset
    assert len(set(phys)) == len(phys)
    assert max(phys) < 2 * 24 + 4
