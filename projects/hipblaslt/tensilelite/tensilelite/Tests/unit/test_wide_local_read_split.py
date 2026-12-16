# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest

from tensilelite.Common.LdsReadPlan import wide_local_read_split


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
