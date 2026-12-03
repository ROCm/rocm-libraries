# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check which TDMSplit read blocks must wait on both half loads."""

import pytest

from tensilelite.Components.LocalRead import tdmSplitBlockStraddles

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("macroTile, blockRows, straddling", [
    # MT=288 with MIWaveGroup 2 x 16-row MI: the vIdx=4 block holds rows 128-159.
    (288, 32, [4]),
    # MT=240 with a 16-row block: the boundary row 120 falls inside vIdx=7 (rows 112-127).
    (240, 16, [7]),
    # MT/2 is a block multiple: no block crosses the boundary.
    (256, 32, []),
    # A single block covers the whole tile (numVectorsPerTile == 1).
    (64, 64, [0]),
])
def test_tdmSplitBlockStraddles(macroTile, blockRows, straddling):
    blocks = range(macroTile // blockRows)
    assert [v for v in blocks
            if tdmSplitBlockStraddles(macroTile, v * blockRows, blockRows)] == straddling
