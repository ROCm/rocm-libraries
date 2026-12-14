# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Store batches of an odd MIWaveTile[0] mxfp8 subtile kernel hold whole N columns.

A paired 16-bit store takes two tiles of a column (sba=0, sba=1).  A column with an
odd tile count has one tile left over, stored on its own.  The batch size used to be
rounded down to an even element count, which for a batch of one column (9 tiles -> 8)
moves the batch boundary one tile per column: every other column it lands inside a
pair, and that pair is stored as two single tiles.  Nothing fails when this happens;
the kernel is correct and slower, so the store order is pinned here.
"""

import re

import pytest

from subtile_mxfp8_odd_test_helpers import emit as _emit

pytestmark = pytest.mark.unit

# MIWaveTile [M, N] at mi[5], mi[6]; MIWaveGroup at mi[7], mi[8].
_ODD_M = [
    [16, 16, 128, 1, 1, 5, 4, 2, 2],
    [16, 16, 128, 1, 1, 5, 8, 2, 2],
    [16, 16, 128, 1, 1, 7, 4, 2, 2],
    [16, 16, 128, 1, 1, 7, 6, 2, 2],
    [16, 16, 128, 1, 1, 9, 4, 1, 2],
    [16, 16, 128, 1, 1, 9, 8, 2, 2],
    [16, 16, 128, 1, 1, 11, 4, 2, 2],
]


def _fused_store_body(src):
    """The first fused store body: from the end of its D address setup to the plain no-load loop."""
    lines = src.split("\n")
    start = next(i for i, l in enumerate(lines) if re.match(r"label_GeneralBatchedGemmLoadDFused\d+_End", l))
    end = next(i for i, l in enumerate(lines) if i > start and re.match(r"label_\w*PlainNLL\w*:", l))
    return "\n".join(lines[start:end])


@pytest.mark.parametrize("mi", _ODD_M)
def test_one_column_batch_keeps_every_pair(gp_gfx950, gfx950_iim, assembler, mi):
    """With the batch capped at one column, the only single-tile store of a column is its last tile."""
    tiles_m, tiles_n = mi[5], mi[6]
    src = _emit(gfx950_iim, assembler, mi, GlobalSplitUAlgorithm="SingleBuffer", NumElementsPerBatchStore=tiles_m)
    body = _fused_store_body(src)
    singles = [int(t) for t in re.findall(r"// orphan tt0=(\d+)", body)]
    paired = len(re.findall(r"^\s*buffer_store_dwordx4 .*paired dwordx4 store", body, re.M))
    assert singles == [tiles_m - 1] * tiles_n, f"a pair was cut by a batch boundary: single-tile stores at tiles {singles}"
    assert paired == (tiles_m // 2) * tiles_n
