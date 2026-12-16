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


def test_whole_column_batches_are_limited_to_mxfp8_on_gfx950():
    """bf16 and mixed-type subtile kernels ship with odd tile counts; their batches do not change."""
    from tensilelite.Common.DataType import DataType
    from tensilelite.Common.Utilities import mxfp8Gfx950SubtileStore

    def kernel(isa=(9, 5, 0), a="float8", b="float8", dest="bfloat16", mx=32, subtile=True, tn=True, grouped=False):
        return {"ISA": isa, "UseSubtileImpl": subtile,
                "ProblemType": {"DataTypeA": DataType(a), "DataTypeB": DataType(b), "DestDataType": DataType(dest),
                                "TransposeA": True, "TransposeB": not tn, "MXBlockA": mx, "MXBlockB": mx,
                                "GroupedGemm": grouped, "SupportUserArgs": True}}

    assert mxfp8Gfx950SubtileStore(kernel()) is True
    assert mxfp8Gfx950SubtileStore(kernel(a="bfloat16", b="bfloat16")) is False   # bf16 x bf16
    assert mxfp8Gfx950SubtileStore(kernel(a="float4")) is False                   # fp4 x fp8
    assert mxfp8Gfx950SubtileStore(kernel(mx=0)) is False                         # fp8 without MX scales
    assert mxfp8Gfx950SubtileStore(kernel(isa=(12, 5, 0))) is False               # gfx1250
    assert mxfp8Gfx950SubtileStore(kernel(subtile=False)) is False
    assert mxfp8Gfx950SubtileStore(kernel(tn=False)) is False                     # TT
    assert mxfp8Gfx950SubtileStore(kernel(dest="half")) is False
    assert mxfp8Gfx950SubtileStore(kernel(grouped=True)) is False
    assert mxfp8Gfx950SubtileStore({}) is False
