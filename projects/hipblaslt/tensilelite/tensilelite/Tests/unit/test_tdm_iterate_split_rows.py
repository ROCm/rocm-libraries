# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A TDMSplit divides the iterate walk's row WIDTH or its row COUNT, never both.

`TdmSplitGeometry` answers which, and the two divisors are complements whose product is the
factor.  Getting that wrong is silent: the LDS byte span per component stays right, so the
descriptor looks plausible while half the macro tile is never fetched and the rows that are
fetched land on the unsplit pitch.
"""
import pytest
from rocisa.code import Module

from tensilelite.Components import TDMSplit as _tdm_split
from tensilelite.KernelWriterAssembly import KernelWriterAssembly

pytestmark = pytest.mark.unit


class _Bpe1:
    """The only thing `_tdmIterTileDim1` asks of a dtype."""

    @staticmethod
    def numBytes():
        return 1


def _geo(axis, *, tlu, mt=128, du=512):
    return _tdm_split.derive(2, axis, tlu=tlu, mt=mt, du=du, bpe=1.0,
                             ldsBlockSizePerPad=2048, ldsPadBytes=16)


@pytest.mark.parametrize("axis,tlu,packed,rowWidth,rowCount", [
    (_tdm_split.AXIS_DU, False, True, 2, 1),   # unroll-major DU: packs, shortens the row
    (_tdm_split.AXIS_MT, False, False, 1, 2),  # unroll-major MT: cuts dim1, shortens the count
    (_tdm_split.AXIS_MT, True, True, 2, 1),    # tlu MT: packs
    (_tdm_split.AXIS_DU, True, False, 1, 2),   # tlu DU: cuts dim1
])
def test_the_two_divisors_are_complements_of_the_packed_diagonal(axis, tlu, packed, rowWidth, rowCount):
    geo = _geo(axis, tlu=tlu)
    assert geo.packed is packed
    assert (geo.splitDim == 0) is packed
    assert geo.rowWidthDivisor == rowWidth
    assert geo.rowCountDivisor == rowCount
    assert geo.rowWidthDivisor * geo.rowCountDivisor == geo.factor


def test_an_unsplit_operand_owes_the_split_nothing():
    geo = _tdm_split.derive(1, None, tlu=False, mt=128, du=512, bpe=1.0)
    assert (geo.rowWidthDivisor, geo.rowCountDivisor) == (1, 1)


# (DepthU, LdsBlockSizePerPad, MacroTile, numComp) -- DepthU 512 x VW 4 is the only shape that
# reaches iterate mode at all, since the auto rule needs DepthU*bpe*VW > 1024.
@pytest.mark.parametrize("du,lbspp,mt,numComp", [(512, 2048, 128, 2), (1024, 2048, 128, 2),
                                                 (512, 2048, 256, 4)])
def test_the_iterate_walk_lands_on_the_packed_rows_the_reader_computes(du, lbspp, mt, numComp):
    """The walk writes row `m` at `(m // tile_dim1) * (lbspp + pad) + (m % tile_dim1) * rowBytes`.

    The read side puts it at `m * rowBytes` with one pad per `lbspp` bytes.  They agree only
    when `tile_dim1` counts PACKED rows per pad block; deriving it from the unsplit DepthU and
    halving the row count instead puts row 4 of a 256-byte-row image at byte 2064, not 1024.
    """
    pad = 16
    kernel = {"LdsBlockSizePerPadA": lbspp, "LdsPadA": pad, "TDMSplitA": 2}
    geo = _geo(_tdm_split.AXIS_DU, tlu=False, mt=mt, du=du)

    tile_dim1 = KernelWriterAssembly._tdmIterTileDim1(kernel, "A", du, _Bpe1(), geo.rowWidthDivisor)
    rowsPerComp = mt // (numComp * geo.rowCountDivisor)
    rowBytes = du // geo.rowWidthDivisor

    assert rowsPerComp == mt // numComp, "a DU split must not shorten the row COUNT"
    assert tile_dim1 * rowBytes == lbspp, "a walk step must be exactly one pad block"
    assert rowsPerComp % tile_dim1 == 0

    for m in range(rowsPerComp):
        walk = (m // tile_dim1) * (lbspp + pad) + (m % tile_dim1) * rowBytes
        read = m * rowBytes + (m * rowBytes // lbspp) * pad
        assert walk == read, f"row {m}: walk wrote {walk}, reader expects {read}"

    # ...and the component's whole walk is its share of one packed region, nothing more.
    assert rowsPerComp // tile_dim1 * (lbspp + pad) == mt // numComp * rowBytes \
        + (mt // numComp * rowBytes // lbspp) * pad


def test_halving_both_divisors_misplaces_the_second_pad_block():
    """The regression, stated: deriving `tile_dim1` from the UNSPLIT row and halving the row
    count keeps the per-component byte span but fetches half the rows and strides them by the
    unsplit pitch.  The first divergence is the first row of the second block."""
    du, lbspp, pad, mt, numComp = 512, 2048, 16, 128, 2
    rowBytes = du // 2                       # the packed row the reader uses

    halved_dim1 = lbspp // du                # 4: rows of an unsplit 512 B row per pad block
    halved_rows = mt // (numComp * 2)        # 32: the MT-split row count, on the DU diagonal

    assert halved_rows * 2 == mt // numComp, "half the macro tile would never be fetched"
    m = halved_dim1                          # row 4
    walk = (m // halved_dim1) * (lbspp + pad) + (m % halved_dim1) * rowBytes
    read = m * rowBytes + (m * rowBytes // lbspp) * pad
    assert (walk, read) == (2064, 1024) and walk != read


def _split_writer(assignments_b):
    """The fields `strideRef` and `tdmSplitGlobalInc` read. Index 1 is B's free axis."""
    writer = KernelWriterAssembly.__new__(KernelWriterAssembly)
    writer.states = type("S", (), {})()
    writer.states.indexChars = ["I", "J", "K", "L"]
    writer.states.kernel = {
        "ProblemType": {
            "UseInitialStridesAB": False,
            "IndexAssignmentsA": [0, 3],
            "IndexAssignmentsB": list(assignments_b),
        },
        "TDMSplitA": 0,
        "TDMSplitB": 1,
        "MacroTile0": 128,
        "MacroTile1": 128,
        "DepthU": 64,
        "LdsBlockSizePerPadA": 0,
        "LdsBlockSizePerPadB": 0,
        "LdsPadA": 0,
        "LdsPadB": 0,
    }
    return writer


def test_a_tlu_free_split_passes_the_unit_stride_as_a_string():
    """ulm_gfx1250 includes TDMSplit 1 on TN and NT. The free axis of a tlu operand is the
    unit stride, so `strideRef` is the constStride name and the region step is a move."""
    writer = _split_writer([1, 3])
    t_p = {"tensorChar": "B", "idx": 1, "tlu": True, "bpeGR": 1.0, "isM": False}
    ref, const = writer.tdmSplitGlobalInc(writer.states.kernel, t_p)
    assert ref == "constStrideBJ"
    assert const == 64
    mod = Module()
    writer._splitIncOperand(mod, 4, ref, const, "region step")
    text = str(mod)
    assert "s_mov_b32" in text
    assert "s_mul_i32" not in text


def test_a_strided_free_split_keeps_the_sgpr_stride():
    writer = _split_writer([3, 1])
    t_p = {"tensorChar": "B", "idx": 1, "tlu": False, "bpeGR": 1.0, "isM": False}
    ref, _const = writer.tdmSplitGlobalInc(writer.states.kernel, t_p)
    assert not isinstance(ref, str)
