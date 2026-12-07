# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The fp6 subtile geometry and how it differs from fp8.

A 12 B direct-to-LDS load lands in a 16 B LDS slot on gfx950, so fp6 shares the
fp8 LDS footprint (bpe 1) while its global addressing runs at 0.75 B/elem.
"""

from types import SimpleNamespace

import pytest

from tensilelite.Components.Subtile.Kernel import (
    AB_B4, AB_B6, AB_B8, AB_GEOMETRY_MAP, MXS_128X4, selectMXScaleGeometry,
)
from tensilelite.Components.Subtile.SubtileScaleEmit import scaleLdsGroupOffset
from tensilelite.Common.DataType import DataType

pytestmark = pytest.mark.unit


def test_fp6_lds_footprint_matches_fp8():
    assert AB_B6.bpe == AB_B8.bpe == 1
    assert AB_B6.mmaTileSize == AB_B8.mmaTileSize == 16 * 128
    assert AB_B6.gr.loadWidth == AB_B8.gr.loadWidth == 16


def test_fp6_global_payload_is_twelve_bytes_per_slot():
    assert AB_B6.globalBpe == 0.75
    assert AB_B6.gr.payloadBytes() == 12
    assert AB_B6.gr.ldsHoleBytes() == 4


def test_fp6_operand_is_six_vgprs():
    assert AB_B6.mmaTileRegCount == 6


@pytest.mark.parametrize("geom", [AB_B4, AB_B8])
def test_other_types_have_no_hole(geom):
    assert geom.globalBpe == geom.bpe
    assert geom.gr.payloadBytes() == geom.gr.loadWidth
    assert geom.gr.ldsHoleBytes() == 0


def test_fp6_is_registered():
    assert AB_GEOMETRY_MAP["AB_B6"] is AB_B6


def test_128x4_scale_geometry_is_selected_by_format():
    kernel = {"MXScaleFormat": "HostPreSwizzle128x4",
              "ProblemType": {"DataTypeA": DataType("F6"), "DataTypeB": DataType("F6")}}
    assert selectMXScaleGeometry(kernel, "MXSA") is MXS_128X4
    assert selectMXScaleGeometry(kernel, "MXSB") is MXS_128X4


def test_128x4_scale_read_is_four_m_tiles_at_one_k_step():
    """One lane dword holds 4 MFMA tiles in M at one 128-K step, so the MFMA
    byte select is tile % 4."""
    assert tuple(MXS_128X4.lr.subtileShape) == (4, 1)
    assert MXS_128X4.lr.loadWidth == 4


def _scaleTi(macroTile, isScale128x4=True):
    return SimpleNamespace(isScale128x4=isScale128x4, macroTile=macroTile,
                           lrSubtileSize=256, lrLocalSubtileGrid=[2, 2])


@pytest.mark.parametrize("macroTile, groupM, groupK, expected", [
    (128, 0, 0, 0),         # tiles 0-3 of group 0: dword 0 of the lane's 8 bytes
    (128, 1, 0, 4),         # tiles 4-7: dword 1
    (256, 2, 0, 512),       # tiles 8-11: next 128-row group's block
    (256, 3, 0, 516),
    (128, 0, 1, 512),       # next K step: one block per group further on
    (256, 1, 1, 1024 + 4),  # two groups per K step at MT256
    (64, 0, 1, 512),        # MT64 still loads a whole group per K step
])
def test_128x4_lds_group_offset(macroTile, groupM, groupK, expected):
    assert scaleLdsGroupOffset(_scaleTi(macroTile), groupM, groupK) == expected


@pytest.mark.parametrize("dtypeA, dtypeB, isa, valid", [
    ("F6", "F6", (9, 5, 0), True),
    ("B6", "F6", (9, 5, 0), True),
    ("F8", "F8", (9, 5, 0), False),   # no subtile 128x4 read for 8-bit
    ("F6", "F8", (9, 5, 0), False),
    ("F6", "F6", (9, 4, 2), False),   # the host makes 128x4 scales for gfx950 only
])
def test_128x4_allowed_for_subtile_fp6_on_gfx950(dtypeA, dtypeB, isa, valid):
    from tensilelite.SolutionStructs.Validators.MXScaleFormat import validateHostPreSwizzle128x4
    state = {"MXScaleFormat": "HostPreSwizzle128x4", "UseSubtileImpl": True, "ISA": isa,
             "Valid": True,
             "ProblemType": {"DataTypeA": DataType(dtypeA), "DataTypeB": DataType(dtypeB)}}
    assert validateHostPreSwizzle128x4(state, False, False) == valid


@pytest.mark.parametrize("numRegs, align", [
    (6, 2),   # fp6 operand: an even start is all a VGPR tuple needs
    (4, 4),   # one b128
    (8, 4),   # fp8 operand: two b128
    (2, 2),
    (1, 1),   # scale dword
])
def test_operand_tile_alignment(numRegs, align):
    """4-aligning a 6-VGPR fp6 tile would pad it to 8, which at MT256 costs the
    occupancy the kernel needs."""
    from tensilelite.Components.Subtile.LogicalScheduler import _checkout_tile
    calls = []

    class _Pool:
        def checkOutAligned(self, size, alignment, tag=""):
            calls.append((size, alignment))
            return 100

    _checkout_tile(_Pool(), numRegs, "t")
    assert calls == [(numRegs, align)]


def test_swizzled_scale_group_offset_is_unchanged():
    """Non-128x4 scales keep lrSubtileSize * (groupM * kGroups + groupK)."""
    ti = _scaleTi(128, isScale128x4=False)
    assert scaleLdsGroupOffset(ti, 1, 1) == 256 * (1 * 2 + 1)
