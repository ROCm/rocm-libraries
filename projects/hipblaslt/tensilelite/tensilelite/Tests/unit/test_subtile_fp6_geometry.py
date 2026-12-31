# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The fp6 subtile geometry and how it differs from fp8.

A 12 B direct-to-LDS load lands in a 16 B LDS slot on gfx950, so fp6 shares the
fp8 LDS footprint (bpe 1) while its global addressing runs at 0.75 B/elem.
"""

import pytest

from tensilelite.Components.Subtile.Kernel import AB_B4, AB_B6, AB_B8, AB_GEOMETRY_MAP

pytestmark = pytest.mark.unit


def test_fp6_lds_footprint_matches_fp8():
    assert AB_B6.bpe == AB_B8.bpe == 1
    assert AB_B6.mmaTileSize == AB_B8.mmaTileSize == 16 * 128
    assert AB_B6.gr.loadWidth == AB_B8.gr.loadWidth == 16


def test_fp6_global_bytes_per_element():
    assert AB_B6.globalBpe == 0.75


def test_fp6_operand_is_six_vgprs():
    assert AB_B6.mmaTileRegCount == 6


@pytest.mark.parametrize("geom", [AB_B4, AB_B8])
def test_other_types_share_global_and_lds_bpe(geom):
    assert geom.globalBpe == geom.bpe


def test_fp6_is_registered():
    assert AB_GEOMETRY_MAP["AB_B6"] is AB_B6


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

