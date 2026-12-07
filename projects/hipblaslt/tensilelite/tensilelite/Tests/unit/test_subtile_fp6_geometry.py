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
