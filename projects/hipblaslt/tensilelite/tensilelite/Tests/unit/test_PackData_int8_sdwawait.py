# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit coverage for the SDWAWait gate in PackData_INT8.

The explicit ``s_nop 0 // 1 wait states`` emitted after the int8 byte/word pack
is a CDNA (gfx9) requirement where SDWA write->read is not hardware-interlocked.
On ``HasSchedMode`` archs (gfx12+, incl. gfx1250) ``NoSDWA`` is also true, so no
SDWA op is even emitted and the remaining VALU->VALU dependency is
hardware-interlocked, making the s_nop pure legacy redundancy. The gate is
``emitSdwaWait = caps["SDWAWait"] and not caps["HasSchedMode"]`` (capability
based, no version literal).

gfx942 (SDWAWait=true, HasSchedMode=false) keeps the s_nop; gfx1250
(SDWAWait=true, HasSchedMode=true) drops it. This test pins both so the gate
cannot silently regress.
"""

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_test_helpers import init_rocisa  # noqa: E402

from tensilelite.Components.PackData import PackData_INT8  # noqa: E402

pytestmark = pytest.mark.unit


def _emit(arch, wavesize):
    """Emit the gwvw=4 int8 pack (the vi%4==3 full-pack branch) for @p arch."""
    init_rocisa(arch, wavesize)
    struct = SimpleNamespace(
        vgprI8Mask0=20, vgprI8Mask1=21, vgprI8Temp0=22, vgprI8Temp1=23
    )
    module = PackData_INT8()(
        gwvw=4, destIdx=0, elementSumIdx=3, i8CVTVgprStruct=struct, tmpS01=30
    )
    return str(module)


def test_sdwawait_kept_on_cdna_gfx942():
    """gfx942 lacks the scoreboard (HasSchedMode=false) and uses real SDWA, so
    the explicit "1 wait states" s_nop must stay (one per byte/word pack)."""
    asm = _emit("gfx942", 64)
    assert asm.count("1 wait states") == 3


def test_sdwawait_dropped_on_gfx1250():
    """gfx1250 has HasSchedMode (hardware interlock) and NoSDWA, so the explicit
    transcendental-style s_nop is redundant and must be gated off entirely."""
    asm = _emit("gfx1250", 32)
    assert asm.count("1 wait states") == 0
