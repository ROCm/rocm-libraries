# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4: DefersDeviceScalarAlphaLoad mirrors the gfx125x defer-scalar-alpha-wait gate.

gfx125x can hide the device scalar-alpha value load behind the strided-batch setup and drain it
with a single kmcnt=0 just before its first consumer, so KernelWriterAssembly schedules the load
early (reserving the pointer SGPR pair) and emits the deferred wait. Other archs load it inline
and never defer. KWA's deferDeviceScalarAlphaWait used to gate this on
self.states.version[:2] == (12, 5); it now reads the DefersDeviceScalarAlphaLoad archCap.

This is a (12,5)-wide cap (both gfx1250 (12,5,0) and gfx1251 (12,5,1)), byte-identical to the
old literal by construction. Unlike the gfx950-only cat4 caps, the gfx1250 True branch IS
exercised by the gfx1250-only A/B harness; this test additionally pins gfx1251 (12,5,1) True and
every non-(12,5) arch False.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected DefersDeviceScalarAlphaLoad (True on gfx125x (12,5))
_CASES = [
    ((9, 0, 8),  0),
    ((9, 4, 2),  0),
    ((9, 5, 0),  0),
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((11, 7, 0), 0),
    ((12, 0, 0), 0),
    ((12, 5, 0), 1),  # gfx1250
    ((12, 5, 1), 1),  # gfx1251 -- (12,5)-wide, unlike HasScalarInstPrefetch
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_defers_device_scalar_alpha_load_mirrors_gfx125x(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["DefersDeviceScalarAlphaLoad"] == expected, (
        f"DefersDeviceScalarAlphaLoad on gfx{isa} = {caps['DefersDeviceScalarAlphaLoad']}, "
        f"expected {expected} (True on gfx125x (12,5): gfx1250 and gfx1251)"
    )
