# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4: HasCustomMainLoopSchedule mirrors the gfx950 custom main-loop schedule (CMS) gate.

gfx950 is the only arch with hand-authored custom main-loop schedules. This is a feature
availability trait, not a hardware instruction: Solution.py resolves a kernel's
UseCustomMainLoopSchedule flag through Components/CustomSchedule.hasCustomSchedule, which only
offers a schedule on gfx950. hasCustomSchedule used to gate this on kernel["ISA"] ==
IsaVersion(9, 5, 0); it now reads the HasCustomMainLoopSchedule archCap.

This is a version-gated (mirror) cap, byte-identical to the old literal by construction. The
A/B harness is gfx1250-only, so it never offers a CMS (cap False); the gfx950 CMS branch is
covered here instead, pinning the cap True on gfx950 (9,5,0) and False everywhere else --
including gfx1250 (12,5,0)/(12,5,1) and the other gfx9 steppings.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected HasCustomMainLoopSchedule (True only on gfx950 (9,5,0))
_CASES = [
    ((9, 0, 8),  0),
    ((9, 0, 10), 0),
    ((9, 4, 2),  0),
    ((9, 5, 0),  1),  # gfx950: the only arch with hand-authored custom main-loop schedules
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((11, 7, 0), 0),
    ((12, 0, 0), 0),
    ((12, 5, 0), 0),  # gfx1250 has no CMS
    ((12, 5, 1), 0),
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_has_custom_main_loop_schedule_mirrors_gfx950(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["HasCustomMainLoopSchedule"] == expected, (
        f"HasCustomMainLoopSchedule on gfx{isa} = {caps['HasCustomMainLoopSchedule']}, "
        f"expected {expected} (True only on gfx950 (9,5,0))"
    )
