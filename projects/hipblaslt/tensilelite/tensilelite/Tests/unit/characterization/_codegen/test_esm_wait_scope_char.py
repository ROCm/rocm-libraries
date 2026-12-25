# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ESM-only s_wait_alu (va_vdst / vm_vsrc) may only appear while SCHED_MODE != 0 (CPU-only)."""

import os
import re

import pytest

import codegen_harness as _ch

pytestmark = pytest.mark.unit

# Solutions that reach every ESM-only wait site outside the window; see the fixture header.
_LOGIC = os.path.join(
    os.path.dirname(__file__), "data", "test_data", "_logic", "gfx1201", "B8F8HS_PGR2_ESM.yaml"
)

_SCHED_MODE = re.compile(r"^\s*s_setreg_imm32_b32\s+hwreg\(\s*26\s*,\s*0\s*,\s*2\s*\)\s*,\s*(\w+)", re.I)
_ESM_WAIT = re.compile(r"^\s*s_wait_alu\b.*depctr_(?:va_vdst|vm_vsrc)\(")


def test_esm_waits_stay_inside_the_window():
    emitted = _ch.emit_kernels_from_logic(_LOGIC, canonical=False)
    assert emitted, "no kernels emitted"
    for base, src, err in emitted:
        assert err == 0, f"{base} failed to emit: err={err}"
        mode, seenOn, inside, outside = 0, False, 0, []
        for line in src.splitlines():
            m = _SCHED_MODE.match(line)
            if m:
                mode = int(m.group(1), 0)
                seenOn = seenOn or mode != 0
            elif _ESM_WAIT.match(line):
                if mode != 0:
                    inside += 1
                else:
                    outside.append(line.strip())
        assert seenOn and inside, f"{base}: no longer runs ESM with waits inside the window, so it proves nothing here"
        assert not outside, (
            f"{base}: {len(outside)} ESM-only wait(s) outside the ESM window, where the hardware "
            f"already checks these counters: {outside[:2]}"
        )
