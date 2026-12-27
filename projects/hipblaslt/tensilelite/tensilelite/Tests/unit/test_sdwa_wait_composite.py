# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit coverage for the SDWAWait (W3) composite.

The explicit ``s_nop 0 // 1 wait states`` emitted after the int8 byte/word pack
(``PackData_INT8``) is a CDNA (gfx9) requirement where an SDWA write->read is not
hardware-interlocked. ``PackData_INT8`` now emits a single arch-neutral
``SNopSdwaWait`` composite after each pack instead of a per-site ``if archCaps``
branch in the writer; the composite's ``setupInstructions()`` decides the wait-state
from ``archCaps`` and is expanded in the rocisa lowering (``compositeToInstruction``),
not hand-placed by the writer.

The predicate is EXACTLY develop's original condition (bare ``SDWAWait``):

gfx9 (gfx942: ``SDWAWait``) -> ``[s_nop]``.
gfx1250 (``SDWAWait`` is set) -> ``[s_nop]``.

Even though gfx1250 has ``NoSDWA`` (the plain v_or path is taken, so the s_nop guards a
hazard that no longer exists there), the migration must stay byte-identical to develop,
so the s_nop is emitted wherever ``SDWAWait`` is set rather than second-guessing
develop's output.

Like ``SNopTransOpWait``, ``SNopSdwaWait`` is dual-wired into the StinkyTofu logical
path: on gfx1250 ``CompositeInstructionLoweringPass`` also emits the s_nop (matching
this rocisa expansion). This test pins the rocisa-side expansion per arch; the gfx1250
logical emission is covered end-to-end by the A/B regression.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_test_helpers import init_rocisa  # noqa: E402

from rocisa.instruction import SNopSdwaWait  # noqa: E402

pytestmark = pytest.mark.unit

# The SDWA wait s_nop carries this distinctive comment.
_WAIT = "1 wait states"
_NOP = "s_nop"


def _expand(arch, wavesize):
    """Expand the SDWAWait pseudo under @p arch's rocisa archCaps."""
    init_rocisa(arch, wavesize)
    comp = SNopSdwaWait(comment="1 wait states")
    return [str(i) for i in comp.getInstructions()]


def test_sdwa_wait_expands_s_nop_on_gfx942():
    """gfx942 (SDWAWait=true, HasSchedMode=false): the composite expands to a
    single guarding s_nop."""
    insts = _expand("gfx942", 64)
    assert len(insts) == 1, insts
    assert _NOP in insts[0], insts[0]
    assert _WAIT in insts[0], insts[0]


def test_sdwa_wait_expands_s_nop_on_gfx1250():
    """gfx1250 (SDWAWait=true): the composite expands to a single guarding s_nop,
    exactly like develop. The logical CompositeInstructionLoweringPass emits the same
    s_nop on gfx1250 so the lazy and trial paths stay byte-identical."""
    insts = _expand("gfx1250", 32)
    assert len(insts) == 1, insts
    assert _NOP in insts[0], insts[0]
    assert _WAIT in insts[0], insts[0]
