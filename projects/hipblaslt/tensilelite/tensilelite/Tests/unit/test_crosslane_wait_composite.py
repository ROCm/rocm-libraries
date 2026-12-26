# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit coverage for the CrosslaneWait (W3) composites.

The two packed cross-lane ``s_nop + v_readfirstlane_b32`` sites in
``KernelWriterAssembly.lwaFirstOffset`` emit a single arch-neutral
``VReadfirstlaneB32Crosslane`` composite instead of a writer ``if archCaps`` branch.
Its ``setupInstructions()`` decides the CDNA wait-state (the ``s_nop`` required
before the cross-lane read) from ``archCaps`` and is expanded in the rocisa
lowering (``compositeToInstruction``), not hand-placed by the writer.

The predicate is EXACTLY develop's original condition (bare ``CrosslaneWait``):
CDNA (gfx942: ``CrosslaneWait``) -> ``[s_nop, v_readfirstlane_b32]``.
gfx1250 (``CrosslaneWait`` is false, scoreboard interlocks) -> ``[v_readfirstlane_b32]``
only.

The third CrosslaneWait site (the StoreSwapAddr swap block) is a *lone retrospective*
wait with no adjacent readfirstlane to fold in, so it emits the payload-free
``SNopCrosslaneWait`` pseudo (same cap predicate, no readfirstlane). gfx942 ->
``[s_nop]``; gfx1250 -> ``[]``. The empty gfx1250 expansion is represented on the
StinkyTofu logical path via CompositeInstructionLoweringPass's "empty expansion =
delete composite" state, so the pseudo is dual-wired like
``VReadfirstlaneB32Crosslane`` (gfx1250 never builds site 3 in practice, so the
logical expand case is a defensive seam).

This pins the composite expansions per arch directly, independent of the
DirectToLds-path end-to-end characterization test
(``characterization/_codegen/test_crosslane_wait_cdna_only_char.py``).
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_test_helpers import init_rocisa  # noqa: E402

from rocisa.container import sgpr, vgpr  # noqa: E402
from rocisa.instruction import SNopCrosslaneWait, VReadfirstlaneB32Crosslane  # noqa: E402

pytestmark = pytest.mark.unit

# The s_nop guarding the cross-lane read carries this distinctive comment.
_WAIT = "1 wait states required before reading vgpr by lane"
_RFL = "v_readfirstlane_b32"
# The lone retrospective wait (SNopCrosslaneWait, site 3) emits a bare s_nop.
_NOP = "s_nop"


def _expand(arch, wavesize):
    """Expand the composite under @p arch's rocisa archCaps."""
    init_rocisa(arch, wavesize)
    comp = VReadfirstlaneB32Crosslane(
        dst=sgpr(0), src=vgpr(10), comment="Copy lds write address VGPR to SGPR"
    )
    return [str(i) for i in comp.getInstructions()]


def _expand_wait(arch, wavesize):
    """Expand the lone-wait pseudo (SNopCrosslaneWait, site 3) under @p arch."""
    init_rocisa(arch, wavesize)
    comp = SNopCrosslaneWait(comment="cross-lane wait (retrospective)")
    return [str(i) for i in comp.getInstructions()]


def test_crosslane_composite_expands_with_wait_on_gfx942():
    """gfx942 (CrosslaneWait=true, HasSchedMode=false): the composite expands to
    the guarding s_nop followed by the v_readfirstlane_b32."""
    insts = _expand("gfx942", 64)
    assert len(insts) == 2, insts
    assert _WAIT in insts[0], insts[0]
    assert _RFL in insts[1], insts[1]


def test_crosslane_composite_no_wait_on_gfx1250():
    """gfx1250 (HasSchedMode interlocks, CrosslaneWait=false): the composite
    expands to the v_readfirstlane_b32 alone -- no s_nop."""
    insts = _expand("gfx1250", 32)
    assert len(insts) == 1, insts
    assert _RFL in insts[0], insts[0]
    assert all(_WAIT not in i for i in insts), insts


def test_lone_wait_pseudo_expands_s_nop_on_gfx942():
    """gfx942 (CrosslaneWait=true, HasSchedMode=false): the lone-wait pseudo
    expands to a single guarding s_nop (payload-free -- no readfirstlane)."""
    insts = _expand_wait("gfx942", 64)
    assert len(insts) == 1, insts
    assert _NOP in insts[0], insts[0]
    assert _RFL not in insts[0], insts[0]


def test_lone_wait_pseudo_empty_on_gfx1250():
    """gfx1250 (HasSchedMode interlocks, CrosslaneWait=false): the lone-wait
    pseudo expands to nothing. On the logical path this empty expansion drives
    CompositeInstructionLoweringPass's empty=delete state (the composite is removed),
    so the pseudo is dual-wired like VReadfirstlaneB32Crosslane."""
    insts = _expand_wait("gfx1250", 32)
    assert insts == [], insts
