# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for which persistent constants get parked in VGPRs, and why.

A StreamK kernel can cache its persistent constants in statically-allocated
VGPRs instead of holding them in SGPRs across the persistent tile loop. Two
unrelated situations do this, and they want different sets:

  gfx1250              parks to keep the constants out of SGPRs at all, so it
                       parks everything it can.
  gfx950 + PLSIN       parks only to open a CONTIGUOUS SGPR run for the fused
                       store epilogue, so it parks the kernarg run and nothing
                       else.

PersistentWorkGroupIndex is the constant the two disagree about. It is a var
rather than a kernel argument, so it carries no kernarg save: it trails the
kernarg run instead of extending it, and parking it trades its own SGPR for a
VGPR slot without lengthening the contiguous run. gfx1250 takes that trade;
the gfx950 fused store cannot, because its widest tiles are already one VGPR
over the cap.

The failure this file is here to catch is the parked set and the register
allocation disagreeing. registerRequirements decides whether
PersistentWorkGroupIndex gets a real SGPR; persistentConstVgprNames decides
whether a VGPR holds it instead. If those two ever answer differently, the
kernel references an SGPR nobody allocated -- which does not raise, it emits.
"""

from types import SimpleNamespace

import pytest

# Prime the component registry before StreamK imports (avoids circular import).
from tensilelite.KernelWriterAssembly import KernelWriterAssembly  # noqa: F401

from tensilelite import Component
from tensilelite.Common import IsaVersion
from tensilelite.Components.StreamK import StreamKKernelState
from tensilelite.Components.WorkAssignment import StaticGrid

GFX950 = IsaVersion(9, 5, 0)
GFX1250 = IsaVersion(12, 5, 0)

INDEX = "PersistentWorkGroupIndex"
KERNARG = "ItersPerTile"  # a constant both arms park, to contrast with INDEX


def _state(keepsConstantsInSgpr=False):
    state = StreamKKernelState()
    state.states = SimpleNamespace(
        tileProcessing=SimpleNamespace(keepsConstantsInSgpr=keepsConstantsInSgpr))
    return state


def _kernel(isa, plsin):
    return {
        "TileProcessingStrategy": "StreamK",
        "WorkAssignment": "StaticGrid",
        "ISA": isa,
        "PostLoopStoreInNll": plsin,
        "SpaceFillingAlgo": 0,
        "ReuseAcrossPersistent": 0,
        "ClusterDim": (1, 1),
        "ClusterAIDMapping": 0,
    }


ARMS = [
    pytest.param(GFX950, True, True, id="gfx950-plsin"),
    pytest.param(GFX1250, False, False, id="gfx1250"),
]


@pytest.mark.parametrize("isa,plsin,fused", ARMS)
def test_only_the_fused_store_arm_leaves_the_index_in_an_sgpr(isa, plsin, fused):
    state = _state()
    kernel = _kernel(isa, plsin)

    names = state.persistentConstVgprNames(kernel)

    assert KERNARG in names, "the kernarg run is parked on both arms"
    assert (INDEX in names) is not fused


@pytest.mark.parametrize("isa,plsin,fused", ARMS)
def test_the_per_name_gate_distinguishes_the_index_from_the_kernarg_run(isa, plsin, fused):
    state = _state()
    kernel = _kernel(isa, plsin)

    index_parked = state.isPersistentConstantsToVgprEnabled(kernel, INDEX)
    kernarg_parked = state.isPersistentConstantsToVgprEnabled(kernel, KERNARG)

    assert kernarg_parked
    assert index_parked is not fused
    # Without a name the question is "is anything parked", which is yes on both.
    assert state.isPersistentConstantsToVgprEnabled(kernel)


@pytest.mark.parametrize("isa,plsin,fused", ARMS)
def test_the_index_gets_an_sgpr_exactly_where_it_is_not_parked(isa, plsin, fused, monkeypatch):
    """registerRequirements and the parked set have to agree.

    This is the half that fails silently: allocate no SGPR and park no VGPR and
    the kernel still emits, naming a register nobody owns.
    """
    state = _state()
    kernel = _kernel(isa, plsin)
    processing = SimpleNamespace(
        staticPartition=lambda: SimpleNamespace(
            initial_rank=INDEX, cursor="NextTile", bound="TotalTiles"),
        persistentTileRegisters=lambda k: [],
        persistentWorkspaceRegisters=lambda k: [])
    writer = SimpleNamespace(
        isPersistentConstantsToVgprEnabled=state.isPersistentConstantsToVgprEnabled,
        isPrefetchAcrossPersistentEnabled=lambda k: False)
    monkeypatch.setattr(Component.Component.TileProcessingStrategy, "find",
                        staticmethod(lambda w: processing))

    unaligned = []
    StaticGrid().registerRequirements(writer, kernel, unaligned, [])

    assert (INDEX in unaligned) is fused
    assert (INDEX in state.persistentConstVgprNames(kernel)) is not fused


@pytest.mark.parametrize("isa,plsin,fused", ARMS)
def test_the_set_follows_the_reason_rather_than_a_second_copy_of_it(isa, plsin, fused):
    """isFusedStoreConstantPark must read the reason, not re-derive the condition.

    If it re-derived it, adding an arch to the fused-store arm of
    persistentConstParkReason -- the natural edit, since that arm is about the
    fused store rather than about gfx950 -- would leave the new arch parking
    the index and silently inheriting the gfx1250 trade.
    """
    state = _state()
    kernel = _kernel(isa, plsin)

    reason = state.persistentConstParkReason(kernel)

    assert reason is not None
    assert state.isFusedStoreConstantPark(kernel) is fused
    assert (reason == StreamKKernelState.PARK_FOR_FUSED_STORE) is fused
    assert state.isPersistentConstantsToVgprEnabled(kernel) is (reason is not None)


@pytest.mark.parametrize("isa,plsin", [(GFX950, False), (GFX1250, False)])
def test_nothing_is_parked_when_the_constants_must_stay_in_sgprs(isa, plsin):
    """keepsConstantsInSgpr and a non-fused gfx950 kernel both park nothing."""
    kernel = _kernel(isa, plsin)

    assert _state(keepsConstantsInSgpr=True).persistentConstParkReason(kernel) is None
    assert _state(keepsConstantsInSgpr=True).persistentConstVgprNames(kernel) == []
    if isa == GFX950:
        assert _state().persistentConstParkReason(kernel) is None
