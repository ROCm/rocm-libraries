# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tail folding on the UseLoopModel path: what the GIR advance and the GIR region walk can carry.

The loop model emits the K-dim shrink itself (`Components/LoopModel/TdmRegion.tdmIncrementGir`),
mirroring `KernelWriterAssembly.tdmIncrementABWaveSperated` row for row, and it walks the TDMSplit
storage regions itself (`_tailFoldRegionKDim`) where the scaffold walks them inside `globalReadDo`.
That walk moves the folded K extent by the region's step in BYTES, so a K dim counted in dim1 rows
(NN / NT / TT) or MatrixInstK groups has no step for it and the kernel keeps its tail loop.
"""

import pytest

from tensilelite.SolutionStructs.Solution import loopModelCarriesFoldedKRegionWalk

pytestmark = pytest.mark.unit

# TDMSplitA/B: 0 = none, 1 = the free (MT) axis, 2 = the reduction (DU) axis.
_NO_SPLIT, _MT_SPLIT, _DU_SPLIT = 0, 1, 2


def _state(tluA=False, tluB=False, splitA=_NO_SPLIT, splitB=_NO_SPLIT, ulm=True):
    return {
        "UseLoopModel": ulm,
        "TDMSplitA": splitA,
        "TDMSplitB": splitB,
        "ProblemType": {"TLUA": tluA, "TLUB": tluB, "Sparse": 0},
    }


@pytest.mark.parametrize("tluA, tluB", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("splitA, splitB", [(_DU_SPLIT, _NO_SPLIT), (_NO_SPLIT, _DU_SPLIT),
                                            (_DU_SPLIT, _DU_SPLIT)])
def test_a_du_split_walking_a_dim1_k_dim_keeps_the_tail_loop(tluA, tluB, splitA, splitB):
    """The split is on the SET, which is one descriptor, so either operand's DU split walks both.

    Folding here would leave region r > 0 of the partial last k-tile reading a full region past K.
    """
    assert loopModelCarriesFoldedKRegionWalk(
        _state(tluA=tluA, tluB=tluB, splitA=splitA, splitB=splitB)) is False


@pytest.mark.parametrize("splitA, splitB", [(_NO_SPLIT, _NO_SPLIT), (_MT_SPLIT, _NO_SPLIT),
                                            (_MT_SPLIT, _MT_SPLIT)])
def test_a_dim1_k_dim_folds_while_no_split_cuts_k(splitA, splitB):
    """An MT split walks the FREE axis: the K extent does not move, so there is nothing to carry."""
    assert loopModelCarriesFoldedKRegionWalk(
        _state(tluA=True, tluB=True, splitA=splitA, splitB=splitB)) is True


@pytest.mark.parametrize("splitA, splitB", [(_DU_SPLIT, _NO_SPLIT), (_DU_SPLIT, _DU_SPLIT)])
def test_a_byte_counted_k_dim_folds_through_a_du_split(splitA, splitB):
    """K-contiguous A and B step their K dim by the address increment, which the walk does have."""
    assert loopModelCarriesFoldedKRegionWalk(
        _state(tluA=False, tluB=False, splitA=splitA, splitB=splitB)) is True


@pytest.mark.parametrize("tluA, tluB", [(True, True), (False, False)])
def test_the_scaffold_path_is_not_restricted(tluA, tluB):
    """Only the loop model walks the regions itself; the scaffold's walk is inside globalReadDo,
    so this predicate must say nothing about a kernel that is not on the loop model path."""
    assert loopModelCarriesFoldedKRegionWalk(
        _state(tluA=tluA, tluB=tluB, splitA=_DU_SPLIT, splitB=_DU_SPLIT, ulm=False)) is True
