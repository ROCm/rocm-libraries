# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The multi-DepthU tail SRD rewind undoes exactly the scale advance of the loop.

The per-epoch scale pointer advance spans every LocalSplitU group's slice of K, so the rewind that
compensates for the PGR 1 over-advance has to use the same increment.
"""

import re
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tensilelite.Components.Subtile.Kernel import _emitMultiDUTailSrdRewind
from tensilelite.Components.Subtile.SubtileScaleEmit import emitScaleGRPtrUpdate

pytestmark = pytest.mark.unit


def _scaleTile(tc, lsu):
    return SimpleNamespace(tc=tc, lrSubtileSize=32, lrGlobalSubtileGrid=(4, 3), lsu=lsu)


def _dataTile():
    return SimpleNamespace(loopDepthUBytes=256, isPreShuffled=False)


class _Writer:
    @contextmanager
    def allocTmpSgpr(self, size):
        yield SimpleNamespace(idx=40)


def _loopIncrement(ti):
    text = str(emitScaleGRPtrUpdate(ti, _Writer(), {}))
    return int(re.search(r"Scale SRD update: \w+ \+= (\d+)", text).group(1))


def _rewindIncrements(numUnroll, scaleTiA, scaleTiB):
    module = _emitMultiDUTailSrdRewind(_Writer(), {}, numUnroll, _dataTile(), _dataTile(),
                                       scaleTiA, scaleTiB, 41)
    found = re.findall(r"(MXS[AB]): rewind = 0 if no main iter else (\d+)", str(module))
    return {tc: int(inc) for tc, inc in found}


@pytest.mark.parametrize("lsu", [1, 2])
@pytest.mark.parametrize("numUnroll", [1, 2])
def test_the_rewind_undoes_the_scale_advance_of_the_loop(lsu, numUnroll):
    scaleTiA, scaleTiB = _scaleTile("MXSA", lsu), _scaleTile("MXSB", lsu)
    rewinds = _rewindIncrements({"A": 1, "B": 1, "SA": numUnroll, "SB": numUnroll}, scaleTiA, scaleTiB)
    assert rewinds == {"MXSA": numUnroll * _loopIncrement(scaleTiA),
                       "MXSB": numUnroll * _loopIncrement(scaleTiB)}
