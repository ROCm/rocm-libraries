# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A scale GR that takes several loads per thread counts that many
buffer_loads in the vmcnt waits."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from tensilelite.Components.Subtile.InstructionEmitter import InstructionEmitter
from tensilelite.Components.Subtile.LogicalScheduler import WaitGRCounts

from test_SubtileBasedLogicalScheduler import make_cfg_256x256_fp4


def _emitter(scaleLoadsA, scaleLoadsB):
    data = lambda: MagicMock(subtileShape=[1, 1], loadRatioGR=1.0, fp6Paired=False)
    scale = lambda n: MagicMock(subtileShape=[1, 1], loadRatioGR=0, numGRTotal=n)
    return InstructionEmitter(
        writer=MagicMock(), kernel={}, config=make_cfg_256x256_fp4(),
        tileInfoA=data(), tileInfoB=data(), dtileInfo=MagicMock(),
        vgprTilesA=[], vgprTilesB=[],
        scaleTileInfoA=scale(scaleLoadsA), scaleTileInfoB=scale(scaleLoadsB))


def _wait(emitter, **counts):
    source = SimpleNamespace(wait_gr_counts=WaitGRCounts(**counts), force_drain=False, adjustVmcnt=True)
    return emitter.emit_wait_gr(source)[0].vlcnt


def test_one_load_scales_count_one():
    assert _wait(_emitter(1, 1), A=1, B=1, SA=1, SB=1) == 4


def test_two_load_scales_count_two():
    """A 512-row side at DepthU 512 (8 KB of scales, 4 KB per load round)."""
    assert _wait(_emitter(2, 1), A=1, B=1, SA=1, SB=1) == 5
    assert _wait(_emitter(2, 2), A=0, B=0, SA=2, SB=1) == 6


def test_mock_load_count_counts_one():
    """A tile info without an integer numGRTotal counts one load."""
    e = _emitter(1, 1)
    e.tileInfoMap['SA'] = MagicMock(subtileShape=[1, 1], loadRatioGR=0)
    assert _wait(e, A=1, B=1, SA=1, SB=1) == 4
