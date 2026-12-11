# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""An odd per-wave tile count keeps prefetch partition granularity 1 in dual-period MXFP8.

An odd scale dimension reads a lone scale tile, so its prefetch partitions need
not be whole scale pairs.  Using the pair granularity (2) for it rejected valid
odd grids and re-partitioned others relative to the schedule they were built for.
"""

import pytest

from subtile_mxfp8_odd_test_helpers import make_params
from tensilelite.Components.Subtile.Kernel import (
    TileInfo, partitionPrefetchGranularity, selectABGeometry, selectMXScaleGeometry,
)
from tensilelite.Components.Subtile.LogicalScheduler import SchedulerConfig
from tensilelite.Components.Subtile.SubtileScaleEmit import isOddScaleDim
from tensilelite.SolutionStructs.Solution import Solution
from toolchain_test_helpers import shared_assembler, shared_isa_info_map_or_skip

pytestmark = pytest.mark.unit

# (MIWaveTile M, N, wave group M, N, per-dimension granularity, pre-merge forced partition).
# The partitions are the values the schedule had before the granularity moved into
# partitionPrefetchGranularity.
_CASES = [
    (5, 4, 2, 2, (1, 2), (3, 2)),
    (3, 3, 2, 2, (1, 1), (2, 2)),
    (3, 3, 4, 1, (1, 1), (2, 2)),
]


@pytest.fixture(scope="module")
def gfx950_iim():
    from tensilelite.Common.GlobalParameters import assignGlobalParameters
    iim = shared_isa_info_map_or_skip("gfx950")
    assignGlobalParameters({}, iim)
    return iim


def _forcedPartition(state):
    grids, grans = [], []
    for dim, tc in enumerate("AB"):
        grids.append(int(TileInfo(selectABGeometry(state, tc), tc, None, state).localMMATileGrid[0]))
        grans.append(partitionPrefetchGranularity(
            selectMXScaleGeometry(state, "MXS" + tc), isOddScaleDim(state, dim)))
    partition = tuple(SchedulerConfig._even_split_size(g, mn) for g, mn in zip(grids, grans))
    return tuple(grans), partition


@pytest.mark.parametrize("scaleA", [32, [32, 32]], ids=["scale1D", "scale2D"])
@pytest.mark.parametrize("wtM,wtN,wgM,wgN,granularity,partition", _CASES)
def test_odd_dim_partition_granularity(gfx950_iim, scaleA, wtM, wtN, wgM, wgN, granularity, partition):
    params = make_params(gfx950_iim, [16, 16, 128, 1, 1, wtM, wtN, wgM, wgN], 128,
                         PrefetchGlobalRead=2, PrefetchLocalRead=1, TransposeLDS=1)
    params["ProblemType"] = dict(params["ProblemType"], MXBlockA=scaleA)
    sol = Solution(params, False, True, False, shared_assembler(), gfx950_iim)
    assert sol.get("Valid") is True
    assert sol.get("_DualPeriodMXFP8") is True
    assert _forcedPartition(sol) == (granularity, partition)
