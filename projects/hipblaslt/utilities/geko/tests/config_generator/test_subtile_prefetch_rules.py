# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""MIDesign pins PrefetchLocalRead below three loop iterations and gives PrefetchGlobalRead 3 groups a plain twin."""

from pathlib import Path
from typing import Any, Dict, List

import pytest

from tests.config_generator.test_swizzle_depthu_prune import SIZE, _design

DEPTHU_VALUES = [128, 256, 512, 1024]


@pytest.fixture(scope="module")
def groups(tmp_path_factory) -> List[Dict[str, Any]]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        from geko.config_generator.fork_params import optimization_param

        monkeypatch.setattr(optimization_param, "load_tensile_metadata", lambda: {})
        design = _design(tmp_path_factory.mktemp("prefetch") / "plain", False)
        return design.generate_for_size(SIZE, depthu_values=DEPTHU_VALUES)


def _values(group: Dict[str, Any], name: str) -> Any:
    return group[name].values if name in group else None


def _loop_iters(group: Dict[str, Any]) -> int:
    mi = group["MatrixInstruction"]
    return group["DepthU"].values[0] // (mi.values[2] * mi.metadata["LSU"])


def test_local_read_is_pinned_below_three_loop_iterations(groups) -> None:
    pinned = [g for g in groups if _values(g, "PrefetchLocalRead") is not None]
    assert pinned
    for group in pinned:
        plr = _values(group, "PrefetchLocalRead")
        assert 3 not in plr
        # Groups pinned to [1, 2] are the ones with too few loop iterations; [1] is the non-deep fallback.
        if plr == [1, 2]:
            assert _loop_iters(group) < 3


def test_unpinned_groups_have_enough_loop_iterations(groups) -> None:
    unpinned = [g for g in groups if _values(g, "PrefetchLocalRead") is None]
    assert unpinned
    assert all(_loop_iters(g) >= 3 for g in unpinned)


def test_global_read_3_groups_have_a_twin_with_the_same_cost_inputs(groups) -> None:
    def ident(group: Dict[str, Any]) -> tuple:
        mi = group["MatrixInstruction"]
        cost = tuple(mi.metadata[k] for k in ("MT", "LSU", "GSU"))
        return tuple(mi.values), group["DepthU"].values[0], str(_values(group, "PrefetchLocalRead")), cost

    pgr3 = [g for g in groups if _values(g, "PrefetchGlobalRead") == [3]]
    assert pgr3
    twins = {}
    for group in groups:
        if _values(group, "PrefetchGlobalRead") != [3]:
            twins.setdefault(ident(group), []).append(_values(group, "PrefetchGlobalRead"))
    assert all(len(g["PrefetchGlobalRead"].values) == 1 for g in pgr3)
    assert all(ident(g) in twins for g in pgr3)
