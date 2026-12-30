# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The gfx950 subtile space searches every (TileProcessingStrategy, WorkGroupMappingXCC) pair."""

from itertools import product
from typing import Any, Dict

import pytest

from geko.config_generator.fork_params import get_optimization_params
from geko.config_generator.fork_params import (
    optimization_param as base_optimization_param,
)
from geko.schemas import GemmConfig, GemmType
from tests.config_generator.subtile_helpers import subtile_space

SIZE = (1152, 64, 1, 5120)
STRATEGIES = ("StreamK", "DataParallel")
XCC_VALUES = (-1, 1, 2, 4, 8)
ALL_PAIRS = set(product(STRATEGIES, XCC_VALUES))


def _policy_pairs(group_dimensions: list) -> list:
    """The (strategy, XCC) of every group entry that sets either."""
    pairs = []
    for dimension in group_dimensions:
        for entry in dimension:
            if "TileProcessingStrategy" not in entry and "WorkGroupMappingXCC" not in entry:
                continue
            assert set(entry) == {"TileProcessingStrategy", "WorkGroupMappingXCC"}
            pairs.append((entry["TileProcessingStrategy"].values, entry["WorkGroupMappingXCC"].values))
    return pairs


@pytest.fixture(scope="module")
def space(tmp_path_factory) -> Dict[str, Any]:
    return subtile_space(tmp_path_factory.mktemp("policy"), SIZE)


@pytest.mark.cg_components
def test_execution_policy_group_has_the_ten_pairs(space: Dict[str, Any]) -> None:
    """One single-valued group entry per pair, each pair once, and no flat value crossing the group."""
    pairs = _policy_pairs(space["Groups"].values)
    assert all(len(strategy) == 1 and len(xcc) == 1 for strategy, xcc in pairs)
    flat = [(strategy[0], xcc[0]) for strategy, xcc in pairs]
    assert len(flat) == 10
    assert set(flat) == ALL_PAIRS
    assert "TileProcessingStrategy" not in space
    assert "WorkGroupMappingXCC" not in space
    assert space["WorkAssignment"].values == ["StaticGrid"]
    assert space["WorkAssignment"].active
    assert space["PersistentXCCMapping"].values == [0]


@pytest.mark.cg_components
@pytest.mark.parametrize("arch,search_space", [("gfx950", "heuristic"), ("gfx942", "heuristic")])
def test_other_profiles_have_no_execution_policy_group(
    arch: str, search_space: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(base_optimization_param, "load_tensile_metadata", lambda: {})
    gemm_type = GemmType.from_tensile("T", "N", "H", "H", "S")
    config = {
        "GemmProblem": GemmConfig(gemm_type, [[4096, 4096, 1, 4096]]),
        "ARCH": arch,
        "CUs": 256 if arch == "gfx950" else 304,
        "XCC": 8,
        "backend": "ductile",
        "search_space": search_space,
        "SIZE_OPTION": 0,
        "StreamK": True,
    }
    _, groups = get_optimization_params(config).generate_for_size((4096, 4096, 1, 4096))
    assert not _policy_pairs(groups)
