# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The gfx950 subtile space searches every (TileProcessingStrategy, WorkGroupMappingXCC) pair."""

from itertools import product
from pathlib import Path
from typing import Any, Dict, Set, Tuple

import pytest
import yaml

from geko.config_generator.output_writer import TuningConfigWriter
from tests.config_generator.test_subtile_shipped_space import _subtile_space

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


@pytest.fixture(scope="module", params=[False, True], ids=["plain", "swizzle_a"])
def space(request, tmp_path_factory) -> Dict[str, Any]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        fork_params = _subtile_space(
            tmp_path_factory.mktemp("policy"), SIZE, monkeypatch, swizzle_a=request.param
        )
    assert ("AssertFree0ElementMultiple" in fork_params) == request.param
    return fork_params


@pytest.mark.cg_components
def test_execution_policy_group_has_the_ten_pairs(space: Dict[str, Any]) -> None:
    """One single-valued group entry per pair, each pair once."""
    pairs = _policy_pairs(space["Groups"].values)
    assert all(len(strategy) == 1 and len(xcc) == 1 for strategy, xcc in pairs)
    flat = [(strategy[0], xcc[0]) for strategy, xcc in pairs]
    assert len(flat) == 10
    assert set(flat) == ALL_PAIRS


@pytest.mark.cg_components
def test_strategy_and_xcc_are_not_flat_parameters(space: Dict[str, Any]) -> None:
    """A flat value would override or be crossed with the group."""
    assert "TileProcessingStrategy" not in space
    assert "WorkGroupMappingXCC" not in space


@pytest.mark.cg_components
def test_work_assignment_and_persistent_xcc_mapping_are_unchanged(space: Dict[str, Any]) -> None:
    assert space["WorkAssignment"].values == ["StaticGrid"]
    assert space["WorkAssignment"].active
    assert space["PersistentXCCMapping"].values == [0]


@pytest.mark.cg_components
def test_written_yaml_has_both_strategies_and_every_xcc(space: Dict[str, Any], tmp_path: Path) -> None:
    mi_group = {"MatrixInstruction": space["Groups"].values[0][0]["MatrixInstruction"]}
    fork_params = dict(space)
    fork_params["Groups"] = type(space["Groups"])(
        name="Groups", values=[[mi_group]] + space["Groups"].values[1:], active=True
    )
    config = {
        "GlobalParameters": {"A": 1},
        "BenchmarkProblems": [[
            {"OperationType": "GEMM"},
            {
                "InitialSolutionParameters": "",
                "BenchmarkCommonParameters": [{"KernelLanguage": "[Assembly]"}],
                "ForkParameters": fork_params,
                "BenchmarkJoinParameters": "",
                "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": "[ 16, 16, 1, 16 ]"}]}],
            },
        ]],
        "LibraryLogic": {"ScheduleName": '"gfx950"'},
        "#LibraryClient": "",
        "Backend": {"Name": "Ductile", "Config": {"soo": True}},
    }
    out = tmp_path / "job.yaml"
    TuningConfigWriter().write(config, "# header\n", out)
    forks = yaml.safe_load(out.read_text())["BenchmarkProblems"][0][1]["ForkParameters"]
    groups = next(item["Groups"] for item in forks if "Groups" in item)
    pairs: Set[Tuple[str, int]] = {
        (entry["TileProcessingStrategy"], entry["WorkGroupMappingXCC"])
        for dimension in groups
        for entry in dimension
        if "TileProcessingStrategy" in entry
    }
    assert pairs == ALL_PAIRS
    assert not [item for item in forks if "TileProcessingStrategy" in item or "WorkGroupMappingXCC" in item]


@pytest.mark.cg_components
@pytest.mark.parametrize(
    "arch,search_space", [("gfx950", "heuristic"), ("gfx950", "generic"), ("gfx942", "heuristic")]
)
def test_other_profiles_have_no_execution_policy_group(
    arch: str, search_space: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from geko.config_generator.fork_params import get_optimization_params
    from geko.config_generator.fork_params import optimization_param as base_optimization_param
    from geko.schemas import GemmConfig, GemmType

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
