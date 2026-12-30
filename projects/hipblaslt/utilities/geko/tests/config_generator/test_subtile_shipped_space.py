# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The gfx950 MXFP8 subtile search space covers the shipped hipBLASLt subtile kernels."""

from pathlib import Path
from typing import Any, Dict, Set, Tuple

import pytest
import yaml

from geko.config_generator.fork_param_generator import generate_fork_params
from geko.config_generator.fork_params import (
    get_optimization_params,
    get_post_processor,
)
from geko.config_generator.fork_params import (
    optimization_param as base_optimization_param,
)
from geko.config_generator.load_input_config import (
    apply_input_config_defaults,
    get_gemm_problem,
    validate_input_config,
)
from geko.config_generator.mi_designer import MIDesign

SHIPPED_LOGIC_DIR = (
    Path(__file__).resolve().parents[4]
    / "library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx950"
)

# Fork parameters the shipped kernels set that change performance, with the TensileLite default
# used when a logic solution omits the key. None means the key is always present in the logic
# files, so there is no default to substitute. GlobalReadVectorWidthA/B (shipped 16) are left to
# TensileLite's auto value, because a forced 16 is rejected when the tile cannot be loaded with it.
SHIPPED_PARAMS: Dict[str, Any] = {
    "DepthU": None,
    "DirectToLds": None,
    "NonTemporalA": 0,
    "NonTemporalB": 0,
    "NonTemporalC": 0,
    "NonTemporalD": 0,
    "PrefetchGlobalRead": 1,
    "PrefetchLocalRead": 1,
    "StaggerU": None,
    "WorkGroupMapping": None,
    "WorkGroupMappingXCC": None,
}


def _load_shipped_solutions() -> list:
    """All UseSubtileImpl solutions of the gfx950 F8BS MXFP8 logic files."""
    solutions = []
    for path in sorted(SHIPPED_LOGIC_DIR.rglob("*F8BS_MXAE8B32*_MXBE8B32*.yaml")):
        with open(path) as f:
            logic = yaml.safe_load(f)
        entries = logic["Solutions"] if isinstance(logic, dict) else logic[5]
        solutions += [s for s in entries if s.get("UseSubtileImpl")]
    return solutions


def _subtile_space(tmp_path: Path, size: Tuple[int, int, int, int]) -> Dict[str, Any]:
    """Fork parameters (with their Groups) of an MXFP8 TN gfx950 subtile config."""
    cfg = {
        "TRANSA": "T",
        "TRANSB": "N",
        "DataType": "F8",
        "DestDataType": "B",
        "ComputeDataType": "S",
        "ARCH": "gfx950",
        "StreamK": True,
        "backend": "ductile",
        "search_space": "subtile",
        "MACROTILE_OPT": False,
        "SIZE_OPTION": 0,
        "ONE_SIZE_PER_CONFIG": True,
        "CLUSTER": 0,
        "MI_FILTER": 0,
        "Sizes": [list(size)],
    }
    validate_input_config(cfg)
    apply_input_config_defaults(cfg)
    get_gemm_problem(cfg)
    cfg["GemmProblem"] = cfg["GemmProblems"][0]
    designer = MIDesign(str(tmp_path), cfg, mx_block_values=(32, 32), subtile_enabled=True)
    # The Tensile metadata lookup needs a built TensileLite, which the space does not depend on.
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(base_optimization_param, "load_tensile_metadata", lambda: {})
        fork_params, _, _ = generate_fork_params(
            designer, get_optimization_params(cfg), cfg, size, get_post_processor(cfg)
        )
    return fork_params


def _searched_values(fork_params: Dict[str, Any], name: str) -> Set[Any]:
    """Values of one parameter that the generated YAML searches (active fork param or group key)."""
    values: Set[Any] = set()
    if name in fork_params and fork_params[name].active:
        values |= set(fork_params[name].values)
    for dimension in fork_params["Groups"].values:
        for entry in dimension:
            if name in entry and entry[name].active:
                values |= set(entry[name].values)
    return values


@pytest.fixture(scope="module")
def large_space(tmp_path_factory) -> Dict[str, Any]:
    return _subtile_space(tmp_path_factory.mktemp("large"), (8192, 8192, 1, 8192))


@pytest.fixture(scope="module")
def shipped_solutions() -> list:
    if not SHIPPED_LOGIC_DIR.is_dir():
        pytest.skip(f"shipped gfx950 logic not found: {SHIPPED_LOGIC_DIR}")
    solutions = _load_shipped_solutions()
    if not solutions:
        pytest.skip("no shipped gfx950 MXFP8 subtile solutions found")
    return solutions


@pytest.mark.cg_components
@pytest.mark.parametrize("name", sorted(SHIPPED_PARAMS))
def test_shipped_param_values_are_searched(
    name: str, large_space: Dict[str, Any], shipped_solutions: list
) -> None:
    """Every value a shipped MXFP8 subtile kernel uses for this parameter is searched."""
    default = SHIPPED_PARAMS[name]
    shipped = {s.get(name, default) for s in shipped_solutions} - {None}
    assert shipped
    assert shipped <= _searched_values(large_space, name)


@pytest.mark.cg_components
def test_shipped_tiles_are_searched(large_space: Dict[str, Any], shipped_solutions: list) -> None:
    """Every shipped (MatrixInstruction, DepthU) pair has an MI group.

    The 18 shipped DepthU 128 tiles with very wide wave tiles (for example 10x7 or 14x5) exceed
    the accumulator cap of the search (reject5), so they are left out.
    """
    searched = {
        (tuple(entry["MatrixInstruction"].values), entry["DepthU"].values[0])
        for entry in large_space["Groups"].values[0]
        if "DepthU" in entry
    }
    shipped = {
        (
            tuple(
                s["MatrixInstruction"][:4] + [s["MIBlock"][4]] + s["MIWaveTile"] + s["MIWaveGroup"]
            ),
            s["DepthU"],
        )
        for s in shipped_solutions
        if s["DepthU"] != 128
    }
    assert shipped <= searched


@pytest.mark.cg_components
def test_direct_to_lds_is_not_a_search_dimension(large_space: Dict[str, Any]) -> None:
    """Subtile kernels read straight to LDS, so only DirectToLds 1 is emitted (no duplicate kernels)."""
    entries = [
        entry
        for dimension in large_space["Groups"].values
        for entry in dimension
        if "DirectToLds" in entry
    ]
    assert len(entries) == 1
    assert entries[0]["DirectToLds"].values == [1]
