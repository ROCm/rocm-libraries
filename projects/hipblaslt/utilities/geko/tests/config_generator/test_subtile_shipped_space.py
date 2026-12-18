# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The gfx950 MXFP8 subtile search space covers the shipped hipBLASLt subtile kernels."""

from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

import pytest
import yaml

from geko.config_generator.fork_param_generator import generate_fork_params
from geko.config_generator.fork_params import get_optimization_params, get_post_processor
from geko.config_generator.fork_params import optimization_param as base_optimization_param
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
# used when a logic solution omits the key. GlobalReadVectorWidthA/B (shipped 16) are left to
# TensileLite's auto value, because a forced 16 is rejected when the tile cannot be loaded with it.
SHIPPED_PARAMS: Dict[str, Any] = {
    "DepthU": None,
    "DirectToLds": None,
    "NonTemporalA": 0,
    "NonTemporalB": 0,
    "NonTemporalC": 0,
    "NonTemporalD": 0,
    "PrefetchGlobalRead": 1,
    "PrefetchLocalRead": 1,  # shipped 0 counts as 1, see _equivalent_value
    "StaggerU": None,
    "WorkGroupMapping": None,
    "WorkGroupMappingXCC": None,
}


def _equivalent_value(name: str, value: Any) -> Any:
    """The searched value that builds the same kernel: TL's subtile scheduler reads one step ahead for PrefetchLocalRead 0 and 1."""
    return 1 if name == "PrefetchLocalRead" and value == 0 else value


def _load_shipped_solutions() -> list:
    """All UseSubtileImpl solutions of the gfx950 F8BS MXFP8 logic files."""
    solutions = []
    for path in sorted(SHIPPED_LOGIC_DIR.rglob("*F8BS_MXAE8B32*_MXBE8B32*.yaml")):
        with open(path) as f:
            logic = yaml.safe_load(f)
        entries = logic["Solutions"] if isinstance(logic, dict) else logic[5]
        solutions += [s for s in entries if s.get("UseSubtileImpl")]
    return solutions


def _subtile_space(
    tmp_path: Path,
    size: Tuple[int, int, int, int],
    monkeypatch,
    swizzle_a: bool = False,
    extra_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fork parameters (with their Groups) of an MXFP8 TN gfx950 subtile config.

    extra_config overrides or adds input-config keys, e.g. DIRECT_STORE_EPILOGUE, DIRECT_TO_VGPR_A or MX_A_2D.
    """
    monkeypatch.setattr(base_optimization_param, "load_tensile_metadata", lambda: {})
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
        "MX_A_2D": False,
    }
    if swizzle_a:
        cfg.update(SWIZZLE_A=True, MX=True, MX_BLOCK=32)
    cfg.update(extra_config or {})
    validate_input_config(cfg)
    apply_input_config_defaults(cfg)
    get_gemm_problem(cfg)
    cfg["GemmProblem"] = cfg["GemmProblems"][0]
    designer = MIDesign(
        str(tmp_path), cfg, mx_block_values=(32, 32), subtile_enabled=True, mx_a_2d=cfg["MX_A_2D"]
    )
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
    with pytest.MonkeyPatch.context() as monkeypatch:
        return _subtile_space(tmp_path_factory.mktemp("large"), (8192, 8192, 1, 8192), monkeypatch)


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
def test_shipped_param_values_are_searched(name: str, large_space: Dict[str, Any], shipped_solutions: list) -> None:
    """Every value a shipped MXFP8 subtile kernel uses for this parameter is searched."""
    default = SHIPPED_PARAMS[name]
    # TensileLite normalises DirectToLds to 3 for DirectToVgprA kernels, which the search sets through its twin groups.
    solutions = [s for s in shipped_solutions if not (name == "DirectToLds" and s.get("DirectToVgprA"))]
    shipped = {_equivalent_value(name, s.get(name, default)) for s in solutions} - {None}
    assert shipped
    assert shipped <= _searched_values(large_space, name)


@pytest.mark.cg_components
def test_shipped_tiles_are_searched(large_space: Dict[str, Any], shipped_solutions: list) -> None:
    """Every shipped (MatrixInstruction, DepthU) pair has an MI group.

    The DepthU 128 tiles of the Origami library are not searched yet, so they are left out.
    """
    searched = {
        (tuple(entry["MatrixInstruction"].values), entry["DepthU"].values[0])
        for entry in large_space["Groups"].values[0]
        if "DepthU" in entry
    }
    shipped = {
        (tuple(s["MatrixInstruction"][:4] + [s["MIBlock"][4]] + s["MIWaveTile"] + s["MIWaveGroup"]), s["DepthU"])
        for s in shipped_solutions
        if s["DepthU"] != 128
    }
    assert shipped <= searched


@pytest.mark.cg_components
def test_skinny_depthu_1024_lsu1_mt16x16_group(tmp_path: Path, monkeypatch) -> None:
    """The single-wave MT16x16 DepthU 1024 LocalSplitU 1 tile that wins for 1152x16x5120 is emitted."""
    fork_params = _subtile_space(tmp_path, (1152, 16, 1, 5120), monkeypatch)
    groups = [
        entry
        for entry in fork_params["Groups"].values[0]
        if entry["MatrixInstruction"].values == [16, 16, 128, 1, 1, 1, 1, 1, 1]
        and entry["DepthU"].values == [1024]
    ]
    # A LocalSplitU group carries an explicit WorkGroup.
    assert [entry for entry in groups if "WorkGroup" not in entry and entry["MatrixInstruction"].metadata["LSU"] == 1]
    assert {0, 1, 2, 4, 8, 16} <= _searched_values(fork_params, "WorkGroupMapping")


@pytest.mark.cg_components
def test_prefetch_local_read_searches_one_to_three(large_space: Dict[str, Any]) -> None:
    """PrefetchLocalRead 0 is not searched (it repeats 1); 2 and 3 are."""
    assert _searched_values(large_space, "PrefetchLocalRead") == {1, 2, 3}


@pytest.mark.cg_components
def test_direct_to_lds_is_not_a_search_dimension(large_space: Dict[str, Any]) -> None:
    """TensileLite normalises DirectToLds to 1 for subtile, so only 1 is emitted (no duplicate kernels)."""
    entries = [entry for dimension in large_space["Groups"].values for entry in dimension if "DirectToLds" in entry]
    assert len(entries) == 1
    assert entries[0]["DirectToLds"].values == [1]


@pytest.mark.cg_components
def test_direct_to_vgpr_a_is_not_searched_without_the_knob(large_space: Dict[str, Any]) -> None:
    """The shipped subtile logic has no DirectToVgprA kernel, and the default space must not add one."""
    assert not large_space["DirectToVgprA"].active
    assert not any("DirectToVgprA" in group for group in large_space["Groups"].values[0])
