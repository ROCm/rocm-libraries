# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import ast
import copy
import os
import types
from pathlib import Path
from typing import Any, Callable, Tuple
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.unit

import tensilelite.BenchmarkProblems as bp
from tensilelite import LibraryIO
from tensilelite.LibraryIO import LOGIC_ROOT_KEY_ORDER, layoutLogicDict
from tensilelite.Common import IsaVersion
from tensilelite.Common.Capabilities import makeIsaInfoMap
from tensilelite.Common.GlobalParameters import assignGlobalParameters, defaultSolution, globalParameters
from tensilelite.SolutionStructs.Problem import ProblemType
from tensilelite.SolutionStructs.Solution import Solution
from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
from tensilelite.Toolchain.Validators import ToolchainDefaults, validateToolchain

POOL_FILE = os.path.join(os.path.dirname(__file__), "test_data", "solution_pool_gfx950.yaml")
_POOL_ISA = IsaVersion(9, 5, 0)


@pytest.fixture(scope="module")
def pool_env() -> types.SimpleNamespace:
    """GPU-free assembler + ISA map matching ``solution_pool_gfx950.yaml``."""
    cxxCompiler, _c_compiler, offload_bundler = validateToolchain(
        ToolchainDefaults.CXX_COMPILER,
        ToolchainDefaults.C_COMPILER,
        ToolchainDefaults.OFFLOAD_BUNDLER,
    )
    isa_info_map = makeIsaInfoMap([_POOL_ISA], cxxCompiler)
    assignGlobalParameters({}, isa_info_map)
    assembler = makeAssemblyToolchain(cxxCompiler, offload_bundler, "default").assembler
    return types.SimpleNamespace(
        assembler=assembler,
        isaInfoMap=isa_info_map,
        debugConfig=types.SimpleNamespace(
            splitGSU=False,
            printSolutionRejectionReason=False,
            printIndexAssignmentInfo=False,
        ),
    )


@pytest.fixture(autouse=True)
def _sequential_cpu_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid oversubscribing workers when pytest-xdist runs the unit suite."""
    monkeypatch.setitem(globalParameters, "CpuThreads", 1)


def _exact_logic_list_to_dict(exact_logic: list[Any] | None) -> dict[tuple[Any, ...], Any]:
    """Convert legacy ``ExactLogic`` list-of-pairs to the dict ``createLibraryLogic`` expects.

    Args:
        exact_logic: ``ExactLogic`` as produced by :func:`LibraryIO.parseLibraryLogicList`
            (list of ``[size_list, index_and_eff]``), or ``None``.

    Returns:
        Mapping from size tuple to the per-size payload (typically ``[sol_idx, eff]``).

    Raises:
        None.
    """
    if not exact_logic:
        return {}
    out: dict[tuple[Any, ...], Any] = {}
    for size_list, payload in exact_logic:
        out[tuple(size_list)] = payload
    return out


def _logic_tuple_from_parsed_pool(
    pdata: dict[str, Any],
    solutions: list[Solution],
) -> tuple[Any, ...]:
    """Build the ``logicTuple`` argument for :func:`LibraryIO.createLibraryLogic`.

    Args:
        pdata: Parsed pool mapping from :func:`tensilelite.BenchmarkProblems._parsePoolFile`.
        solutions: Concrete :class:`~tensilelite.SolutionStructs.Solution.Solution` instances.

    Returns:
        Tuple ``(problemType, solutions, indexOrder, exactLogic, rangeLogic,
        tileSelectionSolutions, tileSelectionIndices, perfMetric)``.

    Raises:
        KeyError: If *pdata* is missing required keys.
    """
    problem_type = ProblemType(pdata["ProblemType"], False)
    index_order = pdata["IndexOrder"]
    exact_dict = _exact_logic_list_to_dict(pdata.get("ExactLogic"))
    range_logic = pdata.get("RangeLogic")
    perf_metric = pdata.get("PerfMetric", "DeviceEfficiency")
    return (
        problem_type,
        solutions,
        index_order,
        exact_dict,
        range_logic,
        None,
        None,
        perf_metric,
    )


def _parse_pool(pool_env: types.SimpleNamespace) -> Tuple[dict[str, Any], list[Solution]]:
    """Load the gfx950 pool file and build :class:`Solution` objects.

    Args:
        pool_env: Toolchain fixture (assembler + ``isaInfoMap`` + debug flags).

    Returns:
        ``(parsed_data, solutions)`` where *parsed_data* is the dict from
        :func:`LibraryIO.parseLibraryLogicList`.

    Raises:
        AssertionError: If the pool yields zero solutions.
    """
    _pt_str, pool_path, pdata = bp._parsePoolFile(POOL_FILE)
    pool_entries = [(pool_path, pdata)]
    stages = bp._poolSolutionStages(
        pool_entries,
        pool_env.assembler,
        pool_env.debugConfig,
        pool_env.isaInfoMap,
    )
    solutions = bp.runBuildStages([stages], 1)[0].result()
    assert len(solutions) >= 1
    return pdata, solutions


def test_parse_library_logic_data_list_input(pool_env: types.SimpleNamespace) -> None:
    """List-format YAML is converted then parsed into a ``LibraryLogic`` record."""
    raw = LibraryIO.read(POOL_FILE, customizedLoader=True)
    assert isinstance(raw, list)
    fields = LibraryIO.parseLibraryLogicData(
        copy.deepcopy(raw),
        POOL_FILE,
        pool_env.assembler,
        False,
        False,
        False,
        pool_env.isaInfoMap,
        False,
    )
    assert fields.schedule == "gfx950"
    assert fields.architecture == "gfx950"
    assert len(fields.solutions) == 1
    assert isinstance(fields.solutions[0], Solution)


def test_parse_library_logic_data_dict_input_matches_list(pool_env: types.SimpleNamespace) -> None:
    """Dict input (post-:func:`parseLibraryLogicList`) parses like the equivalent list."""
    raw_list = LibraryIO.read(POOL_FILE, customizedLoader=True)
    assert isinstance(raw_list, list)
    as_dict = LibraryIO.parseLibraryLogicList(copy.deepcopy(raw_list), POOL_FILE)

    from_list = LibraryIO.parseLibraryLogicData(
        copy.deepcopy(raw_list),
        POOL_FILE,
        pool_env.assembler,
        False,
        False,
        False,
        pool_env.isaInfoMap,
        False,
    )
    from_dict = LibraryIO.parseLibraryLogicData(
        copy.deepcopy(as_dict),
        POOL_FILE,
        pool_env.assembler,
        False,
        False,
        False,
        pool_env.isaInfoMap,
        False,
    )
    assert from_list.schedule == from_dict.schedule
    assert from_list.architecture == from_dict.architecture
    assert len(from_list.solutions) == len(from_dict.solutions)


def test_parse_library_logic_data_default_solution_overrides_solution_state(
    pool_env: types.SimpleNamespace,
) -> None:
    """``DefaultSolution`` supplies values for keys omitted from each solution dict."""
    pdata, _solutions = _parse_pool(pool_env)
    data = copy.deepcopy(pdata)
    baseline_stagger = defaultSolution["StaggerU"]
    override = 999 if baseline_stagger != 999 else 1001
    data["DefaultSolution"] = {"StaggerU": override}
    for sol in data["Solutions"]:
        sol.pop("StaggerU", None)

    fields = LibraryIO.parseLibraryLogicData(
        data,
        POOL_FILE,
        pool_env.assembler,
        False,
        False,
        False,
        pool_env.isaInfoMap,
        False,
    )
    assert fields.solutions[0]["StaggerU"] == override


def test_parse_library_logic_data_normalizes_top_level_gridbased(
    pool_env: types.SimpleNamespace,
) -> None:
    """Top-level ``LibraryType: GridBased`` is normalized to ``Matching`` + ``Library``."""
    pdata, _solutions = _parse_pool(pool_env)
    data = copy.deepcopy(pdata)
    data["LibraryType"] = "GridBased"
    data.pop("Library", None)

    LibraryIO.parseLibraryLogicData(
        data,
        POOL_FILE,
        pool_env.assembler,
        False,
        False,
        False,
        pool_env.isaInfoMap,
        False,
    )
    assert data["LibraryType"] == "Matching"
    assert isinstance(data.get("Library"), dict)
    assert data["Library"].get("distance") == "GridBased"


@pytest.mark.parametrize("architecture", ["gfx950", "gfx1250"])
@patch.object(LibraryIO, "getCUCount", return_value=304)
def test_create_library_logic_returns_dict_format(
    _mock_cu: Any,
    architecture: str,
    pool_env: types.SimpleNamespace,
) -> None:
    """``createLibraryLogic`` always returns dict-format YAML-ready data."""
    pdata, solutions = _parse_pool(pool_env)
    logic_tuple = _logic_tuple_from_parsed_pool(pdata, solutions)
    schedule = pdata["ScheduleName"]
    devices = pdata["DeviceNames"]
    out = LibraryIO.createLibraryLogic(
        schedule,
        architecture,
        devices,
        "GridBased",
        logic_tuple,
    )
    assert isinstance(out, dict)
    assert out["ArchitectureName"] == architecture
    assert out["ScheduleName"] == schedule
    assert out["LibraryType"] == "GridBased"
    assert "DefaultSolution" in out
    assert isinstance(out["Solutions"], list)
    assert len(out["Solutions"]) == len(solutions)
    assert out["IndexOrder"] == pdata["IndexOrder"]
    assert tuple(out) == LOGIC_ROOT_KEY_ORDER
    assert layoutLogicDict(out) == out
    assert all(
        list(a) == list(b)
        for a, b in zip(layoutLogicDict(out)["Solutions"], out["Solutions"])
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_rewrite_logic_drops_stale_tdm_pad(tmp_path: Path, legacy: bool) -> None:
    """Rewriting old logic removes fixed pads from the solutions and file defaults only."""
    data = _unordered_logic_dict()
    data["Solutions"][0]["_TDMStoreLdsPad"] = 8
    data["DefaultSolution"]["TDMStoreLdsPad"] = 4
    if legacy:
        *fields, optional = LibraryIO.rawLibraryLogic(data)
        data = fields + optional
    before = copy.deepcopy(data)
    path = tmp_path / "logic.yaml"
    LibraryIO.writeLogicYAML(str(path), data)
    assert data == before
    written = LibraryIO.readYAML(str(path))
    expected = copy.deepcopy(before)
    (expected[5] if legacy else expected["Solutions"])[0].pop("_TDMStoreLdsPad")
    (expected[12] if legacy else expected["DefaultSolution"]).pop("TDMStoreLdsPad")
    assert written == expected


def test_reorder_solution_dict_for_dict_merge_keeps_kern_args_version() -> None:
    """``reorderSolutionDictForDictMerge`` only reorders; it keeps ``KernArgsVersion``.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If a key is dropped or the input is mutated.
    """
    state = {"SolutionIndex": 0, "InternalSupportParams": {"KernArgsVersion": 2, "a": 1}}
    before = copy.deepcopy(state)

    out = LibraryIO.reorderSolutionDictForDictMerge(state)

    assert state == before
    assert out == state


@patch.object(LibraryIO, "getCUCount", return_value=304)
def test_create_library_logic_drops_kern_args_version(
    _mock_cu: Any,
    pool_env: types.SimpleNamespace,
) -> None:
    """``createLibraryLogic`` writes no ``InternalSupportParams.KernArgsVersion``.

    Args:
        _mock_cu: ``getCUCount`` patch.
        pool_env: Parsed solution-pool fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a written solution still has ``KernArgsVersion``.
    """
    pdata, solutions = _parse_pool(pool_env)
    logic_tuple = _logic_tuple_from_parsed_pool(pdata, solutions)
    original = Solution.getAttributes

    def with_kern_args_version(self: Solution) -> dict[str, Any]:
        """Return the real attributes with ``KernArgsVersion`` added.

        Args:
            self: Solution being serialized.

        Returns:
            Attribute mapping whose ``InternalSupportParams`` has ``KernArgsVersion``.

        Raises:
            None.
        """
        attrs = original(self)
        isp = attrs.get("InternalSupportParams") or {}
        attrs["InternalSupportParams"] = {**isp, "KernArgsVersion": 99}
        return attrs

    with patch.object(Solution, "getAttributes", with_kern_args_version):
        out = LibraryIO.createLibraryLogic(
            pdata["ScheduleName"], "gfx950", pdata["DeviceNames"], "GridBased", logic_tuple
        )

    assert out["Solutions"]
    assert all("InternalSupportParams" in s for s in out["Solutions"])
    assert all("KernArgsVersion" not in s["InternalSupportParams"] for s in out["Solutions"])


def test_drop_kern_args_version_leaves_other_keys() -> None:
    """``dropKernArgsVersion`` removes only ``InternalSupportParams.KernArgsVersion``.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If another key changes or the input is mutated.
    """
    state = {
        "B": 1,
        "InternalSupportParams": {"b": 2, "KernArgsVersion": 2, "a": 1},
        "A": {"KernArgsVersion": 3},
    }
    before = copy.deepcopy(state)

    out = LibraryIO.dropKernArgsVersion(state)

    assert state == before
    assert out == {"B": 1, "InternalSupportParams": {"a": 1, "b": 2}, "A": {"KernArgsVersion": 3}}
    assert list(out) == ["B", "InternalSupportParams", "A"]


_GEKO_LIBRARY_PY = Path(__file__).resolve().parents[4] / "utilities" / "geko" / "geko" / "library" / "library.py"


def _geko_reorder_dict_solution() -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Compile Geko's ``_reorder_dict_solution`` from its source file.

    Geko's library module imports packages TensileLite does not depend on, so
    only this function is compiled, not the module.

    Args:
        None.

    Returns:
        Geko's solution-ordering function.

    Raises:
        AssertionError: If Geko's ``library.py`` no longer defines the function.
    """
    if not _GEKO_LIBRARY_PY.is_file():
        pytest.skip(f"Geko source not found at {_GEKO_LIBRARY_PY}")
    tree = ast.parse(_GEKO_LIBRARY_PY.read_text(encoding="utf-8"), filename=str(_GEKO_LIBRARY_PY))
    node = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_reorder_dict_solution"),
        None,
    )
    assert node is not None, f"_reorder_dict_solution not found in {_GEKO_LIBRARY_PY}"
    namespace: dict[str, Any] = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(_GEKO_LIBRARY_PY), "exec"), namespace)
    return namespace["_reorder_dict_solution"]


@pytest.mark.parametrize(
    "state",
    [
        {
            "tailLoopOptB": 1,
            "SolutionNameMin": "sol",
            "InternalSupportParams": {"UseUniversalArgs": True, "KernArgsVersion": 2, "A": 0},
            "KernelNameMin": "kern",
            "_private": 3,
            "SolutionUID": "uid",
            "SolutionIndex": 4,
            "MatrixInstruction": [16, 16, 32, 1],
        },
        {
            "SolutionNameMin": "sol",
            "zeta": {"b": 1, "a": 2},
            "KernelNameMin": "kern",
            "SolutionIndex": 0,
            "InternalSupportParams": {"KernArgsVersion": 3},
        },
        {"KernelNameMin": "kern", "Alpha": 1, "InternalSupportParams": None},
    ],
    ids=["uid-and-pinned-version", "no-uid", "no-index"],
)
def test_geko_solution_order_matches_tensilelite(state: dict[str, Any]) -> None:
    """Geko's ``_reorder_dict_solution`` lays out a solution like TensileLite's.

    Args:
        state: One solution with its keys out of order.

    Returns:
        None.

    Raises:
        AssertionError: If the two helpers produce different keys, order or values.
    """
    expected = LibraryIO.reorderSolutionDictForDictMerge(copy.deepcopy(state))
    actual = _geko_reorder_dict_solution()(copy.deepcopy(state))

    assert actual == expected
    assert list(actual) == list(expected)
    for key, value in expected.items():
        if isinstance(value, dict):
            assert list(actual[key]) == list(value), key


def _unordered_logic_dict() -> dict[str, Any]:
    """Return dict-format logic whose root, solution and nested keys are out of order.

    Args:
        None.

    Returns:
        Logic mapping for the layout tests.

    Raises:
        None.
    """
    return {
        "LibraryType": "Equality",
        "UseKdTree": True,
        "Solutions": [
            {
                "StaggerUStride": 256,
                "SolutionNameMin": "sol",
                "StaggerUMapping": 0,
                "InternalSupportParams": {"b": 2, "KernArgsVersion": 2, "a": 1},
                "KernelNameMin": "kern",
                "SolutionUID": "0u5",
                "SolutionIndex": 0,
            }
        ],
        "ProblemType": {"TransposeB": 1, "TransposeA": 0},
        "DefaultSolution": {"b": 1, "a": 0},
        "MinimumRequiredVersion": "5.0.0",
        "ExactLogic": [[[1, 1, 1, 1], [0, 1.0]]],
    }


_LAID_OUT_ROOT_KEYS = [
    "MinimumRequiredVersion",
    "ProblemType",
    "DefaultSolution",
    "Solutions",
    "ExactLogic",
    "LibraryType",
    "UseKdTree",
]
_LAID_OUT_SOLUTION_KEYS = [
    "SolutionIndex",
    "SolutionUID",
    "KernelNameMin",
    "SolutionNameMin",
    "InternalSupportParams",
    "StaggerUMapping",
    "StaggerUStride",
]


def test_layout_logic_dict_orders_root_solutions_and_nested_keys() -> None:
    """``layoutLogicDict`` reorders keys only; it adds and removes nothing.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If any mapping has the wrong order or contents.
    """
    data = _unordered_logic_dict()
    before = copy.deepcopy(data)

    out = layoutLogicDict(data)

    assert data == before and list(data) == list(before)
    assert out == data
    assert list(out) == _LAID_OUT_ROOT_KEYS
    assert list(out["ProblemType"]) == ["TransposeA", "TransposeB"]
    assert list(out["DefaultSolution"]) == ["a", "b"]
    sol = out["Solutions"][0]
    assert list(sol) == _LAID_OUT_SOLUTION_KEYS
    assert list(sol["InternalSupportParams"]) == ["KernArgsVersion", "a", "b"]


def test_write_logic_yaml_writes_dict_in_library_logic_layout(tmp_path: Any) -> None:
    """``writeLogicYAML`` lays out dict logic and writes no document markers.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the file layout or contents differ, or the input changes.
    """
    data = _unordered_logic_dict()
    before = copy.deepcopy(data)
    path = tmp_path / "logic.yaml"

    LibraryIO.writeLogicYAML(str(path), data)

    text = path.read_text()
    assert text.startswith("MinimumRequiredVersion:")
    assert "---" not in text and "..." not in text
    assert data == before and list(data) == list(before)
    written = LibraryIO.readYAML(str(path))
    assert written == data
    assert list(written) == _LAID_OUT_ROOT_KEYS
    assert list(written["Solutions"][0]) == _LAID_OUT_SOLUTION_KEYS
    assert list(written["Solutions"][0]["InternalSupportParams"]) == ["KernArgsVersion", "a", "b"]


def test_write_logic_yaml_writes_list_in_legacy_layout(tmp_path: Any) -> None:
    """``writeLogicYAML`` writes list-format logic with sorted keys and no markers.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the contents, key order, or markers differ, or the input changes.
    """
    data = [{"MinimumRequiredVersion": "5.0.0"}, "aldebaran", [{"b": 1, "a": 0}]]
    before = copy.deepcopy(data)
    path = tmp_path / "logic.yaml"

    LibraryIO.writeLogicYAML(str(path), data)

    text = path.read_text()
    assert text.startswith("- {MinimumRequiredVersion: 5.0.0}")
    assert "---" not in text and "..." not in text
    assert data == before and list(data[2][0]) == ["b", "a"]
    written = LibraryIO.readYAML(str(path))
    assert written == data
    assert list(written[2][0]) == ["a", "b"]


def test_reorder_solutions_params_puts_naming_keys_first() -> None:
    """``reorderSolutionsParams`` moves naming keys to the front of each solution."""
    data = {
        "Solutions": [
            {
                "WorkGroupMapping": 8,
                "SolutionIndex": 3,
                "KernelNameMin": "kern_min",
                "SolutionNameMin": "sol_min",
                "NumThreads": 256,
            }
        ]
    }
    LibraryIO.reorderSolutionsParams(data)
    keys = list(data["Solutions"][0].keys())
    assert keys[:3] == ["SolutionIndex", "KernelNameMin", "SolutionNameMin"]
    assert keys[3:] == ["WorkGroupMapping", "NumThreads"]


def test_reorder_solutions_params_puts_solution_uid_after_index() -> None:
    """Verify that ``SolutionUID`` follows ``SolutionIndex``.

    Returns:
        None.

    Raises:
        AssertionError: If solution fields are not in canonical order.
    """
    data = {
        "Solutions": [
            {
                "WorkGroupMapping": 8,
                "SolutionUID": "0u34Z1KlVFjgl",
                "SolutionIndex": 3,
                "KernelNameMin": "kern_min",
                "SolutionNameMin": "sol_min",
                "NumThreads": 256,
            }
        ]
    }
    LibraryIO.reorderSolutionsParams(data)
    keys = list(data["Solutions"][0].keys())
    assert keys[:4] == [
        "SolutionIndex",
        "SolutionUID",
        "KernelNameMin",
        "SolutionNameMin",
    ]
    assert keys[4:] == ["WorkGroupMapping", "NumThreads"]


def test_reorder_solutions_params_no_solutions_is_noop() -> None:
    """``reorderSolutionsParams`` returns immediately when ``Solutions`` is absent."""
    data: dict[str, Any] = {}
    LibraryIO.reorderSolutionsParams(data)
    assert data == {}


def test_prepare_library_logic_dict_freesize() -> None:
    """``prepareLibraryLogicDict`` builds a FreeSize library table."""
    data: dict[str, Any] = {
        "LibraryType": "FreeSize",
        "Solutions": [{"SolutionIndex": 0}, {"SolutionIndex": 1}],
    }
    LibraryIO.prepareLibraryLogicDict(data)
    assert data["Library"]["indexOrder"] is None
    assert data["Library"]["table"] == [0, 2]
    assert data["Library"]["distance"] is None


@patch.object(LibraryIO, "getCUCount", return_value=128)
def test_create_library_logic_dict_adds_cu_count_for_gfx942(
    _mock_cu: Any,
    pool_env: types.SimpleNamespace,
) -> None:
    """``createLibraryLogic`` records non-default ``CUCount`` for gfx942."""
    pdata, solutions = _parse_pool(pool_env)
    logic_tuple = _logic_tuple_from_parsed_pool(pdata, solutions)
    out = LibraryIO.createLibraryLogic(
        pdata["ScheduleName"],
        "gfx942",
        pdata["DeviceNames"],
        "GridBased",
        logic_tuple,
    )
    assert out["CUCount"] == 128


# Canonical top-level key order for dict-format library logic. Both the
# LibraryLogic write path (``createLibraryLogic``) and the merge/convert path
# (``parseLibraryLogicList``/``convertToDict``) must emit exactly this order.
_CANONICAL_LOGIC_KEYS = [
    "MinimumRequiredVersion", "ScheduleName", "ArchitectureName", "CUCount",
    "DeviceNames", "ProblemType", "DefaultSolution", "Solutions", "IndexOrder",
    "ExactLogic", "RangeLogic", "TileSelectionIndices", "PerfMetric", "LibraryType",
]


@pytest.mark.parametrize("architecture", ["gfx950", "gfx1250"])
@patch.object(LibraryIO, "getCUCount", return_value=304)
def test_create_library_logic_canonical_key_order(
    _mock_cu: Any,
    architecture: str,
    pool_env: types.SimpleNamespace,
) -> None:
    """``createLibraryLogic`` emits keys in the canonical order with ``CUCount`` present."""
    pdata, solutions = _parse_pool(pool_env)
    logic_tuple = _logic_tuple_from_parsed_pool(pdata, solutions)
    out = LibraryIO.createLibraryLogic(
        pdata["ScheduleName"], architecture, pdata["DeviceNames"], "GridBased", logic_tuple
    )
    assert list(out.keys()) == _CANONICAL_LOGIC_KEYS
    # Non-gfx942 architectures still carry a (null) CUCount key.
    assert out["CUCount"] is None
    assert out["TileSelectionIndices"] is None


def test_parse_library_logic_list_has_tile_selection_and_canonical_order() -> None:
    """``parseLibraryLogicList`` adds ``TileSelectionIndices`` (null) in canonical position."""
    raw = LibraryIO.read(POOL_FILE, customizedLoader=True)
    assert isinstance(raw, list)
    parsed = LibraryIO.parseLibraryLogicList(copy.deepcopy(raw), POOL_FILE)
    assert "TileSelectionIndices" in parsed
    # ExactLogic precedes TileSelectionIndices which precedes PerfMetric/LibraryType.
    keys = list(parsed.keys())
    assert keys.index("ExactLogic") < keys.index("TileSelectionIndices")
    assert keys.index("TileSelectionIndices") < keys.index("LibraryType")


def test_prepare_library_logic_dict_gridbased() -> None:
    """``prepareLibraryLogicDict`` promotes GridBased to Matching library metadata."""
    data: dict[str, Any] = {
        "LibraryType": "GridBased",
        "IndexOrder": [2, 3, 0, 1],
        "ExactLogic": [[[128, 128, 1, 128], [0, 0.0]]],
        "Solutions": [{"SolutionIndex": 0}],
    }
    LibraryIO.prepareLibraryLogicDict(data)
    assert data["LibraryType"] == "Matching"
    assert data["Library"]["distance"] == "GridBased"
    assert data["Library"]["indexOrder"] == [2, 3, 0, 1]
    assert data["Library"]["table"] == [[[128, 128, 1, 128], [0, 0.0]]]


def test_prepare_library_logic_dict_meshbased() -> None:
    """``prepareLibraryLogicDict`` promotes MeshBased to Matching library metadata."""
    data: dict[str, Any] = {
        "LibraryType": "MeshBased",
        "IndexOrder": [2, 3, 0, 1],
        "ExactLogic": [[[128, 128, 1, 128], [0, 0.0]]],
        "Solutions": [{"SolutionIndex": 0}],
    }
    LibraryIO.prepareLibraryLogicDict(data)
    assert data["LibraryType"] == "Matching"
    assert data["Library"]["distance"] == "MeshBased"
    assert data["Library"]["indexOrder"] == [2, 3, 0, 1]
    assert data["Library"]["table"] == [[[128, 128, 1, 128], [0, 0.0]]]


def test_load_mesh_table_from_csv_xz_without_speed(tmp_path: Any) -> None:
    """``_loadMeshTableFromCsvXz`` defaults speed to 0.0 when column is absent."""
    import csv as _csv
    import lzma

    csv_path = tmp_path / "test.yaml.csv.xz"
    with lzma.open(csv_path, "wt", newline="") as f:
        writer = _csv.writer(f)
        writer.writerow(["M", "N", "batch", "K", "solutionIdx"])
        writer.writerow([128, 256, 1, 512, 7])
        writer.writerow([64, 64, 2, 1024, 3])

    table = LibraryIO._loadMeshTableFromCsvXz(str(csv_path))
    assert len(table) == 2
    assert table[0] == [[128, 256, 1, 512], [7, 0.0]]
    assert table[1] == [[64, 64, 2, 1024], [3, 0.0]]


def test_load_mesh_table_from_csv_xz_with_speed(tmp_path: Any) -> None:
    """``_loadMeshTableFromCsvXz`` reads the speed column when present."""
    import csv as _csv
    import lzma
    import math

    csv_path = tmp_path / "test.yaml.csv.xz"
    with lzma.open(csv_path, "wt", newline="") as f:
        writer = _csv.writer(f)
        writer.writerow(["M", "N", "batch", "K", "solutionIdx", "speed"])
        writer.writerow([128, 256, 1, 512, 7, "273.64"])
        writer.writerow([64, 64, 2, 1024, 3, "0.0"])
        writer.writerow([32, 32, 1, 256, 5, "6.57484e-05"])
        writer.writerow([16, 16, 1, 128, 9, "inf"])

    table = LibraryIO._loadMeshTableFromCsvXz(str(csv_path))
    assert len(table) == 4
    assert table[0] == [[128, 256, 1, 512], [7, 273.64]]
    assert table[1] == [[64, 64, 2, 1024], [3, 0.0]]
    assert table[2] == [[32, 32, 1, 256], [5, 6.57484e-05]]
    assert table[3][0] == [16, 16, 1, 128]
    assert table[3][1][0] == 9
    assert math.isinf(table[3][1][1])


def test_load_mesh_table_from_csv_xz_invalid_speed(tmp_path: Any) -> None:
    """``_loadMeshTableFromCsvXz`` raises ValueError on non-float speed."""
    import csv as _csv
    import lzma

    csv_path = tmp_path / "test.yaml.csv.xz"
    with lzma.open(csv_path, "wt", newline="") as f:
        writer = _csv.writer(f)
        writer.writerow(["M", "N", "batch", "K", "solutionIdx", "speed"])
        writer.writerow([128, 256, 1, 512, 7, "notanumber"])

    with pytest.raises(ValueError, match="invalid speed value"):
        LibraryIO._loadMeshTableFromCsvXz(str(csv_path))


def test_load_mesh_table_from_csv_xz_bad_header(tmp_path: Any) -> None:
    """``_loadMeshTableFromCsvXz`` rejects unrecognised column headers."""
    import csv as _csv
    import lzma

    csv_path = tmp_path / "test.yaml.csv.xz"
    with lzma.open(csv_path, "wt", newline="") as f:
        writer = _csv.writer(f)
        writer.writerow(["M", "N", "batch", "K", "wrong"])
        writer.writerow([128, 256, 1, 512, 7])

    with pytest.raises(ValueError, match="unexpected 5-column header"):
        LibraryIO._loadMeshTableFromCsvXz(str(csv_path))


def test_load_mesh_table_from_csv_xz_wrong_column_count(tmp_path: Any) -> None:
    """``_loadMeshTableFromCsvXz`` rejects headers with unexpected column count."""
    import csv as _csv
    import lzma

    csv_path = tmp_path / "test.yaml.csv.xz"
    with lzma.open(csv_path, "wt", newline="") as f:
        writer = _csv.writer(f)
        writer.writerow(["M", "N", "batch"])
        writer.writerow([128, 256, 1])

    with pytest.raises(ValueError, match="expected 5 or 6 columns, got 3"):
        LibraryIO._loadMeshTableFromCsvXz(str(csv_path))


def test_load_mesh_table_from_csv_xz_row_column_mismatch(tmp_path: Any) -> None:
    """``_loadMeshTableFromCsvXz`` rejects rows whose column count differs from the header."""
    import csv as _csv
    import lzma

    csv_path = tmp_path / "test.yaml.csv.xz"
    with lzma.open(csv_path, "wt", newline="") as f:
        writer = _csv.writer(f)
        writer.writerow(["M", "N", "batch", "K", "solutionIdx"])
        writer.writerow([128, 256, 1, 512, 7])
        writer.writerow([64, 64, 2, 1024, 3, "extra"])

    with pytest.raises(ValueError, match="expected 5 columns, got 6"):
        LibraryIO._loadMeshTableFromCsvXz(str(csv_path))


def test_validate_table_solution_indices_valid() -> None:
    """``_validateTableSolutionIndices`` passes when all indices are present."""
    table = [[[128, 128, 1, 64], [0, 0.0]], [[64, 64, 1, 32], [2, 0.0]]]
    solutions = [{"SolutionIndex": 0}, {"SolutionIndex": 1}, {"SolutionIndex": 2}]
    LibraryIO._validateTableSolutionIndices(table, solutions, "test.csv.xz")


def test_validate_table_solution_indices_invalid() -> None:
    """``_validateTableSolutionIndices`` raises on missing indices."""
    table = [[[128, 128, 1, 64], [0, 0.0]], [[64, 64, 1, 32], [99, 0.0]]]
    solutions = [{"SolutionIndex": 0}, {"SolutionIndex": 1}]
    with pytest.raises(ValueError, match="references 1 solution index"):
        LibraryIO._validateTableSolutionIndices(table, solutions, "test.csv.xz")


def test_validate_table_solution_indices_empty_solutions() -> None:
    """``_validateTableSolutionIndices`` skips validation when solutions list is empty."""
    table = [[[128, 128, 1, 64], [0, 0.0]]]
    LibraryIO._validateTableSolutionIndices(table, [], "test.csv.xz")


def test_companion_csv_xz_path_found(tmp_path: Any) -> None:
    """``_companionCsvXzPath`` returns the path when the companion file exists."""
    yaml_path = tmp_path / "lib.yaml"
    csv_path = tmp_path / "lib.yaml.csv.xz"
    yaml_path.write_text("")
    csv_path.write_text("")
    assert LibraryIO._companionCsvXzPath(str(yaml_path)) == str(csv_path)


def test_companion_csv_xz_path_not_found(tmp_path: Any) -> None:
    """``_companionCsvXzPath`` returns None when no companion file exists."""
    yaml_path = tmp_path / "lib.yaml"
    yaml_path.write_text("")
    assert LibraryIO._companionCsvXzPath(str(yaml_path)) is None


def _make_meshbased_dict(table: Any = None) -> dict[str, Any]:
    return {
        "MinimumRequiredVersion": "0.0.0",
        "ArchitectureName": "gfx950",
        "LibraryType": "MeshBased",
        "IndexOrder": [2, 3, 0, 1],
        "ExactLogic": table,
        "ProblemType": {"OperationType": "GEMM"},
        "Solutions": [{"SolutionIndex": 0}],
    }


def test_parse_meshbased_loads_companion_csv(tmp_path: Any) -> None:
    """MeshBased with empty table loads ExactLogic from companion .csv.xz."""
    import csv as _csv
    import lzma

    yaml_path = tmp_path / "mesh.yaml"
    yaml_path.write_text("")
    csv_path = tmp_path / "mesh.yaml.csv.xz"
    with lzma.open(csv_path, "wt", newline="") as f:
        writer = _csv.writer(f)
        writer.writerow(["M", "N", "batch", "K", "solutionIdx"])
        writer.writerow([128, 128, 1, 64, 0])

    data = _make_meshbased_dict(table=None)
    LibraryIO.prepareLibraryLogicDict(data)
    assert data["Library"]["distance"] == "MeshBased"
    assert not data["Library"]["table"]

    with patch.object(LibraryIO, "_companionCsvXzPath", return_value=str(csv_path)):
        with pytest.raises(KeyError):
            LibraryIO.parseLibraryLogicData(
                data, str(yaml_path), None, False, False, False, {}, False,
            )
    assert data["Library"]["table"] == [[[128, 128, 1, 64], [0, 0.0]]]
    assert data["ExactLogic"] == data["Library"]["table"]


def test_parse_meshbased_warns_when_table_present(tmp_path: Any) -> None:
    """MeshBased with inline table ignores companion CSV and warns."""
    yaml_path = tmp_path / "mesh.yaml"
    yaml_path.write_text("")

    table = [[[128, 128, 1, 64], [0, 0.0]]]
    data = _make_meshbased_dict(table=table)
    LibraryIO.prepareLibraryLogicDict(data)

    with patch.object(LibraryIO, "_companionCsvXzPath", return_value="/fake.csv.xz"), \
         patch.object(LibraryIO, "printWarning") as mock_warn:
        with pytest.raises(KeyError):
            LibraryIO.parseLibraryLogicData(
                data, str(yaml_path), None, False, False, False, {}, False,
            )
    mock_warn.assert_called_once()
    assert "ignored" in mock_warn.call_args[0][0].lower()


def test_parse_meshbased_exits_when_no_companion(tmp_path: Any) -> None:
    """MeshBased with empty table and no companion CSV exits."""
    yaml_path = tmp_path / "mesh.yaml"
    yaml_path.write_text("")

    data = _make_meshbased_dict(table=None)
    LibraryIO.prepareLibraryLogicDict(data)

    with patch.object(LibraryIO, "_companionCsvXzPath", return_value=None), \
         patch.object(LibraryIO, "printExit") as mock_exit:
        with pytest.raises(KeyError):
            LibraryIO.parseLibraryLogicData(
                data, str(yaml_path), None, False, False, False, {}, False,
            )
    mock_exit.assert_called_once()
    assert "no companion csv" in mock_exit.call_args[0][0].lower()


def test_reorder_solution_dict_for_dict_merge_sorts_internal_support_params() -> None:
    """``reorderSolutionDictForDictMerge`` sorts nested ``InternalSupportParams``."""
    state = {
        "WorkGroup": [16, 16, 1],
        "InternalSupportParams": {"b": 2, "a": 1},
    }
    out = LibraryIO.reorderSolutionDictForDictMerge(state)
    assert list(out["InternalSupportParams"].keys()) == ["a", "b"]


def test_use_kd_tree_round_trips_through_list_format() -> None:
    """``UseKdTree`` is carried from the header onto Library metadata, then re-emitted."""
    header = {"Architecture": "gfx942", "CUCount": 228, "UseKdTree": True}
    parsed = LibraryIO.parseLibraryLogicList(
        [
            {"MinimumRequiredVersion": "5.0.0"},
            "aquavanjaram",
            header,
            ["Device 0049"],
            {"OperationType": "GEMM"},
            [{"SolutionIndex": 0}],
            [2, 3, 0, 1],
            [[[128, 128, 1, 128], [0, 0.0]]],
            None,
            None,
            "DeviceEfficiency",
            "GridBased",
        ]
    )
    assert parsed["UseKdTree"] is True
    assert parsed["Library"]["useKdTree"] is True
    assert LibraryIO.rawLibraryLogic(parsed)[2] == header


def test_prepare_library_logic_dict_use_kd_tree() -> None:
    """``prepareLibraryLogicDict`` promotes ``UseKdTree`` for dict-format logic."""
    data: dict[str, Any] = {
        "LibraryType": "GridBased",
        "IndexOrder": [2, 3, 0, 1],
        "ExactLogic": [[[128, 128, 1, 128], [0, 0.0]]],
        "Solutions": [{"SolutionIndex": 0}],
        "UseKdTree": True,
    }
    LibraryIO.prepareLibraryLogicDict(data)
    assert data["Library"]["useKdTree"] is True
