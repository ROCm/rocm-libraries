# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Matching table wrappers and create-library logic workers."""
import pickle
from copy import deepcopy
from pathlib import Path

import pytest

import tensilelite.create_library.run as Run
from tensilelite import LibraryIO, SolutionIdGen
from tensilelite.KernelHelperNaming import kernelObjectNameCallables
from tensilelite.SolutionLibrary import IndexSolutionLibrary, MasterSolutionLibrary, MatchingLibrary
from tensilelite.SolutionStructs.CompactSolution import CompactSolution, compactLibrarySolutions
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_TINY_LOGIC = (
    Path(__file__).parent
    / "characterization"
    / "TensileCreateLibraryRun"
    / "data"
    / "logic_gfx942_HSS_BH_tiny.yaml"
)


class _Sol:
    def __init__(self, index):
        self.index = index


def _matching(table):
    return {"indexOrder": [0, 1], "distance": "Equality", "table": table}


def test_rows_for_one_solution_share_its_wrapper():
    sols = [_Sol(0), _Sol(1)]
    lib = MatchingLibrary.FromOriginalState(
        _matching([[[1, 64], [0, 0.9]], [[1, 128], [1, 0.8]], [[1, 256], [0, 0.7]]]), sols
    )
    wrappers = [row["index"] for row in lib.table]
    assert all(isinstance(w, IndexSolutionLibrary) for w in wrappers)
    assert wrappers[0] is wrappers[2]
    assert wrappers[0] is not wrappers[1]
    assert [w.state() for w in wrappers] == [0, 1, 0]


def test_shared_wrapper_follows_solution_reindexing_after_pickle():
    sols = [_Sol(0)]
    lib = MatchingLibrary.FromOriginalState(
        _matching([[[1, 64], [0, 0.9]], [[1, 256], [0, 0.7]]]), sols
    )
    master = MasterSolutionLibrary({0: sols[0]}, lib)
    restored = pickle.loads(pickle.dumps(master))
    restored.remapSolutionIndicesStartingFrom(5)

    wrappers = [row["index"] for row in restored.library.table]
    assert wrappers[0] is wrappers[1]
    assert wrappers[0].solution is restored.solutions[5]
    assert [wrapper.state() for wrapper in wrappers] == [5, 5]


def test_rows_without_a_solution_are_still_skipped():
    lib = MatchingLibrary.FromOriginalState(_matching([[[1, 64], [3, 0.9]]]), {0: _Sol(0)})
    assert lib.table == []


def _run_worker(args, validate):
    if validate:
        return Run._parseAndValidateLogicFileForLibrary(
            *args, Path(args[0]).parent, frozenset(), None
        )
    return Run._parseLogicFileForLibrary(*args), None


@pytest.mark.parametrize("validate", [False, True], ids=["ordinary", "validated"])
def test_workers_read_once_and_parse_without_retaining_solutions(monkeypatch, tmp_path, validate):
    logic_file = tmp_path / "sample.yaml"
    worker_args = (str(logic_file), "asm", False, True, False, {}, True)
    raw_data = {"Solutions": [{"SolutionIndex": 0}]}
    parsed = LibraryIO.LibraryLogic(
        "schedule", "gfx942", "problemType", None, None, MasterSolutionLibrary({}, None), {"k": 1}
    )
    calls = []

    def fake_read(filename, customizedLoader=False):
        assert (filename, customizedLoader) == (str(logic_file), True)
        calls.append("read")
        return raw_data

    def fake_validate(file, logicPath, data, isaInfoMap, known_bugs, *, rocIsaData=None):
        assert (file, logicPath) == (logic_file, tmp_path)
        assert data is raw_data
        calls.append("validate")
        return (1, 1, 0, 0, 0)

    def fake_parse_data(data, *args, compactWith):
        assert data is raw_data
        assert args == worker_args
        assert compactWith == kernelObjectNameCallables()
        calls.append("parse")
        return parsed

    monkeypatch.setattr(LibraryIO, "read", fake_read)
    monkeypatch.setattr(Run, "validateLogicFileData", fake_validate)
    monkeypatch.setattr(LibraryIO, "parseLibraryLogicData", fake_parse_data)

    logic, counts = _run_worker(worker_args, validate)
    assert calls == (["read", "validate", "parse"] if validate else ["read", "parse"])
    assert counts == ((1, 1, 0, 0, 0) if validate else None)
    assert logic == parsed


def test_parse_and_validate_skips_library_parse_on_rejection(monkeypatch, tmp_path):
    logic_file = tmp_path / "bad.yaml"
    monkeypatch.setattr(
        LibraryIO, "read", lambda filename, customizedLoader=False: {"Solutions": []}
    )
    monkeypatch.setattr(Run, "validateLogicFileData", lambda *a, **kw: (0, 1, 0, 0, 0))

    def fail_if_called(*a, **kw):
        pytest.fail("validation rejected the file before library parsing")

    monkeypatch.setattr(LibraryIO, "parseLibraryLogicData", fail_if_called)

    logic, counts = Run._parseAndValidateLogicFileForLibrary(
        str(logic_file), "asm", False, True, False, {}, True, tmp_path, frozenset(), None
    )
    assert logic is None
    assert counts == (0, 1, 0, 0, 0)


def _solution_library(library, lazy):
    if lazy:
        assert not library.solutions
        [library] = library.lazyLibraries.values()
    else:
        assert not library.lazyLibraries
    return library


@pytest.mark.parametrize(
    "validate,lazy,case,worker_constructions",
    [
        pytest.param(False, False, None, 3, id="ordinary-eager"),
        pytest.param(False, True, None, 3, id="ordinary-lazy"),
        pytest.param(True, False, None, 3, id="validated-eager"),
        pytest.param(True, True, None, 3, id="validated-lazy"),
        pytest.param(True, True, "type-mismatch", 6, id="type-mismatch"),
        pytest.param(False, False, "late-rejection", 4, id="late-rejection"),
        pytest.param(False, False, "gradient-warning", 6, id="gradient-warning"),
    ],
)
def test_worker_matches_general_parse_and_compaction(
    tmp_path, monkeypatch, capsys, assembler, gfx942_iim, validate, lazy, case, worker_constructions
):
    logic_file = tmp_path / "logic.yaml"
    data = LibraryIO.read(_TINY_LOGIC, True)
    problem, solutions, _, exact_logic = data[4:8]
    solutions.extend(deepcopy(solutions[0]) for _ in range(2))
    for index, solution in enumerate(solutions):
        solution["SolutionIndex"] = index
        if index:
            exact_logic.append([[index + 1, 1, 1, 1], [index, 0]])
    solutions[1]["SolutionUID"] = SolutionIdGen.encode_solution_uid(77)
    if case == "type-mismatch":
        problem["TransposeA"] = 1
    elif case == "gradient-warning":
        problem.update(Gradient=True, UseBias=0, UseScaleAlphaVec=0, Activation=False, ActivationType="none")
    elif case == "late-rejection":
        problem["UseE"] = True
        # The sentinel index lets the first constructor report rejection and continue.
        solutions[0].update(GroupLoadStore=True, SolutionIndex=-1)
        exact_logic[0][1][0] = -1
    if lazy:
        data = LibraryIO.parseLibraryLogicList(data, str(logic_file))
        data["LibraryType"] = data.pop("Library")["distance"]
        data.pop("DefaultSolution")
    LibraryIO.writeYAML(logic_file, data, sort_keys=False, explicit_start=False)

    draws = []
    constructions = 0
    original_init = Solution.__init__

    def draw_uid():
        draws.append(101 + len(draws))
        return draws[-1]

    def count_construction(self, *args, **kwargs):
        nonlocal constructions
        constructions += 1
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(SolutionIdGen, "generate_solution_id", draw_uid)
    monkeypatch.setattr(Solution, "__init__", count_construction)

    split_gsu = lazy
    args = (str(logic_file), assembler, split_gsu, True, False, gfx942_iim, lazy)
    capsys.readouterr()
    reference = LibraryIO.parseLibraryLogicFile(*args)
    assert constructions == 6
    assert draws == [101, 102]
    assert len(reference.solutions) == len(reference.exactLogic) == 3
    reference_lib = _solution_library(reference.library, lazy)
    for retained, record in zip(reference.solutions, reference_lib.solutions.values(), strict=True):
        assert retained is not record.originalSolution
        assert retained["ThreadTile"] is not record.originalSolution["ThreadTile"]
    assert reference.solutions[0]["Valid"] is (case != "late-rejection")
    compactLibrarySolutions(reference.library, split_gsu, kernelObjectNameCallables())
    reference_output = capsys.readouterr()

    draws.clear()
    constructions = 0
    actual, counts = _run_worker(args, validate)
    assert counts == ((3, 3, 0, 0, 0) if validate else None)
    assert capsys.readouterr() == reference_output
    if case == "late-rejection":
        assert "Use E does not support GroupLoadStore." in reference_output.out
    if case == "gradient-warning":
        assert "Gradient is disabled" in reference_output.out
    if case == "type-mismatch":
        assert actual.typeMismatches == {
            ("TransposeA", "int", "bool"): {
                "count": 3, "values": {"1"}, "files": {str(logic_file)}
            }
        }
    assert actual.typeMismatches == reference.typeMismatches
    assert actual[:3] == reference[:3]
    assert actual.solutions is actual.exactLogic is None
    assert list(actual.library.lazyLibraries) == list(reference.library.lazyLibraries)
    actual_lib = _solution_library(actual.library, lazy)
    # This fixture omits KernelNameMin. Serialization follows naming.
    actual_lib.applyNaming(split_gsu)
    reference_lib.applyNaming(split_gsu)
    if lazy:
        assert actual.library.state() == reference.library.state()
    assert actual_lib.state() == reference_lib.state()
    assert list(actual_lib.solutions) == list(reference_lib.solutions)

    assert [(s.solutionUid, s.solutionUidStored) for s in actual_lib.solutions.values()] == [
        (101, False), (77, True), (102, False)
    ]
    for index, record in actual_lib.solutions.items():
        expected = reference_lib.solutions[index]
        assert record.srcName == expected.srcName == str(logic_file)
        compact = record.originalSolution
        assert isinstance(compact, CompactSolution)
        expected_compact = expected.originalSolution
        assert str(compact) == str(expected_compact)
        assert compact.baseName == expected_compact.baseName
        assert compact.kernelNameMin == expected_compact.kernelNameMin
        assert compact.helperNames == expected_compact.helperNames
        assert compact.dedupeKey() == expected_compact.dedupeKey()
        hydrated = compact.hydrate()
        assert hydrated["Valid"] is True
        assert hydrated["AssignedDerivedParameters"] is True
        assert hydrated["AssignedProblemIndependentDerivedParameters"] is True
        # Compare exact types and key order as well as the values.
        assert pickle.dumps(hydrated.getAttributes()) == pickle.dumps(
            expected_compact.hydrate().getAttributes()
        )
        hydrated["ThreadTile"][0] += 1
        assert record.sizeMapping.threadTile == expected.sizeMapping.threadTile
        assert compact.hydrate()["ThreadTile"] == expected.sizeMapping.threadTile

    assert draws == [101, 102]
    assert constructions == worker_constructions


@pytest.mark.parametrize("validate", [False, True], ids=["ordinary", "validated"])
def test_worker_preserves_malformed_uid_error(tmp_path, assembler, gfx942_iim, validate):
    logic_file = tmp_path / "logic.yaml"
    data = LibraryIO.read(_TINY_LOGIC, True)
    data[5][0]["SolutionUID"] = "malformed"
    LibraryIO.writeYAML(logic_file, data, sort_keys=False, explicit_start=False)

    args = (str(logic_file), assembler, False, True, False, gfx942_iim, False)
    with pytest.raises(ValueError, match="bad SolutionUID") as reference:
        LibraryIO.parseLibraryLogicFile(*args)
    with pytest.raises(ValueError) as actual:
        _run_worker(args, validate)
    assert str(actual.value) == str(reference.value)
    assert str(actual.value).startswith(f"{logic_file}: bad SolutionUID:")


def test_validate_logic_file_data_does_not_mutate_solutions(tmp_path):
    from tensilelite.logic.run import validateLogicFileData

    logic_file = tmp_path / "gfx942_38cu" / "bad_xcc.yaml"
    logic_file.parent.mkdir(parents=True)
    logic_file.write_text(
        "ScheduleName: aquavanjaram\n"
        "ArchitectureName: gfx942\n"
        "DeviceNames: [Device 0049]\n"
    )
    raw_sol = {
        "SolutionIndex": 0,
        "SolutionNameMin": "bad_sol",
        "ISA": [9, 4, 2],
        "MatrixInstruction": [],
        "WorkGroup": [16, 16, 1],
        "WorkGroupMappingXCC": 4,
        "Valid": True,
    }
    raw_sol_before = dict(raw_sol)
    raw_data = {
        "ProblemType": {"OperationType": "GEMM"},
        "DefaultSolution": {"CustomKernelName": ""},
        "Solutions": [raw_sol],
    }
    keep, total, kb_skips, cid_fails, stale_kb = validateLogicFileData(
        logic_file, tmp_path, raw_data, {}, frozenset()
    )
    assert (keep, total, kb_skips, cid_fails, stale_kb) == (0, 1, 0, 0, 0)
    assert raw_sol == raw_sol_before
