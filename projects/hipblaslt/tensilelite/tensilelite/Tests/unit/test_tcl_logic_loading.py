# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the lighter logic loading in TensileCreateLibrary: shared
solution wrappers in matching tables, and the parse wrapper the loading
workers run."""
import pickle

import pytest

import tensilelite.create_library.run as Run
from tensilelite import LibraryIO
from tensilelite.SolutionLibrary import IndexSolutionLibrary, MasterSolutionLibrary, MatchingLibrary

pytestmark = pytest.mark.unit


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


def test_parse_wrapper_drops_only_what_tcl_discards(monkeypatch):
    calls = []

    def fakeParse(*args):
        calls.append(args)
        return ("schedule", "gfx942", "problemType", ["solution"], ["exactLogic"], "library", {"k": 1})

    monkeypatch.setattr(LibraryIO, "parseLibraryLogicFile", fakeParse)
    logic = Run._parseLogicFileForLibrary("logic.yaml", "assembler", False)
    assert calls == [("logic.yaml", "assembler", False)]
    assert logic == LibraryIO.LibraryLogic(
        "schedule", "gfx942", "problemType", None, None, "library", {"k": 1}
    )


def test_parse_and_validate_reads_yaml_once_and_validates_in_flight(monkeypatch, tmp_path):
    logic_file = tmp_path / "sample.yaml"
    logic_file.write_text("ScheduleName: aquavanjaram\n")
    raw_data = {"ProblemType": {"OperationType": "GEMM"}, "Solutions": [{"SolutionIndex": 0}]}
    read_calls = []
    parse_data_calls = []
    validate_calls = []

    def fake_read(filename, customizedLoader=False):
        read_calls.append((filename, customizedLoader))
        return raw_data

    def fake_validate(file, logicPath, data, isaInfoMap, known_bugs, *, rocIsaData=None):
        validate_calls.append((file, logicPath, data is raw_data))
        return (1, 1, 0, 0, 0)

    def fake_parse_data(data, filename, *rest):
        parse_data_calls.append((data is raw_data, filename))
        return ("schedule", "gfx942", "problemType", ["solution"], ["exactLogic"], "library", {})

    monkeypatch.setattr(LibraryIO, "read", fake_read)
    monkeypatch.setattr(Run, "validateLogicFileData", fake_validate)
    monkeypatch.setattr(LibraryIO, "parseLibraryLogicData", fake_parse_data)

    logic, counts = Run._parseAndValidateLogicFileForLibrary(
        str(logic_file), "asm", False, True, False, {}, True, tmp_path, frozenset(), None
    )
    assert read_calls == [(str(logic_file), True)]
    assert validate_calls == [(logic_file, tmp_path, True)]
    assert parse_data_calls == [(True, str(logic_file))]
    assert counts == (1, 1, 0, 0, 0)
    assert logic == LibraryIO.LibraryLogic(
        "schedule", "gfx942", "problemType", None, None, "library", {}
    )


def test_parse_and_validate_skips_library_parse_on_rejection(monkeypatch, tmp_path):
    logic_file = tmp_path / "bad.yaml"
    logic_file.write_text("ScheduleName: aquavanjaram\n")
    monkeypatch.setattr(LibraryIO, "read", lambda filename, customizedLoader=False: {"Solutions": []})
    monkeypatch.setattr(
        Run, "validateLogicFileData", lambda *a, **kw: (0, 1, 0, 0, 0)
    )
    parse_called = False

    def fail_if_called(*a, **kw):
        nonlocal parse_called
        parse_called = True

    monkeypatch.setattr(LibraryIO, "parseLibraryLogicData", fail_if_called)

    logic, counts = Run._parseAndValidateLogicFileForLibrary(
        str(logic_file), "asm", False, True, False, {}, True, tmp_path, frozenset(), None
    )
    assert logic is None
    assert counts == (0, 1, 0, 0, 0)
    assert not parse_called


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
