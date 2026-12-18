# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Matching table wrappers and create-library logic workers."""
import lzma
import pickle
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path

import pytest
import rocisa
from joblib.externals.loky import reusable_executor

import tensilelite.create_library.run as Run
import tensilelite.MatchingTable as Table
from tensilelite import LibraryIO, SolutionIdGen
from tensilelite.Common import state
from tensilelite.Common.TypeValidationErrors import ConfigTypeError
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


def test_empty_matching_table_stays_empty_after_packing():
    original = _matching([])
    columns = MatchingLibrary.PackOriginalState(original, None)
    assert MatchingLibrary.FromOriginalState(columns, {0: _Sol(0)}).table == []


def test_packed_table_keeps_equal_keys_in_input_order():
    rows = [
        [[1, 64], [2, 2.0]],
        [[1, 32], [1, 1.0]],
        [[1, 64], [99, 0]],
        [[1, 64], [0, 0.0]],
        [[1, 64], [1, 1.0]],
    ]
    original = _matching(rows)
    original["useKdTree"] = True
    columns = MatchingLibrary.PackOriginalState(original, None)
    assert columns.keys.dtype.itemsize == columns.solutionIndices.dtype.itemsize == 4
    assert columns.speedIsInt.tolist() == [False, False, True, False, False]
    solutions = {i: _Sol(i) for i in range(3)}
    expected = MatchingLibrary.FromOriginalState(original, solutions)
    actual = MatchingLibrary.FromOriginalState(columns, solutions)
    assert state(actual) == state(expected)
    assert actual.table.keys.dtype == expected.table.keys.dtype == "int64"
    assert actual.table.keys.flags.c_contiguous
    assert actual.table.keys.shape == (4, 2)
    assert actual.table.speeds.dtype == expected.table.speeds.dtype == "float64"
    assert actual.table.speeds.shape == (4,)
    assert actual.useKdTree is True
    assert [row["index"].state() for row in actual.table] == [1, 2, 0, 1]
    assert actual.table.speedIsInt is None
    assert MatchingLibrary.FromOriginalState(columns, {}).table == []


def test_packed_table_preserves_wide_integer_values():
    key = [1 << 33, -(1 << 32)]
    index = 1 << 35
    original = _matching([[key, [index, 1.0]]])
    columns = MatchingLibrary.PackOriginalState(original, None)
    assert columns.keys.tolist() == [key]
    assert columns.solutionIndices.tolist() == [index]
    solutions = {index: _Sol(index)}
    assert state(MatchingLibrary.FromOriginalState(columns, solutions)) == state(
        MatchingLibrary.FromOriginalState(original, solutions)
    )


def test_packed_fused_a2a_table_matches_serial_row_validation():
    problem = {"FusedA2A": "GemmA2A", "TotalIndices": 4, "NumIndicesLD": 4}
    original = _matching([
        [[1, 64, 1, 1, 4, 128], [0, 1.0]],
        [[1, 64, 1, 1, 1, 1, 1, 1, 2, 256], [1, 0]],
    ])
    solutions = {i: _Sol(i) for i in range(2)}
    expected = MatchingLibrary.FromOriginalState(original, solutions, problem)
    columns = MatchingLibrary.PackOriginalState(original, problem)
    assert columns.keys.tolist() == [[1, 64, 2, 256], [1, 64, 4, 128]]
    actual = MatchingLibrary.FromOriginalState(columns, solutions, problem)
    assert state(actual) == state(expected)
    assert actual.table.keys.dtype == "int64"
    assert actual.table.keys.flags.c_contiguous
    assert actual.table.keys.shape == (2, 4)
    assert actual.table.speedIsInt.dtype == expected.table.speedIsInt.dtype == "bool"
    assert actual.table.speedIsInt.tolist() == [True, False]

    original["table"].append([[1, 64], [99, 0]])
    fallback = MatchingLibrary.PackOriginalState(original, problem)
    assert fallback is original
    assert state(MatchingLibrary.FromOriginalState(fallback, solutions, problem)) == state(expected)
    with pytest.raises(RuntimeError, match="fused GEMM\\+A2A logic row"):
        MatchingLibrary.FromOriginalState(fallback, {**solutions, 99: _Sol(99)}, problem)

    original["distance"] = "GridBased"
    with pytest.raises(RuntimeError, match="supports only the Equality distance"):
        MatchingLibrary.FromOriginalState(MatchingLibrary.PackOriginalState(original, problem), solutions, problem)


def _run_worker(args, validate):
    if validate:
        return Run._parseAndValidateLogicFileForLibrary(
            *args, Path(args[0]).parent, frozenset(), None
        )
    return Run._parseLogicFileForLibrary(*args), None


@pytest.mark.parametrize("validate", [False, True], ids=["ordinary", "validated"])
@pytest.mark.parametrize("batched_loader", [False, True])
def test_workers_read_once_and_parse_without_retaining_solutions(monkeypatch, tmp_path, validate, batched_loader):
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

    def fake_parse_data(data, *args, compactWith, **batch_options):
        assert data is raw_data
        assert args == worker_args
        assert compactWith == kernelObjectNameCallables()
        expected_options = {"shardThreshold": 2, "shardSize": 2} if batched_loader else {}
        assert batch_options == expected_options
        calls.append("parse")
        return parsed

    monkeypatch.setattr(LibraryIO, "read", fake_read)
    monkeypatch.setattr(Run, "validateLogicFileData", fake_validate)
    monkeypatch.setattr(LibraryIO, "parseLibraryLogicData", fake_parse_data)

    if batched_loader:
        args = (*worker_args, tmp_path, frozenset(), None) if validate else worker_args
        logic, counts = Run._prepareLogicFileForLibrary(args, shardThreshold=2, shardSize=2)
    else:
        logic, counts = _run_worker(worker_args, validate)
    assert calls == (["read", "validate", "parse"] if validate else ["read", "parse"])
    assert counts == ((1, 1, 0, 0, 0) if validate else None)
    assert logic == parsed


@pytest.mark.parametrize("batched_loader", [False, True])
@pytest.mark.parametrize("validation", [(0, 1, 0, 0, 0), (1, 1, 0, 1, 0)])
def test_parse_and_validate_skips_library_parse_on_rejection(monkeypatch, tmp_path, batched_loader, validation):
    logic_file = tmp_path / "bad.yaml"
    monkeypatch.setattr(
        LibraryIO, "read", lambda filename, customizedLoader=False: {"Solutions": []}
    )
    monkeypatch.setattr(Run, "validateLogicFileData", lambda *a, **kw: validation)

    def fail_if_called(*a, **kw):
        pytest.fail("validation rejected the file before library parsing")

    monkeypatch.setattr(LibraryIO, "parseLibraryLogicData", fail_if_called)

    args = str(logic_file), "asm", False, True, False, {}, True, tmp_path, frozenset(), None
    if batched_loader:
        logic, counts = Run._prepareLogicFileForLibrary(args, shardThreshold=2, shardSize=2)
    else:
        logic, counts = Run._parseAndValidateLogicFileForLibrary(*args)
    assert logic is None
    assert counts == validation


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
        pytest.param(False, False, "solution-type-mismatch", 6, id="solution-type-mismatch"),
        pytest.param(False, False, "late-rejection", 4, id="late-rejection"),
        pytest.param(False, False, "gradient-warning", 6, id="gradient-warning"),
    ],
)
@pytest.mark.parametrize("batched", [False, True], ids=["unsharded", "sharded"])
def test_worker_matches_general_parse_and_compaction(
    tmp_path, monkeypatch, capsys, assembler, gfx942_iim, validate, lazy, case, worker_constructions, batched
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
    elif case == "solution-type-mismatch":
        solutions[2]["SourceSwap"] = int(solutions[2]["SourceSwap"])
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
    if batched:
        actual, counts, shards, shard_output = _run_batched_worker(args, validate, capsys)
        assert all(shard[2] == 0 for shard in shards.values())
        assert shard_output.out + capsys.readouterr().out == reference_output.out
    else:
        actual, counts = _run_worker(args, validate)
        assert capsys.readouterr() == reference_output
    assert counts == ((3, 3, 0, 0, 0) if validate else None)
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
    if case == "solution-type-mismatch":
        [(key, entry)] = actual.typeMismatches.items()
        assert key == ("SourceSwap", "int", "bool")
        assert entry["count"] == 1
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
        assert compact.__getstate__()[:-2] == expected_compact.__getstate__()[:-2]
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
    assert constructions == (4 if batched and case == "solution-type-mismatch" else worker_constructions)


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


def _run_batched_worker(args, validate, capsys):
    if validate:
        args = (*args, Path(args[0]).parent, frozenset(), None)
    batches, counts = Run._prepareLogicFileForLibrary(args, shardThreshold=2, shardSize=2)
    assert isinstance(batches, LibraryIO.LogicSolutionBatches)
    shards = {
        index: LibraryIO.parseLogicSolutionShard(index, raw, batches.header.context)
        for index, raw in enumerate(batches.slices)
    }
    output = capsys.readouterr()
    logic = LibraryIO.assembleLogicSolutionShards(batches.header, dict(reversed(shards.items())))
    return logic, counts, shards, output


def _logic_data(count, *, distance="Equality", uid_start=None):
    data = LibraryIO.read(_TINY_LOGIC, True)
    solutions, exact = data[5], data[7]
    solutions.extend(deepcopy(solutions[0]) for _ in range(count - 1))
    exact.clear()
    for index, solution in enumerate(solutions):
        solution["SolutionIndex"] = index
        if uid_start is not None:
            solution["SolutionUID"] = SolutionIdGen.encode_solution_uid(uid_start + index)
        key = [count - index, 1, 1, 1]
        if distance == "Range":
            key = [1, count - index, 1, 1, 1, 1, 1, 1]
        exact.append([key, [index, 0 if index % 2 else 0.5]])
    data[6] = list(range(8 if distance == "Range" else 4))
    data[11] = distance
    return data


@pytest.mark.parametrize(
    "distance,lazy,fallback",
    [
        ("Equality", False, None),
        ("GridBased", True, None),
        ("Range", True, None),
        ("FreeSize", False, None),
        ("Equality", True, "nonrepresentable"),
        ("Equality", False, "no-numpy"),
    ],
)
def test_batched_matching_and_skipped_custom_kernels(
    tmp_path, monkeypatch, capsys, assembler, gfx942_iim, distance, lazy, fallback,
):
    filename = str(tmp_path / "logic.yaml")
    data = _logic_data(5, distance=distance, uid_start=1)
    data[2] = {"Architecture": "gfx942", "UseKdTree": True}
    skipped = distance != "FreeSize"
    if skipped:
        for index in (1, 3):
            data[5][index]["CustomKernelName"] = "missing_config_for_logic_shard_test"
    # An explicit missing row, plus rows referencing the two skipped kernels.
    data[7].append([[9] * len(data[6]), [99, 0]])
    if fallback == "nonrepresentable":
        data[7][0][1][1] = (1 << 54) + 1
    if fallback == "no-numpy":
        monkeypatch.setattr(Table, "_numpyModule", False)
    LibraryIO.writeYAML(filename, data, sort_keys=False)

    args = (filename, assembler, lazy, True, False, gfx942_iim, lazy)
    reference = LibraryIO.parseLibraryLogicFile(*args)
    compactLibrarySolutions(reference.library, lazy, kernelObjectNameCallables())
    expected_output = capsys.readouterr().out

    actual, counts, shards, shard_output = _run_batched_worker(args, False, capsys)
    assemble_output = capsys.readouterr().out
    assert counts is None
    assert [shards[i][2] for i in range(len(shards))] == [int(skipped), int(skipped), 0]
    warning = "Skipped 2 solution(s) due to missing or invalid custom.config"
    assert warning not in shard_output.out
    assert assemble_output.count(warning) == int(skipped)
    assert sorted((shard_output.out + assemble_output).splitlines()) == sorted(expected_output.splitlines())
    if fallback == "nonrepresentable":
        assert (
            f"Equality matching table from {filename} kept as row dicts: "
            f"int speed {(1 << 54) + 1} is not exact in float64"
        ) in assemble_output

    ref_leaf = _solution_library(reference.library, lazy)
    actual_leaf = _solution_library(actual.library, lazy)
    for library in (ref_leaf, actual_leaf):
        library.applyNaming(lazy)
    assert list(actual_leaf.solutions) == ([0, 2, 4] if skipped else list(range(5)))
    assert actual_leaf.state() == ref_leaf.state()
    assert actual.library.state() == reference.library.state()
    if distance != "FreeSize":
        if lazy:
            matching = actual_leaf.library.rows[0]["library"]
        else:
            [operation] = actual.library.library.rows
            [metric] = operation["library"].mapping.values()
            [predicate] = metric.rows
            [selection] = predicate["library"].rows
            matching = selection["library"].rows[0]["library"]
        assert matching.useKdTree is True
        assert [row["index"].state() for row in matching.table] == [4, 2, 0]
        assert isinstance(matching.table, Table.MatchingTable) == (fallback is None)

    state = LibraryIO.read(filename, True)
    batches = LibraryIO.parseLibraryLogicData(
        state, *args, compactWith=kernelObjectNameCallables(), shardThreshold=2, shardSize=2,
    )
    assert "ExactLogic" not in batches.header.data
    if fallback is None and distance != "FreeSize":
        columns = batches.header.data["Library"]
        assert columns.keys.dtype.kind == columns.solutionIndices.dtype.kind == "i"
        assert columns.keys.tolist() == sorted(columns.keys.tolist())
        assert not isinstance(columns, dict)


def test_batched_index_repair_spans_shard_boundaries(tmp_path, capsys, assembler, gfx942_iim):
    filename = str(tmp_path / "logic.yaml")
    data = _logic_data(4, uid_start=1)
    for solution, index in zip(data[5], (5, 5, 0, 5), strict=True):
        solution["SolutionIndex"] = index
    for row, index in zip(data[7], (5, 6, 0, 7), strict=True):
        row[1][0] = index
    LibraryIO.writeYAML(filename, data, sort_keys=False, explicit_start=False)

    args = (filename, assembler, False, True, False, gfx942_iim, True)
    reference = LibraryIO.parseLibraryLogicFile(*args)
    actual, _, _, _ = _run_batched_worker(args, False, capsys)
    expected = _solution_library(reference.library, True)
    leaf = _solution_library(actual.library, True)
    assert list(leaf.solutions) == [5, 6, 0, 7]
    for library in (expected, leaf):
        library.applyNaming(False)
    assert leaf.state() == expected.state()
    table = leaf.library.rows[0]["library"].table
    assert [row["index"].state() for row in table] == [7, 0, 6, 5]


def test_skipped_shards_do_not_report_header_as_a_solution_mismatch(
    tmp_path, capsys, assembler, gfx942_iim,
):
    filename = str(tmp_path / "logic.yaml")
    data = _logic_data(3)
    data[4]["TransposeA"] = 1
    for solution in data[5]:
        solution["CustomKernelName"] = "missing_config_for_logic_shard_test"
    LibraryIO.writeYAML(filename, data, sort_keys=False)

    args = (filename, assembler, False, True, False, gfx942_iim, False)
    reference, _ = _run_worker(args, False)
    reference_output = capsys.readouterr().out
    actual, _, shards, shard_output = _run_batched_worker(args, False, capsys)
    assert actual.typeMismatches == reference.typeMismatches == {}
    assert actual.library.solutions == reference.library.solutions == {}
    assert sum(shard[2] for shard in shards.values()) == 3
    assert shard_output.out + capsys.readouterr().out == reference_output


def test_batched_mesh_table_from_companion(tmp_path, capsys, assembler, gfx942_iim):
    path = tmp_path / "mesh.yaml"
    data = LibraryIO.parseLibraryLogicList(_logic_data(3, uid_start=1), str(path))
    data.pop("Library")
    data.update(LibraryType="MeshBased", ExactLogic=None)
    LibraryIO.writeYAML(path, data, sort_keys=False)
    companion = path.with_suffix(".yaml.csv.xz")
    with lzma.open(companion, "wt") as stream:
        stream.write("M,N,batch,K,solutionIdx\n32,64,1,16,0\n64,64,1,16,2\n")

    args = (str(path), assembler, False, True, False, gfx942_iim, True)
    expected = LibraryIO.parseLibraryLogicFile(*args)
    actual, _, _, _ = _run_batched_worker(args, False, capsys)
    for parsed in (expected, actual):
        _solution_library(parsed.library, True).applyNaming(False)
    assert actual.library.state() == expected.library.state()

    with lzma.open(companion, "at") as stream:
        stream.write("96,64,1,16,99\n")
    with pytest.raises(ValueError, match=r"mesh.yaml.csv.xz: references 1 solution index"):
        Run._prepareLogicFileForLibrary(args, shardThreshold=2, shardSize=2)


def test_shard_only_worker_uses_passed_isa_info_and_global_parameters(
    tmp_path, monkeypatch, capfd, assembler, gfx942_iim,
):
    filename = str(tmp_path / "logic.yaml")
    LibraryIO.writeYAML(filename, _logic_data(3, uid_start=1), sort_keys=False)
    args = (filename, assembler, False, True, False, gfx942_iim, False)
    monkeypatch.setitem(Run.globalParameters, "PrintLDSLayout", True)
    reference, _ = _run_worker(args, False)
    reference_output = capfd.readouterr().out
    assert reference_output
    batches, _ = Run._prepareLogicFileForLibrary(args, shardThreshold=2, shardSize=2)

    def build_shard(*shard_args):
        worker_isa = rocisa.rocIsa.getInstance()
        assert all(not info.asmCaps for info in worker_isa.getData().values())
        worker_isa.setData({})
        assert Run.globalParameters["PrintLDSLayout"] is True
        result = LibraryIO.parseLogicSolutionShard(*shard_args)
        assert worker_isa.getData() == {}
        return result

    executor = Run.get_reusable_executor(max_workers=2, reuse=False)
    try:
        futures = {
            idx: executor.submit(
                Run.pcallWithGlobalParamsMultiArg, build_shard,
                (idx, raw, batches.header.context), Run.globalParameters,
            )
            for idx, raw in enumerate(batches.slices)
        }
        shards = {idx: future.result(timeout=30) for idx, future in futures.items()}
    finally:
        executor.shutdown(kill_workers=True)
    actual = LibraryIO.assembleLogicSolutionShards(batches.header, shards)
    assert sorted(capfd.readouterr().out.splitlines()) == sorted(reference_output.splitlines())
    for idx, record in actual.library.solutions.items():
        expected = reference.library.solutions[idx].originalSolution
        assert record.originalSolution.__getstate__()[:-2] == expected.__getstate__()[:-2]


@pytest.mark.parametrize("validate", [False, True], ids=["type-mismatch", "validation"])
def test_real_pool_closes_after_aggregate_rejection(
    tmp_path, monkeypatch, capfd, assembler, gfx942_iim, validate,
):
    path = tmp_path / "logic.yaml"
    data = _logic_data(5, uid_start=1)
    args = {
        "Architecture": "gfx942", "LazyLibraryLoading": False,
        "CodeObjectVersion": "4", "GenSolTable": False,
    }
    if validate:
        data[5][4]["WorkGroup"] = [1, 1, 1]
        args.update(ValidateLogic=True, LogicPath=str(tmp_path))
        error = SystemExit
    else:
        data[4]["TransposeA"] = 1
        data[5][4]["SourceSwap"] = int(data[5][4]["SourceSwap"])
        error = ConfigTypeError
    LibraryIO.writeYAML(path, data, sort_keys=False, explicit_start=False)
    messages = []
    monkeypatch.setattr(LibraryIO, "LOGIC_SOLUTION_SHARD_THRESHOLD", 2)
    monkeypatch.setattr(LibraryIO, "LOGIC_SOLUTION_SHARD_SIZE", 2)
    get_executor = Run.get_reusable_executor
    executors = []

    def record_executor(**kwargs):
        executor = get_executor(**kwargs)
        executors.append(executor)
        return executor

    monkeypatch.setattr(Run, "get_reusable_executor", record_executor)
    try:
        for workers in (1, 2):
            monkeypatch.setattr(Run, "CPUThreadCount", lambda: workers)
            with pytest.raises(error) as exc:
                Run.generateLogicDataAndSolutions([str(path)], args, assembler, gfx942_iim)
            messages.append(str(exc.value))
        [executor] = executors
        assert executor._flags.shutdown
    finally:
        Run.shutdownWorkerPool()
    assert messages[0] == messages[1]
    if validate:
        assert messages[1] == "1"
        assert capfd.readouterr().out.count("Reject 1 solutions") == 2
    else:
        assert "TransposeA: found int in 5 solutions" in messages[1]
        assert "SourceSwap: found int in 1 solutions" in messages[1]


def test_real_pool_closes_when_writing_match_table_fails(
    tmp_path, monkeypatch, assembler, gfx942_iim,
):
    path = tmp_path / "logic.yaml"
    LibraryIO.writeYAML(path, _logic_data(3, uid_start=1), sort_keys=False)
    args = {
        "Architecture": "gfx942", "LazyLibraryLoading": False,
        "CodeObjectVersion": "4", "GenSolTable": True,
    }
    monkeypatch.setattr(Run, "CPUThreadCount", lambda: 2)
    monkeypatch.setattr(LibraryIO, "LOGIC_SOLUTION_SHARD_THRESHOLD", 2)

    def fail_write(name, data):
        assert name == "MatchTable"
        raise OSError("cannot write MatchTable")

    monkeypatch.setattr(LibraryIO, "write", fail_write)
    try:
        with pytest.raises(OSError, match="cannot write MatchTable"):
            Run.generateLogicDataAndSolutions([str(path)], args, assembler, gfx942_iim)
        assert reusable_executor._executor._flags.shutdown
    finally:
        Run.shutdownWorkerPool()


@pytest.mark.parametrize(
    "lazy,distance,diagnostics",
    [
        (False, "Equality", False),
        (True, "Equality", False),
        (True, "GridBased", False),
        (True, "Range", False),
        (False, "FreeSize", False),
        pytest.param(False, "Equality", True, id="diagnostics"),
    ],
)
def test_real_pool_matches_serial_loading_and_match_table(
    tmp_path, monkeypatch, capfd, assembler, gfx942_iim, lazy, distance, diagnostics,
):
    files = []
    middle_count = 3 if diagnostics else 2
    for name, count, uid in [("z-first", 5, 10), ("m-small", middle_count, 20), ("a-last", 1, 30)]:
        path = tmp_path / f"{name}.yaml"
        data = _logic_data(count, distance=distance, uid_start=uid)
        if distance != "FreeSize":
            data[7].append([[99] * len(data[6]), [99, 0]])
        if diagnostics and name == "z-first":
            data[4]["UseE"] = True
            data[5][0].update(GroupLoadStore=True, SolutionIndex=-1)
            data[7][0][1][0] = -1
            data[5][3]["CustomKernelName"] = "missing_config_for_logic_shard_test"
        if diagnostics and name == "m-small":
            data[4].update(Gradient=True, UseBias=0, UseScaleAlphaVec=0, Activation=False, ActivationType="none")
        LibraryIO.writeYAML(path, data, sort_keys=False, explicit_start=False)
        files.append(str(path))
    args = {
        "Architecture": "gfx942",
        "LazyLibraryLoading": lazy,
        "CodeObjectVersion": "4",
        "GenSolTable": True,
        "ValidateLogic": True,
        "LogicPath": str(tmp_path),
    }
    writes = []

    def write_match_table(name, data):
        assert name == "MatchTable"
        writes.append(data)

    monkeypatch.setattr(LibraryIO, "write", write_match_table)
    monkeypatch.setitem(Run.globalParameters, "CpuThreads", 1)
    _, serial_libraries, serial_mapping = Run.generateLogicDataAndSolutions(files, args, assembler, gfx942_iim)
    serial_output = capfd.readouterr().out
    monkeypatch.setitem(Run.globalParameters, "CpuThreads", 2)
    monkeypatch.setattr(Run, "CPUThreadCount", lambda: 2)
    monkeypatch.setattr(LibraryIO, "LOGIC_SOLUTION_SHARD_THRESHOLD", 2)
    monkeypatch.setattr(LibraryIO, "LOGIC_SOLUTION_SHARD_SIZE", 2)
    requested_executors = []
    get_executor = Run.get_reusable_executor
    wait_for_futures = Run.wait
    delivered_later_file = False

    def get_recorded_executor(*, max_workers, env):
        assert env["OPENBLAS_NUM_THREADS"] == "1"
        executor = get_executor(max_workers=max_workers, env=env)
        requested_executors.append((max_workers, executor))
        return executor

    def wait_for_later_file_first(pending, *, return_when):
        nonlocal delivered_later_file
        if delivered_later_file:
            return wait_for_futures(pending, return_when=return_when)
        # Deliver the later, unsharded file before any of the first file's
        # shards can be submitted, regardless of OS scheduling.
        future = next(future for future, index in pending.items() if index == len(files) - 1)
        logic, _ = future.result(timeout=30)
        assert isinstance(logic, LibraryIO.LibraryLogic)
        delivered_later_file = True
        return {future}, set(pending) - {future}

    monkeypatch.setattr(Run, "get_reusable_executor", get_recorded_executor)
    monkeypatch.setattr(Run, "wait", wait_for_later_file_first)
    try:
        _, parallel_libraries, parallel_mapping = Run.generateLogicDataAndSolutions(files, args, assembler, gfx942_iim)
        [(workers, executor)] = requested_executors
        assert workers == 2
        assert executor is reusable_executor._executor
    finally:
        Run.shutdownWorkerPool()
    assert delivered_later_file
    assert executor._flags.shutdown
    output = capfd.readouterr().out
    assert "Loading Logics...: Launching 2 threads for 3 tasks..." in output.splitlines()
    assert any(line.startswith("Loading Logics...: Done. (") and line.endswith(" secs elapsed)")
               for line in output.splitlines())
    total = 6 + middle_count
    for line in (f"Total  {total} solutions", f"Keep   {total} solutions", "Reject 0 solutions"):
        assert line in output and line in serial_output
    if diagnostics:
        for warning in ("Use E does not support GroupLoadStore.", "Gradient is disabled",
                        "Skipped 1 solution(s) due to missing or invalid custom.config"):
            assert output.count(warning) == serial_output.count(warning) > 0
    assert writes[0] == writes[1]
    assert list(writes[1]) == list(range(total - int(diagnostics)))
    expected_order = sorted(files) if lazy else files
    assert list(dict.fromkeys(file for file, _ in writes[1].values())) == expected_order
    assert parallel_mapping == serial_mapping

    serial = serial_libraries["gfx942"]
    parallel = parallel_libraries["gfx942"]
    serial_leaf = _solution_library(serial, lazy)
    parallel_leaf = _solution_library(parallel, lazy)
    serial_leaf.applyNaming(False)
    parallel_leaf.applyNaming(False)
    for key, record in parallel_leaf.solutions.items():
        expected = serial_leaf.solutions[key]
        assert record.index == expected.index
        assert record.originalSolution.__getstate__()[:-2] == expected.originalSolution.__getstate__()[:-2]
    for name, actual, expected in [("master", parallel, serial), ("leaf", parallel_leaf, serial_leaf)]:
        actual_path, expected_path = tmp_path / f"{name}-parallel.dat", tmp_path / f"{name}-serial.dat"
        LibraryIO.writeMsgPack(actual_path, actual.state())
        LibraryIO.writeMsgPack(expected_path, expected.state())
        assert actual_path.with_suffix(".dat.zlib").read_bytes() == expected_path.with_suffix(".dat.zlib").read_bytes()


def test_file_dispatch_and_completion_keep_original_merge_order(tmp_path, monkeypatch):
    paths = []
    for index, size in enumerate((20, 40, 10)):
        path = tmp_path / f"{index}.yaml"
        path.write_bytes(b" " * size)
        paths.append(path)
    submitted = {}
    globals_seen = []
    shard_calls = []

    class Executor:
        def submit(self, task, fn, args, params):
            assert task is Run.pcallWithGlobalParamsMultiArg
            globals_seen.append(params)
            future = Future()
            if fn is Run._prepareLogicFileForLibrary:
                [path], _, _ = args
                submitted[path] = future
            else:
                shard_idx, raw, ctx = args
                shard_calls.append((shard_idx, raw, ctx))
                future.set_result((shard_idx, [raw], 0, {}))
            return future

    def complete(pending, *, return_when):
        assert len(submitted) == len(paths)
        first, large, last = (submitted[p] for p in paths)
        if not last.done():
            last.set_result(("last", None))
            return {last}, set()
        if not first.done():
            first.set_result((LibraryIO.LogicSolutionBatches(header, ["shard 0", "shard 1"]), None))
            return {first}, set()
        if not large.done():
            large.set_result(("large", None))
            return {large}, set()
        return set(pending), set()

    header = type("Header", (), {"context": "context"})()
    monkeypatch.setattr(Run, "get_reusable_executor", lambda **kwargs: Executor())
    monkeypatch.setattr(Run, "wait", complete)
    monkeypatch.setattr(
        LibraryIO, "assembleLogicSolutionShards",
        lambda prepared, shards: tuple(shards[i][1][0] for i in range(len(shards))),
    )
    result = list(Run._loadLogicFilesInBatches([(path,) for path in paths], 2, False))
    assert list(submitted) == [paths[1], paths[0], paths[2]]
    assert result == [("shard 0", "shard 1"), "large", "last"]
    assert shard_calls == [(0, "shard 0", "context"), (1, "shard 1", "context")]
    assert all(params is Run.globalParameters for params in globals_seen)


@pytest.mark.parametrize("patched", ["single-worker", "empty", "parallel-map", "parser", "validated-parser"])
def test_logic_loading_uses_legacy_parallel_map_when_needed(monkeypatch, tmp_path, patched):
    files = [] if patched == "empty" else ["unused.yaml"]
    args = {
        "Architecture": "gfx942",
        "LazyLibraryLoading": False,
        "CodeObjectVersion": "4",
        "GenSolTable": False,
    }
    if patched == "single-worker":
        monkeypatch.setitem(Run.globalParameters, "CpuThreads", 1)
    else:
        monkeypatch.setattr(Run, "CPUThreadCount", lambda: 2)
    monkeypatch.setattr(Run, "get_reusable_executor", lambda **kwargs: pytest.fail("started a pool"))
    calls = []

    def parse(*args):
        calls.append(args)
        logic = LibraryIO.LibraryLogic("schedule", "", None, None, None, None)
        return (logic, (0, 0, 0, 0, 0)) if patched == "validated-parser" else logic

    if patched == "parser":
        monkeypatch.setattr(Run, "_parseLogicFileForLibrary", parse)
    elif patched == "validated-parser":
        args.update(ValidateLogic=True, LogicPath=str(tmp_path))
        monkeypatch.setattr(Run, "check_corpus_invariants", lambda *args: [])
        monkeypatch.setattr(Run, "_parseAndValidateLogicFileForLibrary", parse)
    elif patched != "parallel-map":
        monkeypatch.setattr(LibraryIO, "read", lambda *args: {})
        monkeypatch.setattr(LibraryIO, "parseLibraryLogicData", lambda data, *args, **kwargs: parse(*args))
    if patched == "parallel-map":
        def parallel_map(fn, args, message, *, return_as):
            assert fn is Run._parseLogicFileForLibrary
            assert message == "Loading Logics..."
            assert return_as == "generator"
            return (parse(*item) for item in args)

        monkeypatch.setattr(Run, "ParallelMap2", parallel_map)
    Run.generateLogicDataAndSolutions(files, args, "assembler", {})
    assert [call[0] for call in calls] == files


@pytest.mark.parametrize(
    "error,interrupt_parent",
    [
        (ValueError("bad logic"), False),
        (SystemExit(-1), False),
        (KeyboardInterrupt(), False),
        pytest.param(KeyboardInterrupt(), True, id="interrupt-parent"),
    ],
)
def test_logic_loading_cancels_pending_files_on_error(monkeypatch, error, interrupt_parent):
    failed, pending, running = Future(), Future(), Future()
    if interrupt_parent:
        def interrupted_wait(*args, **kwargs):
            raise error

        monkeypatch.setattr(Run, "wait", interrupted_wait)
    else:
        failed.set_exception(error)
    assert running.set_running_or_notify_cancel()
    futures = iter([failed, pending, running])
    shutdowns = []

    class Executor:
        def submit(self, *args):
            return next(futures)

        def shutdown(self, *, wait, kill_workers):
            shutdowns.append((wait, kill_workers))

    monkeypatch.setattr(Run, "get_reusable_executor", lambda **kwargs: Executor())
    with pytest.raises(type(error)) as exc:
        list(Run._loadLogicFilesInBatches([("bad.yaml",), ("pending.yaml",), ("running.yaml",)], 2, False))
    assert exc.value is error
    assert pending.cancelled()
    if interrupt_parent:
        assert failed.cancelled()
    assert shutdowns == [(True, True)]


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
