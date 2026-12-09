#!/usr/bin/env python3
"""Focused unit tests for find_exact.py logic extraction/writing."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import yaml

import find_exact
from find_exact import fetchDataFromLogic, yamlListInfo


def _mk_info(local_idx: int, splitk: int = 0, tflops: float = 123.4) -> yamlListInfo:
    info = yamlListInfo()
    info.problemSizes = [16, 16, 1, 16, 16, 16, 16, 16]
    info.localSolutionIndex = local_idx
    info.splitK = splitk
    info.tflops = tflops
    return info


def _mk_solution(index: int, gsu: int = 0) -> dict:
    return {
        "SolutionIndex": index,
        "SolutionNameMin": f"S_{index}_GSU{gsu}",
        "GlobalSplitU": gsu,
        "AssertFree0ElementMultiple": 1,
        "AssertFree1ElementMultiple": 1,
        "AssertSummationElementMultiple": 1,
    }


def test_fetch_data_from_logic_list_format(tmp_path: Path) -> None:
    src = tmp_path / "src_list.yaml"
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    list_logic = [
        "v0",            # 0
        "sched",         # 1
        "gfx950",        # 2
        ["Device 0049"], # 3
        {"OperationType": "GEMM"},   # 4
        [_mk_solution(0, 0)],          # 5 Solutions
        [2, 3, 0, 1],                  # 6
        [],                            # 7 ExactLogic
        None,                          # 8 RangeLogic
        None,                          # 9
        "DeviceEfficiency",           # 10
        "Equality",                   # 11 LibraryType
    ]
    src.write_text(yaml.safe_dump(list_logic, sort_keys=False))

    fetchDataFromLogic(str(src), str(out_dir), [_mk_info(0)], logicType="GridBased")

    out = yaml.safe_load((out_dir / src.name).read_text())
    assert isinstance(out, list)
    assert out[11] == "GridBased"
    assert out[8] is None
    assert len(out[5]) == 1
    assert out[5][0]["SolutionIndex"] == 0
    assert out[7][0][0] == [16, 16, 1, 16, 16, 16, 16, 16]


def test_fetch_data_from_logic_dict_format(tmp_path: Path) -> None:
    src = tmp_path / "src_dict.yaml"
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    dict_logic = {
        "ScheduleName": "sched",
        "ArchitectureName": "gfx950",
        "DeviceNames": ["Device 0049"],
        "ProblemType": {"OperationType": "GEMM"},
        "Solutions": [_mk_solution(0, 0)],
        "IndexOrder": [2, 3, 0, 1],
        "ExactLogic": [],
        "RangeLogic": [[1, 2, 3]],
        "PerfMetric": "DeviceEfficiency",
        "LibraryType": "Equality",
    }
    src.write_text(yaml.safe_dump(dict_logic, sort_keys=False))

    fetchDataFromLogic(str(src), str(out_dir), [_mk_info(0)], logicType="GridBased")

    out = yaml.safe_load((out_dir / src.name).read_text())
    assert isinstance(out, dict)
    assert out["LibraryType"] == "GridBased"
    assert out["RangeLogic"] is None
    assert len(out["Solutions"]) == 1
    assert out["Solutions"][0]["SolutionIndex"] == 0
    assert out["ExactLogic"][0][0] == [16, 16, 1, 16, 16, 16, 16, 16]


@pytest.mark.parametrize(
    "solutions, wanted, stubIndices",
    [
        ([{"SolutionIndex": 0, "ExternalUID": "0u3E"}], 0, "0"),
        # The file is rejected whether the wanted index is a real solution
        # or the stub.
        ([{"SolutionIndex": 1, "ExternalUID": "0u3E"}, {"SolutionIndex": 0, "GlobalSplitU": 1}], 0, "1"),
        ([{"SolutionIndex": 1, "ExternalUID": "0u3E"}, {"SolutionIndex": 0, "GlobalSplitU": 1}], 1, "1"),
    ],
    ids=["stub-only", "mixed-real", "mixed-stub"],
)
def test_fetch_data_from_logic_rejects_a_file_with_an_external_uid_stub(
    tmp_path: Path, solutions: list, wanted: int, stubIndices: str
) -> None:
    """A stub names a solution of another file, so no solution is copied out of its file.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        solutions: The file's Solutions list.
        wanted: The SolutionIndex asked for.
        stubIndices: The stubs' SolutionIndex values, as the error lists them.

    Returns:
        None.

    Raises:
        AssertionError: If a solution is copied or nothing is raised.
    """
    src = tmp_path / "src_stub.yaml"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    src.write_text(
        yaml.safe_dump(
            {
                "ArchitectureName": "gfx950",
                "ProblemType": {"OperationType": "GEMM"},
                "Solutions": solutions,
                "ExactLogic": [],
                "LibraryType": "Equality",
            },
            sort_keys=False,
        )
    )

    with pytest.raises(ValueError, match=f"file with ExternalUID stubs, and this file has them at SolutionIndex {stubIndices}$"):
        fetchDataFromLogic(str(src), str(out_dir), [_mk_info(wanted)], logicType="GridBased")
    assert not (out_dir / src.name).exists()


def _write_reordered_logic(path: Path, uids: tuple) -> None:
    """Write a dict-format logic file whose solutions are listed as ``[1, 0]``.

    Args:
        path: The file.
        uids: SolutionUIDs stored on the solutions declaring index 1 and 0.

    Returns:
        None.

    Raises:
        OSError: If the file cannot be written.
    """
    solutions = [
        dict(_mk_solution(1), SolutionUID=uids[0]),
        dict(_mk_solution(0), SolutionUID=uids[1]),
    ]
    path.write_text(
        yaml.safe_dump(
            {
                "ProblemType": {"OperationType": "GEMM"},
                "Solutions": solutions,
                "ExactLogic": [],
                "LibraryType": "Equality",
            },
            sort_keys=False,
        )
    )


def test_fetch_data_from_logic_resolves_the_declared_solution_index(tmp_path: Path) -> None:
    """With solutions listed as ``[1, 0]``, local index 0 is the one declaring it.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the solution at list position 0 is taken.
    """
    src = tmp_path / "src.yaml"
    _write_reordered_logic(src, ("0u2", "0u1"))
    info = _mk_info(0)
    info.solutionUid = 1
    (tmp_path / "out").mkdir()

    fetchDataFromLogic(str(src), str(tmp_path / "out"), [info])

    out = yaml.safe_load((tmp_path / "out" / src.name).read_text())
    assert [s["SolutionNameMin"] for s in out["Solutions"]] == ["S_0_GSU0"]


def test_fetch_data_from_logic_rejects_a_table_that_disagrees_with_the_stored_uid(
    tmp_path: Path,
) -> None:
    """A solution storing another UID than the table maps to its index is an error.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` names the disagreement.
    """
    src = tmp_path / "src.yaml"
    _write_reordered_logic(src, ("0u2", "0u7"))
    info = _mk_info(0)
    info.solutionUid = 1

    with pytest.raises(ValueError, match="SolutionIndex 0 stores SolutionUID 0u7"):
        fetchDataFromLogic(str(src), str(tmp_path / "out"), [info])


def test_fetch_data_from_logic_rejects_an_index_no_solution_declares(tmp_path: Path) -> None:
    """A table entry naming an undeclared index is an error, not an IndexError.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` names the index.
    """
    src = tmp_path / "src.yaml"
    _write_reordered_logic(src, ("0u2", "0u1"))

    with pytest.raises(ValueError, match="no solution with SolutionIndex 5"):
        fetchDataFromLogic(str(src), str(tmp_path / "out"), [_mk_info(5)])


from find_exact import (
    decode_solution_uid,
    encode_solution_uid,
    extract_solution_uid,
    load_match_table,
    read_heuristic_selection,
    read_winner_block,
    replay_command,
)

_HEADER = "transA,transB,batch_count,m,n,k,hipblaslt-Gflops,us"
_VALUES = "N,N,1,16,16,16,100.0,2.0"


def _winner_lines(uid_line: str = "    --Solution UID:   0u3E\n") -> list:
    """Make bench output lines with a ``Winner:`` block.

    Args:
        uid_line: The UID line, or an empty string to omit it.

    Returns:
        Lines as ``readlines`` returns them.

    Raises:
        None.
    """
    lines = [
        "hipblaslt-bench -m 16\n",
        "Winner: \n",
        _HEADER + "\n",
        _VALUES + "\n",
        "    --Solution index: 5\n",
    ]
    if uid_line:
        lines.append(uid_line)
    lines += ["    --Solution name:  s\n", "    --kernel name:    k\n"]
    return lines


def _install_old_tensilelite(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``tensilelite`` an already imported package without ``SolutionIdGen``.

    Args:
        monkeypatch: Pytest fixture that restores ``sys.modules`` afterwards.

    Returns:
        None.

    Raises:
        None.
    """
    old = types.ModuleType("tensilelite")
    old.__path__ = []
    monkeypatch.setitem(sys.modules, "tensilelite", old)
    monkeypatch.delitem(sys.modules, "tensilelite.SolutionIdGen", raising=False)


def test_solution_id_gen_falls_back_to_the_checkout_when_the_installed_package_lacks_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An older installed tensilelite does not hide the checkout's SolutionIdGen.

    Args:
        monkeypatch: Pytest fixture used to install the older package.

    Returns:
        None.

    Raises:
        AssertionError: If the checkout's module is not the one loaded.
    """
    _install_old_tensilelite(monkeypatch)

    module = find_exact._load_solution_id_gen()

    checkout = Path(find_exact.__file__).resolve().parent.parent / "tensilelite" / "tensilelite"
    assert Path(module.__file__) == checkout / "SolutionIdGen.py"
    assert module.decode_solution_uid(module.encode_solution_uid(75)) == 75


def test_solution_id_gen_names_the_missing_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without the module installed or in the checkout, the error names both.

    Args:
        monkeypatch: Pytest fixture used to install the older package and move find_exact.
        tmp_path: A directory with no tensilelite checkout.

    Returns:
        None.

    Raises:
        AssertionError: If the error does not name the missing module.
    """
    _install_old_tensilelite(monkeypatch)
    monkeypatch.setattr(find_exact, "__file__", str(tmp_path / "utilities" / "find_exact.py"))

    with pytest.raises(ImportError, match="SolutionIdGen is not installed and not in this checkout"):
        find_exact._load_solution_id_gen()


@pytest.mark.parametrize(
    ("uid", "text"), [(0, "0u0"), (61, "0uz"), (62, "0u10"), ((1 << 64) - 1, "0uLygHa16AHYF")]
)
def test_solution_uid_codec_round_trips(uid: int, text: str) -> None:
    """Encode and decode agree on canonical text.

    Args:
        uid: Numeric UID.
        text: Canonical text.

    Returns:
        None.

    Raises:
        AssertionError: If either direction differs.
    """
    assert encode_solution_uid(uid) == text
    assert decode_solution_uid(text) == uid


@pytest.mark.parametrize("text", ["0u00", "0u0ABC", "0u+", "7", "0uLygHa16AHYG", ""])
def test_decode_solution_uid_rejects_noncanonical_text(text: str) -> None:
    """Malformed, padded, plain-number and overflowing text is rejected.

    Args:
        text: Invalid text.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    with pytest.raises(ValueError):
        decode_solution_uid(text)


def test_decode_solution_uid_rejects_bare_zero_and_non_strings() -> None:
    """Only ``0u`` text decodes, as in TensileLite and Geko.

    Bare ``0`` is the discover-all sentinel of a config, not a UID.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If bare ``0`` or an int is accepted.
    """
    with pytest.raises(ValueError, match="start with 0u"):
        decode_solution_uid("0")
    with pytest.raises(TypeError):
        decode_solution_uid(7)


def test_encode_solution_uid_rejects_out_of_range_values() -> None:
    """UIDs outside uint64 cannot be encoded.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    for bad in (-1, 1 << 64):
        with pytest.raises(ValueError):
            encode_solution_uid(bad)


def test_extract_solution_uid_finds_the_token_in_a_line() -> None:
    """The UID is read from a bench line and a missing UID is an error.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the token is not decoded or the error is missing.
    """
    assert extract_solution_uid("    --Solution UID:   0u3E\n") == 200
    with pytest.raises(ValueError, match="No SolutionUID"):
        extract_solution_uid("    --Solution index: 5\n")


def test_read_winner_block_returns_header_values_and_uid() -> None:
    """The winner's CSV rows and decoded UID are returned.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If a field differs.
    """
    header, values, uid = read_winner_block(_winner_lines())

    assert header.strip() == _HEADER
    assert values.strip() == _VALUES
    assert uid == 200


def test_read_winner_block_uses_the_last_winner() -> None:
    """With several ``Winner:`` blocks the last one wins.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the first block is used.
    """
    first = _winner_lines("    --Solution UID:   0u1\n")
    second = _winner_lines("    --Solution UID:   0u2\n")

    assert read_winner_block(first + second)[2] == 2


def test_read_winner_block_requires_a_uid_line() -> None:
    """A winner block without a UID line is an error, not a silent zero.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    with pytest.raises(ValueError, match="no '--Solution UID:' line"):
        read_winner_block(_winner_lines(uid_line=""))


def test_read_winner_block_requires_a_winner() -> None:
    """Output with no ``Winner:`` line is an error.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    with pytest.raises(ValueError, match="not found"):
        read_winner_block(["nothing\n"])


def test_read_winner_block_rejects_a_truncated_block() -> None:
    """A winner block cut short is an error.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    with pytest.raises(ValueError, match="no '--Solution UID:' line"):
        read_winner_block(["Winner: \n", _HEADER + "\n"])


def test_read_winner_block_accepts_one_measurement_without_a_winner() -> None:
    """Bench prints no ``Winner:`` block for one candidate, so its measurement is used.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If a value differs.
    """
    lines = [line for line in _winner_lines() if "Winner:" not in line]

    header, values, uid = read_winner_block(lines)

    assert (header.strip(), values.strip(), uid) == (_HEADER, _VALUES, 200)


@pytest.mark.parametrize(
    "lines",
    [
        [line for line in _winner_lines(uid_line="") if "Winner:" not in line],
        [line for line in _winner_lines() if "Winner:" not in line] * 2,
        ["    --Solution index: 5\n", "    --Solution UID:   0u3E\n"],
    ],
    ids=["no-uid", "two-measurements", "no-header"],
)
def test_read_winner_block_without_a_winner_needs_one_complete_measurement(lines: list) -> None:
    """Without ``Winner:``, a measurement with no UID, a second one, or no CSV rows is an error.

    Args:
        lines: Bench output with no ``Winner:`` block.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    with pytest.raises(ValueError, match="Winner block not found"):
        read_winner_block(lines)


def test_replay_command_replaces_every_recorded_selector() -> None:
    """Every recorded selector is removed and the requested one appended.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the command differs.
    """
    recorded = (
        "bench -m 16 --algo_method index --solution_index 5 --solution_uid 0u3E"
        " --requested_solution 1 -n 8"
    ).split()

    assert replay_command(recorded, "uid", "--solution_uid", "0u10") == (
        "bench -m 16 -n 8 --algo_method uid --solution_uid 0u10".split()
    )
    assert replay_command(["bench"], "heuristic", "--requested_solution", "2") == (
        "bench --algo_method heuristic --requested_solution 2".split()
    )


def test_replay_command_rejects_a_selector_without_a_value() -> None:
    """A recorded selector at the end of the command has no value and is an error.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    with pytest.raises(ValueError, match="--solution_index has no value"):
        replay_command(["bench", "--solution_index"], "uid", "--solution_uid", "0u1")


def test_read_heuristic_selection_returns_grid_point_and_uid() -> None:
    """The point printed with the selected UID is returned, not the first ``Best so far``.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If a value differs.
    """
    lines = [
        "16, 32, 1, 64: Best so far 3.0\n",  # a later point beat it
        "16, 48, 1, 64: Best so far 1.0\n",
        "Solution index selected: 4\n",
        "Solution UID selected: 12345 at 16, 48, 1, 64\n",
    ]

    assert read_heuristic_selection(lines) == ([16, 48, 1, 64], 12345)


def test_read_heuristic_selection_without_a_uid_line_returns_zero() -> None:
    """Output without a complete selection record gives no grid point and UID zero.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If a value differs.
    """
    assert read_heuristic_selection(["16, 32, 1, 64: Best so far 3.0\n"]) == ([], 0)
    assert read_heuristic_selection(["nothing\n"]) == ([], 0)
    assert read_heuristic_selection(["Solution UID selected: 7\n"]) == ([], 0)
    assert read_heuristic_selection(["Solution UID selected: 7 at 1, 2, 3\n"]) == ([], 0)


def test_read_heuristic_selection_rejects_a_non_decimal_uid() -> None:
    """The C++ debug line prints a decimal UID, and other text is an error.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    lines = ["Solution UID selected: 0u3E at 16, 32, 1, 64\n"]
    with pytest.raises(ValueError):
        read_heuristic_selection(lines)


def test_load_match_table_decodes_uid_keys(tmp_path: Path) -> None:
    """MatchTable keys decode to integer UIDs.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If keys or locations differ.
    """
    path = tmp_path / "MatchTable.yaml"
    path.write_text(yaml.safe_dump({"0u3E": ["logic.yaml", 4]}))

    assert load_match_table(str(path)) == {200: ["logic.yaml", 4]}


@pytest.mark.parametrize(
    "content",
    [{3: ["logic.yaml", 4]}, {"7": ["logic.yaml", 4]}, {"0": ["logic.yaml", 4]}],
)
def test_load_match_table_rejects_index_keys(tmp_path: Path, content: dict) -> None:
    """A MatchTable keyed by solution index is rejected with a rebuild hint.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        content: MatchTable keyed by an int or a plain numeric string.

    Returns:
        None.

    Raises:
        AssertionError: If the error does not name the key or say to regenerate.
    """
    path = tmp_path / "MatchTable.yaml"
    path.write_text(yaml.safe_dump(content))
    key = next(iter(content))

    with pytest.raises(ValueError, match=rf"key {key!r} is not a SolutionUID.*regenerate"):
        load_match_table(str(path))


def test_load_match_table_requires_a_mapping(tmp_path: Path) -> None:
    """A MatchTable that is not a mapping is rejected.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    path = tmp_path / "MatchTable.yaml"
    path.write_text("- 1\n")

    with pytest.raises(ValueError, match="must contain a mapping"):
        load_match_table(str(path))


# ---------------------------------------------------------------------------
# findExact, CreateExact, UpdateGrid: SolutionUID flow with a fake bench
# ---------------------------------------------------------------------------

import find_exact

_FULL_HEADER = "transA,transB,batch_count,m,n,k,lda,ldb,ldc,ldd,hipblaslt-Gflops,us"
_FULL_VALUES = "N,N,1,16,16,16,16,16,16,16,100.0,2.0"
_BENCH_RESULT = "result_NN_SSS_16x16x1x16.txt"


@pytest.fixture
def work_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Point ``find_exact.globalParameters`` at a temporary build and working tree.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        Mapping with the ``build``, ``bench``, ``logic`` and ``grid`` directories.

    Raises:
        None.
    """
    dirs = {name: tmp_path / name for name in ("build", "bench", "logic", "grid")}
    for path in dirs.values():
        path.mkdir()
    (dirs["build"] / "device-library").mkdir()
    monkeypatch.setitem(find_exact.globalParameters, "BuildDir", str(dirs["build"]))
    monkeypatch.setitem(find_exact.globalParameters["WorkingDir"], "Bench", str(dirs["bench"]))
    monkeypatch.setitem(find_exact.globalParameters["WorkingDir"], "LogicYaml", str(dirs["logic"]))
    monkeypatch.setitem(find_exact.globalParameters["WorkingDir"], "GridYaml", str(dirs["grid"]))
    return dirs


def _bench_config(**test_config) -> dict:
    """Make a minimal findExact config.

    Args:
        **test_config: ``TestConfig`` entries.

    Returns:
        Config with one problem size.

    Raises:
        None.
    """
    return {
        "ProblemType": {
            "ComputeInputDataType": "s",
            "ComputeDataType": "s",
            "DataTypeC": "s",
            "DataTypeD": "s",
            "TransposeA": False,
            "TransposeB": False,
            "UseBias": 0,
        },
        "TestConfig": test_config,
        "ProblemSizes": [[16, 16, 1, 16]],
    }


def _run_find_exact(monkeypatch: pytest.MonkeyPatch, config: dict) -> list:
    """Run ``findExact`` with a fake ``subprocess.run`` and return the commands.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        config: findExact config.

    Returns:
        The bench commands that would have run.

    Raises:
        Exception: Whatever ``findExact`` raises.
    """
    commands = []

    def fake_run(command: list, **kwargs: object) -> SimpleNamespace:
        """Record the command and report success.

        Args:
            command: The bench command.
            **kwargs: Unused ``subprocess.run`` arguments.

        Returns:
            A completed run with exit code 0.

        Raises:
            None.
        """
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(find_exact.subprocess, "run", fake_run)
    find_exact.findExact(config)
    return commands


@pytest.mark.parametrize(
    "uid, expected",
    [("0U3E", "0u3E"), ("0u3E", "0u3E"), (0, "0"), ("0", "0")],
)
def test_find_exact_uid_method_passes_a_canonical_uid(
    work_dirs: dict, monkeypatch: pytest.MonkeyPatch, uid: object, expected: str
) -> None:
    """``AlgoMethod: uid`` runs the bench with the canonical ``--solution_uid``.

    Args:
        work_dirs: Temporary build and working directories.
        monkeypatch: Pytest monkeypatch fixture.
        uid: ``SolutionUid`` from the config.
        expected: Text expected after ``--solution_uid``.

    Returns:
        None.

    Raises:
        AssertionError: If the command differs.
    """
    commands = _run_find_exact(monkeypatch, _bench_config(AlgoMethod="uid", SolutionUid=uid))

    command = commands[0]
    assert command[command.index("--algo_method") + 1] == "uid"
    assert command[command.index("--solution_uid") + 1] == expected


def test_find_exact_other_methods_discover_all_solutions(
    work_dirs: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A method other than ``uid`` runs the bench without ``--solution_uid``.

    The bench warns about a ``--solution_uid`` given with another method, so
    find_exact passes none, whatever ``SolutionUid`` holds.

    Args:
        work_dirs: Temporary build and working directories.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the command differs.
    """
    commands = _run_find_exact(monkeypatch, _bench_config(AlgoMethod="all", SolutionUid="0u3E"))

    command = commands[0]
    assert command[command.index("--algo_method") + 1] == "all"
    assert "--solution_uid" not in command
    assert "--solution_index" not in command


def test_find_exact_rejects_algo_method_index(
    work_dirs: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``AlgoMethod: index`` is no longer supported.

    Args:
        work_dirs: Temporary build and working directories.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    with pytest.raises(ValueError, match="use AlgoMethod uid"):
        _run_find_exact(monkeypatch, _bench_config(AlgoMethod="index"))


@pytest.mark.parametrize("uid", ["0u0", "0U0"])
def test_find_exact_rejects_the_text_of_zero(
    work_dirs: dict, monkeypatch: pytest.MonkeyPatch, uid: str
) -> None:
    """``SolutionUid: 0u0`` is rejected, as the bench rejects it; only ``0`` searches.

    Args:
        work_dirs: Temporary build and working directories.
        monkeypatch: Pytest monkeypatch fixture.
        uid: A spelling of ``0u0``.

    Returns:
        None.

    Raises:
        AssertionError: If the bench would run.
    """
    with pytest.raises(ValueError, match="0u0 names no solution"):
        _run_find_exact(monkeypatch, _bench_config(AlgoMethod="uid", SolutionUid=uid))


def test_find_exact_reports_a_failed_bench_run(
    work_dirs: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """A size whose bench exits nonzero is reported, and CreateExact does not read it.

    Args:
        work_dirs: Temporary build and working directories.
        monkeypatch: Pytest monkeypatch fixture.
        capsys: Pytest output-capture fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the failure is silent or its output keeps the result name.
    """

    def fake_run(command: list, stdout=None, env=None) -> SimpleNamespace:
        """Print a partial result and fail.

        Args:
            command: The bench command.
            stdout: File for the output.
            env: Unused environment.

        Returns:
            A completed run with exit code 1.

        Raises:
            None.
        """
        stdout.write("error: invalid --solution_uid\n")
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(find_exact.subprocess, "run", fake_run)
    find_exact.findExact(_bench_config(AlgoMethod="uid", SolutionUid="0u3E"))

    assert "hipblaslt-bench failed with exit code 1" in capsys.readouterr().out
    assert list(work_dirs["bench"].glob("result_*.txt")) == []
    assert (work_dirs["bench"] / (_BENCH_RESULT + ".failed")).is_file()


def _fail_sizes(monkeypatch: pytest.MonkeyPatch, failing: set) -> None:
    """Make the fake bench exit 42 for the sizes whose result file is in ``failing``.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        failing: Result file names whose run fails.

    Returns:
        None.

    Raises:
        None.
    """

    def fake_run(command: list, stdout=None, env=None) -> SimpleNamespace:
        """Exit 42 for a failing size, 0 otherwise.

        Args:
            command: Unused bench command.
            stdout: File for the output.
            env: Unused environment.

        Returns:
            The completed run.

        Raises:
            None.
        """
        return SimpleNamespace(returncode=42 if Path(stdout.name).name in failing else 0)

    monkeypatch.setattr(find_exact.subprocess, "run", fake_run)


def test_find_exact_reports_whether_any_benchmark_succeeded(
    work_dirs: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Some failures are listed and the rest kept; only all failing is a failure.

    Args:
        work_dirs: Temporary build and working directories.
        monkeypatch: Pytest monkeypatch fixture.
        capsys: Pytest output-capture fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the result or the summary is wrong.
    """
    def _config() -> dict:
        """Make a two-size config; findExact fills in its defaults in place.

        Args:
            None.

        Returns:
            The config.

        Raises:
            None.
        """
        config = _bench_config(AlgoMethod="all")
        config["ProblemSizes"] = [[16, 16, 1, 16], [32, 32, 1, 32]]
        return config

    other = "result_NN_SSS_32x32x1x32.txt"

    _fail_sizes(monkeypatch, {_BENCH_RESULT})
    assert find_exact.findExact(_config()) is True
    assert f"--1 of 2 benchmarks failed: {_BENCH_RESULT}" in capsys.readouterr().out
    assert (work_dirs["bench"] / other).is_file()

    _fail_sizes(monkeypatch, {_BENCH_RESULT, other})
    assert find_exact.findExact(_config()) is False
    assert "--2 of 2 benchmarks failed" in capsys.readouterr().out

    _fail_sizes(monkeypatch, set())
    assert find_exact.findExact(_config()) is True
    assert "benchmarks failed" not in capsys.readouterr().out


@pytest.mark.parametrize("failing, expected", [({_BENCH_RESULT}, 1), (set(), 0)])
def test_main_exits_nonzero_when_no_benchmark_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: set, expected: int
) -> None:
    """With its only benchmark failing, find_exact exits 1 and writes no logic.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
        failing: Result file names whose run fails.
        expected: Expected exit status.

    Returns:
        None.

    Raises:
        AssertionError: If the exit status is wrong or a later step runs.
    """
    working_dir = find_exact.globalParameters["WorkingDir"]
    monkeypatch.setitem(find_exact.globalParameters, "BuildDir", "")
    for key in ("RootDir", "Bench", "LogicYaml", "GridYaml"):
        monkeypatch.setitem(working_dir, key, working_dir.get(key, ""))
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump({"Bench": _bench_config(AlgoMethod="all"), "CreateLogic": {}})
    )
    build = tmp_path / "build"
    build.mkdir()
    created = []
    monkeypatch.setattr(find_exact, "CreateExact", lambda cfg: created.append(cfg))
    _fail_sizes(monkeypatch, failing)

    status = find_exact.main([str(config), str(build), str(tmp_path / "out")])

    assert status == expected
    assert created == ([] if expected else [{}])


def test_find_exact_uid_method_requires_a_uid(
    work_dirs: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``AlgoMethod: uid`` with a null ``SolutionUid`` fails.

    Args:
        work_dirs: Temporary build and working directories.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``AssertionError`` is raised.
    """
    with pytest.raises(AssertionError):
        _run_find_exact(monkeypatch, _bench_config(AlgoMethod="uid", SolutionUid=None))


def _write_logic(path: Path) -> None:
    """Write a one-solution dict-form logic YAML.

    Args:
        path: Destination file.

    Returns:
        None.

    Raises:
        None.
    """
    path.write_text(
        yaml.safe_dump(
            {
                "LibraryType": "Equality",
                "Solutions": [_mk_solution(0, 0)],
                "ExactLogic": [],
                "RangeLogic": None,
            },
            sort_keys=False,
        )
    )


def _write_bench_result(
    bench_dir: Path,
    uid_line: str = "    --Solution UID:   0u3E\n",
    selector: str = "--algo_method all",
) -> Path:
    """Write a bench result file that has a command line and a winner block.

    Args:
        bench_dir: Directory of bench results.
        uid_line: The UID line, or an empty string to omit it.
        selector: The solution selector options of the recorded command.

    Returns:
        Path of the file.

    Raises:
        None.
    """
    lines = [
        "hipblaslt-bench --print_kernel_info " + selector +
        " -m 16 -n 16 -k 16 --batch_count 1 --lda 16 --ldb 16 --ldc 16 --ldd 16\n",
        "Winner: \n",
        _FULL_HEADER + "\n",
        _FULL_VALUES + "\n",
        "    --Solution index: 5\n",
    ]
    if uid_line:
        lines.append(uid_line)
    lines += ["    --Solution name:  s\n", "    --kernel name:    k\n"]
    path = bench_dir / _BENCH_RESULT
    path.write_text("".join(lines))
    return path


def test_create_exact_writes_the_winner_from_the_uid_match_table(work_dirs: dict) -> None:
    """``CreateExact`` finds the winner's logic file by SolutionUID.

    Args:
        work_dirs: Temporary build and working directories.

    Returns:
        None.

    Raises:
        AssertionError: If the exact logic differs.
    """
    logic = work_dirs["build"] / "src_logic.yaml"
    _write_logic(logic)
    (work_dirs["build"] / "device-library" / "MatchTable.yaml").write_text(
        yaml.safe_dump({"0u3E": [str(logic), 0]})
    )
    _write_bench_result(work_dirs["bench"])

    find_exact.CreateExact({})

    out = yaml.safe_load((work_dirs["logic"] / logic.name).read_text())
    assert out["ExactLogic"] == [[[16, 16, 1, 16, 16, 16, 16, 16], [0, 100.0]]]
    assert out["Solutions"][0]["SolutionUID"] not in ("0u3E", "0u0")


def test_create_exact_reports_a_bench_file_without_a_uid(work_dirs: dict) -> None:
    """A winner block without a UID line names the offending file.

    Args:
        work_dirs: Temporary build and working directories.

    Returns:
        None.

    Raises:
        AssertionError: If no ``RuntimeError`` naming the file is raised.
    """
    (work_dirs["build"] / "device-library" / "MatchTable.yaml").write_text("{}\n")
    _write_bench_result(work_dirs["bench"], uid_line="")

    with pytest.raises(RuntimeError, match=_BENCH_RESULT):
        find_exact.CreateExact({})


def _install_fake_bench(
    monkeypatch: pytest.MonkeyPatch,
    heuristic_output: str,
    gflops: dict,
    failing_uid: Optional[str] = None,
) -> list:
    """Replace ``subprocess.run`` with a fake bench for ``UpdateGrid``.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        heuristic_output: Text a ``--requested_solution`` run prints.
        gflops: Gflops a grid run prints, keyed by its ``--solution_uid`` value;
            None prints ``NO solution found!`` as the bench does, with exit code 0.
        failing_uid: A ``--solution_uid`` value whose run exits with 1.

    Returns:
        List the fake appends each command to.

    Raises:
        None.
    """
    commands = []

    def fake_run(command: list, stdout=None, env=None) -> SimpleNamespace:
        """Print what the bench would for the command.

        Args:
            command: The bench command.
            stdout: File for the output.
            env: Unused environment.

        Returns:
            The completed run, with its exit code.

        Raises:
            AssertionError: If a grid run does not use ``--algo_method uid``.
        """
        commands.append(list(command))
        if "--requested_solution" in command:
            stdout.write(heuristic_output)
            return SimpleNamespace(returncode=0)
        # The bench reads --solution_uid only with --algo_method uid.
        assert command[command.index("--algo_method") + 1] == "uid"
        uid = command[command.index("--solution_uid") + 1]
        if uid == failing_uid:
            return SimpleNamespace(returncode=1)
        if gflops[uid] is None:
            stdout.write("NO solution found!\n")
            return SimpleNamespace(returncode=0)
        stdout.write(
            _FULL_HEADER + "\n"
            + "N,N,1,32,32,64,32,32,32,32,%s,2.0\n" % gflops[uid]
            + "done\n"
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(find_exact.subprocess, "run", fake_run)
    return commands


_HEURISTIC_OTHER_UID = "Solution UID selected: 62 at 32, 32, 1, 64\n"


def _prepare_update_grid(work_dirs: dict, selector: str = "--algo_method all") -> Path:
    """Write the logic file, MatchTable and bench result ``UpdateGrid`` reads.

    Args:
        work_dirs: Temporary build and working directories.
        selector: The solution selector options of the recorded command.

    Returns:
        Path of the source logic file.

    Raises:
        None.
    """
    logic = work_dirs["build"] / "src_logic.yaml"
    _write_logic(logic)
    (work_dirs["build"] / "device-library" / "MatchTable.yaml").write_text(
        yaml.safe_dump({"0u3E": [str(logic), 0]})
    )
    _write_bench_result(work_dirs["bench"], selector=selector)
    return logic


@pytest.mark.parametrize(
    "selector",
    [
        "--algo_method all",
        "--algo_method all --solution_uid 0",
        "--algo_method index --solution_index 5",
        "--algo_method uid --solution_uid 0u3E --solution_index 5",
    ],
    ids=["method-only", "uid-zero", "index-only", "both"],
)
def test_update_grid_replaces_a_grid_point_when_the_exact_uid_is_faster(
    work_dirs: dict, monkeypatch: pytest.MonkeyPatch, selector: str
) -> None:
    """``UpdateGrid`` runs both UIDs on the grid point and keeps the faster exact solution.

    Whatever selector the recorded command carries, each replay has only its own.

    Args:
        work_dirs: Temporary build and working directories.
        monkeypatch: Pytest monkeypatch fixture.
        selector: The solution selector options of the recorded command.

    Returns:
        None.

    Raises:
        AssertionError: If the commands or the grid logic differ.
    """
    logic = _prepare_update_grid(work_dirs, selector)
    commands = _install_fake_bench(
        monkeypatch, _HEURISTIC_OTHER_UID, {"0u3E": 150.0, "0u10": 100.0}
    )

    find_exact.UpdateGrid({})

    heuristic, exact, selected = commands
    assert "--requested_solution" in heuristic and "--solution_uid" not in heuristic
    for command in commands:
        assert "--solution_index" not in command
        assert command.count("--algo_method") == 1
    assert heuristic[heuristic.index("--algo_method") + 1] == "heuristic"
    assert exact[exact.index("--solution_uid") + 1] == "0u3E"
    assert selected[selected.index("--solution_uid") + 1] == "0u10"
    assert exact[exact.index("-m") + 1] == "32"
    out = yaml.safe_load((work_dirs["grid"] / logic.name).read_text())
    assert out["LibraryType"] == "GridBased"
    assert out["ExactLogic"] == [[[32, 32, 1, 64, 32, 32, 32, 32], [0, 150.0]]]
    assert out["Solutions"][0]["SolutionUID"] not in ("0u3E", "0u0")


@pytest.mark.parametrize(
    "heuristic_output, gflops",
    [
        ("", {}),  # no grid point
        ("Solution UID selected: 0 at 32, 32, 1, 64\n", {}),  # no UID
        ("Solution UID selected: 200 at 32, 32, 1, 64\n", {}),  # same UID
        (_HEURISTIC_OTHER_UID, {"0u3E": 101.0, "0u10": 100.0}),  # under 5% faster
    ],
    ids=["no-grid-point", "no-uid", "same-uid", "not-faster"],
)
def test_update_grid_skips_a_point_that_cannot_improve(
    work_dirs: dict, monkeypatch: pytest.MonkeyPatch, heuristic_output: str, gflops: dict
) -> None:
    """``UpdateGrid`` writes no grid logic when the point is skipped.

    Args:
        work_dirs: Temporary build and working directories.
        monkeypatch: Pytest monkeypatch fixture.
        heuristic_output: Text the heuristic run prints.
        gflops: Gflops of the grid runs, keyed by UID text.

    Returns:
        None.

    Raises:
        AssertionError: If a grid logic file is written.
    """
    _prepare_update_grid(work_dirs)
    _install_fake_bench(monkeypatch, heuristic_output, gflops)

    find_exact.UpdateGrid({})

    assert list(work_dirs["grid"].glob("*.yaml")) == []


def test_update_grid_reports_a_bench_file_without_a_uid(work_dirs: dict) -> None:
    """A winner block without a UID line names the offending file.

    Args:
        work_dirs: Temporary build and working directories.

    Returns:
        None.

    Raises:
        AssertionError: If no ``RuntimeError`` naming the file is raised.
    """
    (work_dirs["build"] / "device-library" / "MatchTable.yaml").write_text("{}\n")
    _write_bench_result(work_dirs["bench"], uid_line="")

    with pytest.raises(RuntimeError, match=_BENCH_RESULT):
        find_exact.UpdateGrid({})


def test_fetch_data_from_logic_draws_a_new_uid_for_each_copy(tmp_path: Path) -> None:
    """A copied solution, and its GSU override, get UIDs of their own.

    The exact file is built next to its source, so a kept UID is a duplicate,
    and the GSU override is another solution under the same UID.

    Args:
        tmp_path: Temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If a source UID is kept or two copies share one.
    """
    src = tmp_path / "src.yaml"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    solution = dict(_mk_solution(0, 1), SolutionUID="0u3E")
    src.write_text(
        yaml.safe_dump(
            {"LibraryType": "Equality", "Solutions": [solution], "ExactLogic": [], "RangeLogic": None},
            sort_keys=False,
        )
    )

    fetchDataFromLogic(str(src), str(out_dir), [_mk_info(0), _mk_info(0, splitk=4)])

    out = yaml.safe_load((out_dir / src.name).read_text())
    uids = [s["SolutionUID"] for s in out["Solutions"]]
    assert [s["GlobalSplitU"] for s in out["Solutions"]] == [1, 4]
    assert len(set(uids)) == 2
    assert not set(uids) & {"0u3E", "0u0"}
    for uid in uids:
        assert decode_solution_uid(uid) != 0


def test_redraw_colliding_uids_keeps_the_first_file(tmp_path: Path) -> None:
    """Two written files that drew the same UID end with different ones.

    Args:
        tmp_path: Temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If the UIDs still collide or the first file changed.
    """
    for name in ("a.yaml", "b.yaml"):
        (tmp_path / name).write_text(
            yaml.safe_dump({"Solutions": [{"SolutionUID": "0u3E", "SolutionIndex": 0}]})
        )

    assert find_exact.redraw_colliding_uids(str(tmp_path), ["/src/b.yaml", "/src/a.yaml"]) == 1

    first = yaml.safe_load((tmp_path / "a.yaml").read_text())["Solutions"][0]["SolutionUID"]
    second = yaml.safe_load((tmp_path / "b.yaml").read_text())["Solutions"][0]["SolutionUID"]
    assert first == "0u3E"
    assert second != "0u3E"


@pytest.mark.parametrize(
    "gflops, failing_uid",
    [
        ({"0u3E": 150.0, "0u10": 100.0}, "0u3E"),
        ({"0u3E": 150.0, "0u10": 100.0}, "0u10"),
        ({"0u3E": None, "0u10": 100.0}, None),
    ],
    ids=["exact-run-fails", "heuristic-run-fails", "exact-finds-none"],
)
def test_update_grid_skips_a_point_whose_grid_run_fails(
    work_dirs: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    gflops: dict,
    failing_uid: Optional[str],
) -> None:
    """A grid run that fails, or finds no solution, skips the point and says so.

    Args:
        work_dirs: Temporary build and working directories.
        monkeypatch: Pytest monkeypatch fixture.
        capsys: Pytest output-capture fixture.
        gflops: Gflops of the grid runs, keyed by UID text.
        failing_uid: The UID whose grid run exits with 1.

    Returns:
        None.

    Raises:
        AssertionError: If grid logic is written or the skip is silent.
    """
    _prepare_update_grid(work_dirs)
    _install_fake_bench(monkeypatch, _HEURISTIC_OTHER_UID, gflops, failing_uid)

    find_exact.UpdateGrid({})

    assert list(work_dirs["grid"].glob("*.yaml")) == []
    assert "skipping" in capsys.readouterr().out
