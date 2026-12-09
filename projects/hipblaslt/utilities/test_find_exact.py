#!/usr/bin/env python3
"""Focused unit tests for find_exact.py logic extraction/writing."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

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
        # Position 0 is the stub, so a positional lookup of SolutionIndex 0
        # would copy it, and one of 1 would copy the real solution 0.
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
    monkeypatch.setattr(
        find_exact.subprocess, "run", lambda command, **kwargs: commands.append(command)
    )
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
    """A method other than ``uid`` runs the bench with ``--solution_uid 0``.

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
    assert command[command.index("--solution_uid") + 1] == "0"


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
    selector: str = "--algo_method all --solution_uid 0",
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
) -> list:
    """Replace ``subprocess.run`` with a fake bench for ``UpdateGrid``.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        heuristic_output: Text a ``--requested_solution`` run prints.
        gflops: Gflops a grid run prints, keyed by its ``--solution_uid`` value.

    Returns:
        List the fake appends each command to.

    Raises:
        None.
    """
    commands = []

    def fake_run(command: list, stdout=None, env=None) -> None:
        commands.append(list(command))
        if "--requested_solution" in command:
            stdout.write(heuristic_output)
            return
        # The bench reads --solution_uid only with --algo_method uid.
        assert command[command.index("--algo_method") + 1] == "uid"
        uid = command[command.index("--solution_uid") + 1]
        stdout.write(
            _FULL_HEADER + "\n"
            + "N,N,1,32,32,64,32,32,32,32,%s,2.0\n" % gflops[uid]
            + "done\n"
        )

    monkeypatch.setattr(find_exact.subprocess, "run", fake_run)
    return commands


_HEURISTIC_OTHER_UID = "Solution UID selected: 62 at 32, 32, 1, 64\n"


def _prepare_update_grid(work_dirs: dict, selector: str = "--algo_method all --solution_uid 0") -> Path:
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
        "--algo_method all --solution_uid 0",
        "--algo_method index --solution_index 5",
        "--algo_method uid --solution_uid 0u3E --solution_index 5",
    ],
    ids=["uid-zero", "index-only", "both"],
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
