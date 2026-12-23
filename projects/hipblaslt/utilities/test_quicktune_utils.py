# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for QuickTune's parsing of hipblaslt-bench output."""

from __future__ import annotations

import csv
import importlib.util
import warnings
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Optional

import pytest


def _load_quicktune_utils() -> ModuleType:
    """Import ``QuickTune/utils.py`` under a name that cannot collide with other ``utils``.

    Args:
        None.

    Returns:
        The loaded module.

    Raises:
        ImportError: If the file cannot be loaded.
    """
    path = Path(__file__).parent / "QuickTune" / "utils.py"
    spec = importlib.util.spec_from_file_location("quicktune_utils", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


qt = _load_quicktune_utils()

# The columns hipblaslt-bench prints: ``us`` follows the rate columns, and the
# run adds more after it. A tuning run (HIPBLASLT_TUNING_FILE) ends the row
# with ``solution_index``, ``kernel_name`` and ``solution_uid``, which is empty
# for a solution without a UID.
_BASELINE_HEADER = (
    "[0]:transA,transB,batch_count,m,n,k,alpha,beta,hipblaslt-Gflops,hipblaslt-GB/s,us,"
    "rotating_buffer,flush,use_gpu_timer"
)
_BASELINE_ROW = "N,N,1,16,16,16,(1,0),0,100.0,10.0,3.5,0,0,0"
_TUNING_HEADER = (
    "[0]:transA,transB,batch_count,m,n,k,alpha,beta,hipblaslt-Gflops,hipblaslt-GB/s,us,"
    "batch,samples,hot_iters,mean_us,min_us,cv,rel_iqr,status,solution_index,kernel_name,"
    "solution_uid"
)
# The us and solution_index values of a captured tuning row.
_TUNING_ROW = (
    "N,N,1,16,16,16,(1,0),0,100.0,10.0,5.74693,1,20,10,5.8,5.7,0.01,0.01,converged,268217,k,"
    "0u3E"
)


def _bench_output(uid: Optional[str], index: int = 5, mode: str = "baseline") -> str:
    """Make hipblaslt-bench output in the layout the bench prints for ``mode``.

    A baseline run of one solution prints its block. A tuning run prints a block
    per candidate, then ``Winner:`` and the winner's block.

    Args:
        uid: SolutionUID text, or None when the library prints no UID line.
        index: Solution index.
        mode: ``baseline`` or ``tuning``.

    Returns:
        Output text ending in a newline, as the bench prints it.

    Raises:
        None.
    """
    def block(header: str, row: str, block_uid: Optional[str], block_index: int) -> list:
        """One header, row and identity block.

        Args:
            header: CSV header line.
            row: CSV value line.
            block_uid: UID text, or None for no UID line.
            block_index: Solution index.

        Returns:
            The block's lines.

        Raises:
            None.
        """
        lines = [header, row, f"    --Solution index: {block_index}"]
        if block_uid is not None:
            lines.append(f"    --Solution UID:   {block_uid}")
        return lines + ["    --Solution name:  s", "    --kernel name:    k"]

    if mode == "baseline":
        lines = block(_BASELINE_HEADER, _BASELINE_ROW, uid, index)
    else:
        loser = _TUNING_ROW.replace("5.74693", "9.0", 1)
        lines = block(_TUNING_HEADER, loser, "0u1", 1)
        lines += ["Winner: "] + block(_TUNING_HEADER, _TUNING_ROW, uid, index)
    return "\n".join(lines + [""])


def test_find_solution_block_prefers_the_uid_line() -> None:
    """The UID and the index are both read when the bench prints a UID.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the row or identity differs.
    """
    header, row, uid, index = qt.find_solution_block(_bench_output("0u3E").split("\n"))

    assert (header, row) == (_BASELINE_HEADER, _BASELINE_ROW)
    assert (uid, index) == ("0u3E", "5")


def test_find_solution_block_reads_the_winner_of_a_tuning_run() -> None:
    """In a tuning run the last block, the winner's, is read.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If a candidate's block is read.
    """
    output = _bench_output("0u3E", mode="tuning").split("\n")

    assert qt.find_solution_block(output) == (_TUNING_HEADER, _TUNING_ROW, "0u3E", "5")


def test_find_solution_block_leaves_the_uid_empty_without_a_uid_line() -> None:
    """Without a UID line the UID is empty; the index is still read.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the index is read as the UID.
    """
    assert qt.find_solution_block(_bench_output(None, index=9).split("\n")) == (
        _BASELINE_HEADER,
        _BASELINE_ROW,
        "",
        "9",
    )


def test_find_solution_block_requires_a_solution_line() -> None:
    """Output with no solution line raises ``IndexError``.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If no ``IndexError`` is raised.
    """
    with pytest.raises(IndexError):
        qt.find_solution_block(["nothing", "here"])


@pytest.mark.parametrize(
    ("mode", "latency", "key"),
    [("baseline", 3.5, "baseline"), ("tuning", 5.74693, "tuned")],
)
@pytest.mark.parametrize("uid", ["0u3E", None])
def test_parse_hipblaslt_output_reads_latency_and_solution(
    mode: str, latency: float, key: str, uid: Optional[str]
) -> None:
    """The UID cell holds only a printed UID; the index has its own cell.

    Args:
        mode: ``baseline`` or ``tuning``.
        latency: Expected latency for the mode.
        key: Column prefix for the mode.
        uid: UID text, or None for output without a UID line.

    Returns:
        None.

    Raises:
        AssertionError: If a value differs.
    """
    info = {"cmd": {}}

    qt.parse_hipblaslt_output(_bench_output(uid, mode=mode), "cmd", info, mode)

    assert info["cmd"][f"{key}_latency(us)"] == latency
    assert info["cmd"][f"{key}_solution_uid"] == (uid or "")
    assert info["cmd"][f"{key}_solution_idx"] == "5"


def test_read_latency_us_reads_the_us_column_by_name() -> None:
    """``us`` is read by name, whatever columns follow it.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If another column is read.
    """
    assert qt.read_latency_us(_TUNING_HEADER, _TUNING_ROW) == 5.74693
    assert qt.read_latency_us(_TUNING_HEADER, _TUNING_ROW[: -len("0u3E")]) == 5.74693
    assert qt.read_latency_us(_BASELINE_HEADER, _BASELINE_ROW) == 3.5


@pytest.mark.parametrize(
    ("header", "row", "message"),
    [
        ("[0]:m,n,k", "1,2,3", "no 'us' column"),
        ("[0]:m,us", "1", "shorter than its header"),
        ("[0]:m,us", "1,fast", "could not convert"),
    ],
    ids=["no-us", "short-row", "not-a-number"],
)
def test_read_latency_us_rejects_a_row_it_cannot_read(header: str, row: str, message: str) -> None:
    """A header without ``us``, a short row or a non-number is a ``ValueError``.

    Args:
        header: CSV header line.
        row: CSV value line.
        message: Expected text of the error.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` matches.
    """
    with pytest.raises(ValueError, match=message):
        qt.read_latency_us(header, row)


def test_tuning_analysis_rejects_a_csv_with_solution_indices(tmp_path: Path) -> None:
    """A QuickTune CSV that recorded solution indices is rejected by name.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` names the old column.
    """
    path = Path(__file__).parent / "QuickTune" / "tuning_analysis.py"
    spec = importlib.util.spec_from_file_location("quicktune_tuning_analysis", path)
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    old = tmp_path / "old.csv"
    old.write_text("m,n,k,tuned_solution_idx\n16,16,16,5\n")
    new = tmp_path / "new.csv"
    new.write_text(
        "m,n,k,baseline_latency(us),baseline_solution_uid,tuned_latency(us),"
        "tuned_solution_uid,baseline/tuned\n16,16,16,2,0u1,1,0u2,200%\n"
    )

    with pytest.raises(ValueError, match="tuned_solution_idx"):
        analysis.load_tuning_results(str(old))
    loaded = analysis.load_tuning_results(str(new))[(16, 16, 16)]
    assert loaded["tuned_solution_uid"] == "0u2"
    assert loaded["tuned_solution_idx"] == ""


def test_parse_hipblaslt_output_reports_a_parse_error() -> None:
    """Unparseable output marks the index ``PARSE_ERROR``, the UID empty and the latency -1.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the failure is not recorded.
    """
    info = {"cmd": {}}

    qt.parse_hipblaslt_output("garbage", "cmd", info, "baseline")

    assert info["cmd"]["baseline_latency(us)"] == -1
    assert info["cmd"]["baseline_solution_uid"] == ""
    assert info["cmd"]["baseline_solution_idx"] == "PARSE_ERROR"
    assert info["cmd"]["status"] == "BASELINE_FAILED"


def test_parse_hipblaslt_output_reports_no_solution() -> None:
    """The bench's no-solution message is recorded in the index cell as ``NO_SOLUTION``.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the message is not recorded.
    """
    info = {"cmd": {}}

    qt.parse_hipblaslt_output("NO solution found!", "cmd", info, "baseline")

    assert info["cmd"]["baseline_solution_uid"] == ""
    assert info["cmd"]["baseline_solution_idx"] == "NO_SOLUTION"


@pytest.mark.parametrize(
    ("method", "selection"),
    [("index", "--solution_index 5"), ("uid", "--solution_uid 0u3E")],
)
def test_convert_command_drops_either_solution_selection(method: str, selection: str) -> None:
    """Re-running a logged command removes the old solution selection.

    Args:
        method: The logged ``--algo_method`` value.
        selection: The logged selection option.

    Returns:
        None.

    Raises:
        AssertionError: If the selection or algo method survives.
    """
    args = SimpleNamespace(requested_solution=4, cold_iters=1, iters=1, swizzleA=False)
    command = f"hipblaslt-bench -m 16 --algo_method {method} {selection}"

    converted = qt.convert_command(command, args, {command: {}}, "tuning")

    assert "--solution_index" not in converted
    assert "--solution_uid" not in converted
    assert f"--algo_method {method}" not in converted
    assert "--algo_method heuristic" in converted
    assert "--requested_solution 4" in converted


def test_convert_command_patterns_compile_without_warnings() -> None:
    """The ``re.sub`` patterns are raw strings, so Python 3.12 prints no ``SyntaxWarning``.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If compiling ``QuickTune/utils.py`` warns.
    """
    path = Path(__file__).parent / "QuickTune" / "utils.py"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compile(path.read_text(), str(path), "exec")


def test_convert_command_collapses_the_gaps_it_leaves() -> None:
    """Removing options mid-command leaves single spaces between the remaining tokens.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If a gap survives or two tokens are joined.
    """
    args = SimpleNamespace(requested_solution=4, cold_iters=1, iters=1, swizzleA=False)
    command = "hipblaslt-bench -m 16  --algo_method index --solution_index 5 -n 32"

    converted = qt.convert_command(command, args, {command: {}}, "tuning")

    assert converted.startswith("hipblaslt-bench -m 16 -n 32 --algo_method heuristic")
    assert "  " not in converted


def test_export_csv_keeps_the_index_out_of_the_uid_column(tmp_path: Path) -> None:
    """A run without a UID line leaves the UID cell empty in the exported CSV.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the index lands in a UID column or its own is missing.
    """
    cmd = "hipblaslt-bench -m 16 -n 16 -k 16\n"
    workload = tmp_path / "in.txt"
    workload.write_text(cmd)
    info = {cmd: {"m": 16, "n": 16, "k": 16}}
    qt.parse_hipblaslt_output(_bench_output(None, index=9), cmd, info, "baseline")
    qt.parse_hipblaslt_output(_bench_output(None, mode="tuning", index=9), cmd, info, "tuning")

    qt.export_csv(str(workload), info, SimpleNamespace(output_path=str(tmp_path)))

    with open(tmp_path / "tuning_result.csv") as f:
        (row,) = list(csv.DictReader(f))
    assert (row["baseline_solution_uid"], row["tuned_solution_uid"]) == ("", "")
    assert (row["baseline_solution_idx"], row["tuned_solution_idx"]) == ("9", "9")
