# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for QuickTune's parsing of hipblaslt-bench output."""

from __future__ import annotations

import importlib.util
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

_ROW = "N,N,1,16,16,16,100.0,2.5,3.5"


def _bench_output(uid: Optional[str], index: int = 5) -> str:
    """Make hipblaslt-bench output with the solution lines after the value row.

    Args:
        uid: SolutionUID text, or None when the library prints no UID line.
        index: Solution index.

    Returns:
        Output text ending in a newline, as the bench prints it.

    Raises:
        None.
    """
    lines = ["header", "transA,transB,batch_count,m,n,k,gflops,tuned_us,baseline_us", _ROW]
    lines.append(f"    --Solution index: {index}")
    if uid is not None:
        lines.append(f"    --Solution UID:   {uid}")
    lines += ["    --Solution name:  s", "    --kernel name:    k", ""]
    return "\n".join(lines)


def test_find_solution_block_prefers_the_uid_line() -> None:
    """The identity is the UID when the bench prints one.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the row or identity differs.
    """
    row, identity = qt.find_solution_block(_bench_output("0u3E").split("\n"))

    assert row == _ROW
    assert identity == "0u3E"


def test_find_solution_block_falls_back_to_the_index() -> None:
    """Without a UID line the identity is the solution index.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the identity is not the index.
    """
    assert qt.find_solution_block(_bench_output(None, index=9).split("\n")) == (_ROW, "9")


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
    [("baseline", 3.5, "baseline"), ("tuning", 2.5, "tuned")],
)
@pytest.mark.parametrize("uid", ["0u3E", None])
def test_parse_hipblaslt_output_reads_latency_and_solution(
    mode: str, latency: float, key: str, uid: Optional[str]
) -> None:
    """Latency and solution identity are read with or without a UID line.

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

    qt.parse_hipblaslt_output(_bench_output(uid), "cmd", info, mode)

    assert info["cmd"][f"{key}_latency(us)"] == latency
    assert info["cmd"][f"{key}_solution_idx"] == (uid or "5")


def test_parse_hipblaslt_output_reports_a_parse_error() -> None:
    """Unparseable output marks the solution ``PARSE_ERROR`` and the latency -1.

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
    assert info["cmd"]["baseline_solution_idx"] == "PARSE_ERROR"
    assert info["cmd"]["status"] == "BASELINE_FAILED"


def test_parse_hipblaslt_output_reports_no_solution() -> None:
    """The bench's no-solution message is recorded as ``NO_SOLUTION``.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the message is not recorded.
    """
    info = {"cmd": {}}

    qt.parse_hipblaslt_output("NO solution found!", "cmd", info, "baseline")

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
