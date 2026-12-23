# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tooling that drives hipblaslt-bench must select and report solutions by SolutionUID."""

import argparse
import importlib.util
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

from tensilelite import ExperimentalLibrary as EL

pytestmark = pytest.mark.unit

_GENERATOR = "tensilelite.Utilities.tensile_generator.tensile_config_generator"

_BENCH_LINE = (
    "hipblaslt-bench --api_method cpp -m 16 -n 16 -k 16 --lda 16 --ldb 16 --ldc 16 --ldd 16 "
    "--stride_a 256 --stride_b 256 --stride_c 256 --stride_d 256 --alpha 1 --beta 0 "
    "--transA N --transB N --batch_count 1 --scaleA 0 --scaleB 0 "
    "--a_type f16_r --b_type f16_r --c_type f16_r --d_type f16_r --scale_type f32_r "
    "--bias_type f16_r --compute_type f32_r --algo_method {method} {option} {value} "
    "--activation_type none"
)


@pytest.fixture
def bench_pattern() -> "re.Pattern[str]":
    """Compile the generator's bench-line pattern from its source.

    The generator is a script that reads GPU state and ``sys.argv`` when imported, so
    the pattern definitions are executed on their own.

    Args:
        None.

    Returns:
        The compiled pattern for a bench line without a bias vector.

    Raises:
        AssertionError: If the pattern definitions are not found in the source.
    """
    source = Path(importlib.util.find_spec(_GENERATOR).origin).read_text()
    start = source.index("HIPBLASLT_BENCH_BASE = (")
    end_marker = "HIPBLASLT_BENCH_RE = build_pattern()"
    assert end_marker in source
    namespace: Dict[str, object] = {}
    exec(source[start : source.index(end_marker) + len(end_marker)], namespace)  # noqa: S102
    return re.compile(namespace["HIPBLASLT_BENCH_RE"])


@pytest.mark.parametrize(
    ("method", "option", "value"),
    [
        ("index", "--solution_index", "12"),
        ("uid", "--solution_uid", "0u3E"),
        ("uid", "--solution_uid", "0"),
    ],
)
def test_config_generator_parses_index_and_uid_bench_lines(
    bench_pattern: "re.Pattern[str]", method: str, option: str, value: str
) -> None:
    """A logged bench line parses whether it selects by index or by UID.

    Args:
        bench_pattern: Compiled bench-line pattern.
        method: ``--algo_method`` value.
        option: Solution selection option.
        value: Solution selection value.

    Returns:
        None.

    Raises:
        AssertionError: If the line does not match or the fields are wrong.
    """
    match = bench_pattern.search(_BENCH_LINE.format(method=method, option=option, value=value))

    assert match is not None
    assert match.group("ALGO_METHOD").strip() == method
    assert match.group("SOLUTION_ID").strip() == value
    assert match.group("ACTIVATION_TYPE").strip() == "none"


@pytest.mark.parametrize(
    ("text", "expected"),
    [("0", 0), ("0u3E", 200), ("0U3E", 200)],
)
def test_parse_solution_uid_argument_accepts_canonical_text_and_zero(
    text: str, expected: int
) -> None:
    """The bench command line accepts canonical UID text and the bare zero.

    Args:
        text: Command-line value.
        expected: Decoded UID.

    Returns:
        None.

    Raises:
        AssertionError: If the decoded value differs.
    """
    assert EL.parse_solution_uid_argument(text) == expected


@pytest.mark.parametrize("text", ["7", "0u00", "0u+", "", "0uLygHa16AHYG", "0u0", "0U0"])
def test_parse_solution_uid_argument_rejects_malformed_text(text: str) -> None:
    """Plain numbers, padded, non-base62, empty and overflowing text, and ``0u0``, are rejected.

    Args:
        text: Malformed command-line value.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    with pytest.raises(ValueError):
        EL.parse_solution_uid_argument(text)


def _capture_run_command(
    monkeypatch: pytest.MonkeyPatch, output: str = ""
) -> List[Tuple[List[str], Optional[Dict[str, str]]]]:
    """Replace ``run_command`` with a recorder.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        output: Output the fake command returns.

    Returns:
        List that receives ``(command, env_overrides)`` for each call.

    Raises:
        None.
    """
    calls: List[Tuple[List[str], Optional[Dict[str, str]]]] = []

    def _fake(cmd, *, env_overrides=None, **_kwargs):
        calls.append((list(cmd), env_overrides))
        return 0, output

    monkeypatch.setattr(EL, "run_command", _fake)
    return calls


@pytest.fixture
def library_dir(tmp_path: Path) -> str:
    """Make a minimal per-arch library directory.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        Path of the directory holding the master lazy file.

    Raises:
        None.
    """
    arch_dir = tmp_path / "library" / "gfx950"
    arch_dir.mkdir(parents=True)
    (arch_dir / "TensileLibrary_lazy_gfx950.dat").write_bytes(b"")
    return str(arch_dir)


def _bench_args(lib: str, **overrides: object) -> argparse.Namespace:
    """Make the namespace ``cmd_bench`` and ``cmd_find_index`` read.

    Args:
        lib: Library directory.
        **overrides: Values that replace the defaults.

    Returns:
        Parsed-argument stand-in.

    Raises:
        None.
    """
    values = dict(
        lib=lib,
        arch="gfx950",
        bench="hipblaslt-bench",
        solution_uid=200,
        extra=["--", "-m", "16"],
        dry_run=False,
        verbose=False,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_cmd_bench_selects_the_solution_by_uid(
    monkeypatch: pytest.MonkeyPatch, library_dir: str
) -> None:
    """``bench`` runs ``--algo_method uid`` with the canonical UID text.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        library_dir: Library directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the command is not UID based.
    """
    calls = _capture_run_command(monkeypatch)

    assert EL.cmd_bench(_bench_args(library_dir)) == 0

    cmd, env = calls[0]
    assert cmd == ["hipblaslt-bench", "--algo_method", "uid", "--solution_uid", "0u3E", "-m", "16"]
    assert env is not None and "HIPBLASLT_TENSILE_LIBPATH" in env


def test_cmd_bench_dry_run_does_not_need_a_built_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dry run prints the UID command without requiring the library to exist.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the dry run fails.
    """
    _capture_run_command(monkeypatch)

    assert EL.cmd_bench(_bench_args("/does/not/exist", dry_run=True)) == 0


def test_cmd_find_index_lists_only_uid_lines(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, library_dir: str
) -> None:
    """``find-index`` reports the ``--Solution UID:`` lines of the bench output.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        capsys: Pytest output capture fixture.
        library_dir: Library directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If an index line is listed or a UID line is missing.
    """
    output = (
        "    --Solution index: 5\n"
        "    --Solution UID:   0u3E\n"
        "    --Solution name:  s\n"
        "    --kernel name:    k\n"
    )
    calls = _capture_run_command(monkeypatch, output=output)

    assert EL.cmd_find_index(_bench_args(library_dir)) == 0

    cmd, _ = calls[0]
    assert cmd == ["hipblaslt-bench", "--algo_method", "all", "--print_kernel_info", "-m", "16"]
    listed = capsys.readouterr().out.split("Candidate solution lines:")[1]
    assert "--Solution UID:   0u3E" in listed
    assert "--Solution index" not in listed


def test_cmd_find_index_reports_when_no_uid_is_printed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, library_dir: str
) -> None:
    """Output without a UID line says so instead of listing nothing.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        capsys: Pytest output capture fixture.
        library_dir: Library directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the hint is missing.
    """
    _capture_run_command(monkeypatch, output="    --Solution index: 5\n")

    assert EL.cmd_find_index(_bench_args(library_dir)) == 0

    assert "could not parse solution UIDs" in capsys.readouterr().out


def test_cmd_find_index_prints_a_command_that_prints_uids(
    capsys: pytest.CaptureFixture, library_dir: str
) -> None:
    """Without ``--bench`` the printed command carries ``--print_kernel_info``.

    Args:
        capsys: Pytest output capture fixture.
        library_dir: Library directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the flag is missing.
    """
    assert EL.cmd_find_index(_bench_args(library_dir, bench=None)) == 0

    assert "hipblaslt-bench --algo_method all --print_kernel_info -m 16" in capsys.readouterr().out


def test_bench_command_parses_the_solution_uid_option() -> None:
    """``bench --solution-uid`` is parsed to the integer UID.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the parsed UID differs.
    """
    args = EL.build_parser().parse_args(
        ["bench", "--lib", "build", "--bench", "b", "--solution-uid", "0u3E", "--", "-m", "16"]
    )

    assert args.solution_uid == 200


def test_bench_command_rejects_a_malformed_solution_uid(capsys: pytest.CaptureFixture) -> None:
    """``bench --solution-uid`` with an index-style value exits with a usage error.

    Args:
        capsys: Pytest capture fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the parser does not exit.
    """
    with pytest.raises(SystemExit):
        EL.build_parser().parse_args(["bench", "--lib", "build", "--bench", "b", "--solution-uid", "7"])

    assert "solution-uid" in capsys.readouterr().err
