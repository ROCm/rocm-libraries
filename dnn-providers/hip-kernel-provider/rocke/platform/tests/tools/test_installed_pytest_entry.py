# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rocke_installed_pytest_entry writes the one shape of an installed pytest entry.

The function lives in tests/cmake/InstalledPytestEntry.cmake. These tests run it
in CMake's script mode with the stand-in command pieces of
tests/cmake/InstalledPytestEntryStandIns.cmake, so they need cmake but no
configure.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "cmake" / "InstalledPytestEntry.cmake"
STAND_INS = MODULE.with_name("InstalledPytestEntryStandIns.cmake")

pytestmark = pytest.mark.skipif(
    shutil.which("cmake") is None, reason="needs cmake on PATH"
)

# The command pieces the module reads, which platform/CMakeLists.txt defines.
_PIECE_NAMES = (
    "_ROCKE_INSTALLED_PYTEST",
    "_ROCKE_INSTALLED_PYTEST_WORKERS",
    "_ROCKE_INSTALLED_PYTEST_DEFAULT_WORKER_COUNT",
    "_ROCKE_INSTALLED_PYTEST_GPU_TEST_POLICY",
    "_ROCKE_INSTALLED_PYTEST_GPU_TEST_LIMIT",
    "_ROCKE_INSTALLED_GPU_RESOURCE_LOCK",
)


def _run(
    call: str, scratch: Path, piece_overrides: str = ""
) -> subprocess.CompletedProcess:
    """Run ``call`` (a rocke_installed_pytest_entry call that sets ``entry``)
    in script mode, printing ``entry`` to stderr. The stand-in command pieces
    come first, then ``piece_overrides``, CMake that changes them."""
    script = scratch / "entry.cmake"
    script.write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        f'include("{STAND_INS.as_posix()}")\n{piece_overrides}\n'
        f'include("{MODULE.as_posix()}")\n{call}\nmessage("${{entry}}")\n'
    )
    return subprocess.run(
        ["cmake", "-P", str(script)], capture_output=True, text=True, check=False
    )


def test_an_entry_has_the_shared_command_its_properties_and_quoted_arguments(
    tmp_path,
):
    result = _run(
        "rocke_installed_pytest_entry(entry rocke_x_pytest WORKERS GPU\n"
        "  TESTS a.py dir/b.py::test_c\n"
        '  ARGUMENTS -m "not exhaustive" -v\n'
        "  LABELS ckc python gpu\n"
        '  ENVIRONMENT "PYTHONPATH=lib"\n'
        "  TIMEOUT 1800)",
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr.strip("\n").splitlines() == [
        (
            'add_test(rocke_x_pytest python -m pytest -p shard -p workers 4 "a.py" '
            '"dir/b.py::test_c" "-m" "not exhaustive" "-v" '
            "--timeout=120 -p gpu_policy)"
        ),
        "set_tests_properties(rocke_x_pytest PROPERTIES",
        '  LABELS "ckc;python;gpu"',
        '  ENVIRONMENT "PYTHONPATH=lib"',
        "  RESOURCE_LOCK rocke_gpu",
        "  TIMEOUT 1800)",
    ]


def test_an_entry_with_its_own_gpu_test_limit_ends_with_the_gpu_policy_alone(
    tmp_path,
):
    result = _run(
        "rocke_installed_pytest_entry(entry rocke_x_pytest GPU_OWN_TEST_LIMIT\n"
        "  PYTEST_CONFIG tests/pytest.ini\n"
        "  TESTS dir ARGUMENTS --timeout=60 -m gpu\n"
        "  LABELS ckc gpu ENVIRONMENT PYTHONPATH=lib TIMEOUT 1800\n"
        "  SKIP_RETURN_CODE 77)",
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr.strip("\n").splitlines() == [
        (
            'add_test(rocke_x_pytest python -m pytest -p shard -c "tests/pytest.ini" '
            '"dir" "--timeout=60" "-m" "gpu" -p gpu_policy)'
        ),
        "set_tests_properties(rocke_x_pytest PROPERTIES",
        '  LABELS "ckc;gpu"',
        '  ENVIRONMENT "PYTHONPATH=lib"',
        "  SKIP_RETURN_CODE 77",
        "  RESOURCE_LOCK rocke_gpu",
        "  TIMEOUT 1800)",
    ]


@pytest.mark.parametrize(
    ("options", "refusal"),
    [
        (
            "GPU GPU_OWN_TEST_LIMIT ARGUMENTS --timeout=60",
            "give GPU or GPU_OWN_TEST_LIMIT, not both",
        ),
        (
            "GPU_OWN_TEST_LIMIT ARGUMENTS -v",
            (
                "GPU_OWN_TEST_LIMIT needs the entry's --timeout=<seconds> in "
                "ARGUMENTS; without one, give GPU"
            ),
        ),
    ],
    ids=["both-gpu-options", "own-limit-without-timeout"],
)
def test_a_contradictory_gpu_test_limit_stops_the_configure(tmp_path, options, refusal):
    result = _run(
        f"rocke_installed_pytest_entry(entry rocke_x_pytest TESTS a.py {options}\n"
        "  LABELS ckc ENVIRONMENT A=1 TIMEOUT 9)",
        tmp_path,
    )
    assert result.returncode != 0
    assert f"rocke_installed_pytest_entry(rocke_x_pytest): {refusal}" in " ".join(
        result.stderr.split()
    )


def test_a_worker_count_follows_the_worker_plugin(tmp_path):
    result = _run(
        "rocke_installed_pytest_entry(entry rocke_x_pytest WORKERS WORKER_COUNT 8\n"
        "  TESTS a.py LABELS ckc ENVIRONMENT A=1 TIMEOUT 9)",
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr.splitlines()[0] == (
        'add_test(rocke_x_pytest python -m pytest -p shard -p workers 8 "a.py")'
    )


@pytest.mark.parametrize(
    ("options", "refusal"),
    [
        ("WORKER_COUNT 8", "WORKER_COUNT 8 needs WORKERS"),
        ("WORKERS WORKER_COUNT", "WORKER_COUNT needs a value"),
        *(
            (
                f"WORKERS WORKER_COUNT {count}",
                f"WORKER_COUNT={count}, expected a whole number of at least 2",
            )
            for count in ("1", "0", "08", "eight")
        ),
    ],
    ids=["without-workers", "without-a-value", "one", "zero", "leading-zero", "word"],
)
def test_a_worker_count_it_cannot_run_stops_the_configure(tmp_path, options, refusal):
    result = _run(
        f"rocke_installed_pytest_entry(entry rocke_x_pytest {options}\n"
        "  TESTS a.py LABELS ckc ENVIRONMENT A=1 TIMEOUT 9)",
        tmp_path,
    )
    assert result.returncode != 0
    assert f"rocke_installed_pytest_entry(rocke_x_pytest): {refusal}" in " ".join(
        result.stderr.split()
    )


@pytest.mark.parametrize("piece", _PIECE_NAMES)
def test_a_command_piece_the_includer_did_not_define_stops_the_configure(
    tmp_path, piece
):
    """An includer that misses a piece fails naming it, whatever the entry
    uses: the default worker count of an entry without WORKERS included."""
    result = _run(
        "rocke_installed_pytest_entry(entry rocke_x_pytest\n"
        "  TESTS a.py LABELS ckc ENVIRONMENT A=1 TIMEOUT 9)",
        tmp_path,
        piece_overrides=f"unset({piece})",
    )
    assert result.returncode != 0
    assert (
        f"rocke_installed_pytest_entry(rocke_x_pytest): {piece} not defined; the "
        "including project defines the command pieces this module reads"
    ) in " ".join(result.stderr.split())


@pytest.mark.parametrize("count", ["", "1"], ids=["empty", "one"])
def test_a_default_worker_count_it_cannot_run_stops_the_configure(tmp_path, count):
    """An entry never loses its workers to a default worker count it cannot
    run."""
    result = _run(
        "rocke_installed_pytest_entry(entry rocke_x_pytest WORKERS\n"
        "  TESTS a.py LABELS ckc ENVIRONMENT A=1 TIMEOUT 9)",
        tmp_path,
        piece_overrides=f'set(_ROCKE_INSTALLED_PYTEST_DEFAULT_WORKER_COUNT "{count}")',
    )
    assert result.returncode != 0
    assert (
        "rocke_installed_pytest_entry(rocke_x_pytest): "
        f"_ROCKE_INSTALLED_PYTEST_DEFAULT_WORKER_COUNT={count}, expected a whole "
        "number of at least 2"
    ) in " ".join(result.stderr.split())


def test_the_compiler_options_extend_the_entrys_environment_list(tmp_path):
    result = _run(
        "rocke_installed_pytest_entry(entry rocke_x_pytest\n"
        "  COMPILER_TOOLS COMPILER_REQUIREMENT\n"
        "  TESTS a.py LABELS ckc ENVIRONMENT PYTHONPATH=lib TIMEOUT 900)",
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    assert lines[:4] == [
        'set(_rocke_x_pytest_environment "PYTHONPATH=lib")',
        "list(APPEND _rocke_x_pytest_environment",
        "     ${_rocke_compiler_tool_environment}",
        "     ${_rocke_compiler_requirement_environment})",
    ]
    assert '  ENVIRONMENT "${_rocke_x_pytest_environment}"' in lines


def test_a_test_path_listed_twice_stops_the_configure(tmp_path):
    result = _run(
        "rocke_installed_pytest_entry(entry rocke_x_pytest\n"
        "  TESTS a.py b.py a.py c.py b.py\n"
        "  LABELS ckc ENVIRONMENT PYTHONPATH=lib TIMEOUT 900)",
        tmp_path,
    )
    assert result.returncode != 0
    message = " ".join(result.stderr.split())
    assert (
        "rocke_installed_pytest_entry(rocke_x_pytest): TESTS lists a.py, b.py "
        "more than once; list each path once"
    ) in message


@pytest.mark.parametrize("missing", ["LABELS", "ENVIRONMENT", "TIMEOUT"])
def test_an_entry_without_a_required_property_stops_the_configure(tmp_path, missing):
    given = {
        "LABELS": "LABELS ckc",
        "ENVIRONMENT": "ENVIRONMENT A=1",
        "TIMEOUT": "TIMEOUT 9",
    }
    del given[missing]
    result = _run(
        f"rocke_installed_pytest_entry(entry rocke_x_pytest TESTS a.py "
        f"{' '.join(given.values())})",
        tmp_path,
    )
    assert result.returncode != 0
    assert f"rocke_x_pytest): {missing} is required" in " ".join(result.stderr.split())


def test_an_unknown_argument_stops_the_configure(tmp_path):
    result = _run(
        "rocke_installed_pytest_entry(entry rocke_x_pytest TESTS a.py "
        "LABELS ckc ENVIRONMENT A=1 TIMEOUT 9 WILL_FAIL ON)",
        tmp_path,
    )
    assert result.returncode != 0
    assert "rocke_x_pytest): unknown arguments WILL_FAIL;ON" in " ".join(
        result.stderr.split()
    )
