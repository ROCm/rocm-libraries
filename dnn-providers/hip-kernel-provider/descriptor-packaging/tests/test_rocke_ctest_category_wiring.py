# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Contracts for comprehensive-only rocKE CTest enrollment."""

import re
import subprocess
import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import pytest

_PROVIDER = Path(__file__).resolve().parents[2]
_PROVIDER_CMAKE = _PROVIDER / "src" / "CMakeLists.txt"
_ROCKE_CTEST_LISTS = _PROVIDER / "rocke" / "library" / "tests" / "ctest_lists.cmake"
_ROCKE_TEST_CMAKE = _PROVIDER / "rocke" / "platform" / "tests" / "cmake"
_ROCKE_INSTALLED_PYTEST_ENTRY = _ROCKE_TEST_CMAKE / "InstalledPytestEntry.cmake"
_ROCKE_INSTALLED_PYTEST_ENTRY_STAND_INS = (
    _ROCKE_TEST_CMAKE / "InstalledPytestEntryStandIns.cmake"
)
_ROCKE_TEST_TIMEOUTS = _ROCKE_TEST_CMAKE / "TestTimeouts.cmake"
_ROCKE_CATEGORIES = _PROVIDER / "ROCKE_ENGINE_test_categories_external.yaml"
_CATEGORY_PARSER = _PROVIDER.parents[1] / "shared/ctest/parse_ctest_categories.py"

_NEW_TESTS = {
    "rocke_library_runner_contract_pytest",
    "rocke_library_worker_integration_pytest",
    "rocke_library_counted_structural_gate",
    "rocke_library_counted_compiler_gate",
    "rocke_library_scalar_reduce_compiler_gate",
}


@dataclass(frozen=True)
class _Registration:
    """One test of the installed CTestTestfile rocKE writes, as ctest reads it."""

    command: tuple[str, ...]
    properties: dict[str, str]

    @property
    def labels(self) -> set[str]:
        return set(self.properties.get("LABELS", "").split(";"))

    @property
    def environment(self) -> list[str]:
        return self.properties.get("ENVIRONMENT", "").split(";")


# Evaluates rocke/library/tests/ctest_lists.cmake in CMake script mode with
# stand-ins for what rocke/platform/CMakeLists.txt defines before including it
# (rocKE's own stand-ins for the command pieces of its installed pytest entries,
# and its own CTest limits, from the files it keeps for them), writes the
# installed CTestTestfile text it builds, then reads that file back with
# add_test and set_tests_properties recording each call, one argument per
# field, so the test sees the registrations ctest would run whatever CMake
# function wrote them.
_REGISTRATION_SCRIPT = """
cmake_minimum_required(VERSION 3.19)
include("{entry_stand_ins}")
set(ROCKE_TEST_CTEST_REL "")
include("{test_timeouts}")
set(_ROCKE_LIBRARY_PYTHONPATH "tests/library")
set(_ROCKE_INSTALLED_CTEST_ENTRIES "")
include("{entry_module}")
include("{ctest_lists}")
file(WRITE "{ctest_file}" "${{_ROCKE_INSTALLED_CTEST_ENTRIES}}")

# Each recorder prints its call and arguments joined by the unit separator. It
# reads ARGV<n> one by one: ${{ARGV}} would split an argument that holds a list.
string(ASCII 31 _field)
function(add_test)
  set(_line "add_test")
  math(EXPR _last "${{ARGC}} - 1")
  foreach(_index RANGE ${{_last}})
    string(APPEND _line "${{_field}}${{ARGV${{_index}}}}")
  endforeach()
  message("${{_line}}")
endfunction()
function(set_tests_properties)
  set(_line "set_tests_properties")
  math(EXPR _last "${{ARGC}} - 1")
  foreach(_index RANGE ${{_last}})
    string(APPEND _line "${{_field}}${{ARGV${{_index}}}}")
  endforeach()
  message("${{_line}}")
endfunction()
set(_rocke_compiler_tool_environment "")
set(_rocke_compiler_requirement_environment "")
include("{ctest_file}")
"""


def _installed_registrations(cmake: str, scratch: Path) -> dict[str, _Registration]:
    """Map each test name rocKE's library lists register to its registration."""
    script = scratch / "registrations.cmake"
    script.write_text(
        _REGISTRATION_SCRIPT.format(
            entry_stand_ins=_ROCKE_INSTALLED_PYTEST_ENTRY_STAND_INS.as_posix(),
            test_timeouts=_ROCKE_TEST_TIMEOUTS.as_posix(),
            entry_module=_ROCKE_INSTALLED_PYTEST_ENTRY.as_posix(),
            ctest_lists=_ROCKE_CTEST_LISTS.as_posix(),
            ctest_file=(scratch / "CTestTestfile.cmake").as_posix(),
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [cmake, "-P", str(script)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    commands: dict[str, tuple[str, ...]] = {}
    properties: dict[str, dict[str, str]] = {}
    for line in result.stderr.splitlines():
        call, *arguments = line.split("\x1f")
        if call == "add_test":
            name, *command = arguments
            assert name not in commands, f"{name} is registered twice"
            commands[name] = tuple(command)
        elif call == "set_tests_properties":
            split = arguments.index("PROPERTIES")
            pairs = arguments[split + 1 :]
            for name in arguments[:split]:
                # ctest honours the last value of each property.
                properties.setdefault(name, {}).update(zip(pairs[::2], pairs[1::2]))
    return {
        name: _Registration(command, properties.get(name, {}))
        for name, command in commands.items()
    }


def _late_staging_block() -> str:
    text = _PROVIDER_CMAKE.read_text(encoding="utf-8")
    start = text.index("# Label what was just folded in")
    end = text.index("# Install the ctest files", start)
    return text[start:end]


def test_late_staging_drain_applies_provider_and_rocke_categories():
    block = _late_staging_block()
    assert '"${HIPKERNELPROVIDER_CTEST_CATEGORIES_YAML}"' in block
    assert '"${ROCKE_ENGINE_CTEST_CATEGORIES_YAML}"' in block
    assert block.count("apply_ctest_category_labels(") == 2


def test_category_parser_assigns_comprehensive_only(tmp_path):
    if not _CATEGORY_PARSER.is_file():
        pytest.skip("shared CTest category parser is unavailable")
    pytest.importorskip("yaml", reason="the shared category parser needs PyYAML")
    ctests = tmp_path / "CTestTestfile.cmake"
    ctests.write_text(
        "".join(f"add_test({name} python)\n" for name in sorted(_NEW_TESTS)),
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(_CATEGORY_PARSER), str(_ROCKE_CATEGORIES), str(ctests)],
        check=True,
        capture_output=True,
        text=True,
    )
    labels = {
        name: set(value.split(";"))
        for name, value in re.findall(
            r'set_tests_properties\("([^"]+)" PROPERTIES LABELS "([^"]*)"\)',
            result.stdout,
        )
    }
    assert set(labels) == _NEW_TESTS
    for name in _NEW_TESTS:
        assert {"comprehensive", "full"} <= labels[name]
        assert not {"quick", "standard"} & labels[name]


def test_new_tests_are_registered_outside_fast_ci_tiers(cmake, tmp_path):
    registrations = _installed_registrations(cmake, tmp_path)
    categories = _ROCKE_CATEGORIES.read_text(encoding="utf-8")

    # Fast counted/resource contracts remain source-runner coverage rather than
    # increasing the existing quick attention CTest.
    for name, registration in registrations.items():
        arguments = registration.command
        for module in (
            "test_attention_bwd_counted_sync.py",
            "test_attention_bwd_resources.py",
        ):
            assert not any(module in argument for argument in arguments), name
        marker_selections = list(pairwise(arguments))
        assert ("-m", "not compiler_integration") not in marker_selections, name

    # Fallback labels and YAML categories both keep the new entries away from
    # quick/standard pre-merge and post-merge selection.
    for name in _NEW_TESTS:
        assert name in registrations, f"{name} is not registered"
        assert categories.count(f'"{name}"') == 1
        labels = registrations[name].labels
        assert {"comprehensive", "full"} <= labels, name
        assert not {"quick", "standard"} & labels, name

    # The compiler gate inspects ISA through the staged probe and never pins
    # COMGR; no registration pins it.
    compiler_gate = registrations["rocke_library_counted_compiler_gate"].environment
    assert "ROCKE_BWD_NO_COMGR_PIN=" in compiler_gate
    probe = [
        entry for entry in compiler_gate if entry.startswith("ROCKE_ISA_INSPECT_PROBE=")
    ]
    assert len(probe) == 1 and probe[0] != "ROCKE_ISA_INSPECT_PROBE="
    for name, registration in registrations.items():
        assert "ROCKE_BWD_NO_COMGR_PIN=1" not in registration.environment, name
