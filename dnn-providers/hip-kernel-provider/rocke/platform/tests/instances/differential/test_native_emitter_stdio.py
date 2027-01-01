# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Every native parity emitter puts its stdio in binary mode before it prints.

The differential gates hash an emitter's stdout bytes against the Python
emitter's, which run_emit writes with LF line ends on every OS. Windows writes
each LF through a text-mode stdout as CRLF, so a native emitter that skipped
``rocke_parity_stdio_binary()`` (``parity_stdio.h``) would disagree with its
Python twin there and nowhere else (rocke_coalesced_loader_async_refusals once
failed that way). Linux cannot show the difference by running an emitter, so
this reads each emitter's source: it includes the header and its main calls the
helper as its first statement, before anything can be written (an emitter that
reuses another's main by including it is checked through that one). A CMake target
that compiles an emitter (an ``*_emit.c`` source, or a source that includes one)
from outside the header's directory names that directory,
``ROCKE_PARITY_STDIO_DIR``, in its include directories, or its build cannot find
the header; a target whose sources sit beside the header finds it without.

Source-tree only: the installed test tree leaves the C emitters out.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_diff

INCLUDE_LINE = f'#include "{run_diff.PARITY_STDIO_HEADER.name}"'
MAIN_OPENS_WITH_STDIO_SETUP = re.compile(
    r"^int main\([^)]*\)\s*\{\s*rocke_parity_stdio_binary\(\);", re.MULTILINE
)
_DEFINES_MAIN = re.compile(r"^int main\(", re.MULTILINE)
_INCLUDED_EMITTER = re.compile(
    r'^[ \t]*#[ \t]*include[ \t]+"([^"]*_emit\.c)"', re.MULTILINE
)


def _main_source(source: Path) -> Path:
    """The emitter whose main ``source`` runs: itself, or, for an emitter that
    defines no main and includes one other emitter (to reuse its main with
    another config table), that emitter's."""
    text = source.read_text(encoding="utf-8")
    if _DEFINES_MAIN.search(text):
        return source
    included = _INCLUDED_EMITTER.findall(text)
    assert len(included) == 1, (
        f"{source.name} defines no main and includes {included}, expected one "
        "emitter whose main it runs"
    )
    return _main_source(source.parent / included[0])


def _native_emitters() -> list[Path]:
    """The C emitters run_diff compiles: the platform's, and the library's when
    this copy of the tree has them."""
    directories = [run_diff.PARITY]
    if run_diff.LIB_PARITY.is_dir():
        directories.append(run_diff.LIB_PARITY)
    return [
        source
        for directory in directories
        for source in sorted(directory.glob("*_emit.c"))
    ]


NATIVE_EMITTERS = _native_emitters()


def test_the_platform_has_native_emitters_to_check():
    assert any(source.parent == run_diff.PARITY for source in NATIVE_EMITTERS), (
        f"no *_emit.c under {run_diff.PARITY}: the check below would pass "
        "without reading any emitter"
    )


@pytest.mark.parametrize(
    "source",
    NATIVE_EMITTERS,
    ids=[
        source.relative_to(run_diff.ROCKE.parent).as_posix()
        for source in NATIVE_EMITTERS
    ],
)
def test_main_sets_binary_stdio_before_printing(source: Path):
    text = source.read_text(encoding="utf-8")
    assert INCLUDE_LINE in text.splitlines(), (
        f"{source.name} does not include {run_diff.PARITY_STDIO_HEADER.name}; add "
        f"{INCLUDE_LINE} beside its rocke/ includes"
    )
    main_source = _main_source(source)
    assert MAIN_OPENS_WITH_STDIO_SETUP.search(
        main_source.read_text(encoding="utf-8")
    ), (
        f"{source.name}'s main (in {main_source.name}) does not call "
        "rocke_parity_stdio_binary() first; make it main's first statement, so "
        "Windows prints the engine's LF line ends unchanged"
    )


STDIO_DIR_VARIABLE = "${ROCKE_PARITY_STDIO_DIR}"
# A CMake string is kept whole, so a "#" inside one does not start a comment.
_CMAKE_STRING_OR_COMMENT = re.compile(r'"(?:\\.|[^"\\])*"|#[^\n]*')
_ADD_EXECUTABLE = re.compile(
    r"\badd_executable\s*\(\s*([^\s)]+)([^)]*)\)", re.IGNORECASE
)
_ADD_EXECUTABLE_KEYWORDS = frozenset({"WIN32", "MACOSX_BUNDLE", "EXCLUDE_FROM_ALL"})
_INCLUDES_AN_EMITTER = re.compile(
    r'^[ \t]*#[ \t]*include[ \t]+"[^"]*_emit\.c"', re.MULTILINE
)


def _cmake_code(cmake_text: str) -> str:
    """The CMake text with its comments removed, so a commented-out call or
    argument does not count."""
    return _CMAKE_STRING_OR_COMMENT.sub(
        lambda match: match.group(0) if match.group(0).startswith('"') else "",
        cmake_text,
    )


def _source_directory(cmake_file: Path) -> Path:
    """Where a CMake file's relative source paths resolve: its own directory,
    or for a fragment under ``<dir>/cmake/`` the ``<dir>`` whose CMakeLists.txt
    include()s it."""
    if cmake_file.name != "CMakeLists.txt" and cmake_file.parent.name == "cmake":
        return cmake_file.parent.parent
    return cmake_file.parent


def _compiles_an_emitter(source: Path) -> bool:
    return source.name.endswith("_emit.c") or bool(
        _INCLUDES_AN_EMITTER.search(source.read_text(encoding="utf-8"))
    )


class _EmitterTarget(NamedTuple):
    name: str
    sources: list[Path]

    @property
    def needs_stdio_dir(self) -> bool:
        """A quoted include looks in the including file's own directory first,
        so only a target with a source outside the header's directory needs it
        on the include path."""
        header_directory = run_diff.PARITY_STDIO_HEADER.parent.resolve()
        return any(
            source.resolve().parent != header_directory for source in self.sources
        )


def _emitter_targets(
    cmake_code: str, source_directory: Path
) -> Iterator[_EmitterTarget]:
    """The add_executable targets whose literal sources compile an emitter. A
    source spelled with a variable or generator expression cannot be read here
    and is passed over; a literal source that does not exist fails, so a wrong
    source directory cannot hide a target."""
    for target, arguments in _ADD_EXECUTABLE.findall(cmake_code):
        sources = [
            Path(argument.strip('"'))
            for argument in arguments.split()
            if argument not in _ADD_EXECUTABLE_KEYWORDS and "$" not in argument
        ]
        for relative_source in sources:
            source = source_directory / relative_source
            assert source.is_file(), (
                f"add_executable({target}) names {relative_source}, which is not "
                f"under {source_directory}"
            )
        resolved_sources = [source_directory / source for source in sources]
        if any(_compiles_an_emitter(source) for source in resolved_sources):
            yield _EmitterTarget(target, resolved_sources)


def _include_directories(cmake_code: str, target: str) -> str:
    """The arguments of every target_include_directories call on ``target``."""
    calls = re.findall(
        rf"\btarget_include_directories\s*\(\s*{re.escape(target)}\s([^)]*)\)",
        cmake_code,
        re.IGNORECASE,
    )
    return " ".join(calls)


def _targets_without_stdio_dir(cmake_code: str, source_directory: Path) -> list[str]:
    return [
        target.name
        for target in _emitter_targets(cmake_code, source_directory)
        if target.needs_stdio_dir
        and STDIO_DIR_VARIABLE not in _include_directories(cmake_code, target.name)
    ]


class _CmakeFile(NamedTuple):
    path: Path
    code: str  # comments removed
    source_directory: Path


def _cmake_files() -> list[_CmakeFile]:
    """Every CMake file of the platform and, when this copy has it, the library."""
    roots = [run_diff.ROCKE]
    if run_diff.LIB_ROOT.is_dir():
        roots.append(run_diff.LIB_ROOT)
    return [
        _CmakeFile(
            path,
            _cmake_code(path.read_text(encoding="utf-8")),
            _source_directory(path),
        )
        for root in roots
        for pattern in ("CMakeLists.txt", "*.cmake")
        for path in sorted(root.rglob(pattern))
        if not any(
            part.startswith(("build", "_deps", "."))
            for part in path.relative_to(root).parts
        )
    ]


def _emitter_targets_by_file() -> dict[_CmakeFile, list[_EmitterTarget]]:
    targets_by_file = {
        cmake_file: list(_emitter_targets(cmake_file.code, cmake_file.source_directory))
        for cmake_file in _cmake_files()
    }
    return {
        cmake_file: targets
        for cmake_file, targets in targets_by_file.items()
        if targets
    }


def test_every_emitter_target_has_the_stdio_header_on_its_include_path():
    targets_by_file = _emitter_targets_by_file()
    assert targets_by_file, (
        "no CMake target compiles a native emitter: the include-path check would "
        "pass without reading any target"
    )
    missing = {
        cmake_file.path.relative_to(run_diff.ROCKE.parent).as_posix(): targets
        for cmake_file in targets_by_file
        if (
            targets := _targets_without_stdio_dir(
                cmake_file.code, cmake_file.source_directory
            )
        )
    }
    assert not missing, (
        f"these targets compile a native emitter, which includes "
        f"{run_diff.PARITY_STDIO_HEADER.name}, but do not name {STDIO_DIR_VARIABLE} "
        f"in target_include_directories: {missing}"
    )


def test_the_include_path_check_reports_a_target_without_the_stdio_dir():
    for cmake_file, targets in _emitter_targets_by_file().items():
        code_without_dir = cmake_file.code.replace(f'"{STDIO_DIR_VARIABLE}"', "")
        reported = _targets_without_stdio_dir(
            code_without_dir, cmake_file.source_directory
        )
        expected = [target.name for target in targets if target.needs_stdio_dir]
        assert reported == expected, cmake_file.path
