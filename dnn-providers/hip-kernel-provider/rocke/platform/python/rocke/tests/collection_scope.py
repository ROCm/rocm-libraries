# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Which Python files a pytest process collects when it keeps only some of them.

A plugin that knows which test files a run needs answers pytest's
``pytest_ignore_collect`` with :func:`ignore_unkept_test_file`: pytest then
makes no module collector for any other test file, which it would otherwise do
for every test file of a directory it collects. ``__init__.py`` and
``conftest.py`` are left to pytest, as are directories and files that are not
Python.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path

__all__ = ["ignore_unkept_test_file"]

_FILES_LEFT_TO_PYTEST = frozenset({"__init__.py", "conftest.py"})


def ignore_unkept_test_file(
    path: Path, kept_files: Collection[Path], kept_directories: Sequence[Path] = ()
) -> bool | None:
    """The ``pytest_ignore_collect`` answer for ``path`` (absolute, as pytest
    gives it) of a run that keeps only ``kept_files`` and the files below
    ``kept_directories`` (absolute, normalized): True for any other Python
    file, None (no answer; the other hooks decide) for every other path."""
    if path.suffix != ".py" or path.name in _FILES_LEFT_TO_PYTEST:
        return None
    if path in kept_files:
        return None
    if any(directory in path.parents for directory in kept_directories):
        return None
    return True
