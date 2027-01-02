# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Pytest plugin: collect only the test files the command line names.

Load it with ``python -m pytest -p rocke.tests.collect_named_paths``. Given
several test files of one package directory, pytest collects that directory
once for each of them, and each time makes a module collector for every test
file in it before it keeps the one asked for. An installed rocKE entry names
tens of files of ``tests/library/tests``, which holds hundreds, and each worker
process of each CI shard collects the entry again, so most of its collection
time went to modules it never ran.

With this plugin a Python file is collected only when the command line names
it (as a path or a node id) or names a directory above it; a run that names no
path collects what pytest's own default names (``testpaths``, or the directory
it runs in). Every other Python file is ignored
(:func:`rocke.tests.collection_scope.ignore_unkept_test_file`), so the tests a
run collects are the same, without the modules it would have dropped. A run
with ``--pyargs`` names modules, not paths, and is left to pytest.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from .collection_scope import ignore_unkept_test_file

__all__ = ["PLUGIN_NAME"]

PLUGIN_NAME = "rocke.tests.collect_named_paths"
_NAMED_PATHS_KEY = pytest.StashKey[tuple[frozenset[Path], tuple[Path, ...]]]()


def _named_paths(config) -> tuple[frozenset[Path], tuple[Path, ...]]:
    """The files and the directories the run names (``config.args``: the
    command line's paths and node ids, or pytest's default), as absolute
    paths in pytest's form, without the node id part. pytest resolves them
    against the directory it runs in, as this does."""
    named = config.stash.get(_NAMED_PATHS_KEY, None)
    if named is None:
        files, directories = set(), []
        base = config.invocation_params.dir
        for argument in config.args:
            path = Path(os.path.normpath(base / argument.split("::", 1)[0]))
            if path.is_dir():
                directories.append(path)
            else:
                files.add(path)
        named = config.stash[_NAMED_PATHS_KEY] = (
            frozenset(files),
            tuple(directories),
        )
    return named


@pytest.hookimpl(tryfirst=True)
def pytest_ignore_collect(collection_path: Path, config) -> bool | None:
    """Ignore a Python file the run names neither itself nor by a directory
    above it; leave every other path, and every path of a ``--pyargs`` run, to
    the other hooks."""
    if config.option.pyargs:
        return None
    files, directories = _named_paths(config)
    return ignore_unkept_test_file(collection_path, files, directories)
