# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rocke.tests.collection_scope.ignore_unkept_test_file ignores exactly the
Python files a run does not keep, and leaves every other path to pytest."""

from __future__ import annotations

from pathlib import Path

import pytest
from rocke.tests.collection_scope import ignore_unkept_test_file

_ROOT = Path("/tree/tests")
_KEPT_FILE = _ROOT / "test_kept.py"
_KEPT_DIRECTORY = _ROOT / "kept"


@pytest.mark.parametrize(
    ("path", "answer"),
    [
        (_KEPT_FILE, None),
        (_KEPT_DIRECTORY / "deeper" / "test_below.py", None),
        (_ROOT / "test_other.py", True),
        (_ROOT / "helpers.py", True),
        (_ROOT / "conftest.py", None),
        (_ROOT / "__init__.py", None),
        (_ROOT / "data.json", None),
        (_ROOT / "other", None),
    ],
    ids=[
        "kept-file",
        "below-a-kept-directory",
        "other-test-file",
        "other-python-file",
        "conftest",
        "package-init",
        "not-python",
        "directory",
    ],
)
def test_only_python_files_the_run_does_not_keep_are_ignored(path, answer):
    assert ignore_unkept_test_file(path, {_KEPT_FILE}, [_KEPT_DIRECTORY]) is answer
