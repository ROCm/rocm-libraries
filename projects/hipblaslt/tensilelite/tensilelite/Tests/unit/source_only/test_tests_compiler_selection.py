# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The tests take amdclang++ from the selected ROCm, never from PATH."""

from pathlib import Path
import re

import pytest

pytestmark = pytest.mark.unit
_TESTS = Path(__file__).resolve().parents[2]
_PATH_LOOKUP = re.compile(r"""which\(\s*['"]amdclang""")


def test_tests_do_not_look_up_amdclang_on_path():
    """rocisa keeps the first capability probe of each ISA for the whole process. A test
    that probes with the amdclang++ on PATH, when that is not the compiler of the selected
    ROCm, changes the capabilities every later test in the process sees. Use
    ``toolchain_test_helpers.cxx_compiler`` or ``cxx_compiler_or_skip``."""
    offenders = [
        f"{path.relative_to(_TESTS)}:{number}"
        for path in sorted(_TESTS.rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if _PATH_LOOKUP.search(line)
    ]
    assert offenders == []
