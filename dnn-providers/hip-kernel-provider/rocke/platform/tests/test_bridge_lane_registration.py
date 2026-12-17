# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Every C++-twin bridge test is registered the same way.

The ported kernels (batched_transpose, transpose_bc, qwen3_qk_norm_rope,
qwen3_sampler, qwen3_token_embedding, qwen3_kv_cache) each have bridge tests that import
``rocke_engine`` at module level, so they:

* are skipped by the generic sweep (the ignore list of the installed pytest
  entries) and named in ``pending_lanes`` as whole files that need the engine;
* run under ``ROCKE_BACKEND=cpp`` and ``both`` in a build-tree CTest
  ``rocke_<kernel>_bridge_pytest`` whose ``PYTHONPATH`` is the engine's own
  directory plus the python root;
* have an installed-tree entry of the same name.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_PLATFORM = Path(__file__).resolve().parents[1]
_INSTANCES = _PLATFORM / "tests" / "instances"
_KERNELS = [
    "batched_transpose",
    "transpose_bc",
    "qwen3_qk_norm_rope",
    "qwen3_sampler",
    "qwen3_token_embedding",
    "qwen3_kv_cache",
    "batched_contraction",
]


def _bridge_files(kernel: str) -> list[str]:
    return sorted(p.name for p in _INSTANCES.glob(f"test_{kernel}_cpp_*.py"))


@pytest.fixture(scope="module")
def cmake_text() -> str:
    return (_PLATFORM / "CMakeLists.txt").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def pending_text() -> str:
    return (_PLATFORM / "python/rocke/tests/pending_lanes.py").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize("kernel", _KERNELS)
def test_bridge_tests_are_registered_like_their_neighbours(
    kernel, cmake_text, pending_text
):
    files = _bridge_files(kernel)
    assert f"test_{kernel}_cpp_bridge.py" in files
    for name in files:
        text = (_INSTANCES / name).read_text(encoding="utf-8")
        # a hard module-level import: a missing engine is an error, not a skip
        assert re.search(r"^import rocke_engine\b", text, re.M), name
        assert "skip_until_shared_engine" not in text, name
        assert f"instances/{name}" in cmake_text, f"{name} is not in the ignore list"
        assert f"platform/tests/instances/{name}" in pending_text, name
    name = f"rocke_{kernel}_bridge_pytest"
    # the build-tree test: both backends, the engine's own directory on the path
    block = re.search(
        rf"add_test\(\s*NAME {name}\b(.*?)\n\s*set_tests_properties\(\s*{name}\b(.*?)\nendif\(\)",
        cmake_text,
        re.S,
    )
    assert block, f"no build-tree CTest {name}"
    assert "ROCKE_BACKEND=cpp" in block.group(
        1
    ) and "ROCKE_BACKEND=both" in block.group(1)
    assert "$<TARGET_FILE_DIR:rocke_engine>" in block.group(2)
    assert "/python" in block.group(2)
    # the installed-tree entry
    entry = re.search(
        rf"rocke_installed_pytest_entry\(_rocke_pytest_entry {name}\b(.*?)TIMEOUT",
        cmake_text,
        re.S,
    )
    assert entry, f"no installed-tree entry {name}"
    # every bridge file of the kernel runs in BOTH entries (a file in the
    # ignore list and pending_lanes but in no entry would never run)
    guard = re.search(
        rf"if\(ROCKE_BUILD_PYBIND AND BUILD_TESTING(?:(?!endif\(\)).)*?NAME {name}\b.*?endif\(\)",
        cmake_text,
        re.S,
    )
    assert guard, f"no guarded build-tree block for {name}"
    for file in files:
        assert file in guard.group(0), f"{file} is not in the build-tree {name}"
        assert file in entry.group(1), f"{file} is not in the installed {name}"
