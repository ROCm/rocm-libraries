# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Test helper: the policy for a compile-backed test whose compiler tools are missing.

A test that compiles a kernel through COMGR or reads a code object with the LLVM tools depends on
the host: the tools must be installed and able to build for the test's arch. Without them the test
skips, because that is a fact about the host, not a defect in the kernel, as waiting for the CI
test environment to supply them (``rocke.tests.lanes.BUILD_VARIANT``). A run that sets
``ROCKE_REQUIRE_COMPILER_TOOLS=1`` (a CI lane that supplies the tools) fails instead: a gate that
skips everywhere looks green and checks nothing.
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import unittest
from typing import NoReturn

from ..analysis.isa import missing_hsaco_tools
from .lanes import BUILD_VARIANT, skip_until_reason

__all__ = [
    "REQUIRE_COMPILER_TOOLS_ENV",
    "require_hip_compiler",
    "require_hsaco_tools",
    "require_tools_or_skip",
]

# platform/CMakeLists.txt sets it to "1" only for the installed CTest entries whose tests consume
# it, where ROCM_PATH supplies the tools (Linux); see TESTING.md section 5.1.4.
REQUIRE_COMPILER_TOOLS_ENV = "ROCKE_REQUIRE_COMPILER_TOOLS"


def require_tools_or_skip(reason: str) -> NoReturn:
    """Skip the running test for ``reason``, as waiting for the CI test environment's tools
    (``BUILD_VARIANT``), or fail it with ``AssertionError`` when
    ``ROCKE_REQUIRE_COMPILER_TOOLS=1`` says the tools must be there.

    The skip is raised as ``unittest.SkipTest``, which pytest test functions and fixtures and a
    ``unittest`` ``setUpClass`` all report as a skip."""
    if os.environ.get(REQUIRE_COMPILER_TOOLS_ENV) == "1":
        raise AssertionError(f"{REQUIRE_COMPILER_TOOLS_ENV}=1 but {reason}")
    raise unittest.SkipTest(skip_until_reason(BUILD_VARIANT, reason=reason))


def require_hsaco_tools() -> None:
    """Skip the running test (see :func:`require_tools_or_skip`) unless the tools
    ``rocke.analysis.isa.analyze_hsaco`` runs are on PATH. A sweep whose every
    case analyzes a code object calls it before its first case, so a host
    without them skips the sweep as a whole instead of skipping every case."""
    missing = missing_hsaco_tools()
    if missing:
        require_tools_or_skip(
            f"HSACO introspection unavailable: missing tool: {', '.join(missing)}"
        )


# What clang prints, one ``error:`` line each, when the host has no HIP installation to supply the
# headers: a HIP header that is not found (``fatal error: 'hip/hip_runtime.h' file not found``), or
# no ROCm / HIP runtime directory at all (``cannot find HIP runtime``, ``cannot find ROCm ...``).
# A header outside ``hip/`` that is not found (``stddef.h``) is a broken host toolchain, not a
# missing HIP installation.
_MISSING_HIP_INSTALLATION = re.compile(
    r"'?hip/[^'\s]+'? file not found|cannot find HIP runtime|cannot find ROCm"
)


@functools.lru_cache(maxsize=None)
def _hip_headers_error(amdclang: str) -> str:
    """Why ``amdclang`` cannot preprocess the includes the HIP lowering emits
    (``<hip/hip_runtime.h>``, ``<hip/hip_fp16.h>``), or the empty string when it
    can.

    The probe is host-side preprocessing only (``--offload-host-only -E``): it names
    no GPU target, so it says nothing about which arches the compiler can build for
    and cannot fail a test of one arch because of another. A failure whose every
    ``error:`` line shows a missing HIP installation (a HIP header that is not
    found, no HIP or ROCm directory) returns those lines, joined with ``"; "`` (not
    clang's trailing ``N errors generated.``), for the caller to skip or fail on.
    Any other failure (a compiler that crashes or rejects the headers, a host
    header such as ``stddef.h`` that is not found, a missing-HIP line beside any
    other error line, or no ``error:`` line at all) is not a missing prerequisite
    and raises ``RuntimeError`` with the full stderr, in every environment."""
    probe = subprocess.run(
        [amdclang, "-x", "hip", "--offload-host-only", "-E", "-"],
        input="#include <hip/hip_runtime.h>\n#include <hip/hip_fp16.h>\n",
        capture_output=True,
        text=True,
        timeout=120,
    )
    if probe.returncode == 0:
        return ""
    stderr = probe.stderr.strip()
    error_lines = [line.strip() for line in stderr.splitlines() if "error:" in line]
    if error_lines and all(
        _MISSING_HIP_INSTALLATION.search(line) for line in error_lines
    ):
        return "; ".join(error_lines)
    raise RuntimeError(
        f"{amdclang} exited with status {probe.returncode} preprocessing the HIP "
        f"headers, and not because a HIP installation is missing:\n"
        f"{stderr or '(no output)'}"
    )


def require_hip_compiler() -> None:
    """Skip the running test (see :func:`require_tools_or_skip`) unless
    ``amdclang++``, which ``rocke.helpers.compile.compile_kernel_via_hip`` runs, is
    on PATH and finds the HIP headers the lowered source includes. A case whose
    subject is the HIP compile route calls it before it compiles; a case that only
    checks a kernel compiles through COMGR instead, which every test environment
    has. Once both are there a compile failure is the test's to report. The header
    probe names no GPU target, so the helper serves every arch's HIP cases alike; a
    probe that fails for a reason other than a missing HIP installation raises
    ``RuntimeError`` (see :func:`_hip_headers_error`) instead of skipping."""
    amdclang = shutil.which("amdclang++")
    if amdclang is None:
        require_tools_or_skip(
            "amdclang++ is not on PATH (compile_kernel_via_hip runs it)"
        )
    error = _hip_headers_error(amdclang)
    if error:
        require_tools_or_skip(
            f"amdclang++ cannot find the HIP headers the lowered source includes: {error}"
        )
