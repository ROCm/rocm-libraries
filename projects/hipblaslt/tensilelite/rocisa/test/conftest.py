# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared fixtures for the rocisa tests.

rocisa keeps one process-wide target (ISA and wavefront size). ``use_isa`` selects it
for a test and puts the previous one back afterwards, so tests do not leak their target
into each other. ``assemble`` runs the ROCm assembler on generated text.
"""

import os
import shutil
import subprocess

import pytest

import rocisa

DEFAULT_ISA = (9, 4, 2)


def _rocm_tool(name):
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    search_path = os.pathsep.join(
        [os.path.join(rocm_path, "bin"), os.path.join(rocm_path, "lib", "llvm", "bin")]
    )
    return shutil.which(name, path=search_path)


def _select_isa(isa, wave=64):
    ti = rocisa.rocIsa.getInstance()
    ti.init(isa, _rocm_tool("amdclang++") or "amdclang++", False)
    ti.setKernel(isa, wave)
    return ti


@pytest.fixture
def use_isa():
    """Start the test on gfx942 (wave64) and return ``use_isa(isa, wave=64)`` to switch.

    Whatever target was active before the test is restored afterwards. A module whose
    tests never switch can still opt in with
    ``pytestmark = pytest.mark.usefixtures("use_isa")``.
    """
    kernel = rocisa.rocIsa.getInstance().getKernel()
    previous = (tuple(kernel.isa[i] for i in range(3)), kernel.wavefrontSize)
    _select_isa(DEFAULT_ISA)
    yield _select_isa
    if previous[0] != (0, 0, 0):
        _select_isa(*previous)
    else:
        _select_isa(DEFAULT_ISA)


@pytest.fixture
def assemble(tmp_path):
    """Return ``assemble(text, arch)``: run the ROCm assembler on ``text`` for ``-mcpu=arch``.

    Trailing ``//`` comments are stripped first. The test is skipped when ROCm's clang is
    not installed. The result is the finished ``subprocess.CompletedProcess``.
    """
    clang = _rocm_tool("clang")
    if clang is None:
        pytest.skip("ROCm clang not found")

    def run(text, arch):
        src = tmp_path / "generated.s"
        src.write_text("\n".join(line.split("//")[0].rstrip() for line in text.splitlines()) + "\n")
        return subprocess.run(
            [clang, "-x", "assembler", "-target", "amdgcn-amd-amdhsa", f"-mcpu={arch}", "-c",
             str(src), "-o", str(tmp_path / "generated.o")],
            capture_output=True, text=True)

    return run
