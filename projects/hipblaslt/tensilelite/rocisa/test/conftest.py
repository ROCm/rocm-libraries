# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared fixtures for the rocisa tests.

rocisa keeps one process-wide target (ISA and wavefront size). ``use_isa`` selects it
for a test and puts the previous one back afterwards, so tests do not leak their target
into each other. ``assemble`` runs the ROCm assembler on generated text.
"""

from contextlib import contextmanager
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


@contextmanager
def _preserve_rocisa_kernel_state():
    """Restore rocisa's active kernel, register tracking, and output options."""
    ri = rocisa.rocIsa.getInstance()
    previous_kernel = ri.getKernel()
    previous_vgpr_idx = dict(ri.getVgprIdx())
    previous_vgpr_msb = ri.getVgprMsb()
    previous_force_scaled_wmma = ri.getForceScaledWMMA()
    previous_no_comment = ri.getOutputOptions().outputNoComment
    try:
        yield
    finally:
        opts = ri.getOutputOptions()
        opts.outputNoComment = previous_no_comment
        ri.setOutputOptions(opts)
        ri.setForceScaledWMMA(previous_force_scaled_wmma)
        previous_isa = getattr(previous_kernel, "isa", None)
        if previous_isa is None:
            ri.setKernelInfo(previous_kernel)
        else:
            ri.setKernel(tuple(previous_isa), previous_kernel.wavefrontSize)
        ri.getVgprIdx().clear()
        for name, idx in previous_vgpr_idx.items():
            ri.setVgprIdx(name, idx)
        ri.setVgprMsb(previous_vgpr_msb)


@pytest.fixture(scope="module", autouse=True)
def _isolate_rocisa_state_module():
    with _preserve_rocisa_kernel_state():
        yield


@pytest.fixture(scope="class", autouse=True)
def _isolate_rocisa_state_class():
    with _preserve_rocisa_kernel_state():
        yield


@pytest.fixture(autouse=True)
def _isolate_rocisa_state():
    with _preserve_rocisa_kernel_state():
        yield


@pytest.fixture
def use_isa():
    """Start the test on gfx942 (wave64) and return ``use_isa(isa, wave=64)`` to switch.

    Whatever target was active before the test is restored afterwards. A module whose
    tests never switch can still opt in with
    ``pytestmark = pytest.mark.usefixtures("use_isa")``.
    """
    with _preserve_rocisa_kernel_state():
        _select_isa(DEFAULT_ISA)
        yield _select_isa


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
