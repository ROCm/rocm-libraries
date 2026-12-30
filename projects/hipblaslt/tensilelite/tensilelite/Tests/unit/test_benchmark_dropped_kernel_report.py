# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A benchmark or tuning build carries on without the kernels whose code generation failed. It has
to say which kernels it dropped, why and how many: a sweep that loses candidates to a register
overflow otherwise reads as "those candidates were slower"."""

from types import SimpleNamespace

import pytest

from tensilelite.Common import DebugConfig
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.create_library import run as Run

pytestmark = pytest.mark.unit

_SGPRS = "too many sgprs (errorCode=2)"


def test_tolerant_build_names_each_dropped_kernel_and_counts_them(monkeypatch, capsys):
    monkeypatch.setattr(Run, "getKernelCompileKey", lambda kernel, splitGSU: kernel["name"])
    outcomes = [("fits", 0, None), ("a", -2, _SGPRS), ("noReason", -2, None), ("b", -2, _SGPRS)]
    results = [Run.KernelCodeGenResult(err, "", "", name, None, (12, 5, 0), 32, 1, 1, 1, errReason=reason)
               for name, err, reason in outcomes]
    kernels = [{"name": name} for name, _, _ in outcomes]
    # Two solutions share the kernel "a": both go with it.
    solutions = [SimpleNamespace(getKernels=lambda k=k: [k]) for k in [*kernels, kernels[1]]]

    Run.removeInvalidSolutionsAndKernels(results, kernels, solutions, errorTolerant=True, printLevel=1,
                                         splitGSU=False)

    assert ([k["name"] for k in kernels], len(results), len(solutions)) == (["fits"], 1, 1)
    out = capsys.readouterr().out
    for name, reason in (("a", _SGPRS), ("noReason", "error code -2"), ("b", _SGPRS)):
        assert f"Dropping kernel {name}: code generation failed: {reason}\n" in out
    assert "Dropped 3 of 4 kernels and 4 of 5 solutions" in out
    assert f"(2 x {_SGPRS}; 1 x error code -2)" in out


@pytest.mark.parametrize("overflow, error, reason", [
    (2, None, _SGPRS),
    (0, RuntimeError("instruction mismatch for A"), "instruction mismatch for A"),
], ids=["overflow", "other-failure"])
def test_the_reason_travels_from_the_writer_to_the_result(monkeypatch, overflow, error, reason):
    class Kernel(dict):
        _state = {}

    writer = object.__new__(KernelWriterAssembly)
    writer.debugConfig = DebugConfig()
    writer.states = SimpleNamespace(overflowedResources=0, kernelName="k", kernel={}, regCaps={"MaxVgpr": 256},
                                    postLoopStoreInNll=False)
    writer.vgprPool = writer.sgprPool = SimpleNamespace(size=lambda: 0)
    writer.getHeaderFileString = lambda kernel: ""

    def initKernel(kernel, tPA, tPB):
        writer.states.overflowedResources = overflow
        if error:
            raise error

    writer._initKernel = initKernel
    monkeypatch.setattr(Run, "_assertCorrectBackendForKernel", lambda kernel: None)
    monkeypatch.setattr(Run, "getKernelFileBase", lambda splitGSU, kernel: "k")
    kernel = Kernel(KernelLanguage="Assembly", ISA=(12, 5, 0), WavefrontSize=32, CUOccupancy=1,
                    PrefetchGlobalRead=1, MathClocksUnrolledLoop=0)

    result = Run._emitKernel(writer, False, kernel)
    assert (result.err, result.errReason) == (-2, reason)
