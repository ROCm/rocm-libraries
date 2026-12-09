# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A benchmark or tuning build carries on without the kernels whose code generation failed
(errorTolerant). It has to say which kernels it dropped and why, and how many: a sweep that
loses candidates to a register overflow otherwise reads as "those candidates were slower".
A library build still exits on the first failure."""

from types import SimpleNamespace

import pytest

from tensilelite.Common import DebugConfig
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.create_library import run as Run

pytestmark = pytest.mark.unit

_SGPR_REASON = "too many sgprs (errorCode=2)"
_LDS_REASON = "not enough LDS space (errorCode=8)"


class _Solution:
    def __init__(self, kernels):
        self._kernels = kernels

    def getKernels(self):
        return self._kernels


def _result(name, err=0, errReason=None):
    return Run.KernelCodeGenResult(
        err, "", "", name, None, (12, 5, 0), 32, 1, 1, 1, errReason=errReason
    )


def _kernel(name):
    return {"name": name, "SolutionIndex": 0, "SolutionNameMin": name}


@pytest.fixture
def compileKeyIsName(monkeypatch):
    monkeypatch.setattr(Run, "getKernelCompileKey", lambda kernel, splitGSU: kernel["name"])


def _remove(results, kernels, solutions, errorTolerant=True):
    Run.removeInvalidSolutionsAndKernels(
        results, kernels, solutions, errorTolerant=errorTolerant, printLevel=1, splitGSU=False
    )


def test_tolerant_build_names_each_dropped_kernel_and_counts_them(compileKeyIsName, capsys):
    results = [
        _result("fits"),
        _result("sgprA", -2, _SGPR_REASON),
        _result("lds", -2, _LDS_REASON),
        _result("sgprB", -2, _SGPR_REASON),
    ]
    kernels = [_kernel(r.name) for r in results]
    # Two solutions share the kernel "sgprA": both go with it.
    solutions = [_Solution([k]) for k in kernels] + [_Solution([kernels[1]])]

    _remove(results, kernels, solutions)

    assert [k["name"] for k in kernels] == ["fits"]
    assert [r.name for r in results] == ["fits"]
    assert len(solutions) == 1
    lines = [line for line in capsys.readouterr().out.splitlines() if "Tensile::WARNING" in line]
    assert lines == [
        "Tensile::WARNING: Dropping kernel sgprA: code generation failed: " + _SGPR_REASON,
        "Tensile::WARNING: Dropping kernel lds: code generation failed: " + _LDS_REASON,
        "Tensile::WARNING: Dropping kernel sgprB: code generation failed: " + _SGPR_REASON,
        "Tensile::WARNING: Dropped 3 of 4 kernels and 4 of 5 solutions that failed code "
        "generation (2 x %s; 1 x %s)" % (_SGPR_REASON, _LDS_REASON),
    ]


def test_dropped_kernel_without_a_recorded_reason_reports_its_error_code(compileKeyIsName, capsys):
    results = [_result("noReason", -2)]
    kernels = [_kernel("noReason")]
    solutions = [_Solution(list(kernels))]

    _remove(results, kernels, solutions)

    out = capsys.readouterr().out
    assert "Dropping kernel noReason: code generation failed: error code -2" in out
    assert "Dropped 1 of 1 kernels and 1 of 1 solutions" in out


def test_nothing_is_reported_when_every_kernel_generates(compileKeyIsName, capsys):
    results = [_result("a"), _result("b")]
    kernels = [_kernel("a"), _kernel("b")]
    solutions = [_Solution([k]) for k in kernels]

    _remove(results, kernels, solutions)

    assert len(kernels) == len(results) == len(solutions) == 2
    assert "Drop" not in capsys.readouterr().out


def test_library_build_still_exits_on_a_failed_kernel(compileKeyIsName, capsys):
    results = [_result("fits"), _result("sgprA", -2, _SGPR_REASON)]
    kernels = [_kernel(r.name) for r in results]
    solutions = [_Solution([k]) for k in kernels]

    with pytest.raises(SystemExit):
        _remove(results, kernels, solutions, errorTolerant=False)

    out = capsys.readouterr().out
    assert "** kernel generation failure **" in out
    assert "Dropping kernel" not in out and "Dropped" not in out
    # Nothing is filtered on the way out.
    assert len(kernels) == len(results) == len(solutions) == 2


def _rejectingWriter(code, sgprs):
    """A KernelWriterAssembly whose _initKernel records `code`, as a real overflow site does."""
    kw = object.__new__(KernelWriterAssembly)
    kw.debugConfig = DebugConfig()
    kw.states = SimpleNamespace(
        regCaps={"MaxVgpr": 256, "MaxSgpr": 106},
        overflowedResources=0,
        postLoopStoreInNll=False,
        kernelName="KernelUnderTest",
        kernel={},
    )
    kw.vgprPool = SimpleNamespace(size=lambda: 128)
    kw.sgprPool = SimpleNamespace(size=lambda: sgprs)
    kw.sourceErrorReason = "left over from the previous kernel"

    def _initKernel(kernel, tPA, tPB):
        kw.states.overflowedResources = code

    kw._initKernel = _initKernel
    return kw


def test_writer_records_why_code_generation_failed(capsys):
    kw = _rejectingWriter(2, 107)

    assert kw.getSourceFileString({"KernelLanguage": "Assembly"}) == (-2, "")

    assert kw.sourceErrorReason == _SGPR_REASON
    assert "Generating kernel source resulted in error 2" in capsys.readouterr().out


def test_writer_records_a_failure_that_is_not_a_resource_overflow(capsys):
    kw = _rejectingWriter(0, 80)

    def _raises(kernel, tPA, tPB):
        raise RuntimeError("FP32 LDS padding/read instruction mismatch for A")

    kw._initKernel = _raises

    assert kw.getSourceFileString({"KernelLanguage": "Assembly"}) == (-2, "")

    assert kw.sourceErrorReason == "FP32 LDS padding/read instruction mismatch for A"
    capsys.readouterr()


class _Kernel(dict):
    _state = {}


def _emit(monkeypatch, writer):
    monkeypatch.setattr(Run, "_assertCorrectBackendForKernel", lambda kernel: None)
    monkeypatch.setattr(Run, "getKernelFileBase", lambda splitGSU, kernel: "KernelUnderTest")
    kernel = _Kernel(
        ISA=(12, 5, 0), WavefrontSize=32, CUOccupancy=1, PrefetchGlobalRead=1,
        MathClocksUnrolledLoop=0,
    )
    return Run._emitKernel(writer, False, kernel)


def test_codegen_result_carries_the_failure_reason(monkeypatch):
    writer = SimpleNamespace(
        getSourceFileString=lambda kernel: (-2, ""),
        getHeaderFileString=lambda kernel: "",
        sourceErrorReason=_SGPR_REASON,
    )
    result = _emit(monkeypatch, writer)
    assert (result.err, result.name, result.errReason) == (-2, "KernelUnderTest", _SGPR_REASON)


def test_codegen_result_of_a_generated_kernel_has_no_failure_reason(monkeypatch):
    # Writers without the attribute (helper-kernel writers, test doubles) are fine too.
    writer = SimpleNamespace(
        getSourceFileString=lambda kernel: (0, "source"),
        getHeaderFileString=lambda kernel: "",
    )
    result = _emit(monkeypatch, writer)
    assert (result.err, result.errReason) == (0, None)
