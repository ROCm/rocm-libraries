# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A register overflow of a subtile DirectToVgprA kernel is loud: library builds exit and an error
tolerant writer (tuning) raises, so getSourceFileString drops the candidate (error -2).  Without
it the kernel would be emitted as an empty shell and silently vanish from the library, as a
PostLoopStoreInNll one would."""

from types import SimpleNamespace

import pytest

from tensilelite.KernelWriter import dtvaExitsOnRegisterOverflow
from tensilelite.create_library import run as createLibraryRun

from test_overflowed_resources_fail_fast import MAX_SGPR, MAX_VGPR, _writer

pytestmark = pytest.mark.unit

VGPR_MSG = "DirectToVgprA kernel KernelUnderTest needs 257 VGPRs against a cap of 256"
SGPR_MSG = "DirectToVgprA kernel KernelUnderTest needs 103 SGPRs against a cap of 102"
OVERFLOWS = [
    pytest.param(MAX_VGPR + 1, MAX_SGPR, VGPR_MSG, id="vgpr"),
    pytest.param(MAX_VGPR, MAX_SGPR + 1, SGPR_MSG, id="sgpr"),
]


def _dtvaWriter(errorTolerant, vgprs=128, sgprs=80, dtva=True, postLoopStoreInNll=False):
    kw = _writer(vgprs=vgprs)
    kw.states.dtvaExitsOnRegisterOverflow = dtva
    kw.states.postLoopStoreInNll = postLoopStoreInNll
    kw.sgprPool = SimpleNamespace(size=lambda: sgprs)
    kw.errorTolerant = errorTolerant
    return kw


@pytest.mark.parametrize("vgprs, sgprs, msg", OVERFLOWS)
def test_strict_exits(capsys, vgprs, sgprs, msg):
    with pytest.raises(SystemExit):
        _dtvaWriter(False).exitOnPostLoopStoreInNllRegisterOverflow(vgprs, sgprs)
    assert "Tensile::FATAL: " + msg in capsys.readouterr().out


@pytest.mark.parametrize("vgprs, sgprs, msg", OVERFLOWS)
def test_tolerant_raises_runtime_error(vgprs, sgprs, msg):
    with pytest.raises(RuntimeError, match=msg):
        _dtvaWriter(True).exitOnPostLoopStoreInNllRegisterOverflow(vgprs, sgprs)


@pytest.mark.parametrize("errorTolerant", [False, True])
def test_within_the_caps_nothing_is_raised(errorTolerant):
    _dtvaWriter(errorTolerant).exitOnPostLoopStoreInNllRegisterOverflow(MAX_VGPR, MAX_SGPR)


@pytest.mark.parametrize("errorTolerant", [False, True])
def test_a_kernel_that_is_neither_dtva_nor_plsin_is_left_to_the_empty_shell_path(errorTolerant):
    kw = _dtvaWriter(errorTolerant, dtva=False)
    kw.exitOnPostLoopStoreInNllRegisterOverflow(MAX_VGPR + 1, MAX_SGPR + 1)


@pytest.mark.parametrize("vgprs, sgprs, msg", [
    pytest.param(MAX_VGPR + 1, MAX_SGPR, "PostLoopStoreInNll kernel KernelUnderTest needs 257 VGPRs", id="vgpr"),
    pytest.param(MAX_VGPR, MAX_SGPR + 1, "SGPRs against a cap of 102. It would be emitted as an empty shell and "
                 "silently dropped from the library. Re-check the persistent constant park set", id="sgpr"),
])
def test_a_plsin_kernel_keeps_its_own_message(vgprs, sgprs, msg):
    kw = _dtvaWriter(True, dtva=False, postLoopStoreInNll=True)
    with pytest.raises(RuntimeError, match=msg):
        kw.exitOnPostLoopStoreInNllRegisterOverflow(vgprs, sgprs)


@pytest.mark.parametrize("vgprs, sgprs, msg", OVERFLOWS)
def test_a_fused_store_direct_to_vgpr_a_kernel_is_held_to_the_direct_to_vgpr_a_rule(vgprs, sgprs, msg):
    # Both rules are on for it; the DirectToVgprA one names it first, so the message is the same as unfused.
    with pytest.raises(RuntimeError, match=msg):
        _dtvaWriter(True, postLoopStoreInNll=True).exitOnPostLoopStoreInNllRegisterOverflow(vgprs, sgprs)


@pytest.mark.parametrize("errorTolerant", [False, True])
def test_a_fused_store_direct_to_vgpr_a_kernel_with_deep_local_reads_is_dropped_like_its_unfused_twin(errorTolerant):
    # PrefetchLocalRead 2+: plsinDropsOnRegisterOverflow, so neither rule exits and the overflow takes the drop path.
    kernel = {"UseSubtileImpl": True, "DirectToVgprA": True, "PrefetchLocalRead": 2}
    kw = _dtvaWriter(errorTolerant, dtva=dtvaExitsOnRegisterOverflow(kernel), postLoopStoreInNll=True)
    kw.states.plsinDropsOnRegisterOverflow = True
    kw.exitOnPostLoopStoreInNllRegisterOverflow(MAX_VGPR + 1, MAX_SGPR + 1)


@pytest.mark.parametrize("vgprs, sgprs, msg", OVERFLOWS)
def test_get_source_file_string(vgprs, sgprs, msg):
    def initKernel(kw):
        return lambda kernel, tPA, tPB: kw.exitOnPostLoopStoreInNllRegisterOverflow(vgprs, sgprs)

    kw = _dtvaWriter(True)
    kw._initKernel = initKernel(kw)
    assert kw.getSourceFileString({"KernelLanguage": "Assembly"}) == (-2, "")

    kw = _dtvaWriter(False)
    kw._initKernel = initKernel(kw)
    with pytest.raises(SystemExit):
        kw.getSourceFileString({"KernelLanguage": "Assembly"})


@pytest.mark.parametrize("errorTolerant, exc", [(False, SystemExit), (True, RuntimeError)])
def test_judge_register_budget(errorTolerant, exc):
    kw = _dtvaWriter(errorTolerant)
    mkb = SimpleNamespace(setGprs=lambda **counts: None)
    with pytest.raises(exc):
        kw.judgeRegisterBudget({}, mkb, MAX_VGPR + 1, 0, 80)


@pytest.mark.parametrize("errorTolerant, exc", [(False, SystemExit), (True, RuntimeError)])
def test_stop_on_overflowed_resources(errorTolerant, exc):
    kw = _dtvaWriter(errorTolerant, vgprs=MAX_VGPR + 1)
    kw.states.overflowedResources = 1
    with pytest.raises(exc):
        kw.stopOnOverflowedResources({})


@pytest.mark.parametrize("subtile, dtva, plr, exits", [
    (True, True, 1, True),
    (True, True, 2, False),  # The deeper local-read schedules drop like any other kernel of that schedule.
    (True, False, 1, False),
    (False, True, 1, False),
    (False, False, 1, False),
])
def test_only_a_subtile_direct_to_vgpr_a_kernel_exits(subtile, dtva, plr, exits):
    kernel = {"UseSubtileImpl": subtile, "DirectToVgprA": dtva, "PrefetchLocalRead": plr}
    assert dtvaExitsOnRegisterOverflow(kernel) is exits


# A library build runs the failed kernel's result through removeInvalidSolutionsAndKernels.
class _Solution:
    def __init__(self, kernels):
        self._kernels = kernels

    def getKernels(self):
        return self._kernels


def _library(monkeypatch):
    monkeypatch.setattr(createLibraryRun, "getKernelCompileKey", lambda kernel, splitGSU: kernel["name"])
    results = [SimpleNamespace(err=0), SimpleNamespace(err=-2)]
    kernels = [{"name": "ok", "SolutionIndex": 0, "SolutionNameMin": "ok"},
               {"name": "dtva", "SolutionIndex": 1, "SolutionNameMin": "dtva"}]
    solutions = [_Solution([{"name": "ok"}]), _Solution([{"name": "dtva"}])]
    return results, kernels, solutions


def test_a_library_build_stops_on_a_dropped_dtva_kernel(monkeypatch, capsys):
    results, kernels, solutions = _library(monkeypatch)
    with pytest.raises(SystemExit):
        createLibraryRun.removeInvalidSolutionsAndKernels(results, kernels, solutions, False, 1, False)
    assert "Kernel generation failed for kernel: 1" in capsys.readouterr().out


def test_a_tolerant_build_drops_the_dtva_kernel_and_keeps_the_rest(monkeypatch):
    results, kernels, solutions = _library(monkeypatch)
    createLibraryRun.removeInvalidSolutionsAndKernels(results, kernels, solutions, True, 1, False)
    assert [kernel["name"] for kernel in kernels] == ["ok"]
    assert len(results) == 1 and len(solutions) == 1
