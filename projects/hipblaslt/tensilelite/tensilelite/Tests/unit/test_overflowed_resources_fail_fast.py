# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Fail fast once overflowedResources is set: the code sites that reject a kernel (SGPR/VGPR
overflow, LDS scheduling, LDS size, ...) stop code generation right there with the error the
end-of-codegen check gives (getSourceFileString error -2), print the reason under
PrintSolutionRejectionReason, and only record the code under ForceGenerateKernel."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

import tensilelite
from tensilelite.Common import DebugConfig
from tensilelite.KernelWriter import plsinDropsOnRegisterOverflow
from tensilelite.KernelWriterAssembly import KernelWriterAssembly

pytestmark = pytest.mark.unit

MAX_VGPR = 256
MAX_SGPR = 102


class _Body:
    def __init__(self):
        self.items = []

    def add(self, item, pos=None):
        self.items.append(item)


def _writer(vgprs=128, forceGenerateKernel=False, printSolutionRejectionReason=False):
    kw = object.__new__(KernelWriterAssembly)
    kw.debugConfig = DebugConfig(
        forceGenerateKernel=forceGenerateKernel,
        printSolutionRejectionReason=printSolutionRejectionReason,
    )
    kw.states = SimpleNamespace(
        regCaps={"MaxVgpr": MAX_VGPR, "MaxSgpr": MAX_SGPR, "PhysicalMaxVgprCU": 512 * 256},
        asmCaps={"HasWMMA": False},
        overflowedResources=0,
        overflowPendingRA=0,
        postLoopStoreInNll=False,
        plsinDropsOnRegisterOverflow=False,
        dtvaExitsOnRegisterOverflow=False,
        invalidLSUCode=False,
        doubleVgpr=False,
        kernelName="KernelUnderTest",
        kernel={},
    )
    kw.vgprPool = SimpleNamespace(size=lambda: vgprs, checkFinalState=lambda: None)
    kw.agprPool = SimpleNamespace(size=lambda: 0)
    kw.sgprPool = SimpleNamespace(size=lambda: 80)
    return kw


def test_setting_a_code_stops_generation():
    kw = _writer()
    with pytest.raises(RuntimeError, match="resulted in error 5$"):
        kw.setOverflowedResources({}, 5)
    assert kw.states.overflowedResources == 5


def test_force_generate_kernel_records_the_code_and_continues():
    kw = _writer(forceGenerateKernel=True)
    kw.setOverflowedResources({}, 5)
    assert kw.states.overflowedResources == 5


def test_stop_without_a_code_continues():
    kw = _writer()
    kw.stopOnOverflowedResources({})
    assert kw.states.overflowedResources == 0


@pytest.mark.parametrize("printReason", [False, True])
def test_reason_printed_only_when_requested(capsys, printReason):
    kw = _writer(printSolutionRejectionReason=printReason)
    with pytest.raises(RuntimeError):
        kw.setOverflowedResources({}, 2)
    out = capsys.readouterr().out
    if printReason:
        assert (
            'KernelUnderTest overflowed resources.  errorCode=2, msg="too many sgprs", '
            "vgprs=128, sgprs=80" in out
        )
    else:
        assert "overflowed resources" not in out


def _initKernelRejecting(kw):
    """_initKernel stand-in that records a rejection the way applyLdsLayout does (code 8)."""

    def _initKernel(kernel, tPA, tPB):
        kw.states.overflowedResources = 8

    return _initKernel


def test_get_source_stops_after_an_init_kernel_rejection(capsys):
    """A code _initKernel records stops generation before anything past it runs."""
    kw = _writer(printSolutionRejectionReason=True)
    kw._initKernel = _initKernelRejecting(kw)

    def _notReached(kernel):
        raise AssertionError("code generation continued past the recorded rejection")

    kw._registerKernelArgs = _notReached
    assert kw.getSourceFileString({"KernelLanguage": "Assembly"}) == (-2, "")
    assert "errorCode=8" in capsys.readouterr().out


def test_get_source_continues_after_an_init_kernel_rejection_with_force_generate_kernel():
    class _Reached(Exception):
        pass

    kw = _writer(forceGenerateKernel=True)
    kw._initKernel = _initKernelRejecting(kw)

    def _reached(kernel):
        raise _Reached()

    kw._registerKernelArgs = _reached
    with pytest.raises(_Reached):
        kw.getSourceFileString({"KernelLanguage": "Assembly"})


def _sgprWriter(**flags):
    kw = _writer(**flags)
    kw.db = {"AssertOnSgprOverflow": False}
    checkedIn = []
    # checkOutAligned grows the pool past the 2 SGPRs it hands out at MAX_SGPR - 1.
    kw.sgprPool = SimpleNamespace(
        size=lambda: MAX_SGPR + 1,
        checkOutAligned=lambda num, alignment, tag, preventOverflow: MAX_SGPR - 1,
        checkIn=checkedIn.append,
    )
    return kw, checkedIn


def test_sgpr_overflow_stops_at_the_allocation():
    kw, checkedIn = _sgprWriter()
    with pytest.raises(RuntimeError, match="resulted in error 2$"):
        with kw.allocTmpSgpr(2):
            raise AssertionError("the overflowing temporary SGPR was handed out")
    assert kw.states.overflowedResources == 2
    assert checkedIn == [MAX_SGPR - 1]


def test_sgpr_overflow_continues_with_force_generate_kernel():
    kw, checkedIn = _sgprWriter(forceGenerateKernel=True)
    with kw.allocTmpSgpr(2) as reg:
        assert reg.idx == MAX_SGPR - 1
    assert kw.states.overflowedResources == 2
    assert checkedIn == [MAX_SGPR - 1]


def _checkResources(kw, nextFreeVgpr):
    kw.getOccupancy = lambda *args: 2
    kw.getLdsSize = lambda kernel: 0
    body = _Body()
    mkb = SimpleNamespace(
        setGprs=lambda **counts: None, getNextFreeVgpr=lambda: nextFreeVgpr, body=body
    )
    kernel = {"NumThreads": 256, "_ScheduleIterAlg": 3}
    # checkResources records the verdict; applyOverflowVerdict, which main runs right after
    # (and after any deferral to register allocation), acts on it.
    kw.checkResources(kernel, mkb)
    kw.applyOverflowVerdict(kernel, mkb)
    return body.items


def test_apply_overflow_verdict_stops_on_an_overflow():
    kw = _writer(vgprs=MAX_VGPR + 1)
    with pytest.raises(RuntimeError, match="resulted in error 1$"):
        _checkResources(kw, MAX_VGPR + 1)
    assert kw.states.overflowedResources == 1


def test_apply_overflow_verdict_ends_the_kernel_with_force_generate_kernel():
    kw = _writer(vgprs=MAX_VGPR + 1, forceGenerateKernel=True)
    items = _checkResources(kw, MAX_VGPR + 1)
    assert kw.states.overflowedResources == 1
    assert [type(item).__name__ for item in items] == ["ValueEndif", "SEndpgm", "ValueIf"]


def test_a_register_budget_verdict_that_allocation_may_settle_does_not_stop():
    """Force-apply register allocation (mode 3) may still fit a kernel the pool estimate rejects:
    its verdicts are deferred, so an SGPR overflow while generating is only recorded."""
    kw, checkedIn = _sgprWriter()
    kw.stinkyTofuRegisterAllocationMode = lambda kernel: 3
    with kw.allocTmpSgpr(2) as reg:
        assert reg.idx == MAX_SGPR - 1
    assert kw.states.overflowedResources == 2
    assert checkedIn == [MAX_SGPR - 1]


def test_a_rejection_that_is_not_a_register_budget_verdict_stops_in_mode_3():
    kw = _writer()
    kw.stinkyTofuRegisterAllocationMode = lambda kernel: 3
    with pytest.raises(RuntimeError, match="resulted in error 5$"):
        kw.setOverflowedResources({}, 5)


def test_check_resources_accepts_a_kernel_that_fits():
    kw = _writer()
    assert _checkResources(kw, 128) == []
    assert kw.states.overflowedResources == 0


# judgeRegisterBudget exits on a PostLoopStoreInNll (PLSIN) kernel that overflows its registers,
# so it cannot be emitted as an empty shell and silently dropped. Stopping early must not get
# around that by rejecting the kernel before generation reaches judgeRegisterBudget.
def _overflowStaticVgprs(kw):
    kw.vgprPool = SimpleNamespace(size=lambda: MAX_VGPR + 1)
    kw._rejectStaticVgprOverflow({})


def _overflowTmpSgprs(kw):
    kw.db = {"AssertOnSgprOverflow": False}
    kw.sgprPool = SimpleNamespace(
        size=lambda: MAX_SGPR + 1,
        checkOutAligned=lambda num, alignment, tag, preventOverflow: MAX_SGPR - 1,
        checkIn=lambda idx: None,
    )
    with kw.allocTmpSgpr(2):
        pass


@pytest.mark.parametrize(
    "overflow, message",
    [(_overflowStaticVgprs, "needs 257 VGPRs"), (_overflowTmpSgprs, "needs 103 SGPRs")],
    ids=["static-vgpr", "tmp-sgpr"],
)
def test_a_plsin_register_overflow_exits_when_generation_stops_early(capsys, overflow, message):
    kw = _writer()
    kw.states.postLoopStoreInNll = True
    with pytest.raises(SystemExit):
        overflow(kw)
    assert "PostLoopStoreInNll kernel KernelUnderTest " + message in capsys.readouterr().out


def test_a_deep_plr_plsin_register_overflow_is_dropped_not_fatal():
    """A PrefetchLocalRead >= 2 candidate can overflow registers the partition search cannot foresee,
    so it is rejected as too many registers instead of aborting the run."""
    kw = _writer()
    kw.states.postLoopStoreInNll = True
    kw.states.plsinDropsOnRegisterOverflow = True
    kw.exitOnPostLoopStoreInNllRegisterOverflow(MAX_VGPR + 1, MAX_SGPR + 1)
    with pytest.raises(RuntimeError, match="resulted in error 1$"):
        _overflowStaticVgprs(kw)


def test_a_plsin_kernel_rejected_without_a_register_overflow_stops_as_usual():
    kw = _writer()
    kw.states.postLoopStoreInNll = True
    with pytest.raises(RuntimeError, match="resulted in error 5$"):
        kw.setOverflowedResources({}, 5)


@pytest.mark.parametrize(
    "vgprs, sgprs, message",
    [(MAX_VGPR + 1, 80, "needs 257 VGPRs"), (128, MAX_SGPR + 1, "needs 103 SGPRs")],
    ids=["vgpr", "sgpr"],
)
def test_judge_register_budget_exits_on_a_plsin_register_overflow(capsys, vgprs, sgprs, message):
    """judgeRegisterBudget also judges the counts declared after register allocation, which the
    pools no longer describe, so it checks the counts it is given itself."""
    kw = _writer()
    kw.states.postLoopStoreInNll = True
    mkb = SimpleNamespace(setGprs=lambda **counts: None)
    with pytest.raises(SystemExit):
        kw.judgeRegisterBudget({}, mkb, vgprs, 0, sgprs)
    assert "PostLoopStoreInNll kernel KernelUnderTest " + message in capsys.readouterr().out


# The only functions allowed to assign overflowedResources directly, keyed by package-relative
# file and enclosing function. Every other site must call setOverflowedResources, so that it stops
# generation; a plain assignment would silently lose the fail-fast for that code.
_DIRECT_ASSIGNMENT_ALLOWLIST = {
    # The central setter.
    ("KernelWriter.py", "KernelWriter.setOverflowedResources"),
    # Set, re-raise under AssertOnSgprOverflow, then stopOnOverflowedResources.
    # (_reportTmpSgprOverflow sets it for the allocTmpSgpr/allocTmpSgprList overflowListeners.)
    ("KernelWriterAssembly.py", "KernelWriterAssembly._reportTmpSgprOverflow"),
    ("KernelWriterAssembly.py", "KernelWriterAssembly.loadDeviceScalarAlpha"),
    # The end-of-codegen verdicts: recorded here, acted on (stopped, or deferred to register
    # allocation first) by applyOverflowVerdict.
    ("KernelWriterAssembly.py", "KernelWriterAssembly.checkResources"),
    ("KernelWriterAssembly.py", "KernelWriterAssembly.judgeRegisterBudget"),
    ("KernelWriterAssembly.py", "KernelWriterAssembly.deferRegisterOverflowForAllocation"),
    # Puts back a deferred verdict nothing resolved; the error is returned to _getKernelSource.
    ("KernelWriter.py", "KernelWriter.kernelBody"),
    # Runs inside _initKernel, which ductile calls alone; _getKernelSource stops after it.
    ("Components/Subtile/SubtileLdsLayout.py", "applyLdsLayout"),
}


def _directAssignments():
    root = Path(tensilelite.__file__).parent
    found = set()
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if rel.parts[0] == "Tests":
            continue

        def visit(node, scope):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    visit(child, scope + [child.name])
                    continue
                if isinstance(child, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                    for target in targets:
                        for sub in ast.walk(target):
                            if isinstance(sub, ast.Attribute) and sub.attr == "overflowedResources":
                                found.add((rel.as_posix(), ".".join(scope)))
                visit(child, scope)

        visit(ast.parse(path.read_text(), str(path)), [])
    return found


def test_overflowed_resources_is_set_only_through_the_stopping_setter():
    found = _directAssignments()
    assert found - _DIRECT_ASSIGNMENT_ALLOWLIST == set(), (
        "assign overflowedResources through KernelWriter.setOverflowedResources so the kernel "
        "stops at the rejection"
    )
    assert _DIRECT_ASSIGNMENT_ALLOWLIST - found == set(), "stale allowlist entry"


@pytest.mark.parametrize("subtile,plr,pgr,drops", [
    (True, 2, 2, True),
    (True, 3, 2, True),
    (True, 3, 3, True),
    (True, 0, 1, False),
    (True, 1, 1, False),
    (True, 1, 2, False),
    (True, 1, 3, False),
    (False, 2, 2, False),
    (False, 3, 2, False),
])
def test_only_a_deep_plr_subtile_kernel_drops_on_a_plsin_register_overflow(subtile, plr, pgr, drops):
    # PostLoopStoreInNll is off from PGR 3 on (test_subtile_pgr3), so PGR does not decide the flag.
    kernel = {"UseSubtileImpl": subtile, "PrefetchLocalRead": plr, "PrefetchGlobalRead": pgr}
    assert plsinDropsOnRegisterOverflow(kernel) is drops
