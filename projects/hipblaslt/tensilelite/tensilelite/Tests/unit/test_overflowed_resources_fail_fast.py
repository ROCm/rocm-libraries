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
from tensilelite.KernelWriter import subtileOverflowIsFatal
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
        subtileOverflowIsFatal=False,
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


# judgeRegisterBudget exits on a fatal-overflow subtile kernel that overflows its registers,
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
def test_a_subtile_register_overflow_exits_when_generation_stops_early(capsys, overflow, message):
    kw = _writer()
    kw.states.subtileOverflowIsFatal = True
    with pytest.raises(SystemExit):
        overflow(kw)
    assert "subtile kernel KernelUnderTest " + message in capsys.readouterr().out


def test_a_subtile_kernel_rejected_without_a_register_overflow_stops_as_usual():
    kw = _writer()
    kw.states.subtileOverflowIsFatal = True
    with pytest.raises(RuntimeError, match="resulted in error 5$"):
        kw.setOverflowedResources({}, 5)


@pytest.mark.parametrize(
    "vgprs, sgprs, message",
    [(MAX_VGPR + 1, 80, "needs 257 VGPRs"), (128, MAX_SGPR + 1, "needs 103 SGPRs")],
    ids=["vgpr", "sgpr"],
)
def test_judge_register_budget_exits_on_a_subtile_register_overflow(capsys, vgprs, sgprs, message):
    """judgeRegisterBudget also judges the counts declared after register allocation, which the
    pools no longer describe, so it checks the counts it is given itself."""
    kw = _writer()
    kw.states.subtileOverflowIsFatal = True
    mkb = SimpleNamespace(setGprs=lambda **counts: None)
    with pytest.raises(SystemExit):
        kw.judgeRegisterBudget({}, mkb, vgprs, 0, sgprs)
    assert "subtile kernel KernelUnderTest " + message in capsys.readouterr().out


def test_a_writer_is_strict_unless_it_is_made_error_tolerant():
    import inspect

    param = inspect.signature(KernelWriterAssembly.__init__).parameters["errorTolerant"]
    assert param.default is False
    assert KernelWriterAssembly.errorTolerant is False


_STRICT_OVERFLOWS = [
    pytest.param(MAX_VGPR + 1, MAX_SGPR, "needs 257 VGPRs against a cap of 256", id="vgpr"),
    pytest.param(MAX_VGPR, MAX_SGPR + 1, "needs 103 SGPRs against a cap of 102", id="sgpr"),
]


def _strictWriter(vgprs=128, sgprs=80):
    kw = _writer(vgprs=vgprs)
    kw.states.subtileOverflowIsFatal = True
    kw.sgprPool = SimpleNamespace(size=lambda: sgprs)
    return kw


@pytest.mark.parametrize("vgprs, sgprs, message", _STRICT_OVERFLOWS)
def test_a_strict_writer_exits_with_the_overflow_message(capsys, vgprs, sgprs, message):
    with pytest.raises(SystemExit):
        _strictWriter().handleSubtileRegisterOverflow(vgprs, sgprs)
    assert "Tensile::FATAL: subtile kernel KernelUnderTest " + message in capsys.readouterr().out


@pytest.mark.parametrize("vgprs, sgprs, message", _STRICT_OVERFLOWS)
def test_get_source_file_string_exits_on_a_strict_overflow(vgprs, sgprs, message):
    kw = _strictWriter()
    kw._initKernel = lambda kernel, tPA, tPB: kw.handleSubtileRegisterOverflow(vgprs, sgprs)
    with pytest.raises(SystemExit):
        kw.getSourceFileString({"KernelLanguage": "Assembly"})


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


@pytest.mark.parametrize("subtile, plsin, dtva, pgr, plr, fatal", [
    (True, True, False, 1, 1, True),
    (True, False, True, 1, 1, True),
    (True, False, False, 1, 2, True),
    (True, False, False, 1, 3, True),
    (True, False, False, 3, 1, True),
    (True, False, False, 2, 1, False),
    (True, False, False, 1, 0, False),
    (True, False, False, 1, 1, False),
    (False, True, False, 1, 1, False),
    (False, False, True, 1, 1, False),
    (False, False, False, 3, 1, False),
    (False, False, False, 1, 2, False),
])
def test_only_a_subtile_plsin_dtva_pgr3_or_deep_plr_kernel_overflow_is_fatal(subtile, plsin, dtva, pgr, plr, fatal):
    kernel = {"UseSubtileImpl": subtile, "PostLoopStoreInNll": plsin, "DirectToVgprA": dtva,
              "PrefetchGlobalRead": pgr, "PrefetchLocalRead": plr}
    assert subtileOverflowIsFatal(kernel) is fatal


# An error tolerant writer (tuning) drops the candidate with a RuntimeError, getSourceFileString
# error -2, where a library build exits.
def _tolerantWriter(vgprs=128, sgprs=80, fatal=True):
    kw = _writer(vgprs=vgprs)
    kw.states.subtileOverflowIsFatal = fatal
    kw.sgprPool = SimpleNamespace(size=lambda: sgprs)
    kw.errorTolerant = True
    return kw


_TOLERANT_OVERFLOWS = [
    pytest.param(MAX_VGPR + 1, MAX_SGPR, "needs 257 VGPRs against a cap of 256", id="vgpr"),
    pytest.param(MAX_VGPR, MAX_SGPR + 1, "needs 103 SGPRs against a cap of 102", id="sgpr"),
]


@pytest.mark.parametrize("vgprs, sgprs, message", _TOLERANT_OVERFLOWS)
def test_a_tolerant_writer_raises_on_a_subtile_register_overflow(vgprs, sgprs, message):
    with pytest.raises(RuntimeError, match="subtile kernel KernelUnderTest " + message):
        _tolerantWriter().handleSubtileRegisterOverflow(vgprs, sgprs)


@pytest.mark.parametrize("plsin, hint", [(True, True), (False, False)])
def test_the_sgpr_park_set_hint_is_only_for_a_plsin_kernel(plsin, hint):
    kw = _tolerantWriter()
    kw.states.postLoopStoreInNll = plsin
    with pytest.raises(RuntimeError) as info:
        kw.handleSubtileRegisterOverflow(MAX_VGPR, MAX_SGPR + 1)
    assert ("Re-check the persistent constant park set" in str(info.value)) is hint


def test_a_tolerant_writer_ignores_what_fits_and_an_uncovered_kernel():
    _tolerantWriter().handleSubtileRegisterOverflow(MAX_VGPR, MAX_SGPR)
    _tolerantWriter(fatal=False).handleSubtileRegisterOverflow(MAX_VGPR + 1, MAX_SGPR + 1)


@pytest.mark.parametrize("vgprs, sgprs, message", _TOLERANT_OVERFLOWS)
def test_get_source_file_string_drops_a_tolerant_overflow(vgprs, sgprs, message):
    kw = _tolerantWriter()
    kw._initKernel = lambda kernel, tPA, tPB: kw.handleSubtileRegisterOverflow(vgprs, sgprs)
    assert kw.getSourceFileString({"KernelLanguage": "Assembly"}) == (-2, "")


def test_stopping_early_raises_for_a_tolerant_writer():
    kw = _tolerantWriter(vgprs=MAX_VGPR + 1)
    kw.states.overflowedResources = 1
    with pytest.raises(RuntimeError, match="needs 257 VGPRs"):
        kw.stopOnOverflowedResources({})


@pytest.mark.parametrize("plsin", [True, False])
def test_kernel_generation_sets_the_fatal_overflow_state_from_the_kernel(monkeypatch, gp_gfx950, gfx950_iim, assembler, plsin):
    """DepthU 128 at PrefetchGlobalRead 2 is where an MXFP8 kernel can be fused (PostLoopStoreInNll)."""
    from subtile_mxfp8_odd_test_helpers import emit

    seen = []
    handle = KernelWriterAssembly.handleSubtileRegisterOverflow

    def recordFatalState(self, totalVgprs, totalSgprs):
        seen.append(self.states.subtileOverflowIsFatal)
        handle(self, totalVgprs, totalSgprs)

    monkeypatch.setattr(KernelWriterAssembly, "handleSubtileRegisterOverflow", recordFatalState)
    emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 4, 4, 2, 2], 128, 2,
         PostLoopStoreInNll=plsin, PrefetchLocalRead=1, StreamK=3, GlobalSplitU=0)
    assert seen == [plsin]


@pytest.mark.parametrize("mode, fatal", [(2, True), (3, False)])
def test_force_apply_register_allocation_keeps_a_subtile_overflow_verdict_deferred(
        monkeypatch, gp_gfx950, gfx950_iim, assembler, mode, fatal):
    """Mode 3 may still settle an overflow verdict, so only the lower modes make a fused kernel's overflow fatal."""
    from subtile_mxfp8_odd_test_helpers import emit

    seen = []
    handle = KernelWriterAssembly.handleSubtileRegisterOverflow

    def recordFatalState(self, totalVgprs, totalSgprs):
        seen.append(self.states.subtileOverflowIsFatal)
        handle(self, totalVgprs, totalSgprs)

    monkeypatch.setattr(KernelWriterAssembly, "handleSubtileRegisterOverflow", recordFatalState)
    monkeypatch.setattr(KernelWriterAssembly, "stinkyTofuRegisterAllocationMode", lambda self, kernel: mode)
    emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 4, 4, 2, 2], 128, 2,
         PostLoopStoreInNll=True, PrefetchLocalRead=1, StreamK=3, GlobalSplitU=0)
    assert seen == [fatal]


@pytest.mark.parametrize("errorTolerant, exc", [(False, SystemExit), (True, RuntimeError)])
def test_a_direct_to_vgpr_a_kernel_overflow_is_dropped_or_exits(errorTolerant, exc):
    kernel = {"UseSubtileImpl": True, "PostLoopStoreInNll": False, "DirectToVgprA": True, "PrefetchLocalRead": 1}
    kw = _tolerantWriter(fatal=subtileOverflowIsFatal(kernel))
    kw.errorTolerant = errorTolerant
    with pytest.raises(exc):
        kw.handleSubtileRegisterOverflow(MAX_VGPR + 1, MAX_SGPR)
