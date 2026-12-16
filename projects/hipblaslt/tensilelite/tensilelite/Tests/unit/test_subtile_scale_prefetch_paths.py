# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LogicalScheduler.checkScalePrefetchPaths: a scale register read in one body and used in another.

A dual-period MXFP8 kernel that prefetches its entry scales (even tiles, and
odd tiles on "modtile") reads them in the tail of C1 for the next C0, seeds
them in the preloop, and loads the next epoch in an exit body for its NLL.
The check follows every scale read over the control-flow graph of the
preloop, the loop and the exits to its first consumer.

These tests pin, on instruction lists built by hand and on the final order of
real kernels:
  * completion before use on the back edge and on the exits, with the
    in-order rule for a partial wait and a full drain once a scalar load can
    be in flight;
  * that a read for the next epoch has no consumer left in its own region,
    and that a register read in one region is not fixed up in another;
  * that a path may not leave the module with a read in flight;
  * that the check runs for every kernel that prefetches, even tiles
    included, and refuses mutations of a real kernel with the path named;
  * that the loops of the fused-store arms are walked under their own
    names, that an indirect call leaves only a full drain, and that a
    kernel whose bodies the check cannot walk stops the build.
"""

import types

import re

import pytest

from subtile_mxfp8_odd_test_helpers import DUAL_PERIOD as _DU128, emit as _emit

pytestmark = pytest.mark.unit

_ODD_9X8 = [16, 16, 128, 1, 1, 9, 8, 2, 2]      # MT288x256, "modtile" on M: entry scales prefetched in C1
_EVEN_8X4 = [16, 16, 128, 1, 1, 8, 4, 2, 4]     # MT256x256: an even kernel that prefetches
_SELECTOR = 9


@pytest.fixture(autouse=True)
def _gfx950_rocisa(gfx950_iim):
    """rocisa spells an MFMA after its active kernel; see test_subtile_mxfp8_odd_wavetile_schedule."""
    import rocisa
    rocisa.rocIsa.getInstance().setKernel((9, 5, 0), 64)


def _builders():
    """Scale registers v3 and v5, a data read, waits, a fix-up of v3 (selector v9) and the labels and branches of a loop."""
    from rocisa.code import Label
    from rocisa.container import DSModifiers, VOP3PModifiers, sgpr, vgpr
    from rocisa.enum import InstType
    from rocisa.instruction import (
        DSLoadB32, DSLoadB128, MXMFMAInstruction, SBranch, SCBranchSCC0, SLoadB32, SSetPCB64, SWaitCnt, VMovB32,
        VPermB32)
    read = lambda dst: DSLoadB32(dst=vgpr(dst), src=vgpr(20), ds=DSModifiers(offset=0), comment="")
    wait = lambda count: SWaitCnt(dscnt=count, vlcnt=-1, vscnt=-1, comment="")
    mfma = lambda sa: MXMFMAInstruction(
        instType=InstType.INST_F8, accType=InstType.INST_F32, variant=[16, 16, 128, 1],
        acc=vgpr(40, 8), a=vgpr(50, 8), b=vgpr(60, 8), acc2=vgpr(40, 8), mxsa=vgpr(sa), mxsb=vgpr(7),
        vop3=VOP3PModifiers(op_sel=[0, 0], op_sel_hi=[0, 0]), comment="")
    return {
        "read3": lambda: read(3), "next3": lambda: read(3), "next5": lambda: read(5),
        "data": lambda: DSLoadB128(dst=vgpr(30, 4), src=vgpr(21), ds=DSModifiers(offset=0), comment=""),
        "wait0": lambda: wait(0), "wait1": lambda: wait(1), "wait2": lambda: wait(2), "wait15": lambda: wait(15),
        "mfma3": lambda: mfma(3), "mfma5": lambda: mfma(5),
        "fix3": lambda: VPermB32(dst=vgpr(3), src0=vgpr(3), src1=vgpr(3), src2=vgpr(_SELECTOR), comment=""),
        "valu3": lambda: VMovB32(dst=vgpr(70), src=vgpr(3), comment=""),
        "sload": lambda: SLoadB32(dst=sgpr(40), base=sgpr(42), soffset=0, comment=""),
        "top": lambda: Label("LoopBeginL", ""), "exit": lambda: Label("ExitC0", ""), "end": lambda: Label("SkipToEnd", ""),
        "back": lambda: SCBranchSCC0("label_LoopBeginL", ""), "toexit": lambda: SCBranchSCC0("label_ExitC0", ""),
        "toend": lambda: SBranch("label_SkipToEnd", ""), "outside": lambda: SBranch("label_NotInTheModule", ""),
        "call": lambda: SSetPCB64(src=sgpr(44, 2), comment=""),
    }


def _check(spec, failures=None):
    """Run the check on 'REGION: names | REGION: names ...'; a region named '-' is code between the regions.
    The reads named next* are the ones placed for the next epoch."""
    from rocisa.code import Module
    from tensilelite.Components.Subtile.LogicalScheduler import checkScalePrefetchPaths
    build = _builders()
    top = Module("MainAndExitLoops")
    regions, nextEpoch = {}, []
    for part in spec.split("|"):
        name, order = (x.strip() for x in part.split(":"))
        target = top
        if name != "-":
            target = Module(name)
            regions[id(target)] = name
            top.add(target)
        for item in order.split():
            inst = build[item]()
            target.add(inst)
            if item.startswith("next"):
                nextEpoch.append(inst)
    return checkScalePrefetchPaths(top, {_SELECTOR}, "some_kernel: scale prefetch (final order)", regions,
                                   {id(inst) for inst in nextEpoch}, failures=failures)


def _refused(spec, pattern):
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    with pytest.raises(OddScaleSchemeError, match=pattern):
        _check(spec)


# The loop: C0, an exit from C0 into NGLL_C0, C1 (which reads v3 and v5 for the next epoch), the back edge, and
# the fall-through into NGLL_C1.
_C0 = "wait0 mfma3 mfma5"
_C1 = "wait0 mfma3 mfma5 next3 next5 data"
_AFTER_C1 = "wait0 mfma3 mfma5"
_AFTER_C0 = "wait0 mfma3"


def _loop(c0=_C0, c1=_C1, afterC1=_AFTER_C1, afterC0=_AFTER_C0):
    return ("-: top | MAINLOOP_C0: %s | -: toexit | MAINLOOP_C1: %s | -: back | NGLL_C1: %s | -: toend exit | NGLL_C0: %s | -: end"
            % (c0, c1, afterC1, afterC0))


_BACK_EDGE = r"\(path: MAINLOOP_C1 -> .*branch to label_LoopBeginL -> MAINLOOP_C0\)"


def test_prefetch_passes_when_every_body_behind_the_read_drains_first():
    counts = _check(_loop())
    assert counts["reads"] == 2 and counts["nextEpochReads"] == 2 and counts["crossRegionReads"] == 2
    assert counts["consumerRegions"] == {"MAINLOOP_C0": 2, "NGLL_C1": 2}
    assert counts["coverRegions"] == {"MAINLOOP_C0": 2, "NGLL_C1": 2}


def test_consumer_ahead_of_the_wait_on_the_back_edge_is_refused():
    _refused(_loop(c0="mfma3 wait0 mfma5"),
             r"^some_kernel: scale prefetch \(final order\): v3 is read before its read \(ds_read_b32 v3, v20 offset:0 in MAINLOOP_C1\) "
             r"has been waited for: v_mfma\S+ .*\[MAINLOOP_C0\] " + _BACK_EDGE)


def test_partial_wait_covers_only_reads_with_enough_lds_ops_behind_them():
    _check(_loop(c0="wait1 mfma3 mfma5"))      # one LDS op (data) behind next5, two behind next3: both have returned
    _refused(_loop(c0="wait2 mfma3 mfma5"), r"v5 is read before its read .* " + _BACK_EDGE)
    _refused(_loop(c0="wait15 mfma3 mfma5"), r"v3 is read before its read .* " + _BACK_EDGE)     # the counter saturates at 15


def test_scalar_load_in_flight_leaves_only_a_full_drain():
    c1 = "wait0 mfma3 mfma5 next3 next5 sload data"
    _refused(_loop(c0="wait1 mfma3 mfma5", c1=c1), r"is read before its read .* " + _BACK_EDGE)
    _check(_loop(c1=c1))


def test_what_is_in_flight_ahead_of_the_read_is_unknown_without_a_drain():
    """No full drain between the region's entry and the reads: a scalar load of the body before may be in flight."""
    c1 = "mfma3 mfma5 next3 next5 data"
    _refused(_loop(c0="wait1 mfma3 mfma5", c1=c1), r"is read before its read .* " + _BACK_EDGE)
    _check(_loop(c1=c1))


def test_exit_body_that_uses_the_register_without_a_wait_is_refused():
    _refused(_loop(afterC1="mfma3 wait0 mfma5"), r"v3 is read before its read .* \[NGLL_C1\] \(path: MAINLOOP_C1 -> .*NGLL_C1\)")
    # a read of C0 and the body C0's own exit runs
    early = dict(c0="wait0 mfma5 read3", c1="wait0 mfma3")
    _refused(_loop(afterC0="mfma3 wait0", **early),
             r"v3 is read before its read .* \[NGLL_C0\] \(path: MAINLOOP_C0 -> .*branch to label_ExitC0 -> NGLL_C0\)")
    _check(_loop(**early))


def test_path_that_leaves_the_module_with_the_read_in_flight_is_refused():
    spec = "-: top | MAINLOOP_C0: %s | MAINLOOP_C1: %s | -: back outside" % (_C0, _C1)
    _refused(spec, r"v3 \(ds_read_b32 v3, v20 offset:0 in MAINLOOP_C1\) is still in flight where the path leaves the loop and its exits: "
                   r"s_branch label_NotInTheModule .*branch to label_NotInTheModule\)")
    _refused("-: top | MAINLOOP_C0: %s | MAINLOOP_C1: %s | -: back" % (_C0, _C1), r"is still in flight where the path leaves the loop and its exits")
    _check("-: top | MAINLOOP_C0: %s | MAINLOOP_C1: %s | -: back wait0 outside" % (_C0, _C1))


def test_a_body_of_any_name_is_walked():
    """The walk goes by instruction: a region the caller did not name is held to the same rules."""
    from rocisa.code import Module
    from tensilelite.Components.Subtile.LogicalScheduler import checkScalePrefetchPaths
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    build = _builders()
    top, loop, tail = Module("MainAndExitLoops"), Module("MAINLOOP_C1"), Module("SomeOtherBody")
    for name in "wait0 mfma3 read3".split():
        loop.add(build[name]())
    tail.add(build["mfma3"]())
    top.add(loop)
    top.add(tail)
    with pytest.raises(OddScaleSchemeError, match=r"v3 is read before its read .* \[SomeOtherBody\] \(path: MAINLOOP_C1 -> SomeOtherBody\)"):
        checkScalePrefetchPaths(top, {_SELECTOR}, "some_kernel", {id(loop): "MAINLOOP_C1"})


def test_next_epoch_read_ahead_of_a_consumer_of_the_old_epoch_is_refused():
    _refused(_loop(c1="wait0 mfma3 next3 data wait0 mfma3 mfma5 next5"),
             r"the next epoch's read of v3 .* is followed in its own region by a consumer of the epoch it replaces")
    _refused(_loop(afterC1="wait0 mfma5", afterC0="wait0 mfma5", c0="wait0 mfma5"),
             r"the next epoch's read of v3 has no consumer in another region")


def test_read_between_two_consumers_of_one_region_is_refused():
    _refused("-: top | MAINLOOP_C0: wait0 mfma3 read3 wait0 mfma3 | -: back wait0 outside", r"v3 is consumed on both sides of its read")


def test_register_read_in_another_region_takes_no_fix_up():
    _refused(_loop(c0="wait0 fix3 data data mfma3 mfma5"),
             r"the first consumer of v3, read in another region \(ds_read_b32 v3, v20 offset:0 in MAINLOOP_C1\), is a scale fix-up")
    _refused(_loop(c0="wait0 mfma3 mfma5 fix3"), r"v3, read in another region .*, is used ahead of its fix-up")
    # read and fixed in one region: checkScaleFixOrder's business
    _check("-: top | MAINLOOP_C0: read3 wait0 fix3 data data mfma3 | -: back wait0 outside")


def test_any_instruction_that_reads_the_register_counts_as_a_consumer():
    _refused(_loop(c0="valu3 wait0 mfma3 mfma5"), r"v3 is read before its read .*: v_mov_b32 ")


def test_indirect_call_leaves_only_a_full_drain():
    """A jump through a register returns behind it, and the callee may have issued anything."""
    called = "-: top | MAINLOOP_C0: %%s | MAINLOOP_C1: %s | -: call back wait0 outside" % _C1
    _check(called % "wait1 mfma3 mfma5".replace("wait1", "wait0"))
    _refused(called % "wait1 mfma3 mfma5", r"v3 is read before its read .* \[MAINLOOP_C0\]")
    _check("-: top | MAINLOOP_C0: wait1 mfma3 mfma5 | MAINLOOP_C1: %s | -: back wait0 outside" % _C1)     # the control: no call


def test_every_read_reports_its_first_failure_when_asked():
    found = []
    counts = _check(_loop(c0="mfma3 mfma5 wait0"), failures=found)
    assert counts["reads"] == 2 and len(found) == 2
    assert re.search(r"v3 is read before", found[0]) and re.search(r"v5 is read before", found[1])


# ---------------------------------------------------------------------------
# Real kernels: the check runs on the final order, and refuses mutations of it.
# ---------------------------------------------------------------------------
def _emit_checked(gfx950_iim, assembler, mi):
    """What the generator gave the check for one kernel, and what it returned."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    seen = []
    check = LS.checkScalePrefetchPaths

    def record(module, selectorVgprs, where, regions, nextEpochReads=(), failures=None):
        counts = check(module, selectorVgprs, where, regions, nextEpochReads, failures)
        seen.append(((module, set(selectorVgprs), where, dict(regions), set(nextEpochReads)), counts))
        return counts

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(LS, "checkScalePrefetchPaths", record)
        _emit(gfx950_iim, assembler, mi, **_DU128)
    assert len(seen) == 1, "the check runs once, on the kernel's final order"
    return seen[0]


@pytest.fixture(scope="module")
def odd_kernel(gp_gfx950, gfx950_iim, assembler):
    return _emit_checked(gfx950_iim, assembler, _ODD_9X8)


def _run(args, failures=None):
    from tensilelite.Components.Subtile.LogicalScheduler import checkScalePrefetchPaths
    return checkScalePrefetchPaths(*args, failures=failures)


def _leaves(module, regions, label):
    """[(container, index, instruction)] of the region `label` of module."""
    from tensilelite.Components.Subtile.InstructionPredicates import _isCodeModule

    def walk(container, inside):
        out = []
        for index, item in enumerate(container.items()):
            if _isCodeModule(item):
                out += walk(item, inside or regions.get(id(item)) == label)
            elif inside:
                out.append((container, index, item))
        return out

    return walk(module, False)


def _snapshot(module):
    from tensilelite.Components.Subtile.InstructionPredicates import _isCodeModule
    saved = [(module, list(module.items()))]
    for item in module.items():
        if _isCodeModule(item):
            saved += _snapshot(item)
    return saved


def _restore(saved):
    for container, items in saved:
        container.setItems(items)


def _full_drain(args, label):
    """The first s_waitcnt lgkmcnt(0) of a region."""
    return next(x for x in _leaves(args[0], args[3], label) if str(x[2]).startswith("s_waitcnt") and "lgkmcnt(0)" in str(x[2]))


def _first_mfma_ahead_of_the_drain(args, label):
    """Move the region's first MFMA in front of its first full drain."""
    container, index, mfma = next(x for x in _leaves(args[0], args[3], label) if str(x[2]).startswith("v_mfma"))
    items = list(container.items())
    del items[index]
    container.setItems(items)
    container, index, _ = _full_drain(args, label)
    items = list(container.items())
    items.insert(index, mfma)
    container.setItems(items)


def _refuses(args, pattern):
    """The check raises, and one of the reads' failures matches pattern; returns them all without the kernel name."""
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    with pytest.raises(OddScaleSchemeError, match=r"scale prefetch \(final order\)"):
        _run(args)
    found = []
    _run(args, failures=found)
    found = [message.split(": scale prefetch (final order): ", 1)[1] for message in found]
    assert any(re.search(pattern, message) for message in found), found
    return found


_KERNEL_BACK_EDGE = r"in MAINLOOP_C1\) has been waited for: .*\[MAINLOOP_C0\] " + _BACK_EDGE


def test_odd_kernel_is_checked_on_its_final_order_over_the_back_edge_and_the_exits(odd_kernel):
    args, counts = odd_kernel
    assert counts["nextEpochReads"] == len(args[4]) >= 5
    assert counts["crossRegionReads"] >= counts["nextEpochReads"]
    for label in ("MAINLOOP_C0", "NGLL_C1", "NLL_C0"):
        assert counts["consumerRegions"].get(label), label
    assert _run(args) == counts


def test_even_kernel_that_prefetches_is_checked_too(gp_gfx950, gfx950_iim, assembler):
    args, counts = _emit_checked(gfx950_iim, assembler, _EVEN_8X4)
    assert not args[1], "an even kernel has no selector register"
    assert counts["nextEpochReads"] == len(args[4]) > 0 and counts["consumerRegions"].get("MAINLOOP_C0")


def test_first_consumer_moved_ahead_of_the_covering_wait_on_the_back_edge_is_refused(odd_kernel):
    args, _counts = odd_kernel
    saved = _snapshot(args[0])
    try:
        _first_mfma_ahead_of_the_drain(args, "MAINLOOP_C0")
        _refuses(args, r"is read before its read \(ds_read_b32 .* " + _KERNEL_BACK_EDGE)
    finally:
        _restore(saved)
    _run(args)


def test_relaxed_covering_wait_is_refused_where_it_leaves_a_read_in_flight(odd_kernel):
    args, _counts = odd_kernel
    wait = _full_drain(args, "MAINLOOP_C0")[2]
    try:
        # lgkmcnt(1): every read of C1's tail has an LDS op behind it, so in order it has returned; the preloop's
        # last seed read has none behind it, and that entry is what fails
        wait.dscnt = 1
        found = _refuses(args, r"in PRELOOP\) has been waited for: .*\[MAINLOOP_C0\] \(path: PRELOOP -> ")
        assert all(" in PRELOOP)" in message for message in found), found
        # lgkmcnt(15): the counter saturates, the wait says nothing, and the back edge fails as well
        wait.dscnt = 15
        _refuses(args, _KERNEL_BACK_EDGE)
    finally:
        wait.dscnt = 0
    _run(args)


def test_scalar_load_behind_a_prefetch_read_leaves_only_a_full_drain(odd_kernel):
    from rocisa.container import sgpr
    from rocisa.instruction import SLoadB32
    args, _counts = odd_kernel
    wait = _full_drain(args, "MAINLOOP_C0")[2]
    saved = _snapshot(args[0])
    try:
        wait.dscnt = 1
        found = []
        _run(args, failures=found)
        assert not any(" in MAINLOOP_C1)" in message for message in found), found      # the control: see the test above
        container, index, _ = [x for x in _leaves(args[0], args[3], "MAINLOOP_C1") if id(x[2]) in args[4]][-1]
        items = list(container.items())
        items.insert(index + 1, SLoadB32(dst=sgpr(40), base=sgpr(42), soffset=0, comment=""))
        container.setItems(items)
        _refuses(args, _KERNEL_BACK_EDGE)      # the scalar load may return out of order: the partial wait covers nothing
        wait.dscnt = 0
        _run(args)                             # a full drain covers the reads again
    finally:
        wait.dscnt = 0
        _restore(saved)
    _run(args)


def test_exit_body_that_consumes_ahead_of_its_wait_is_refused(odd_kernel):
    args, _counts = odd_kernel
    saved = _snapshot(args[0])
    try:
        _first_mfma_ahead_of_the_drain(args, "NGLL_C1")
        _refuses(args, r"in MAINLOOP_C1\) has been waited for: v_mfma.*\[NGLL_C1\] \(path: MAINLOOP_C1 -> .*NGLL_C1\)")
    finally:
        _restore(saved)
    _run(args)


def test_prefetch_read_missing_from_the_final_order_is_an_error(gp_gfx950, gfx950_iim, assembler):
    """The next-epoch rule looks the reads up by identity: a pass that rebuilt them must not leave it empty."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    check = LS.checkScalePrefetchPaths
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(LS, "checkScalePrefetchPaths", lambda module, selectors, where, regions, nextEpochReads=(), failures=None:
                   check(module, selectors, where, regions, set(), failures))
        with pytest.raises(OddScaleSchemeError, match=r"scale prefetch \(final order\): 0 of the \d+ scale reads placed for the next epoch"):
            _emit(gfx950_iim, assembler, _ODD_9X8, **_DU128)


# ---------------------------------------------------------------------------
# The fused-store arms, and what the check does not walk
# ---------------------------------------------------------------------------
_FUSED_5X4 = [16, 16, 128, 1, 1, 5, 4, 2, 2]     # with StreamK 3 the kernel has the fused store (PostLoopStoreInNll)


@pytest.fixture(scope="module")
def fused_kernel(gp_gfx950, gfx950_iim, assembler):
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    seen = []
    check = LS.checkScalePrefetchPaths

    def record(module, selectorVgprs, where, regions, nextEpochReads=(), failures=None):
        counts = check(module, selectorVgprs, where, regions, nextEpochReads, failures)
        seen.append(((module, set(selectorVgprs), where, dict(regions), set(nextEpochReads)), counts))
        return counts

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(LS, "checkScalePrefetchPaths", record)
        _emit(gfx950_iim, assembler, _FUSED_5X4, StreamK=3, **_DU128)
    assert len(seen) == 1
    return seen[0]


_FUSED_ARMS = ("NGLL_C0_INIT", "NLL_C0_FUSED", "NGLL_C1_INIT", "NLL_C1_FUSED")


def test_fused_store_arms_are_walked_under_their_own_names(fused_kernel):
    """The loop of an arm is woven into a module of another name; the check is told which it is."""
    args, counts = fused_kernel
    assert set(_FUSED_ARMS) <= set(args[3].values())
    # the arm behind C1 consumes what C1's tail read for the next epoch, the arm that runs the next epoch what the
    # exit body ahead of it loaded
    assert counts["consumerRegions"].get("NGLL_C1_INIT") and counts["consumerRegions"].get("NLL_C0_FUSED")


def test_fused_arm_that_consumes_ahead_of_its_wait_is_refused(fused_kernel):
    args, _counts = fused_kernel
    saved = _snapshot(args[0])
    try:
        _first_mfma_ahead_of_the_drain(args, "NGLL_C1_INIT")
        _refuses(args, r"in MAINLOOP_C1\) has been waited for: v_mfma.*\[NGLL_C1_INIT\] \(path: MAINLOOP_C1 -> .*NGLL_C1_INIT\)")
    finally:
        _restore(saved)
    _run(args)


def _scheduler(**over):
    from rocisa.code import Module
    scheduler = types.SimpleNamespace(
        halfDisjoint=True, _entry_scales_qualify=lambda: True, _nextEpochScaleReads=[], _tail_merged_scheduler=None,
        _fusedExitArms={}, _regionLabels=set(), config=types.SimpleNamespace(scaleGroupReadTensors=()),
        _emitter=types.SimpleNamespace(tileInfoMap={}))
    scheduler.__dict__.update(over)
    writer = types.SimpleNamespace(states=types.SimpleNamespace(kernelName="some_kernel"))
    return scheduler, writer, Module("MainAndExitLoops")


def test_kernel_with_a_four_deep_tail_that_prefetches_stops_the_build():
    """The tail is another schedule with registers and reads of its own: not walked, so not accepted silently."""
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    scheduler, writer, module = _scheduler(_tail_merged_scheduler=object())
    with pytest.raises(OddScaleSchemeError, match=r"^some_kernel: scale prefetch \(final order\): the kernel prefetches entry scales "
                                                  r"and has a four-deep tail, whose bodies this check does not walk"):
        LogicalScheduler._checkScalePrefetchPaths(scheduler, writer, module)
    # a kernel that does not prefetch is not this check's business
    scheduler, writer, module = _scheduler(_tail_merged_scheduler=object(), _entry_scales_qualify=lambda: False)
    LogicalScheduler._checkScalePrefetchPaths(scheduler, writer, module)


def test_fused_arm_outside_the_loop_module_stops_the_build():
    from rocisa.code import Module
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    scheduler, writer, module = _scheduler(_fusedExitArms={"NLL_C0_FUSED": [Module("elsewhere")]})
    with pytest.raises(OddScaleSchemeError, match=r"the fused-store arms NLL_C0_FUSED are not part of the loop and its exits"):
        LogicalScheduler._checkScalePrefetchPaths(scheduler, writer, module)
