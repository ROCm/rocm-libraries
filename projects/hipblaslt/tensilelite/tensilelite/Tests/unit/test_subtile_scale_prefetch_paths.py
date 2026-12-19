# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""FinalOrderRules.ScalePrefetchPaths: a scale register read in one body and used in another.

A dual-period MXFP8 kernel that prefetches its entry scales (even tiles, and
odd tiles on "modtile" or on "perm" with 7 tiles or more) reads them in the
tail of C1 for the next C0, seeds them in the preloop, and loads the next
epoch in an exit body for its NLL.  The rule follows every scale read over
the paths of the preloop, the loop and the exits (FinalOrderCheck) to its
first consumer, and a register that a fix-up names on to its next read.

These tests pin, on instruction lists built by hand and on the final order of
real kernels:
  * completion before use on the back edge and on the exits, with the
    in-order rule for a partial wait and a full drain once a scalar load can
    be in flight;
  * that a read for the next epoch has no consumer left in its own region;
  * the fix-up order of a register read in one region and fixed in another
    ("perm"): one fix-up between two reads and ahead of every MFMA, the
    source register as read and used once, both registers of a fix-up from
    one state of the scale buffer, and a read on every path into a fix-up;
  * that a path may not leave the module with a read in flight;
  * that the rule runs for every kernel that prefetches, even tiles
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
_PERM_13X4 = [16, 16, 128, 1, 1, 13, 4, 1, 4]   # MT208x256, "perm" on M: entry scales prefetched in C1, fixed in C0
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
        VPermB32, VXorB32)
    read = lambda dst, address=20: DSLoadB32(dst=vgpr(dst), src=vgpr(address), ds=DSModifiers(offset=0), comment="")
    fix = lambda dst, source: VPermB32(dst=vgpr(dst), src0=vgpr(source), src1=vgpr(dst), src2=vgpr(_SELECTOR), comment="")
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
        "fix3": lambda: fix(3, 3),
        # "perm": v3 takes its upper bytes from v4 as read, v4 (the last register) from itself; v20 is the
        # address register of the scale reads, swapped once per epoch
        "read4": lambda: read(4), "next4": lambda: read(4), "read4other": lambda: read(4, 22), "mfma4": lambda: mfma(4),
        "fix34": lambda: fix(3, 4), "fix4": lambda: fix(4, 4), "fix54": lambda: fix(5, 4),
        "swap": lambda: VXorB32(dst=vgpr(20), src0=vgpr(20), src1=vgpr(23), comment=""),
        "valu3": lambda: VMovB32(dst=vgpr(70), src=vgpr(3), comment=""),
        "sload": lambda: SLoadB32(dst=sgpr(40), base=sgpr(42), soffset=0, comment=""),
        "top": lambda: Label("LoopBeginL", ""), "exit": lambda: Label("ExitC0", ""), "end": lambda: Label("SkipToEnd", ""),
        "back": lambda: SCBranchSCC0("label_LoopBeginL", ""), "toexit": lambda: SCBranchSCC0("label_ExitC0", ""),
        "toend": lambda: SBranch("label_SkipToEnd", ""), "outside": lambda: SBranch("label_NotInTheModule", ""),
        "call": lambda: SSetPCB64(src=sgpr(44, 2), comment=""),
    }


def _check(spec, failures=None):
    """Run the rule on 'REGION: names | REGION: names ...'; a region named '-' is code between the regions.
    The reads named next* are the ones placed for the next epoch."""
    from rocisa.code import Module
    from tensilelite.Components.Subtile.FinalOrderCheck import EmittedFlow, checkFinalOrder
    from tensilelite.Components.Subtile.FinalOrderRules import ScalePrefetchPaths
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
    rule = ScalePrefetchPaths({_SELECTOR}, {id(inst) for inst in nextEpoch}, failures=failures)
    return checkFinalOrder(EmittedFlow(top, regions), [rule], kernel="some_kernel")["scalePrefetchPaths"]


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
    from tensilelite.Components.Subtile.FinalOrderCheck import EmittedFlow, checkFinalOrder
    from tensilelite.Components.Subtile.FinalOrderRules import ScalePrefetchPaths
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    build = _builders()
    top, loop, tail = Module("MainAndExitLoops"), Module("MAINLOOP_C1"), Module("SomeOtherBody")
    for name in "wait0 mfma3 read3".split():
        loop.add(build[name]())
    tail.add(build["mfma3"]())
    top.add(loop)
    top.add(tail)
    with pytest.raises(OddScaleSchemeError, match=r"v3 is read before its read .* \[SomeOtherBody\] \(path: MAINLOOP_C1 -> SomeOtherBody\)"):
        checkFinalOrder(EmittedFlow(top, {id(loop): "MAINLOOP_C1"}), [ScalePrefetchPaths({_SELECTOR})], kernel="some_kernel")


def test_next_epoch_read_ahead_of_a_consumer_of_the_old_epoch_is_refused():
    _refused(_loop(c1="wait0 mfma3 next3 data wait0 mfma3 mfma5 next5"),
             r"the next epoch's read of v3 .* is followed in its own region by a consumer of the epoch it replaces")
    _refused(_loop(afterC1="wait0 mfma5", afterC0="wait0 mfma5", c0="wait0 mfma5"),
             r"the next epoch's read of v3 has no consumer in another region")


def test_read_between_two_consumers_of_one_region_is_refused():
    _refused("-: top | MAINLOOP_C0: wait0 mfma3 read3 wait0 mfma3 | -: back wait0 outside", r"v3 is consumed on both sides of its read")


# ---------------------------------------------------------------------------
# A register read in one region and fixed in another ("perm" entry scales)
# ---------------------------------------------------------------------------
# v3 and v4 are the registers of a "perm" tensor.  The preloop seeds them, C1's tail reads them for the next
# epoch, and every body that starts an epoch (C0, and the NGLL behind C1) fixes them in front of its MFMAs.
_FIXED = "wait0 fix34 fix4 data data mfma3 mfma4"
_PERM_C1 = "wait0 mfma3 mfma4 next3 next4 data"


def _perm_loop(pre="read3 read4", c0=_FIXED, c1=_PERM_C1, afterC1=_FIXED, afterC0="wait0 mfma3 mfma4"):
    return ("PRELOOP: %s | -: top | MAINLOOP_C0: %s | -: toexit | MAINLOOP_C1: %s | -: back | NGLL_C1: %s | -: toend exit "
            "| NGLL_C0: %s | -: end" % (pre, c0, c1, afterC1, afterC0))


def test_fix_up_of_a_register_read_in_another_region_passes_when_every_epoch_fixes_it_once():
    counts = _check(_perm_loop())
    assert counts["reads"] == 4 and counts["nextEpochReads"] == 2 and counts["crossRegionReads"] == 4
    assert counts["fixUps"] == 4 and counts["crossRegionFixUps"] == 4
    assert counts["consumerRegions"] == {"MAINLOOP_C0": 4, "NGLL_C1": 2}
    # one register, fixed from itself
    _check(_perm_loop(pre="read3", c0="wait0 fix3 data data mfma3", c1="wait0 mfma3 next3 data",
                      afterC1="wait0 fix3 data data mfma3", afterC0="wait0 mfma3"))
    # read and fixed in one region is still fine
    _check("-: top | MAINLOOP_C0: read3 wait0 fix3 data data mfma3 | -: back wait0 outside")


def test_register_used_ahead_of_its_fix_up_on_some_path_is_refused():
    # the body the exit from C1 runs starts the epoch C1's tail read, without the fix-ups
    _refused(_perm_loop(afterC1="wait0 mfma3 mfma4"),
             r"v3 \(ds_read_b32 v3, v20 offset:0 in MAINLOOP_C1\) is used ahead of its fix-up: v_mfma\S+ .*\[NGLL_C1\] "
             r"\(path: MAINLOOP_C1 -> .*NGLL_C1\)")
    _refused(_perm_loop(c0="wait0 fix34 data data mfma3 mfma4 fix4"), r"v4 .* is used ahead of its fix-up: .*\[MAINLOOP_C0\]")


def test_fix_up_ahead_of_the_wait_that_covers_its_registers_is_refused():
    _refused(_perm_loop(c0="fix34 wait0 fix4 data data mfma3 mfma4"),
             r"v3 is read before its read \(ds_read_b32 v3, v20 offset:0 in (PRELOOP|MAINLOOP_C1)\) has been waited for: v_perm_b32 ")


def test_register_fixed_twice_in_one_epoch_is_refused():
    _refused(_perm_loop(c0="wait0 fix34 fix4 fix4 data data mfma3 mfma4"), r"v4 is fixed twice without a read in between")
    # C1 fixes again what C0 fixed
    _refused(_perm_loop(c1="wait0 fix4 data data mfma3 mfma4 next3 next4 data"), r"v4 is fixed twice without a read in between")


def test_fix_up_that_takes_its_bytes_from_a_fixed_register_is_refused():
    _refused(_perm_loop(c0="wait0 fix4 fix34 data data mfma3 mfma4"),
             r"a scale fix-up takes its upper bytes from v4, which is already fixed since its read "
             r"\(ds_read_b32 v4, v20 offset:0 in (PRELOOP|MAINLOOP_C1)\): v_perm_b32 v3, v4, v3, v9")


def test_source_register_serves_one_fix_up():
    found = []
    _check(_perm_loop(c0="wait0 fix34 fix54 fix4 data data mfma3 mfma4 mfma5", c1="wait0 mfma3 mfma4 mfma5 next3 next4 next5 data",
                      pre="read3 read4 next5", afterC1="wait0 fix34 fix4 data data mfma3 mfma4", afterC0="wait0 mfma3 mfma4"),
           failures=found)
    assert any(re.search(r"v4 .* gives its upper bytes to a second scale fix-up without a newer read", message) for message in found), found


# Only v3 is prefetched; v4 is read at the epoch start, ahead of the swap of the address register, as the
# registers behind the entry scales of a "perm" tensor are.
_PARTLY = dict(pre="read3", c0="read4 swap wait0 fix34 fix4 data data mfma3 mfma4", c1="wait0 mfma3 mfma4 next3 data",
               afterC1="read4 swap wait0 fix34 fix4 data data mfma3 mfma4")


def test_both_registers_of_a_fix_up_are_read_from_one_state_of_the_scale_buffer():
    _check(_perm_loop(**_PARTLY))
    # the swap ahead of the epoch-start read: v4 would come from the buffer half of the epoch after v3's
    _refused(_perm_loop(**dict(_PARTLY, c0="swap read4 wait0 fix34 fix4 data data mfma3 mfma4")),
             r"a scale fix-up joins v3 \(ds_read_b32 v3, v20 offset:0 in (PRELOOP|MAINLOOP_C1)\) and v4, read behind it from another state "
             r"of the scale buffer .*: v_perm_b32 v3, v4, v3, v9 \[MAINLOOP_C0\]")
    # another address register
    _refused(_perm_loop(**dict(_PARTLY, c0="read4other swap wait0 fix34 fix4 data data mfma3 mfma4")),
             r"a scale fix-up joins v3 .* and v4, read behind it from another state of the scale buffer")


def test_fix_up_reached_without_a_read_of_its_registers_is_refused():
    """The first epoch: no body precedes it, so the preloop has to seed what C1's tail reads later."""
    found = []
    _check(_perm_loop(pre="read3"), failures=found)
    assert any(re.search(r"a scale fix-up is reached on a path with no read of v4: v_perm_b32 v3, v4, v3, v9 \[MAINLOOP_C0\]", message)
               for message in found), found
    assert not any("no read of v3" in message for message in found), found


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
def _emit_checked(gfx950_iim, assembler, mi, **over):
    """What the generator gave the final-order check for one kernel, and what the prefetch rule returned:
    ((module, selector registers, kernel name, regions, ids of the next-epoch reads), counts)."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    seen = []
    check = LS.LogicalScheduler._checkFinalOrder

    def record(self, writer, mainloop, module):
        selectors = self._scaleFixSelectors() if self.config.scaleGroupReadTensors else set()
        given = (module, selectors, writer.states.kernelName, self._finalOrderRegions(module)[0],
                 {id(read) for read in self._nextEpochScaleReads})
        counts = check(self, writer, mainloop, module)
        seen.append((given, counts["scalePrefetchPaths"]))
        return counts

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(LS.LogicalScheduler, "_checkFinalOrder", record)
        _emit(gfx950_iim, assembler, mi, **dict(_DU128, **over))
    assert len(seen) == 1, "the check runs once, on the kernel's final order"
    return seen[0]


@pytest.fixture(scope="module")
def odd_kernel(gp_gfx950, gfx950_iim, assembler):
    return _emit_checked(gfx950_iim, assembler, _ODD_9X8)


def _run(args, failures=None):
    """The prefetch rule alone on what the generator gave the check (and on a mutation of it)."""
    from tensilelite.Components.Subtile.FinalOrderCheck import EmittedFlow, checkFinalOrder
    from tensilelite.Components.Subtile.FinalOrderRules import ScalePrefetchPaths
    module, selectors, kernel, regions, nextEpoch = args
    return checkFinalOrder(EmittedFlow(module, regions), [ScalePrefetchPaths(selectors, nextEpoch, failures=failures)],
                           kernel=kernel)["scalePrefetchPaths"]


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

    class Forgetful(LS.ScalePrefetchPaths):
        def __init__(self, selectorVgprs, nextEpochReads=(), failures=None):
            super().__init__(selectorVgprs, set(), failures)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(LS, "ScalePrefetchPaths", Forgetful)
        with pytest.raises(OddScaleSchemeError, match=r"scale prefetch \(final order\): 0 of the \d+ scale reads placed for the next epoch"):
            _emit(gfx950_iim, assembler, _ODD_9X8, **_DU128)


# ---------------------------------------------------------------------------
# A real "perm" kernel: its entry scales are read in C1 (and seeded in the preloop) and fixed in C0
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def perm_kernel(gp_gfx950, gfx950_iim, assembler):
    return _emit_checked(gfx950_iim, assembler, _PERM_13X4)


def _fix_ups(args, label):
    """The scale fix-ups of a region, in order."""
    return [x for x in _leaves(args[0], args[3], label) if str(x[2]).startswith("v_perm_b32")]


def _remove(leaf):
    container, index, _ = leaf
    items = list(container.items())
    del items[index]
    container.setItems(items)


def _insert(leaf, inst, behind=False):
    container, index, _ = leaf
    items = list(container.items())
    items.insert(index + behind, inst)
    container.setItems(items)


def _mutated(args, mutate, pattern):
    saved = _snapshot(args[0])
    try:
        mutate()
        return _refuses(args, pattern)
    finally:
        _restore(saved)
        _run(args)


def test_perm_kernel_fixes_in_c0_what_c1_and_the_preloop_read(perm_kernel):
    args, counts = perm_kernel
    assert len(args[1]) == 1, "one selector register: M is the odd dimension"
    assert counts["nextEpochReads"] == len(args[4]) > 0
    # 13 tiles are computed 6 + 7: of the 7 registers, C1 reads the three of tiles 0..5 and the one behind them,
    # which the third fix-up takes its upper bytes from
    c1 = [str(x[2]) for x in _leaves(args[0], args[3], "MAINLOOP_C1") if id(x[2]) in args[4] and "// SA " in str(x[2])]
    assert len(c1) == 4, c1
    fixes = _fix_ups(args, "MAINLOOP_C0")
    c0 = [x[2] for x in _leaves(args[0], args[3], "MAINLOOP_C0")]
    firstMfma = next(i for i, inst in enumerate(c0) if str(inst).startswith("v_mfma"))
    assert sum(str(inst).startswith("v_perm_b32") for inst in c0[:firstMfma]) == 3
    assert not any(str(inst).startswith(("ds_read", "s_barrier")) for inst in c0[:firstMfma])
    assert len(fixes) == 7 and counts["crossRegionFixUps"] > 0 and counts["fixUps"] >= counts["crossRegionFixUps"]
    for label in ("MAINLOOP_C0", "NGLL_C1", "NLL_C0"):
        assert counts["consumerRegions"].get(label), label
    assert _run(args) == counts


def test_perm_kernel_without_one_fix_up_is_refused(perm_kernel):
    args, _counts = perm_kernel
    first = _fix_ups(args, "MAINLOOP_C0")[0]
    _mutated(args, lambda: _remove(first),
             r"in MAINLOOP_C1\) is used ahead of its fix-up: v_mfma.*\[MAINLOOP_C0\] " + _BACK_EDGE)


def test_perm_kernel_with_a_fix_up_twice_is_refused(perm_kernel):
    import copy
    args, _counts = perm_kernel
    first = _fix_ups(args, "MAINLOOP_C0")[0]
    found = _mutated(args, lambda: _insert(first, copy.deepcopy(first[2])), r"is fixed twice without a read in between")
    assert any("[MAINLOOP_C0]" in message for message in found), found


def test_perm_kernel_with_two_fix_ups_in_the_other_order_is_refused(perm_kernel):
    """Each register takes its upper bytes from the next one as read, so the fix-ups run in ascending order."""
    args, _counts = perm_kernel
    first, second = _fix_ups(args, "MAINLOOP_C0")[:2]

    def swap():
        _remove(second)
        _insert(first, second[2])

    _mutated(args, swap, r"a scale fix-up takes its upper bytes from v\d+, which is already fixed since its read "
                         r"\(ds_read_b32 .* in MAINLOOP_C1\): .*\[MAINLOOP_C0\] " + _BACK_EDGE)


def test_perm_kernel_with_a_fix_up_ahead_of_the_covering_wait_is_refused(perm_kernel):
    args, _counts = perm_kernel
    first = _fix_ups(args, "MAINLOOP_C0")[0]

    def hoist():
        _remove(first)
        _insert(_full_drain(args, "MAINLOOP_C0"), first[2])

    # C1's tail reads are covered by a wait of C1 itself; the preloop's seeds are not
    _mutated(args, hoist, r"is read before its read \(ds_read_b32 .* in PRELOOP\) has been waited for: v_perm_b32 .*\[MAINLOOP_C0\]")


def test_perm_kernel_without_a_preloop_seed_is_refused(perm_kernel):
    """The seeds are the reads of the first epoch's entry scales; without one a fix-up of C0 has nothing to fix."""
    args, _counts = perm_kernel
    from tensilelite.Components.Subtile.InstructionPredicates import _isCodeModule
    fixed = str(_fix_ups(args, "MAINLOOP_C0")[0][2]).split()[1].rstrip(",")

    def reads(container):
        """Every read of the register, in the order of the module."""
        out = []
        for index, item in enumerate(container.items()):
            if _isCodeModule(item):
                out += reads(item)
            elif str(item).startswith("ds_read_b32 %s," % fixed):
                out.append((container, index, item))
        return out

    found = reads(args[0])
    assert id(found[0][2]) not in args[4] and found[0][0] is not _leaves(args[0], args[3], "MAINLOOP_C0")[0][0], "the preloop's comes first"
    _mutated(args, lambda: _remove(found[0]), r"a scale fix-up is reached on a path with no read of %s: v_perm_b32 %s," % (fixed, fixed))


def test_perm_kernel_whose_epoch_start_read_follows_the_address_swap_is_refused(perm_kernel):
    """The registers behind the entry scales are read in C0, from the buffer half C1's tail read the entry scales
    from: the swap of the address register comes behind them."""
    args, _counts = perm_kernel
    leaves = _leaves(args[0], args[3], "MAINLOOP_C0")
    read = next(x for x in leaves if str(x[2]).startswith("ds_read_b32") and "// SA " in str(x[2]))
    address = str(read[2]).split()[2].rstrip(",")
    swap = next(x for x in leaves if str(x[2]).startswith("v_xor_b32 %s," % address))
    assert leaves.index(read) < leaves.index(swap)

    def hoist():
        _remove(swap)
        _insert(next(x for x in _leaves(args[0], args[3], "MAINLOOP_C0") if x[2] is read[2]), swap[2])

    _mutated(args, hoist, r"a scale fix-up joins v\d+ \(ds_read_b32 .* in MAINLOOP_C1\) and v\d+, read behind it from another state "
                          r"of the scale buffer")


# ---------------------------------------------------------------------------
# The fused-store arms, and what the check does not walk
# ---------------------------------------------------------------------------
_FUSED_5X4 = [16, 16, 128, 1, 1, 5, 4, 2, 2]     # with StreamK 3 the kernel has the fused store (PostLoopStoreInNll)


@pytest.fixture(scope="module")
def fused_kernel(gp_gfx950, gfx950_iim, assembler):
    return _emit_checked(gfx950_iim, assembler, _FUSED_5X4, StreamK=3)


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
    """A scheduler that has only what LogicalScheduler._checkFinalOrder reads, with an empty loop."""
    from rocisa.code import Module
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    scheduler = types.SimpleNamespace(
        halfDisjoint=True, _entry_scales_qualify=lambda: True, _nextEpochScaleReads=[], _tail_merged_scheduler=None,
        _fusedExitArms={}, _regionLabels=set(), config=types.SimpleNamespace(scaleGroupReadTensors=()),
        _emitter=types.SimpleNamespace(tileInfoMap={}))
    scheduler.__dict__.update(over)
    for method in ("_finalOrderRegions", "_mainLoopBodies"):
        setattr(scheduler, method, types.MethodType(getattr(LogicalScheduler, method), scheduler))
    writer = types.SimpleNamespace(states=types.SimpleNamespace(kernelName="some_kernel", archCaps={}))
    return scheduler, writer, Module("MainAndExitLoops")


def test_kernel_with_a_four_deep_tail_that_prefetches_stops_the_build():
    """The tail is another schedule with registers and reads of its own: not walked, so not accepted silently."""
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    scheduler, writer, module = _scheduler(_tail_merged_scheduler=object())
    with pytest.raises(OddScaleSchemeError, match=r"^some_kernel: scale prefetch \(final order\): the kernel prefetches entry scales "
                                                  r"and has a four-deep tail, whose bodies this check does not walk"):
        LogicalScheduler._checkFinalOrder(scheduler, writer, module, module)
    # a kernel that does not prefetch is not held to the prefetch rule
    scheduler, writer, module = _scheduler(_tail_merged_scheduler=object(), halfDisjoint=False)
    assert "scalePrefetchPaths" not in LogicalScheduler._checkFinalOrder(scheduler, writer, module, module)


def test_fused_arm_outside_the_loop_module_stops_the_build():
    from rocisa.code import Module
    from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    scheduler, writer, module = _scheduler(_fusedExitArms={"NLL_C0_FUSED": [Module("elsewhere")]})
    with pytest.raises(OddScaleSchemeError, match=r"the fused-store arms NLL_C0_FUSED are not part of the loop and its exits"):
        LogicalScheduler._checkFinalOrder(scheduler, writer, module, module)
    # every rule goes by what is in the module: a kernel that does not prefetch is stopped as well
    scheduler, writer, module = _scheduler(_fusedExitArms={"NLL_C0_FUSED": [Module("elsewhere")]}, halfDisjoint=False)
    with pytest.raises(RuntimeError, match=r"^some_kernel: final order: the fused-store arms NLL_C0_FUSED are not part of the loop and its exits$"):
        LogicalScheduler._checkFinalOrder(scheduler, writer, module, module)
