# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""FinalOrderRules: the rules of the final-order check, on instruction lists built by hand.

Each rule is run alone through checkFinalOrder on a small flow with labels
and branches, so what is pinned is the rule on the paths of the code and
not on one region in a straight line:
  * ReadsRetireBeforeMfmas: data and scale operands, the back edge, an
    exit, a path from the preloop, and the rule that finds no MFMA;
  * BarriersFollowReadDrain: the back edge and the way in from the code
    ahead of the loop, the drain in straight line within a region, only
    the regions named, and the rule that finds no barrier;
  * ScaleFixOrder: what a path knows of a register across regions and
    labels, and the distance behind a fix-up's VALU write;
  * ScalePrefetchPaths: one case per rule of it (the cases on real kernels
    are in test_subtile_scale_prefetch_paths.py);
  * the rules together: one walk, the first rule by priority is raised.
"""

import pytest

pytestmark = pytest.mark.unit

_SELECTOR = 9


@pytest.fixture(autouse=True)
def _gfx950_rocisa(gfx950_iim):
    """rocisa spells an MFMA after its active kernel."""
    import rocisa
    rocisa.rocIsa.getInstance().setKernel((9, 5, 0), 64)


def _builders():
    """Scale registers v3, v4, v5 (selector v9), data registers v50.. (A) and v60.. (B), and the labels and branches of a loop."""
    from rocisa.code import Label
    from rocisa.container import DSModifiers, VOP3PModifiers, sgpr, vgpr
    from rocisa.enum import InstType
    from rocisa.instruction import (
        DSLoadB32, DSLoadB128, MFMAInstruction, MXMFMAInstruction, SBarrier, SBranch, SCBranchSCC0, SLoadB32, SNop,
        SWaitCnt, VPermB32)
    read = lambda dst: DSLoadB32(dst=vgpr(dst), src=vgpr(20), ds=DSModifiers(offset=0), comment="")
    fix = lambda dst, source: VPermB32(dst=vgpr(dst), src0=vgpr(source), src1=vgpr(dst), src2=vgpr(_SELECTOR), comment="")
    wait = lambda count: SWaitCnt(dscnt=count, vlcnt=-1, vscnt=-1, comment="")
    mfma = lambda sa: MXMFMAInstruction(
        instType=InstType.INST_F8, accType=InstType.INST_F32, variant=[16, 16, 128, 1],
        acc=vgpr(40, 8), a=vgpr(50, 8), b=vgpr(60, 8), acc2=vgpr(40, 8), mxsa=vgpr(sa), mxsb=vgpr(7),
        vop3=VOP3PModifiers(op_sel=[0, 0], op_sel_hi=[0, 0]), comment="")
    return {
        "read3": lambda: read(3), "read4": lambda: read(4), "read5": lambda: read(5),
        "next3": lambda: read(3), "next5": lambda: read(5),
        "dataA": lambda: DSLoadB128(dst=vgpr(50, 4), src=vgpr(21), ds=DSModifiers(offset=0), comment=""),
        "dataB": lambda: DSLoadB128(dst=vgpr(64, 4), src=vgpr(21), ds=DSModifiers(offset=0), comment=""),
        "other": lambda: DSLoadB128(dst=vgpr(90, 4), src=vgpr(21), ds=DSModifiers(offset=0), comment=""),
        "wait0": lambda: wait(0), "wait1": lambda: wait(1), "wait2": lambda: wait(2),
        "mfma3": lambda: mfma(3), "mfma4": lambda: mfma(4), "mfma5": lambda: mfma(5),
        "plain": lambda: MFMAInstruction(instType=InstType.INST_F32, accType=InstType.INST_F32, variant=[16, 16, 32],
                                         mfma1k=False, acc=vgpr(40, 4), a=vgpr(50, 4), b=vgpr(60, 4), acc2=vgpr(40, 4),
                                         comment=""),
        "fix3": lambda: fix(3, 3), "fix34": lambda: fix(3, 4), "fix4": lambda: fix(4, 4), "fix5": lambda: fix(5, 5),
        "nop0": lambda: SNop(waitState=0, comment=""), "nop1": lambda: SNop(waitState=1, comment=""),
        "barrier": lambda: SBarrier(comment=""),
        "sload": lambda: SLoadB32(dst=sgpr(40), base=sgpr(42), soffset=0, comment=""),
        "top": lambda: Label("LoopBeginL", ""), "exit": lambda: Label("ExitC0", ""), "end": lambda: Label("SkipToEnd", ""),
        "skip": lambda: Label("SkipToNLL", ""), "join": lambda: Label("Join", ""),
        "back": lambda: SCBranchSCC0("label_LoopBeginL", ""), "toexit": lambda: SCBranchSCC0("label_ExitC0", ""),
        "toskip": lambda: SCBranchSCC0("label_SkipToNLL", ""), "tojoin": lambda: SCBranchSCC0("label_Join", ""),
        "toend": lambda: SBranch("label_SkipToEnd", ""),
    }


def _run(spec, rules, entry=None, kernel="some_kernel"):
    """checkFinalOrder on 'REGION: names | REGION: names ...'; a region named '-' is code between the regions.
    The reads named next* are handed to a rule that takes nextEpochReads."""
    from rocisa.code import Module
    from tensilelite.Components.Subtile.FinalOrderCheck import ENTRY_DRAINED, EmittedFlow, checkFinalOrder
    build = _builders()
    top = Module("MainAndExitLoops")
    regions, nextEpoch = {}, set()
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
                nextEpoch.add(id(inst))
    made = [rule(nextEpoch) if callable(rule) else rule for rule in rules]
    return checkFinalOrder(EmittedFlow(top, regions, entry=entry or ENTRY_DRAINED), made, kernel=kernel)


def _loop(c0, c1, afterC1="wait0", afterC0="wait0", pre="wait0"):
    """The preloop, C0, an exit from C0 into NLL_C0, C1, the back edge, and the fall-through into NLL_C1."""
    return ("PRELOOP: %s | -: top | MAINLOOP_C0: %s | -: toexit | MAINLOOP_C1: %s | -: back | NLL_C1: %s | -: toend exit "
            "| NLL_C0: %s | -: end" % (pre, c0, c1, afterC1, afterC0))


# ---------------------------------------------------------------------------
# ReadsRetireBeforeMfmas
# ---------------------------------------------------------------------------
def _reads(spec, **kwargs):
    from tensilelite.Components.Subtile.FinalOrderRules import ReadsRetireBeforeMfmas
    return _run(spec, [ReadsRetireBeforeMfmas(**kwargs)])["readsRetireBeforeMfmas"]


def test_mfma_behind_the_drain_of_its_operand_reads_passes_and_is_counted_per_region():
    counts = _reads(_loop("dataA dataB wait0 mfma3 plain", "dataA wait0 mfma3"), requireIn="MAINLOOP_C")
    assert counts == {"mfmas": 3, "regions": {"MAINLOOP_C0": 2, "MAINLOOP_C1": 1}}


@pytest.mark.parametrize("operand, register", [("dataA", 50), ("dataB", 60), ("read3", 3)])
def test_mfma_that_reads_a_register_whose_read_is_in_flight_is_refused(operand, register):
    """Data of A, data of B (a read that covers part of the operand), and a scale operand."""
    with pytest.raises(RuntimeError, match=r"^some_kernel: MAINLOOP_C0: an MFMA reads v%d while the ds_read that writes it "
                                           r"\(MAINLOOP_C0\) has not retired: v_mfma" % register):
        _reads(_loop("%s mfma3" % operand, "wait0"))


def test_read_of_another_register_may_stay_in_flight():
    _reads(_loop("other mfma3", "wait0"))


def test_partial_wait_retires_the_reads_ahead_of_the_last():
    _reads(_loop("dataA other wait1 mfma3", "wait0"))
    with pytest.raises(RuntimeError, match="has not retired"):
        _reads(_loop("other dataA wait1 mfma3", "wait0"))
    with pytest.raises(RuntimeError, match="has not retired"):
        _reads(_loop("dataA sload other wait1 mfma3", "wait0"))      # a scalar load may return out of order


def test_read_left_in_flight_over_the_back_edge_is_found():
    with pytest.raises(RuntimeError, match=r"MAINLOOP_C0: an MFMA reads v50 .*\(MAINLOOP_C1\) has not retired"):
        _reads(_loop("mfma3 wait0", "wait0 mfma3 dataA"))
    _reads(_loop("wait0 mfma3", "wait0 mfma3 dataA", afterC1="wait0 mfma3"))


def test_read_left_in_flight_into_an_exit_is_found():
    """The exit of C0 and the fall-through behind C1 are paths like the back edge."""
    with pytest.raises(RuntimeError, match=r"NLL_C0: an MFMA reads v50 .*\(MAINLOOP_C0\)"):
        _reads(_loop("wait0 mfma3 dataA", "wait0 mfma3", afterC0="mfma3"))
    with pytest.raises(RuntimeError, match=r"NLL_C1: an MFMA reads v50 .*\(MAINLOOP_C1\)"):
        _reads(_loop("wait0 mfma3", "wait0 mfma3 dataA", afterC1="mfma3"))


def test_read_of_the_preloop_is_in_flight_in_the_body_it_enters():
    with pytest.raises(RuntimeError, match=r"MAINLOOP_C0: an MFMA reads v50 .*\(PRELOOP\)"):
        _reads(_loop("mfma3 wait0", "wait0", pre="wait0 dataA"))
    # and in an exit the preloop skips to
    spec = "PRELOOP: dataA toskip wait0 | MAINLOOP_C0: wait0 mfma3 | -: skip | NLL_C0: mfma3"
    with pytest.raises(RuntimeError, match=r"NLL_C0: an MFMA reads v50 .*\(PRELOOP\)"):
        _reads(spec)


def test_what_is_in_flight_on_entry_is_unknown_to_a_partial_wait():
    from tensilelite.Components.Subtile.FinalOrderCheck import ENTRY_UNKNOWN
    from tensilelite.Components.Subtile.FinalOrderRules import ReadsRetireBeforeMfmas
    spec = "MAINLOOP_C0: dataA other wait1 mfma3"
    _run(spec, [ReadsRetireBeforeMfmas()])
    with pytest.raises(RuntimeError, match="has not retired"):
        _run(spec, [ReadsRetireBeforeMfmas()], entry=ENTRY_UNKNOWN)


def test_rule_that_finds_no_mfma_where_it_must_is_an_error():
    with pytest.raises(RuntimeError, match="^the main-loop MFMA operand check found no MFMA$"):
        _reads(_loop("wait0", "wait0", afterC1="wait0 mfma3"), requireIn="MAINLOOP_C")
    assert _reads(_loop("wait0", "wait0", afterC1="wait0 mfma3"))["mfmas"] == 1


def test_messages_name_the_region_alone_without_a_kernel():
    from tensilelite.Components.Subtile.FinalOrderRules import ReadsRetireBeforeMfmas
    with pytest.raises(RuntimeError, match=r"^MAINLOOP_C0: an MFMA reads v50 "):
        _run("MAINLOOP_C0: dataA mfma3", [ReadsRetireBeforeMfmas()], kernel="")


# ---------------------------------------------------------------------------
# BarriersFollowReadDrain
# ---------------------------------------------------------------------------
def _barriers(spec, **kwargs):
    from tensilelite.Components.Subtile.FinalOrderRules import BarriersFollowReadDrain
    return _run(spec, [BarriersFollowReadDrain(**kwargs)])["barriersFollowReadDrain"]


def test_barrier_behind_a_full_drain_passes():
    assert _barriers(_loop("dataA wait0 barrier", "wait0 barrier dataA wait0")) == {"barriers": 2}


def test_barrier_with_a_read_in_flight_is_refused():
    with pytest.raises(RuntimeError, match=r"^some_kernel: MAINLOOP_C0: an s_barrier passes with up to 1 local reads in flight$"):
        _barriers(_loop("wait0 dataA barrier", "wait0"))
    with pytest.raises(RuntimeError, match="up to 1 local reads in flight"):
        _barriers(_loop("dataA other wait1 barrier", "wait0"))
    with pytest.raises(RuntimeError, match="an unknown number of local reads in flight"):
        _barriers(_loop("wait0 sload barrier", "wait0"))


def test_barrier_is_held_over_the_back_edge():
    """The body is fine on its own; over the back edge the tail read of C1 is in flight at the barrier of C0."""
    with pytest.raises(RuntimeError, match="MAINLOOP_C0: an s_barrier passes with up to 1"):
        _barriers(_loop("barrier wait0", "wait0 dataA"))
    # the drain of the body before counts: no label or branch between the regions hides it
    _barriers(_loop("barrier", "wait0 barrier dataA wait0"))


def test_drain_is_in_straight_line_ahead_of_the_barrier_within_a_region():
    """A label or a branch of the region between the drain and the barrier: nothing says what another way into the
    label left in flight.  The labels and branches between the regions are the loop's own and are followed."""
    with pytest.raises(RuntimeError, match="MAINLOOP_C0: an s_barrier passes with an unknown number of local reads in flight"):
        _barriers(_loop("wait0 join barrier", "wait0"))
    with pytest.raises(RuntimeError, match="MAINLOOP_C0: an s_barrier passes with an unknown number of"):
        _barriers(_loop("wait0 tojoin barrier join", "wait0"))
    _barriers(_loop("join wait0 barrier", "wait0"))
    _barriers(_loop("wait0 barrier join", "wait0 barrier"))       # C1's own drain is behind the label
    with pytest.raises(RuntimeError, match="MAINLOOP_C1: an s_barrier passes with an unknown number of"):
        _barriers(_loop("wait0 barrier join", "barrier"))
    # a region that is not held is not held to this either
    _barriers(_loop("wait0 barrier", "wait0", afterC1="wait0 join barrier"))


def test_barrier_is_held_on_the_way_in_from_the_preloop():
    with pytest.raises(RuntimeError, match="MAINLOOP_C0: an s_barrier passes with up to 1"):
        _barriers(_loop("barrier wait0", "wait0", pre="wait0 dataA"))


def test_barrier_outside_the_regions_named_is_not_held():
    assert _barriers(_loop("wait0 barrier", "wait0", afterC1="dataA barrier")) == {"barriers": 1}
    with pytest.raises(RuntimeError, match="NLL_C1: an s_barrier passes"):
        _barriers(_loop("wait0 barrier", "wait0", afterC1="dataA barrier"), within="")


def test_rule_that_finds_no_barrier_is_an_error():
    with pytest.raises(RuntimeError, match="^the main-loop barrier check found no s_barrier$"):
        _barriers(_loop("wait0", "wait0", afterC1="barrier"))
    assert _barriers(_loop("wait0", "wait0"), require=False) == {"barriers": 0}


# ---------------------------------------------------------------------------
# ScaleFixOrder
# ---------------------------------------------------------------------------
def _fixes(spec, spacing=False, suffix=" (final order)"):
    from tensilelite.Components.Subtile.FinalOrderRules import ScaleFixOrder
    return _run(spec, [ScaleFixOrder({_SELECTOR}, spacing=spacing, suffix=suffix)]).get("scaleFixOrder")


def _fix_refused(spec, message, **kwargs):
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    with pytest.raises(OddScaleSchemeError, match=message):
        _fixes(spec, **kwargs)


def test_register_read_in_one_region_and_fixed_in_the_next_is_followed_across_them():
    """C1's tail reads v3 for the next C0, which fixes it in front of its MFMAs: the read is known in C0."""
    good = _loop("wait0 fix3 other other mfma3", "wait0 mfma3 read3 other", afterC1="wait0 fix3 other other mfma3",
                 pre="read3")
    assert _fixes(good) == {"fixUps": 2}
    _fix_refused(_loop("fix3 wait0 other other mfma3", "wait0 mfma3 read3 other", pre="read3"),
                 r"^some_kernel: MAINLOOP_C0 \(final order\): a scale fix-up comes before the read of v3 has been waited for: v_perm_b32")
    # the exit behind C1 uses the register C1's tail read, ahead of its wait
    _fix_refused(_loop("wait0 fix3 other other mfma3", "wait0 mfma3 read3 other", afterC1="mfma3 wait0 fix3", pre="read3"),
                 r"NLL_C1 \(final order\): an MFMA comes before the read of its scale register v3 has been waited for")


def test_register_fixed_again_in_the_next_region_without_a_read_is_refused():
    _fix_refused(_loop("read3 wait0 fix3 other other mfma3", "wait0 fix3 other other mfma3"),
                 r"MAINLOOP_C1 \(final order\): a scale register is fixed twice without a read in between")


def test_what_a_path_knows_is_kept_across_a_label():
    _fix_refused("MAINLOOP_C0: read3 join wait1 fix3 other other mfma3", r"a scale fix-up comes before the read of v3")
    _fix_refused("MAINLOOP_C0: read3 wait0 fix3 join fix3 other other mfma3", r"a scale register is fixed twice")
    _fix_refused("MAINLOOP_C0: read3 wait0 mfma3 join fix3 other other mfma3",
                 r"an MFMA comes before the fix-up of its scale register v3: v_mfma")


def test_a_branch_around_the_fix_up_leaves_a_path_that_uses_the_register_unfixed_then_fixes_it():
    """Only the path that skips the fix-up reaches the second one with the register used and not fixed."""
    _fix_refused("MAINLOOP_C0: read3 wait0 tojoin fix3 other other join mfma3 | MAINLOOP_C1: fix3 other other mfma3 read3 wait0",
                 r"MAINLOOP_C0 \(final order\): an MFMA comes before the fix-up of its scale register v3")


def test_flow_without_a_fix_up_is_not_held():
    assert _fixes("MAINLOOP_C0: read3 mfma3") is None


def test_messages_carry_the_suffix_given():
    _fix_refused("MAINLOOP_C0: read3 fix3 wait0 other other mfma3", r"^some_kernel: MAINLOOP_C0: a scale fix-up comes before",
                 suffix="")


@pytest.mark.parametrize("between, kept", [("", 0), ("other", 1), ("nop0", 1), ("top", 0), ("fix5", 1)])
def test_mfma_too_close_behind_a_fix_up_is_refused(between, kept):
    """A label is not an instruction; another fix-up is one."""
    spec = "MAINLOOP_C0: read3 read5 wait0 fix3 %s mfma3" % between
    _fixes(spec)
    _fix_refused(spec, r"^some_kernel: MAINLOOP_C0 \(final order\): an MFMA reads v3 with %d instruction\(s\) between it and the "
                       r"register's scale fix-up; a VALU write needs 2: v_mfma" % kept, spacing=True)


@pytest.mark.parametrize("between", ["other other", "nop1", "nop0 other", "wait0 barrier", "other mfma5"])
def test_mfma_two_instructions_behind_a_fix_up_passes(between):
    _fixes("MAINLOOP_C0: read3 read5 wait0 fix3 %s mfma3" % between, spacing=True)


def test_distance_behind_a_fix_up_is_held_across_regions_and_on_every_path():
    _fix_refused("MAINLOOP_C0: read3 wait0 fix3 | MAINLOOP_C1: mfma3", r"MAINLOOP_C1 \(final order\): an MFMA reads v3 with 0",
                 spacing=True)
    # the branch skips the two instructions that keep the distance
    _fix_refused("MAINLOOP_C0: read3 wait0 fix3 tojoin other other join mfma3", r"an MFMA reads v3 with 1 instruction",
                 spacing=True)
    _fixes("MAINLOOP_C0: read3 wait0 fix3 other tojoin other other join mfma3", spacing=True)


def test_mfma_that_does_not_read_the_fixed_register_may_follow_at_once():
    _fixes("MAINLOOP_C0: read3 read5 wait0 fix3 mfma5 other mfma3", spacing=True)


# ---------------------------------------------------------------------------
# ScalePrefetchPaths
# ---------------------------------------------------------------------------
def _prefetch(spec, failures=None):
    from tensilelite.Components.Subtile.FinalOrderRules import ScalePrefetchPaths
    return _run(spec, [lambda nextEpoch: ScalePrefetchPaths({_SELECTOR}, nextEpoch, failures=failures)],
                entry="unknown")["scalePrefetchPaths"]


_C0, _C1 = "wait0 mfma3 mfma5", "wait0 mfma3 mfma5 next3 next5 other"


def test_prefetched_reads_are_followed_to_the_bodies_that_consume_them():
    counts = _prefetch(_loop(_C0, _C1, afterC1="wait0 mfma3 mfma5", afterC0="wait0 mfma3"))
    assert counts == {"reads": 2, "crossRegionReads": 2, "nextEpochReads": 2, "fixUps": 0, "crossRegionFixUps": 0,
                      "consumerRegions": {"MAINLOOP_C0": 2, "NLL_C1": 2}, "coverRegions": {"MAINLOOP_C0": 2, "NLL_C1": 2}}


def test_prefetch_rules_one_case_each():
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    refused = {
        # completion before use, on the back edge
        _loop("mfma3 wait0 mfma5", _C1, afterC1="wait0 mfma3 mfma5"):
            r"^some_kernel: scale prefetch \(final order\): v3 is read before its read \(ds_read_b32 v3, v20 offset:0 in MAINLOOP_C1\) "
            r"has been waited for: v_mfma\S+ .*\[MAINLOOP_C0\] \(path: MAINLOOP_C1 -> .*branch to label_LoopBeginL -> MAINLOOP_C0\)",
        # what was in flight ahead of the read is unknown without a drain in straight line
        _loop("wait1 mfma3 mfma5", "mfma3 mfma5 next3 next5 other", afterC1="wait0 mfma3 mfma5"): r"v3 is read before its read",
        # no clobber
        _loop(_C0, "wait0 mfma3 next3 other wait0 mfma3 mfma5 next5", afterC1="wait0 mfma3 mfma5"):
            r"the next epoch's read of v3 .* is followed in its own region by a consumer of the epoch it replaces",
        _loop("wait0 mfma5", _C1, afterC1="wait0 mfma5"): r"the next epoch's read of v3 has no consumer in another region",
        # nothing left behind
        "-: top | MAINLOOP_C0: %s | MAINLOOP_C1: %s | -: back" % (_C0, _C1): r"is still in flight where the path leaves the loop and its exits",
    }
    for spec, message in refused.items():
        with pytest.raises(OddScaleSchemeError, match=message):
            _prefetch(spec)


def test_prefetch_fix_up_order_across_regions():
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    fixed = "wait0 fix34 fix4 other other mfma3 mfma4"
    perm = lambda c0=fixed, pre="read3 read4": _loop(c0, "wait0 mfma3 mfma4 next3 read4 other", afterC1=fixed, pre=pre)
    assert _prefetch(perm())["crossRegionFixUps"] == 4
    with pytest.raises(OddScaleSchemeError, match=r"v4 .* is used ahead of its fix-up: .*\[MAINLOOP_C0\]"):
        _prefetch(perm("wait0 fix34 other other mfma3 mfma4 fix4"))
    found = []
    _prefetch(perm(pre="read3"), failures=found)
    assert any("a scale fix-up is reached on a path with no read of v4" in message for message in found), found


def test_prefetch_failures_are_collected_per_read_in_the_order_of_the_reads():
    found = []
    counts = _prefetch(_loop("mfma3 mfma5 wait0", _C1, afterC1="wait0 mfma3 mfma5"), failures=found)
    assert counts["reads"] == 2 and len(found) == 2
    assert "v3 is read before" in found[0] and "v5 is read before" in found[1]


# ---------------------------------------------------------------------------
# The rules together
# ---------------------------------------------------------------------------
def _all():
    from tensilelite.Components.Subtile.FinalOrderRules import (
        BarriersFollowReadDrain, ReadsRetireBeforeMfmas, ScaleFixOrder, ScalePrefetchPaths)
    return [ReadsRetireBeforeMfmas(requireIn="MAINLOOP_C"), BarriersFollowReadDrain(within="MAINLOOP_C"),
            lambda nextEpoch: ScalePrefetchPaths({_SELECTOR}, nextEpoch), ScaleFixOrder({_SELECTOR}, spacing=True)]


_GOOD_C0 = "wait0 barrier fix3 other other mfma3 mfma5"
_GOOD_C1 = "wait0 barrier mfma3 mfma5 next3 next5 other wait0"


def test_one_walk_holds_every_rule():
    counts = _run(_loop(_GOOD_C0, _GOOD_C1, afterC1=_GOOD_C0, afterC0="wait0 mfma3", pre="read3 read5 wait0"), _all(),
                  entry="unknown")
    assert set(counts) == {"flow", "readsRetireBeforeMfmas", "barriersFollowReadDrain", "scaleFixOrder", "scalePrefetchPaths"}
    assert counts["readsRetireBeforeMfmas"]["mfmas"] == 7 and counts["barriersFollowReadDrain"]["barriers"] == 2


def test_first_rule_by_priority_is_the_one_raised():
    """One defect that every rule sees: C1 ends without its drain, so C0's barrier, fix-up and MFMAs come too early."""
    from tensilelite.Components.Subtile.SubtileScaleEmit import OddScaleSchemeError
    broken = _loop("barrier fix3 other other mfma3 mfma5 wait0", _GOOD_C1[:-6], afterC1=_GOOD_C0, afterC0="wait0 mfma3",
                   pre="read3 read5 wait0")
    with pytest.raises(OddScaleSchemeError, match=r"a scale fix-up comes before the read of v3 has been waited for"):
        _run(broken, _all(), entry="unknown")
    from tensilelite.Components.Subtile.FinalOrderRules import BarriersFollowReadDrain, ReadsRetireBeforeMfmas
    with pytest.raises(RuntimeError, match="an s_barrier passes with"):
        _run(broken, [ReadsRetireBeforeMfmas(), BarriersFollowReadDrain()], entry="unknown")
    with pytest.raises(RuntimeError, match="an MFMA reads v"):
        _run(broken, [ReadsRetireBeforeMfmas()], entry="unknown")
