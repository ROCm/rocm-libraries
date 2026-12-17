# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""FinalOrderCheck: the path model and the machine state of the final-order check.

The rules of the check (FinalOrderRules) are pinned in
test_subtile_final_order_rules.py, test_subtile_scale_prefetch_paths.py and
test_subtile_mxfp8_odd_scale_modes.py.  These tests pin what every rule
stands on, with a rule that only records the state it is shown:
  * EmittedFlow: the region an instruction is named by, what counts as a
    label, where control goes from a branch, a long branch, an indirect jump
    and a branch out of the module, and where a flow is entered;
  * the state: what a wait retires (in order, the saturated counter, more
    reads in flight than the counter tells apart), and what leaves only a
    full drain (a scalar load, an LDS write, raw text, an indirect jump, an
    unknown entry);
  * the walk: every path once, a join met again in the same state ends the
    path, the loop back edge and both sides of a branch are followed, a rule
    is told of a label and of where a path leaves, and the path a message
    names;
  * checkFinalOrder: the failures of the first rule by priority are raised,
    in the order the rule gave them.
"""

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _gfx950_rocisa(gfx950_iim):
    """rocisa spells an instruction after its active kernel."""
    import rocisa
    rocisa.rocIsa.getInstance().setKernel((9, 5, 0), 64)


def _builders():
    from rocisa.code import Label, TextBlock
    from rocisa.container import ContinuousRegister, DSModifiers, sgpr, vgpr
    from rocisa.instruction import (
        DSLoadB128, DSStoreB32, SBarrier, SBranch, SCBranchSCC0, SEndpgm, SLoadB32, SLongBranchPositive,
        SSetPCB64, SWaitCnt, VMovB32)
    wait = lambda count: SWaitCnt(dscnt=count, vlcnt=-1, vscnt=-1, comment="")
    build = {
        "wait0": lambda: wait(0), "wait1": lambda: wait(1), "wait2": lambda: wait(2), "wait14": lambda: wait(14),
        "wait15": lambda: wait(15), "waitgr": lambda: SWaitCnt(vlcnt=0, comment=""),
        "probe": lambda: SBarrier(comment=""),
        "sload": lambda: SLoadB32(dst=sgpr(40), base=sgpr(42), soffset=0, comment=""),
        "lwrite": lambda: DSStoreB32(dstAddr=vgpr(2), src=vgpr(3), ds=DSModifiers(offset=0), comment=""),
        "valu": lambda: VMovB32(dst=vgpr(70), src=vgpr(71), comment=""),
        "raw": lambda: TextBlock("s_load_dword s1, s[2:3], 0\n"),
        "comment": lambda: TextBlock("// only a comment\n"),
        "textlabel": lambda: TextBlock(".align 16\nlabel_Aligned:\n"),
        "top": lambda: Label("Top", ""), "mid": lambda: Label("Mid", ""), "end": lambda: Label("End", ""),
        "back": lambda: SCBranchSCC0("label_Top", ""), "tomid": lambda: SCBranchSCC0("label_Mid", ""),
        "toend": lambda: SBranch("label_End", ""), "toaligned": lambda: SBranch("label_Aligned", ""),
        "outside": lambda: SBranch("label_NotInTheModule", ""),
        "long": lambda: SLongBranchPositive(Label("End", ""), ContinuousRegister(10, 3), ""),
        "call": lambda: SSetPCB64(src=sgpr(44, 2), comment=""),
        "endpgm": lambda: SEndpgm(comment=""),
    }
    for n in range(20):      # r0..r19: reads of v100, v104, ...
        build["r%d" % n] = lambda n=n: DSLoadB128(dst=vgpr(100 + 4 * n, 4), src=vgpr(1), ds=DSModifiers(offset=0), comment="")
    return build


def _flow(spec, entry=None, regions=True):
    """EmittedFlow of 'REGION: names | REGION: names ...'; a region named '-' is code between the regions."""
    from rocisa.code import Module
    from tensilelite.Components.Subtile.FinalOrderCheck import ENTRY_DRAINED, EmittedFlow
    build = _builders()
    top, named = Module("Top"), {}
    for part in spec.split("|"):
        name, order = (x.strip() for x in part.split(":"))
        target = top
        if name != "-":
            target = Module(name)
            named[id(target)] = name
            top.add(target)
        for item in order.split():
            target.add(build[item]())
    return EmittedFlow(top, named if regions else None, entry=entry or ENTRY_DRAINED)


def _index(flow, text, nth=0):
    """Index of the nth instruction whose text starts with ``text``."""
    return [i for i in range(len(flow.items)) if flow.instruction(i).startswith(text)][nth]


def _probe():
    """A rule that records, at each s_barrier and where a path leaves, the state it is shown."""
    from tensilelite.Components.Subtile.FinalOrderCheck import FinalOrderRule

    class Probe(FinalOrderRule):
        name = "probe"

        def begin(self, check):
            self.check, self.seen, self.left = check, [], []
            return True

        def barrier(self, st, _own, i):
            reads = sorted(int(self.check.flow.instruction(read).split()[1].strip("v[,").split(":")[0]) for read in st.inFlight)
            self.seen.append(("blocked" if st.blocked else "in order", reads, tuple(st.path(None))))

        def leave(self, st, _own, cameFrom):
            self.left.append(self.check.flow.instruction(cameFrom))

    return Probe()


def _seen(spec, entry=None):
    """What the probe saw at each s_barrier of spec: [(blocked or in order, registers of the reads in flight)]."""
    from tensilelite.Components.Subtile.FinalOrderCheck import checkFinalOrder
    probe = _probe()
    checkFinalOrder(_flow(spec, entry), [probe])
    return [(how, reads) for how, reads, _path in probe.seen]


# ---------------------------------------------------------------------------
# EmittedFlow
# ---------------------------------------------------------------------------
def test_an_instruction_is_named_by_the_region_map_then_by_the_outermost_module_around_it():
    from rocisa.code import Module
    from tensilelite.Components.Subtile.FinalOrderCheck import OUTSIDE_REGIONS, EmittedFlow
    build = _builders()
    top, body, woven, inner, wrapper = Module("Top"), Module("NLL_C0"), Module("NLL_C0_woven"), Module("inner"), Module("Preloop")
    body.add(build["r0"]())
    inner.add(build["r1"]())
    woven.add(inner)
    wrapper.add(build["r2"]())
    for item in (body, woven, wrapper, build["r3"]()):
        top.add(item)
    flow = EmittedFlow(top, {id(body): "NLL_C0", id(woven): "NLL_C0_FUSED"})
    assert flow.region == ["NLL_C0", "NLL_C0_FUSED", "Preloop", OUTSIDE_REGIONS]
    # a region checked on its own is given its name
    assert EmittedFlow(body, name="NLL_C0").region == ["NLL_C0"]


def test_labels_are_label_items_and_text_that_holds_only_labels_and_directives():
    from tensilelite.Components.Subtile.FinalOrderCheck import _LABEL, _OTHER, _SKIP
    flow = _flow("-: top textlabel comment raw")
    assert [flow.kind[i] for i in range(4)] == [_LABEL, _LABEL, _SKIP, _OTHER]
    assert flow.labelAt == {"label_Top": 0, "label_Aligned": 1}
    assert flow.blocks[3] and flow.issued[3] is None, "raw text may issue anything"
    assert flow.blocks[1] and not flow.blocks[0], "and so may text that holds a label, which is a label as well"


def test_successors_of_branches():
    from tensilelite.Components.Subtile.FinalOrderCheck import _INDIRECT_CALL
    flow = _flow("-: top r0 tomid r1 mid toend r2 end outside call endpgm")
    at = lambda text, nth=0: _index(flow, text, nth)
    assert flow.succ[at("ds_read")] is None, "fall-through"
    assert flow.succ[at("s_cbranch")] == ((at("label_Mid"), "label_Mid"), (at("s_cbranch") + 1, None))
    assert flow.succ[at("s_branch")] == ((at("label_End"), "label_End"),)
    assert flow.succ[at("s_branch", 1)] == ((None, "label_NotInTheModule"),), "a label outside the module: the path leaves"
    assert flow.succ[at("s_setpc")] == ((at("s_setpc") + 1, _INDIRECT_CALL),), "a jump through a register returns behind it"
    assert flow.succ[at("s_endpgm")] == ((None, "s_endpgm"),)


def test_long_branch_goes_to_its_label_and_text_labels_are_branch_targets():
    flow = _flow("-: long r0 end toaligned r1 textlabel")
    jump = _index(flow, "s_setpc")
    assert flow.succ[jump] == ((_index(flow, "label_End"), "label_End"),)
    assert flow.succ[_index(flow, "s_branch")] == ((len(flow.items) - 1, "label_Aligned"),)
    # the read behind each unconditional branch is reached by nothing
    assert flow.entries == [0, _index(flow, "ds_read"), _index(flow, "ds_read", 1)]


def test_flow_is_entered_at_its_first_instruction_only_when_everything_else_is_reached():
    assert _flow("-: top r0 tomid r1 mid back").entries == [0]


# ---------------------------------------------------------------------------
# The state: what is in flight and what a wait retires
# ---------------------------------------------------------------------------
def test_a_wait_for_n_retires_all_but_the_reads_issued_last():
    assert _seen("B: r0 r1 r2 probe wait2 probe wait1 probe wait0 probe") == [
        ("in order", [100, 104, 108]), ("in order", [104, 108]), ("in order", [108]), ("in order", [])]


def test_a_wait_for_at_least_what_is_in_flight_retires_nothing():
    assert _seen("B: r0 r1 wait2 probe waitgr probe") == [("in order", [100, 104])] * 2


def test_saturated_counter_is_not_a_wait():
    assert _seen("B: r0 r1 r2 wait15 probe wait14 probe") == [("in order", [100, 104, 108])] * 2


def test_reads_older_than_the_counter_tells_apart_are_retired_by_any_wait_that_waits():
    sixteen = " ".join("r%d" % n for n in range(16))
    newest = lambda count: [100 + 4 * n for n in range(16 - count, 16)]
    assert _seen("B: %s probe wait14 probe" % sixteen) == [("in order", newest(16)), ("in order", newest(14))]
    assert _seen("B: %s wait15 probe" % sixteen) == [("in order", newest(16))]


@pytest.mark.parametrize("op", ["sload", "lwrite", "raw", "textlabel", "call"])
def test_what_may_return_out_of_order_leaves_only_a_full_drain(op):
    """A scalar load, an LDS write, raw text (even text that holds only a label and a directive), the callee of an
    indirect jump: a partial wait retires nothing."""
    assert _seen("B: r0 %s r1 r2 wait1 probe wait0 probe r3 r4 wait1 probe" % op) == [
        ("blocked", [100, 104, 108]), ("in order", []), ("in order", [116])]
    # ahead of the reads as well
    assert _seen("B: %s r0 r1 wait1 probe" % op)[0] == ("blocked", [100, 104])


@pytest.mark.parametrize("op", ["valu", "comment", "top", "waitgr"])
def test_what_issues_no_lgkm_op_leaves_the_order_known(op):
    assert _seen("B: r0 %s r1 wait1 probe" % op) == [("in order", [104])]


def test_entry_states():
    from tensilelite.Components.Subtile.FinalOrderCheck import ENTRY_DRAINED, ENTRY_UNKNOWN
    spec = "B: r0 r1 wait1 probe wait0 probe"
    assert _seen(spec, ENTRY_DRAINED) == [("in order", [104]), ("in order", [])]
    assert _seen(spec, ENTRY_UNKNOWN) == [("blocked", [100, 104]), ("in order", [])]


# ---------------------------------------------------------------------------
# The walk
# ---------------------------------------------------------------------------
def test_the_back_edge_is_followed_and_a_state_met_again_ends_the_path():
    """The probe at the top of the loop sees the entry (nothing in flight) and the back edge (the tail read); the
    second time round the state at the label is the one of the first, so the walk stops."""
    from tensilelite.Components.Subtile.FinalOrderCheck import checkFinalOrder
    flow = _flow("-: top | C0: probe wait0 r0 | -: back")
    probe = _probe()
    counts = checkFinalOrder(flow, [probe])
    assert [(how, reads) for how, reads, _ in probe.seen] == [("in order", []), ("in order", [100])]
    assert counts["flow"] == {"instructions": 5, "states": 2}     # label_Top: from the entry, and over the back edge
    assert probe.left == ["s_cbranch_scc0 label_Top"] * 2, "the fall-through leaves the module, in either state"


def test_both_sides_of_a_branch_are_followed():
    assert _seen("-: r0 tomid wait0 mid probe") == [("in order", [100]), ("in order", [])]      # taken first


def test_two_paths_that_join_in_one_state_go_on_once():
    from tensilelite.Components.Subtile.FinalOrderCheck import checkFinalOrder
    probe = _probe()
    checkFinalOrder(_flow("-: wait0 tomid valu mid r0 probe"), [probe])
    assert len(probe.seen) == 1


def test_code_nothing_leads_to_is_entered_like_the_flow():
    from tensilelite.Components.Subtile.FinalOrderCheck import ENTRY_UNKNOWN
    assert _seen("-: r0 toend r1 wait1 probe end probe") == [("in order", [100]), ("in order", [104]), ("in order", [104])]
    assert ("blocked", [104]) in _seen("-: r0 toend r1 wait1 probe end probe", ENTRY_UNKNOWN)


def test_path_names_the_regions_and_the_branches_taken():
    """The path is what a message shows; it is not part of the state, so the read of C1 is what tells the two apart."""
    from tensilelite.Components.Subtile.FinalOrderCheck import OUTSIDE_REGIONS, checkFinalOrder
    probe = _probe()
    checkFinalOrder(_flow("C0: valu | -: tomid | C1: r0 | -: mid | X: probe"), [probe])
    paths = {path for _how, _reads, path in probe.seen}
    # the regions entered and the branches taken since the start (a rule adds the region it starts from)
    assert paths == {(OUTSIDE_REGIONS, "branch to label_Mid", "X"), (OUTSIDE_REGIONS, "C1", OUTSIDE_REGIONS, "X")}


def test_a_rule_is_told_of_every_label_on_a_path():
    from tensilelite.Components.Subtile.FinalOrderCheck import FinalOrderRule, checkFinalOrder

    class Labels(FinalOrderRule):
        name = "labels"

        def begin(self, check):
            self.check, self.seen = check, []
            return True

        def label(self, st, _own, i):
            self.seen.append(self.check.flow.instruction(i).splitlines()[-1])

    rule = Labels()
    checkFinalOrder(_flow("-: top valu textlabel toend mid end"), [rule])
    assert rule.seen == ["label_Top:", "label_Aligned:", "label_End:", "label_Mid:", "label_End:"]      # label_Mid is entered on its own


def test_a_rule_is_told_where_a_path_leaves():
    from tensilelite.Components.Subtile.FinalOrderCheck import checkFinalOrder
    probe = _probe()
    checkFinalOrder(_flow("-: valu tomid outside mid endpgm"), [probe])
    assert sorted(probe.left) == ["s_branch label_NotInTheModule", "s_endpgm"]


# ---------------------------------------------------------------------------
# checkFinalOrder
# ---------------------------------------------------------------------------
def _failing(name_, priority_, error_, orders):
    from tensilelite.Components.Subtile.FinalOrderCheck import FinalOrderRule

    class Failing(FinalOrderRule):
        name, priority, error = name_, priority_, error_

        def begin(self, check):
            self.check = check
            return True

        def barrier(self, st, _own, i):
            for order in orders:
                self.check.fail(self, order, "%s %d" % (name_, order))

        def finish(self):
            return {"seen": True}

        def refuse(self, messages):
            raise self.error("; ".join(messages))

    return Failing()


def test_failures_of_the_first_rule_by_priority_are_raised_in_the_order_the_rule_gave():
    from tensilelite.Components.Subtile.FinalOrderCheck import checkFinalOrder
    first, second = _failing("first", 1, ValueError, [7, 3]), _failing("second", 2, KeyError, [1])
    with pytest.raises(ValueError, match="^first 3; first 7$"):
        checkFinalOrder(_flow("B: probe"), [second, first])


def test_counts_are_returned_per_rule():
    from tensilelite.Components.Subtile.FinalOrderCheck import checkFinalOrder
    counts = checkFinalOrder(_flow("B: valu"), [_failing("quiet", 1, ValueError, [1])])
    assert counts == {"flow": {"instructions": 1, "states": 1}, "quiet": {"seen": True}}


def test_where_names_the_kernel_and_the_region():
    from tensilelite.Components.Subtile.FinalOrderCheck import _Check
    flow = _flow("C0: valu")
    assert _Check(flow, [], "some_kernel").where(0, " (final order)") == "some_kernel: C0 (final order)"
    assert _Check(flow, [], "").where(0) == "C0"
