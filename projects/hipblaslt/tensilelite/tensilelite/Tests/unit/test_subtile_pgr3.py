# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Subtile PrefetchGlobalRead 3: global reads three K iterations ahead through three LDS buffers (gfx950 MXFP8 TN).

Pins the scheduler geometry that follows from a three-iteration lookahead, the scope the scheduler and
Solution validation enforce, and the shape of the assembly that is generated.
"""

import re
from types import SimpleNamespace

import pytest

from subtile_mxfp8_odd_test_helpers import emit, solve as _solve
from test_subtile_deep_local_read import _built, _config
from tensilelite.Components.Subtile import LogicalScheduler as ls
from tensilelite.Components.Subtile.LogicalScheduler import LRPlacement, LogicalScheduler

pytestmark = pytest.mark.unit

_MT16X16 = [16, 16, 128, 1, 1, 1, 1, 1, 1]
_MT160X128 = [16, 16, 128, 1, 1, 5, 4, 2, 2]
_MT32X32 = [16, 16, 128, 1, 1, 2, 2, 1, 1]
_MAX_VMCNT = 63


def _pgr3(gfx950_iim, assembler, mi=_MT16X16, depth_u=1024, **over):
    over.setdefault("PrefetchLocalRead", 1)
    over.setdefault("PrefetchGlobalRead", 3)
    over.setdefault("WorkGroup", [16, 4, 1])
    over.setdefault("LocalReadVectorWidth", 16)
    return _solve(gfx950_iim, assembler, mi, depth_u, **over)


def _assert_rejected(sol, capsys, reason):
    assert not sol["Valid"]
    assert reason in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Scheduler geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pgr,buffers,offset", [(0, 2, 0), (1, 2, 0), (2, 2, 1), (3, 3, 2)])
def test_the_lds_buffers_and_partition_offset_follow_the_prefetch_distance(pgr, buffers, offset):
    config = _config(plr=1, pgr=pgr)
    assert config.ldsBuffers == buffers
    assert config.offsetPartition == offset


@pytest.mark.parametrize("plr", [1, 2, 3])
def test_every_global_read_of_the_loop_body_loads_three_iterations_ahead(plr):
    scheduler = _built(plr, pgr=3)
    reads = [gr.mtIteration for slot in scheduler._partitions[0] for gr in slot.grs]
    assert reads
    assert set(reads) == {3}


def test_a_prefetch_of_two_loads_two_iterations_ahead():
    scheduler = _built(1, pgr=2)
    assert {gr.mtIteration for slot in scheduler._partitions[0] for gr in slot.grs} == {2}


@pytest.mark.parametrize("pgr,buffers", [(2, 2), (3, 3)])
def test_a_global_read_depends_on_the_local_reads_of_the_tile_sharing_its_buffer(pgr, buffers):
    """The load of MT n+B lands in the buffer MT n is read from, with B LDS buffers."""
    scheduler = _built(1, pgr=pgr)
    deps = [(gr, dep) for slot in scheduler._partitions[0] for gr in slot.grs for dep in gr.deps
            if isinstance(dep.ref, LRPlacement)]
    assert deps
    for gr, dep in deps:
        assert dep.ref.mtIteration + dep.mt_offset == gr.mtIteration - buffers


@pytest.mark.parametrize("pgr,reusing_mt", [(2, 2), (3, 3)])
def test_only_the_load_that_reuses_a_buffer_conflicts_with_a_later_read(pgr, reusing_mt):
    scheduler = LogicalScheduler(_config(plr=1, pgr=pgr))
    later_read = {'A': [(5, 0, 2, 0, 2)]}
    for mt in (1, 2, 3):
        assert scheduler._has_lr_conflict(later_read, 'A', mt, 0, 0, 2, 0, 2) == (mt == reusing_mt)


def test_the_preloop_prefetches_macro_tiles_zero_one_and_two():
    scheduler = _built(1, pgr=3)
    preloop = scheduler.build_preloop()[0][0]
    tiles = [em.source.mtIteration for em in preloop if em.opType == 'gr']
    assert tiles == sorted(tiles)
    assert tiles.count(1) and tiles.count(1) == tiles.count(2) and set(tiles) == {0, 1, 2}


def test_pgr3_without_a_local_read_prefetch_is_an_error():
    with pytest.raises(AssertionError, match="pgr 3 requires plr >= 1"):
        LogicalScheduler(_config(plr=0, pgr=3)).build()


def test_pgr_above_three_is_an_error():
    with pytest.raises(AssertionError):
        LogicalScheduler(_config(plr=1, pgr=4)).build()


# ---------------------------------------------------------------------------
# Solution validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("plr", [1, 2, 3])
def test_a_skinny_mxfp8_solution_is_valid_at_pgr3(gp_gfx950, gfx950_iim, assembler, plr):
    sol = _pgr3(gfx950_iim, assembler, PrefetchLocalRead=plr)
    assert sol["Valid"]
    assert sol["PrefetchGlobalRead"] == 3
    assert sol["NumLdsBlk"] == 3


@pytest.mark.parametrize("lsu", [2, 4])
def test_local_split_u_is_valid_at_pgr3(gp_gfx950, gfx950_iim, assembler, lsu):
    assert _pgr3(gfx950_iim, assembler, WorkGroup=[16, 4, lsu])["Valid"]


def test_the_post_loop_store_in_the_nll_is_off_at_pgr3_where_pgr2_keeps_it(gp_gfx950, gfx950_iim, assembler):
    """Stream-K resolves the fused store on at PGR 2; PGR 3's two NGLL bodies have nowhere to hook it."""
    assert _pgr3(gfx950_iim, assembler, PrefetchGlobalRead=2, StreamK=3)["PostLoopStoreInNll"]
    assert not _pgr3(gfx950_iim, assembler, StreamK=3)["PostLoopStoreInNll"]


def test_pgr3_with_a_multi_du_split_is_rejected(gp_gfx950, gfx950_iim, assembler, capsys):
    """DepthU 256 with a macro tile past the 128-K data unroll splits each K iteration in two."""
    sol = _pgr3(gfx950_iim, assembler, mi=_MT160X128, depth_u=256, WorkGroup=[16, 16, 1])
    _assert_rejected(sol, capsys, "requires a single DepthU per K iteration")


def test_pgr3_that_overflows_the_lds_is_rejected(gp_gfx950, gfx950_iim, assembler, capsys):
    """Three buffers of a large tile exceed the LDS where two would fit."""
    over = dict(mi=_MT32X32, depth_u=1024, WorkGroup=[16, 4, 1], PrefetchLocalRead=1)
    assert _pgr3(gfx950_iim, assembler, PrefetchGlobalRead=2, **over)["Valid"]
    capsys.readouterr()
    _assert_rejected(_pgr3(gfx950_iim, assembler, **over), capsys, "bytes of LDS")


# ---------------------------------------------------------------------------
# Generated assembly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("plr", [1, 3])
def test_the_assembly_rotates_through_three_buffers(gp_gfx950, gfx950_iim, assembler, plr):
    asm = emit(gfx950_iim, assembler, _MT16X16, depth_u=1024, PrefetchLocalRead=plr, PrefetchGlobalRead=3,
               WorkGroup=[16, 4, 1], LocalReadVectorWidth=16)
    assert "s_cselect_b32 s[sgprLdsWritePhaseA], 0," in asm
    assert "SkipToNGLLFirst" in asm
    assert "s_xor_b32 s[sgprLocalWriteBaseAddrA]" not in asm


# ---------------------------------------------------------------------------
# Refusal function on a constructed state
# ---------------------------------------------------------------------------


def _refusal_state(**over):
    from types import SimpleNamespace
    dtype = SimpleNamespace(is8bitFloat=lambda: True)
    state = {"ISA": (9, 5, 0), "PrefetchLocalRead": 1, "PrefetchAcrossPersistent": 0, "TDMInst": 0, "PrefetchGL2": 0,
             "ProblemType": {"MXBlockA": 32, "MXBlockB": 32, "DataTypeA": dtype, "DataTypeB": dtype,
                             "TransposeA": True, "TransposeB": False}}
    state.update(over)
    return state


def test_a_supported_state_has_no_refusal():
    from tensilelite.SolutionStructs.Solution import subtilePgr3Refusal
    assert subtilePgr3Refusal(_refusal_state(), False, False) is None


@pytest.mark.parametrize("over,reason", [
    (dict(ISA=(12, 5, 0)), "gfx950 only"),
    (dict(PrefetchLocalRead=0), "PrefetchLocalRead>=1"),
    (dict(PrefetchAcrossPersistent=1), "PrefetchAcrossPersistent"),
    (dict(TDMInst=3), "TDM"),
    (dict(PrefetchGL2=2), "PrefetchGL2"),
])
def test_the_refusal_names_each_unsupported_parameter(over, reason):
    from tensilelite.SolutionStructs.Solution import subtilePgr3Refusal
    assert reason in subtilePgr3Refusal(_refusal_state(**over), False, False)


def test_the_refusal_names_the_dual_period_and_multi_du_shapes():
    from tensilelite.SolutionStructs.Solution import subtilePgr3Refusal
    assert "dual-period" in subtilePgr3Refusal(_refusal_state(), True, False)
    assert "single DepthU" in subtilePgr3Refusal(_refusal_state(), False, True)


# ---------------------------------------------------------------------------
# Emitted control flow of the three-buffer prefetch
# ---------------------------------------------------------------------------


def _sections(asm):
    """Text of each named section ('PRELOOP', 'NGLLFirst_C0', ...) of an emitted kernel."""
    parts = re.split(r"^/\* (\w+) (start|end) \*/$", asm, flags=re.M)
    return {parts[i]: parts[i + 2] for i in range(1, len(parts) - 2, 3) if parts[i + 1] == "start"}


@pytest.fixture(scope="module")
def _pgr3_asm(gp_gfx950, gfx950_iim, assembler):
    return _sections(emit(gfx950_iim, assembler, _MT16X16, depth_u=1024, PrefetchLocalRead=1, PrefetchGlobalRead=3,
                          WorkGroup=[16, 4, 1], LocalReadVectorWidth=16))


def test_the_preloop_skips_to_the_nll_the_last_ngll_and_the_first_ngll_after_one_two_and_three_iterations(_pgr3_asm):
    skips = re.findall(r"s_cmp_le_u32 s\[sgprLoopCounterL\], (\d+)\s.*\n\s*s_cbranch_scc1 label_SkipTo(\w+)",
                       _pgr3_asm["PRELOOP"])
    assert skips == [("1", "NLL"), ("2", "NGLL"), ("3", "NGLLFirst")]


def _preloop_events(preloop):
    """The loads, vmcnt waits, barriers, guard labels and guard branches of the preloop, in order."""
    events = []
    for line in preloop.splitlines():
        line = line.strip()
        label = re.match(r"label_SubtilePreloop(\w+):", line)
        branch = re.match(r"s_(?:cbranch_scc1|branch) label_SubtilePreloop(\w+)", line)
        wait = re.match(r"s_waitcnt vmcnt[(](\d+)", line)
        if line.startswith("buffer_load"):
            events.append("load")
        elif wait:
            events.append(f"wait{wait.group(1)}")
        elif line.startswith("s_barrier"):
            events.append("barrier")
        elif label:
            events.append(f"label:{label.group(1)}")
        elif branch:
            events.append(f"branch:{branch.group(1)}")
    return events


def _first_wait(events):
    return next(i for i, event in enumerate(events) if event.startswith("wait"))


def test_the_preloop_issues_all_three_stages_before_its_first_wait(_pgr3_asm):
    events = _preloop_events(_pgr3_asm["PRELOOP"])
    before = events[:_first_wait(events)]
    assert before.count("load") == events.count("load")
    assert [event for event in before if event != "load"] == ["branch:NoMT1", "branch:OnlyMT1"]


def test_the_preloop_waits_leave_the_stages_each_route_enters_with_in_flight(_pgr3_asm):
    events = _preloop_events(_pgr3_asm["PRELOOP"])
    # Assumes no hoisted epilogue loads, which would retire under the same counted waits.
    stage = events.count("load") // 3
    assert events[_first_wait(events):] == [
        f"wait{min(2 * stage, _MAX_VMCNT)}", "branch:WaitDone",
        "label:OnlyMT1", f"wait{stage}", "branch:WaitDone",
        "label:NoMT1", "wait0", "label:WaitDone"]


def test_each_preloop_stage_issues_the_same_number_of_loads(_pgr3_asm):
    events = _preloop_events(_pgr3_asm["PRELOOP"])
    no_mt1, only_mt1 = events.index("branch:NoMT1"), events.index("branch:OnlyMT1")
    stages = (events[:no_mt1], events[no_mt1:only_mt1], events[only_mt1:_first_wait(events)])
    assert len({stage.count("load") for stage in stages}) == 1 and "load" in stages[0]


def test_the_preloop_barrier_follows_the_join_of_the_wait_paths(gp_gfx950, gfx950_iim, assembler):
    preloop = _sections(emit(gfx950_iim, assembler, _MT16X16, depth_u=1024, PrefetchLocalRead=1,
                             PrefetchGlobalRead=3, WorkGroup=[16, 4, 2], LocalReadVectorWidth=16))["PRELOOP"]
    events = _preloop_events(preloop)
    assert events.index("barrier") == events.index("label:WaitDone") + 1


def test_only_the_last_ngll_advances_the_global_read_pointers(_pgr3_asm):
    advance = "s_add_u32 s[sgprSrdA], s[sgprSrdA]"
    assert advance not in _pgr3_asm["NGLLFirst_C0"]
    assert advance in _pgr3_asm["NGLL_C0"]
    assert advance not in _pgr3_asm["NLL_C0"]


def test_the_first_ngll_waits_for_one_batch_of_loads_and_the_later_stages_drain(_pgr3_asm):
    first = {int(n) for n in re.findall(r"vmcnt\((\d+)\)", _pgr3_asm["NGLLFirst_C0"])}
    assert len(first) == 1 and first != {0}
    for stage in ("NGLL_C0", "NLL_C0"):
        assert {int(n) for n in re.findall(r"vmcnt\((\d+)\)", _pgr3_asm[stage])} == {0}


def _ds_read_dst_regs(line):
    m = re.match(r"ds_read\w+ v(?:(\d+)|\[(\d+):(\d+)\])", line)
    if not m:
        return set()
    lo, hi = (int(m.group(1)),) * 2 if m.group(1) else (int(m.group(2)), int(m.group(3)))
    return set(range(lo, hi + 1))


def _wait_registers(comment):
    regs = set()
    for lo, hi in re.findall(r"v(\d+)(?:-(\d+))?", comment.split("collides with:")[1]):
        regs |= set(range(int(lo), int(hi or lo) + 1))
    return regs


def test_a_counted_global_read_wait_covers_the_collision_read_of_the_previous_unroll_copy(
        gp_gfx950, gfx950_iim, assembler):
    """Unroll copies fill different registers for the same read; the count must still reach the read the wait names."""
    sections = _sections(emit(gfx950_iim, assembler, _MT16X16, depth_u=512, PrefetchLocalRead=3, PrefetchGlobalRead=3,
                              WorkGroup=[16, 4, 1], LocalReadVectorWidth=16))
    copies = sorted(name for name in sections if name.startswith("MAINLOOP_C"))
    assert len(copies) > 1
    checked = 0
    for n, name in enumerate(copies):
        lines = [line.strip() for line in sections[name].split("\n") if line.strip()]
        own_reads = [line for line in lines if line.startswith("ds_read")]
        previous = [line.strip() for line in sections[copies[n - 1]].split("\n")
                    if line.strip().startswith("ds_read")]
        issued = 0
        for line in lines:
            if line.startswith("ds_read"):
                issued += 1
            m = re.match(r"s_waitcnt lgkmcnt\((\d+)\)\s+// Wait for the LR this GR collides with", line)
            if not m:
                continue
            regs = _wait_registers(line)
            ours = [i for i, rd in enumerate(own_reads) if _ds_read_dst_regs(rd) & regs]
            assert ours, "the wait names no read of its own copy"
            # The read it names in the previous copy is the one with the same comment (tensor, tile and step).
            behind = []
            for i in ours:
                key = own_reads[i].split("//")[1].strip()
                earlier = [j for j, r in enumerate(previous) if r.split("//")[1].strip() == key]
                assert earlier
                behind.append(len(previous) - 1 - earlier[-1] + issued)
            assert int(m.group(1)) <= min(min(behind), 15), (name, line)
            checked += 1
    assert checked


# ---------------------------------------------------------------------------
# Several unroll copies, counted lgkm waits and exit checks
# ---------------------------------------------------------------------------

_UNROLL_COPIES = [(256, 1, 2), (512, 3, 3)]
_COUNTED_WAIT_COPIES = [(512, 3, 3)]  # Counted waits are placed from PLR 2.


def _emit_pgr3(gfx950_iim, assembler, depth_u, plr):
    return emit(gfx950_iim, assembler, _MT16X16, depth_u=depth_u, PrefetchLocalRead=plr, PrefetchGlobalRead=3,
                WorkGroup=[16, 4, 1], LocalReadVectorWidth=16)


@pytest.mark.parametrize("depth_u,plr,copies", _UNROLL_COPIES)
def test_each_skip_label_sits_before_the_body_that_starts_at_unroll_index_zero(
        gp_gfx950, gfx950_iim, assembler, depth_u, plr, copies):
    asm = _emit_pgr3(gfx950_iim, assembler, depth_u, plr)
    marks = re.findall(r"label_(SkipToNGLLFirst|SkipToNGLL):|/\* (\w+) start \*/", asm)
    marks = [label or section for label, section in marks]
    for label, body, copy in (("SkipToNGLLFirst", "NGLLFirst", copies - 1), ("SkipToNGLL", "NGLL", copies - 2)):
        assert marks.count(label) == 1
        assert marks[marks.index(label) + 1] == f"{body}_C{copy}"


@pytest.mark.parametrize("depth_u,plr,copies", _COUNTED_WAIT_COPIES)
def test_every_pgr3_body_carries_counted_local_read_waits(gp_gfx950, gfx950_iim, assembler, depth_u, plr, copies):
    """A body whose waits were never counted keeps full lgkmcnt(0) drains."""
    sections = _sections(_emit_pgr3(gfx950_iim, assembler, depth_u, plr))
    bodies = [f"{kind}_C{n}" for kind in ("MAINLOOP", "NGLLFirst", "NGLL") for n in range(copies)]
    for body in bodies:
        assert "Wait for the LR this slot consumes" in sections[body], body


def test_the_counted_waits_of_the_ngll_bodies_follow_the_body_that_runs_before_them(
        gp_gfx950, gfx950_iim, assembler, monkeypatch):
    calls = []
    schedulers = []
    counted = ls.assignCountedLgkmWaits
    assign = LogicalScheduler._assign_counted_lgkm_waits

    def record_call(body, preds):
        calls.append((body, preds))
        return counted(body, preds)

    def record_scheduler(self):
        calls.clear()
        schedulers.append(self)
        return assign(self)

    monkeypatch.setattr(ls, "assignCountedLgkmWaits", record_call)
    monkeypatch.setattr(LogicalScheduler, "_assign_counted_lgkm_waits", record_scheduler)
    _emit_pgr3(gfx950_iim, assembler, 512, 3)
    sched = schedulers[-1]
    mains, firsts, nglls = sched._emitted_per_unroll, sched._ngll_first_per_unroll, sched._ngll_per_unroll
    uf = sched.unroll_factor
    preds = {id(body): [id(p) for p in ps] for body, ps in calls}
    for ui in range(uf):
        fromPreloop = [id(sched._preloop_emitted)] if ui == 0 else []
        assert preds[id(firsts[ui])] == [id(mains[(ui - 1) % uf])] + fromPreloop
        assert preds[id(nglls[ui])] == [id(firsts[(ui - 1) % uf])] + fromPreloop


def test_the_exit_checks_walk_the_first_ngll_ahead_of_the_last(gp_gfx950, gfx950_iim, assembler, monkeypatch):
    paths = []
    exit_paths = LogicalScheduler._exitPaths

    def record_paths(self, bodies, module):
        found = exit_paths(self, bodies, module)
        paths.extend(found)
        return found

    monkeypatch.setattr(LogicalScheduler, "_exitPaths", record_paths)
    _emit_pgr3(gfx950_iim, assembler, 256, 1)
    assert paths
    for path in paths:
        names = [name for name, _body in path]
        assert [n.split("_C")[0] for n in names[-3:]] == ["NGLLFirst", "NGLL", "NLL"]


def _spliceIndex(pgr, emList):
    return LogicalScheduler._preloopSpliceIndex(SimpleNamespace(config=SimpleNamespace(pgr=pgr)), emList)


def _em(opType, target=None, rawLabel=False):
    return SimpleNamespace(opType=opType, source=SimpleNamespace(target=target, rawLabel=rawLabel))


def test_the_preloop_splice_goes_before_the_guard_the_nll_route_jumps_over():
    guarded = [_em("gr"), _em("skip", ls.PGR3_NO_MT1_LABEL, rawLabel=True), _em("gr"), _em("wait_gr")]
    assert _spliceIndex(3, guarded) == 1
    assert _spliceIndex(2, guarded) == 3
    assert _spliceIndex(3, [_em("gr"), _em("skip", "NLL")]) == 2
