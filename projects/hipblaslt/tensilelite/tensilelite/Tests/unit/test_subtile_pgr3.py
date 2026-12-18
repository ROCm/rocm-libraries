# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Subtile PrefetchGlobalRead 3: global reads three K iterations ahead through three LDS buffers (gfx950 MXFP8 TN).

Pins the scheduler geometry that follows from a three-iteration lookahead, the scope the scheduler and
Solution validation enforce, and the shape of the assembly that is generated.
"""

import re

import pytest

from subtile_mxfp8_odd_test_helpers import emit, solve as _solve
from test_subtile_deep_local_read import _built, _config
from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler

pytestmark = pytest.mark.unit

_MT16X16 = [16, 16, 128, 1, 1, 1, 1, 1, 1]
_MT160X128 = [16, 16, 128, 1, 1, 5, 4, 2, 2]
_MT32X32 = [16, 16, 128, 1, 1, 2, 2, 1, 1]
_MT48X128 = [16, 16, 128, 1, 1, 3, 4, 1, 2]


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


def test_a_global_read_waits_for_the_local_reads_of_the_buffer_it_reuses():
    """A load three iterations ahead lands in the buffer the reads of the current iteration use."""
    scheduler = _built(1, pgr=3)
    reuse = [lr.mtIteration for slot in scheduler._partitions[0] for lr in slot.lrs]
    assert reuse
    assert min(reuse) <= 1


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


def test_the_post_loop_store_in_the_nll_is_off_at_pgr3(gp_gfx950, gfx950_iim, assembler):
    assert not _pgr3(gfx950_iim, assembler)["PostLoopStoreInNll"]


def test_pgr3_without_a_local_read_prefetch_is_rejected(gp_gfx950, gfx950_iim, assembler, capsys):
    _assert_rejected(_pgr3(gfx950_iim, assembler, PrefetchLocalRead=0), capsys, "requires PrefetchLocalRead>=1")


def test_pgr3_with_the_dual_period_schedule_is_rejected(gp_gfx950, gfx950_iim, assembler):
    sol = _pgr3(gfx950_iim, assembler, mi=_MT48X128, depth_u=128, WorkGroup=[16, 16, 1])
    assert not sol["Valid"]


def test_pgr3_with_a_multi_du_split_is_rejected(gp_gfx950, gfx950_iim, assembler):
    """DepthU 256 with a macro tile past the 128-K data unroll splits each K iteration in two."""
    sol = _pgr3(gfx950_iim, assembler, mi=_MT160X128, depth_u=256, WorkGroup=[16, 16, 1])
    assert not sol["Valid"]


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


def test_a_counted_global_read_wait_covers_the_collision_read_of_the_previous_unroll_copy(gp_gfx950, gfx950_iim, assembler):
    """Unroll copies fill different registers for the same read; the count must still reach the read the wait names."""
    sections = _sections(emit(gfx950_iim, assembler, _MT16X16, depth_u=512, PrefetchLocalRead=3, PrefetchGlobalRead=3,
                              WorkGroup=[16, 4, 1], LocalReadVectorWidth=16))
    copies = sorted(name for name in sections if name.startswith("MAINLOOP_C"))
    assert len(copies) > 1
    checked = 0
    for n, name in enumerate(copies):
        previous = [ln.strip() for ln in sections[copies[n - 1]].split("\n") if ln.strip().startswith("ds_read")]
        lines = [ln.strip() for ln in sections[name].split("\n") if ln.strip()]
        issued = 0
        for ln in lines:
            if ln.startswith("ds_read"):
                issued += 1
            m = re.match(r"s_waitcnt lgkmcnt\((\d+)\)\s+// Wait for the LR this GR collides with", ln)
            if not m:
                continue
            regs = _wait_registers(ln)
            ours = [i for i, r in enumerate(l for l in lines if l.startswith("ds_read")) if _ds_read_dst_regs(r) & regs]
            assert ours, "the wait names no read of its own copy"
            # The read it names in the previous copy is the one with the same comment (tensor, tile and step).
            own_reads = [l for l in lines if l.startswith("ds_read")]
            behind = []
            for i in ours:
                key = own_reads[i].split("//")[1].strip()
                earlier = [j for j, r in enumerate(previous) if r.split("//")[1].strip() == key]
                assert earlier
                behind.append(len(previous) - 1 - earlier[-1] + issued)
            assert int(m.group(1)) <= min(min(behind), 15), (name, ln)
            checked += 1
    assert checked
