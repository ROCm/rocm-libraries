# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Where the last NLL's PAP group issues on gfx1250 TDM (CPU-only emitted asm).

PLR0: the group issues after the NLL's barrier and nothing retires it in the
NLL; a StreamK next range without a full DepthU iteration skips it on a bit
latched before that barrier. PLR1: the group, issued in place, is tagged with
the bank it writes, so the NLL does not drain it. A stashed TDM member keeps the
in-place issue behind a barrier that orders the bank's reads first.
"""

import re

import pytest

from test_PrefetchAcrossPersistent import _MI_W2, _NO_MX_EMIT, _emit_asm, _gp_gfx1250  # noqa: F401  (fixture)

pytestmark = pytest.mark.unit


def _emit(gfx1250_iim, assembler, capsys, **overrides):
    _, asm = _emit_asm(gfx1250_iim, assembler, PrefetchAcrossPersistent=1, **overrides)
    assert asm, "rejected or not emitted: %r" % capsys.readouterr().out
    return [line.split("//", 1)[0].strip() for line in asm.splitlines()]


def _find(lines, pattern, start=0, stop=None):
    return next(i for i in range(start, len(lines) if stop is None else stop) if re.match(pattern, lines[i]))


def _nll_end(lines, start):
    return _find(lines, r"label_toPGR1end_OrdNLL:", start)


def _issue_region(lines):
    skip = _find(lines, r"label_PersistentSkipPrefetch(_\d+)?:$")
    after = _find(lines, r"label_PapAfterIssueSync(_\d+)?:$", skip)
    branch = max(i for i in range(skip) if lines[i].startswith("s_branch label_PapAfterIssueSync"))
    barrier = max(i for i in range(branch) if lines[i].startswith("s_barrier_wait"))
    return barrier, branch, skip, after


def _assert_issues_after_the_nll_barrier(lines):
    barrier, branch, skip, after = _issue_region(lines)
    signal = max(i for i in range(barrier) if lines[i].startswith("s_barrier_signal"))
    assert any(lines[i].startswith("s_wait_tensorcnt 0") for i in range(signal - 4, signal))
    issues = [i for i in range(barrier, branch) if lines[i].startswith("tensor_load_to_lds")]
    last_read = max(i for i in range(barrier) if lines[i].startswith("ds_load"))
    assert len(issues) == 1
    assert not any(lines[i].startswith("tensor_load_to_lds") for i in range(last_read, barrier))
    # The skipped path has its own barrier; nothing retires the group in the NLL.
    assert any(lines[i].startswith("s_barrier_wait") for i in range(skip, after))
    assert not any(lines[i].startswith(("s_barrier", "s_wait_tensorcnt")) for i in range(after, _nll_end(lines, after)))
    return barrier, issues[0], branch


def test_plr0_pap_issues_after_the_nll_barrier(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    _assert_issues_after_the_nll_barrier(_emit(gfx1250_iim, assembler, capsys, **dict(_NO_MX_EMIT, PrefetchLocalRead=0)))


def test_streamk_zero_iteration_skip_covers_the_deferred_issue(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    lines = _emit(gfx1250_iim, assembler, capsys, **dict(_NO_MX_EMIT, PrefetchLocalRead=0, StreamKForceDPOnly=0))
    barrier, issue, branch = _assert_issues_after_the_nll_barrier(lines)
    skip = _find(lines, r"s_cbranch_scc1 label_PapSkipZeroIterIssue", barrier, issue)
    join = lines.index(lines[skip].split()[1] + ":")
    assert issue < join < branch
    assert lines[skip - 1] == "s_bitcmp1_b32 s[sgprPersistentPrefetchState], 30"
    assert any("s[sgprPersistentPrefetchState], 0xbfffffff" in lines[i] for i in range(join, branch))
    # Latched before the barrier, after the state write that would clear it.
    latch = max(i for i in range(barrier) if lines[i].startswith("s_cselect_b32") and "0x40000000" in lines[i])
    assert any(lines[i] == "s_mov_b32 s[sgprPersistentPrefetchState], 1" for i in range(latch))
    assert not [line for line in lines if line.startswith("label_PapSkipZeroIterLoads")]


def _assert_in_place_issue_after_the_bank_reads(lines):
    skip = _find(lines, r"label_PersistentSkipPrefetch(_\d+)?:$")
    issue = max(i for i in range(skip) if lines[i].startswith("tensor_load_to_lds"))
    wait = max(i for i in range(issue) if lines[i].startswith("s_barrier_wait"))
    # Every wave's reads of the bank complete before the barrier the group waits on.
    assert max(i for i in range(issue) if lines[i].startswith("ds_")) < wait
    return issue


def test_plr1_pap_group_is_not_drained_in_the_nll(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    lines = _emit(gfx1250_iim, assembler, capsys, **_NO_MX_EMIT)
    assert not [line for line in lines if line.startswith("label_PapAfterIssueSync")]
    issue = _assert_in_place_issue_after_the_bank_reads(lines)
    assert not any(lines[i].startswith("s_wait_tensorcnt") for i in range(issue, _nll_end(lines, issue)))
    # The next tile still waits for the group before its first LDS read.
    entry = lines.index("label_PersistentLoopStart:")
    assert any(lines[i].startswith("s_wait_tensorcnt") for i in range(entry, _find(lines, r"ds_load_", entry)))


def test_stashed_member_pap_issues_in_place_after_the_bank_reads(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    lines = _emit(gfx1250_iim, assembler, capsys, TDMFuse=2, mi=_MI_W2, PrefetchLocalRead=0)
    assert not [line for line in lines if line.startswith("label_PapAfterIssueSync")]
    _assert_in_place_issue_after_the_bank_reads(lines)
