# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The last NLL's PAP group issues after the NLL's barrier on gfx1250 TDM PLR0 (CPU-only emitted asm).

The issue path has one barrier, ahead of the issue, naming both banks: the
NLL's wait for its own data and the release of the PAP bank are merged. The
skip path has its own. A StreamK next range without a full DepthU iteration
skips the group on a bit latched before that barrier.
"""

import re

import pytest

from tensilelite.Components.PersistentLoop import PAP_ZERO_ITER_SKIP_BIT, PAP_ZERO_ITER_SKIP_MASK
from test_PrefetchAcrossPersistent import _NO_MX_EMIT, _emit_asm, _gp_gfx1250  # noqa: F401  (fixture)

pytestmark = pytest.mark.unit


def _find(lines, pattern, start=0):
    return next(i for i in range(start, len(lines)) if re.match(pattern, lines[i]))


@pytest.mark.parametrize("streamk", [False, True], ids=["data-parallel", "streamk"])
def test_plr0_pap_issues_after_the_nll_barrier(_gp_gfx1250, gfx1250_iim, assembler, capsys, streamk):
    _, asm = _emit_asm(gfx1250_iim, assembler, PrefetchAcrossPersistent=1,
                       **dict(_NO_MX_EMIT, PrefetchLocalRead=0, StreamKForceDPOnly=int(not streamk)))
    assert asm, "rejected or not emitted: %r" % capsys.readouterr().out
    raw = asm.splitlines()
    lines = [line.split("//", 1)[0].strip() for line in raw]
    skip = _find(lines, r"label_PersistentSkipPrefetch(_\d+)?:$")
    after = _find(lines, r"label_PapAfterIssueSync(_\d+)?:$", skip)
    branch = max(i for i in range(skip) if lines[i].startswith("s_branch label_PapAfterIssueSync"))
    barrier = max(i for i in range(branch) if lines[i].startswith("s_barrier_wait"))
    signal = max(i for i in range(barrier) if lines[i].startswith("s_barrier_signal"))
    # The NLL's own TDM data has landed before the barrier that frees the PAP bank.
    reads_done = max(i for i in range(signal) if lines[i] == "s_wait_dscnt 0")
    assert "s_wait_tensorcnt 0" in lines[reads_done:signal]
    # The group issues after the barrier, none of it between the PAP eligibility tests and the barrier.
    issues = [i for i in range(barrier, branch) if lines[i].startswith("tensor_load_to_lds")]
    eligible = max(i for i in range(barrier) if lines[i].startswith("s_cbranch_scc1 label_PersistentSkipPrefetch"))
    assert issues
    assert not any(lines[i].startswith("tensor_load_to_lds") for i in range(eligible, barrier))
    # The issue path runs exactly one barrier, before the issue, and it names both banks.
    waits = [i for i in range(eligible, branch) if lines[i].startswith("s_barrier_wait")]
    assert waits == [barrier]
    assert "sync LDS0" in raw[barrier] and "sync LDS1" in raw[barrier], raw[barrier]
    # The skipped path has its own barrier, also after the NLL's TDM data and LDS reads.
    skip_barrier = _find(lines, r"s_barrier_wait", skip)
    assert skip_barrier < after
    skip_signal = max(i for i in range(skip, skip_barrier) if lines[i].startswith("s_barrier_signal"))
    assert "s_wait_tensorcnt 0" in lines[skip:skip_signal]
    # The skip path: up to the first branch to the skip label, then from the label.
    to_skip = min(i for i in range(skip) if lines[i].startswith("s_cbranch_scc1 label_PersistentSkipPrefetch"))
    skip_path = list(range(to_skip)) + list(range(skip, skip_signal))
    skip_reads_done = max(i for i in skip_path if lines[i] == "s_wait_dscnt 0")
    assert not any(lines[i].startswith("ds_") for i in skip_path if i > skip_reads_done)
    # The planner carries the skip path's state past the join (both banks standby,
    # PersistentLoop.deferredIssue): the rest of the NLL adds no barrier or tensor wait.
    nll_end = _find(lines, r"label_toPGR1end_OrdNLL:", after)
    assert not any(lines[i].startswith(("s_barrier", "s_wait_tensorcnt")) for i in range(after, nll_end))
    latches = [i for i in range(barrier) if re.fullmatch(r"s_cselect_b32 s\S+, %s, 0" % hex(PAP_ZERO_ITER_SKIP_MASK), lines[i])]
    if not streamk:
        assert not latches and not any(line.startswith("label_PapSkipZeroIterIssue") for line in lines)
        return
    # The zero-iteration skip covers the deferred issue, on a bit latched before the barrier
    # (set when the next range runs no iteration), after the state write that would clear it.
    assert latches and all(re.fullmatch(r"s_cmp_eq_u32 \S+, 0", lines[i - 1]) for i in latches)
    test = _find(lines, r"s_cbranch_scc1 label_PapSkipZeroIterIssue", barrier)
    join = lines.index(lines[test].split()[1] + ":")
    assert test < issues[0] < join < branch
    assert lines[test - 1] == "s_bitcmp1_b32 s[sgprPersistentPrefetchState], %d" % PAP_ZERO_ITER_SKIP_BIT
    clear = "s[sgprPersistentPrefetchState], %s" % hex(~PAP_ZERO_ITER_SKIP_MASK & 0xffffffff)
    assert any(clear in lines[i] for i in range(join, branch))
    assert any(lines[i] == "s_mov_b32 s[sgprPersistentPrefetchState], 1" for i in range(max(latches)))
    assert not any(line.startswith("label_PapSkipZeroIterLoads") for line in lines)


def test_cluster_pap_keeps_the_in_place_issue(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    """A spatial cluster orders the group behind its own cluster handoff, so it is not deferred."""
    _, asm = _emit_asm(gfx1250_iim, assembler, PrefetchAcrossPersistent=1,
                       **dict(_NO_MX_EMIT, PrefetchLocalRead=0, ClusterDim=[2, 2], ForceDisableShadowInit=True,
                              ClusterLocalRead=0))
    assert asm, "rejected or not emitted: %r" % capsys.readouterr().out
    assert "label_PersistentSkipPrefetch:" in asm
    assert "label_PapAfterIssueSync" not in asm
