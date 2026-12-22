# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Replay of an emitted subtile loop against its hazards (SyncCheck)."""

import pytest

from tensilelite.Components.Subtile.SyncCheck import (
    BARRIER, LOAD, READ, WAIT, Event, checkLoopSync, waitEvent,
)


def load(owner, deps=()):
    return Event(copy=0, kind=LOAD, owner=owner, deps=deps)


def read(owner, deps=()):
    return Event(copy=0, kind=READ, owner=owner, deps=deps)


def wait(vmcnt=None, lgkmcnt=None):
    return Event(copy=0, kind=WAIT, vmcnt=vmcnt, lgkmcnt=lgkmcnt)


BAR = Event(copy=0, kind=BARRIER)


def check(events):
    return checkLoopSync(events, numCopies=1)


def test_load_waited_and_published_covers_read():
    """A read after vmcnt(0) and a barrier sees its iteration's load."""
    errors, stats = check([load("gr"), wait(vmcnt=0), BAR, read("lr", [("gr", 0)])])
    assert errors == [] and stats["checked"] > 0


def test_load_without_barrier_is_a_hazard():
    """Waiting is not enough: other waves' loads are only seen after a barrier."""
    errors, _ = check([load("gr"), wait(vmcnt=0), read("lr", [("gr", 0)])])
    assert errors and "GR -> LR" in errors[0]


def test_wait_that_keeps_the_load_is_a_hazard():
    """vmcnt(1) leaves the newest load outstanding."""
    errors, _ = check([load("gr"), wait(vmcnt=1), BAR, read("lr", [("gr", 0)])])
    assert errors


def test_overwrite_needs_reads_retired_and_published():
    """A load over what an LR read needs lgkmcnt and a barrier between them."""
    good = [read("lr"), wait(lgkmcnt=0), BAR, load("gr", [("lr", 0)])]
    bad = [read("lr"), BAR, load("gr", [("lr", 0)])]
    assert check(good)[0] == []
    assert check(bad)[0] and "LR -> GR" in check(bad)[0][0]


def test_previous_iteration_producer():
    """A read of the load issued one iteration earlier: covered by this
    iteration's wait and barrier, and by nothing if those are dropped."""
    body = [wait(vmcnt=0), BAR, read("lr", [("gr", -1)]), load("gr")]
    assert check(body)[0] == []
    assert check([BAR, read("lr", [("gr", -1)]), load("gr")])[0]


def test_consumer_before_its_producer_is_a_hazard():
    """A producer the loop issues, but after its consumer, covers nothing."""
    assert check([read("lr", [("gr", 0)]), load("gr"), wait(vmcnt=0), BAR])[0]
    assert check([load("gr", [("lr", 0)]), read("lr"), wait(lgkmcnt=0), BAR])[0]


def test_partly_issued_producer_is_a_hazard():
    """Every load or read of the producer's iteration must have retired."""
    assert check([load("gr"), wait(vmcnt=0), BAR, read("lr", [("gr", 0)]), load("gr")])[0]
    assert check([read("lr"), wait(lgkmcnt=0), BAR, load("gr", [("lr", 0)]), read("lr")])[0]
    assert check([read("lr"), read("lr"), wait(lgkmcnt=0), BAR, load("gr", [("lr", 0)])])[0] == []


def test_producer_the_loop_never_issues_raises():
    """A hazard on a placement the loop never issues cannot be checked."""
    with pytest.raises(RuntimeError, match="never issues"):
        check([read("lr", [("preloop", 0)])])


def test_wait_counts_add_up_per_counter():
    """gfx9 waits on dscnt + kmcnt for lgkmcnt and vlcnt + vscnt for vmcnt:
    dscnt(0) with kmcnt(1) still leaves one ds_read outstanding."""
    from rocisa.instruction import SWaitCnt
    read_wait = waitEvent(0, SWaitCnt(dscnt=0, kmcnt=1, vlcnt=-1, vscnt=-1))
    assert (read_wait.vmcnt, read_wait.lgkmcnt) == (None, 1)
    assert check([read("lr"), read_wait, BAR, load("gr", [("lr", 0)])])[0]
    load_wait = waitEvent(0, SWaitCnt(dscnt=-1, vlcnt=0, vscnt=1))
    assert (load_wait.vmcnt, load_wait.lgkmcnt) == (1, None)
    assert check([load("gr"), load_wait, BAR, read("lr", [("gr", 0)])])[0]
