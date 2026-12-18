# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Replay of an emitted subtile loop against its hazards (SyncCheck)."""

from tensilelite.Components.Subtile.SyncCheck import (
    BARRIER, LOAD, MFMA, READ, WAIT, Event, checkLoopSync,
)


def load(owner, deps=()):
    return Event(copy=0, kind=LOAD, owner=owner, deps=deps)


def read(owner, deps=()):
    return Event(copy=0, kind=READ, owner=owner, deps=deps)


def wait(vmcnt=None, lgkmcnt=None):
    return Event(copy=0, kind=WAIT, vmcnt=vmcnt, lgkmcnt=lgkmcnt)


BAR = Event(copy=0, kind=BARRIER)


def check(events, copies=1):
    errors, stats = checkLoopSync(events, numCopies=copies)
    return errors, stats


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


def test_mfma_needs_only_its_own_reads_retired():
    """Operands are per wave: an lgkmcnt wait suffices, no barrier."""
    good = [read("lr"), wait(lgkmcnt=0), Event(copy=0, kind=MFMA, owner="m", deps=[("lr", 0)])]
    bad = [read("lr"), Event(copy=0, kind=MFMA, owner="m", deps=[("lr", 0)])]
    assert check(good)[0] == []
    assert check(bad)[0]


def test_previous_iteration_producer():
    """A read of the load issued one iteration earlier: covered by this
    iteration's wait and barrier, and by nothing if those are dropped."""
    body = [wait(vmcnt=0), BAR, read("lr", [("gr", -1)]), load("gr")]
    assert check(body)[0] == []
    assert check([BAR, read("lr", [("gr", -1)]), load("gr")])[0]


def test_consumer_before_its_producer_is_a_hazard():
    """A producer the loop issues, but after its consumer, covers nothing."""
    assert check([read("lr", [("gr", 0)]), load("gr"), wait(vmcnt=0), BAR])[0]
    assert check([Event(copy=0, kind=MFMA, owner="m", deps=[("lr", 0)]), read("lr"), wait(lgkmcnt=0)])[0]
    assert check([load("gr", [("lr", 0)]), read("lr"), wait(lgkmcnt=0), BAR])[0]


def test_partly_issued_producer_is_a_hazard():
    """Every load or read of the producer's iteration must have retired."""
    assert check([load("gr"), wait(vmcnt=0), BAR, read("lr", [("gr", 0)]), load("gr")])[0]
    mfma = Event(copy=0, kind=MFMA, owner="m", deps=[("lr", 0)])
    assert check([read("lr"), wait(lgkmcnt=0), mfma, read("lr")])[0]
    assert check([read("lr"), read("lr"), wait(lgkmcnt=0), mfma])[0] == []


def test_mfma_waits_only_for_reads_of_its_registers():
    """An MFMA consumer's reads may land between its MFMAs: each MFMA needs
    only the reads that write the VGPRs it reads."""
    def mfma(regs):
        return Event(copy=0, kind=MFMA, owner="m", deps=[("lr", 0)], regs=frozenset(regs))

    lr = Event(copy=0, kind=READ, owner="lr", regs=frozenset({8, 9}))
    assert check([mfma({0, 1}), lr, wait(lgkmcnt=0), mfma({8, 9})])[0] == []
    assert check([mfma({0, 1}), lr, mfma({8, 9}), wait(lgkmcnt=0)])[0]
    assert check([mfma({8, 9}), lr, wait(lgkmcnt=0)])[0]


def test_producer_outside_the_loop_is_counted_not_checked():
    """A hazard on a placement the loop never issues is reported in stats."""
    errors, stats = check([read("lr", [("preloop", 0)])])
    assert errors == [] and stats["outside"] > 0 and stats["checked"] == 0
