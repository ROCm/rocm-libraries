# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A helper holds a CPU only while it computes. The budget lends helper processes as far as
memory has room and publishes the slots no call holds itself, and a helper takes one of them
before it computes or hands its call back.

The budget's accounting is tested on threads, the slots on real processes (a lock is a
process's), the helper pool on real helpers with slot sources a test steers or the budget's
own, and a job on real library workers (``spare_slot_cases``, ``budget_wiring_cases``). No
generator, scorer or GPU."""

import fcntl
import functools
import json
import multiprocessing
import os
import socket
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from kintsugi.advisor.jobs import Cancelled
from kintsugi.advisor.zeroshot import budget as budget_module
from kintsugi.advisor.zeroshot import driver, helpers, score_helpers

from . import budget_wiring_cases as wiring
from . import helper_cases
from . import parallel_harness as harness
from . import score_cases
from . import spare_slot_cases as cases
from .test_budget import WAIT, Calls
from .test_budget_wiring import (
    GUARDED,
    counted,
    fallback,
    job,
    most_alive,
    owned,
    same_arrays,
    scored,
    spans,
    view,
    without_helpers,
)
from .test_discovery import gone, threads, until

SPARE = budget_module._Lent.SPARE


@pytest.fixture
def machine(monkeypatch):
    """A machine with 8 usable CPUs, plenty of memory and descriptors and no operator or Slurm
    setting."""
    monkeypatch.setattr(budget_module, "_available", lambda: 8)
    monkeypatch.setattr(budget_module, "_memory_mb", lambda environ: 1 << 20)
    monkeypatch.setattr(budget_module, "_files", lambda: None)
    for name in (budget_module.LIMIT_VARIABLE, budget_module.WORKER_MEMORY_VARIABLE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)


@pytest.fixture(autouse=True)
def what_a_worker_is_lent_stays_in_its_test(monkeypatch):
    """A job test's pool of threads runs a worker's initializer in this process."""
    monkeypatch.setitem(budget_module._WORKER, "lent", budget_module._WORKER["lent"])


def published(shared):
    """The spare slots ``shared`` tells the helpers of."""
    return shared._lent.read(SPARE)


def ended(pid):
    """Whether process ``pid`` has exited, that is, it is gone or waits to be reaped."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] in "ZX"
    except (OSError, IndexError):
        return gone([pid])


def unheld(cells, slots):
    """Whether no other process holds any of the first ``slots`` slots of ``cells``. This
    process, which holds none, locks them all at once and lets them go."""
    try:
        fcntl.lockf(cells._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB, slots, cells.SLOTS)
    except OSError:
        return False
    fcntl.lockf(cells._file.fileno(), fcntl.LOCK_UN, slots, cells.SLOTS)
    return True


# --- the budget lends helper processes by memory and publishes the slots no call holds ---------


def test_the_spare_slots_are_published_before_a_call_that_takes_one_starts(machine):
    calls, shared, made, seen = Calls(), budget_module.Budget(6), [], []

    def make(lent=None):
        seen.append(published(shared))  # as the call's executor is made, before the call starts
        made.append(lent)
        return ThreadPoolExecutor(1)

    with shared.gate(make) as pool:
        futures = [pool.submit(calls.run, name, most=3) for name in "ab"]
        calls.wait_started(2)
        assert seen == [5, 4] and published(shared) == 4
        pool.lend()
        # Each is lent its most. Helper processes hold no slot, and four slots stay spare.
        assert [lent() for lent in made] == [3, 3] and published(shared) == 4
        assert (shared._used, shared._helpers) == (2, 6)
        # A call submitted at this point starts at once, on a slot those helpers computed on.
        # The number has dropped before it starts, and it is lent nothing beside six helpers.
        late = pool.submit(calls.run, "c", most=3)
        assert calls.wait_started(3)[2] == "c"
        assert seen[2] == 3 and published(shared) == 3 and made[2]() == 0
        # The slots of code that holds them itself lower the number too.
        with shared.slots(2) as held:
            assert held == 2 and published(shared) == 1
        assert published(shared) == 3
        # A call that ends frees its slot and the helper processes it was lent.
        calls.release("a")
        assert futures[0].result(WAIT) == "a"
        until(lambda: published(shared) == 4 and made[2]() == 3)
        assert (shared._used, shared._helpers) == (2, 6)
        calls.release("b", "c")
        assert [future.result(WAIT) for future in (futures[1], late)] == ["b", "c"]
    with shared.slots() as free:
        assert free == 6 and published(shared) == 0
    assert published(shared) == 6 and counted(shared) == 0
    # The budget's record, which a job keeps, says nothing of the processes.
    assert sorted(shared.record) == sorted(
        ["cpus", "bound_by", "limits", "worker_memory_mb", "threads_per_worker", "build_checks"]
    )


def test_a_quarantined_slot_is_not_spare_and_its_helper_processes_count_no_longer(
    machine, monkeypatch
):
    monkeypatch.setattr(budget_module, "QUARANTINE_POLL_S", 0.01)
    calls, shared, made, ended = Calls(), budget_module.Budget(4), [], threading.Event()

    class Leaves(ThreadPoolExecutor):
        """An executor whose call leaves something running until ``ended`` is set."""

        def __init__(self, lent=None):
            super().__init__(1)
            made.append(lent)

        def left(self):
            return ended.is_set

    with shared.gate(Leaves) as pool:
        future = pool.submit(calls.run, "a", most=2)
        calls.wait_started(1)
        pool.lend()
        assert made[0]() == 2 and published(shared) == 3 and shared._helpers == 2
        calls.release("a")
        assert future.result(WAIT) == "a"
    # What the call left may still run on its slot, so the slot is not spare. A helper of its
    # that still computed would hold its own slot, so its helper processes are not counted.
    assert shared.quarantined == 1 and published(shared) == 3
    assert (shared._used, shared._helpers) == (1, 0)
    ended.set()
    until(lambda: shared.quarantined == 0 and published(shared) == 4)
    with shared.slots() as free:
        assert free == 4


def test_helper_processes_are_lent_as_far_as_memory_has_room(machine, monkeypatch):
    found = {"cpus": 8, "limits": {"memory": None}}
    assert budget_module.processes(found) == 8  # with no known limit, one for each slot
    for memory, expected in ((8, 8), (11, 11), (4096, 16)):  # twice the slots at most
        found["limits"]["memory"] = memory
        assert budget_module.processes(found) == expected
    # Room for six worker processes on four CPUs.
    room = 6 * budget_module.WORKER_MEMORY_MB
    monkeypatch.setattr(budget_module, "_memory_mb", lambda environ: room)
    calls, shared, made = Calls(), budget_module.Budget(4), []
    with shared.gate(owned(made)) as pool:
        futures = [pool.submit(calls.run, name, most=3) for name in "ab"]
        calls.wait_started(2)
        pool.lend()
        assert [lent() for lent in made] == [2, 2] and counted(shared) == 6
        # A call that arrives at this point has a slot and no memory for its worker, so it
        # waits for a call to end.
        until(lambda: shared._starter is None)  # the thread that started them has ended
        looked, look = [], shared._next

        def looks():  # the thread that starts the next request looks at the line
            found = look()
            looked.append(found is None)
            return found

        shared._next = looks
        late = pool.submit(calls.run, "c", most=3)
        until(lambda: looked and looked[-1])  # it was looked at, and stays in the line
        assert not late.running() and sorted(calls.started) == ["a", "b"]
        assert len(pool._claim.waiting) == 1 and (shared._used, shared._helpers) == (2, 4)
        calls.release("a")
        assert futures[0].result(WAIT) == "a"
        assert calls.wait_started(3)[2] == "c"
        calls.release("b", "c")
        assert [future.result(WAIT) for future in (futures[1], late)] == ["b", "c"]
    with shared.slots() as free:
        assert free == 4
    # Without a known memory limit there is a helper process for each spare slot.
    monkeypatch.setattr(budget_module, "_memory_mb", lambda environ: None)
    calls, shared, made = Calls(), budget_module.Budget(6), []
    with shared.gate(owned(made)) as pool:
        futures = [pool.submit(calls.run, name, most=3) for name in "ab"]
        calls.wait_started(2)
        pool.lend()
        assert [lent() for lent in made] == [2, 2] and counted(shared) == 6
        calls.release("a", "b")
        assert [future.result(WAIT) for future in futures] == ["a", "b"]


def test_no_call_is_lent_more_helper_processes_than_there_are_spare_slots(machine):
    calls, shared, made = Calls(), budget_module.Budget(8), []
    with shared.gate(owned(made)) as pool:
        futures = [pool.submit(calls.run, name, most=9) for name in "abcdefg"]
        calls.wait_started(7)
        pool.lend()
        # One slot is spare, so it gets two helper processes, one a call, the earliest first.
        assert [lent() for lent in made] == [1, 1, 0, 0, 0, 0, 0] and published(shared) == 1
        calls.release(*"cdefg")
        assert [future.result(WAIT) for future in futures[2:]] == list("cdefg")
        # With six spare, each call is lent up to that many, and twice that many together.
        until(lambda: [made[0](), made[1]()] == [6, 6])
        assert published(shared) == 6 and shared._helpers == 12
        calls.release("a", "b")
        assert [future.result(WAIT) for future in futures[:2]] == ["a", "b"]


def test_a_limit_below_the_cpus_caps_a_gates_processes_and_one_at_them_does_not(machine):
    for limit, expected in ((3, [1, 0]), (4, [2, 2]), (None, [2, 2])):
        calls, shared, made = Calls(), budget_module.Budget(4), []
        with shared.gate(owned(made), limit) as pool:
            futures = [pool.submit(calls.run, name, most=3) for name in "ab"]
            calls.wait_started(2)
            pool.lend()
            # Below the CPUs it bounds the gate's slots and helper processes together, and
            # so the processes of the gate that compute; at them the budget's own slots do.
            assert [lent() for lent in made] == expected, limit
            assert counted(shared) == 2 + sum(expected) and (limit != 3 or counted(shared) == 3)
            calls.release("a", "b")
            assert [future.result(WAIT) for future in futures] == ["a", "b"]
        with shared.slots() as free:
            assert free == 4


def test_a_number_that_cannot_be_lowered_fails_the_call_and_one_not_raised_stays(
    machine, monkeypatch
):
    real, fail = budget_module._Lent, {"spare": False}

    class Flaky(real):
        def write(self, cell, slots):
            if fail["spare"] and cell == SPARE:
                raise OSError("no space left")
            super().write(cell, slots)

    monkeypatch.setattr(budget_module, "_Lent", Flaky)
    calls, shared, made = Calls(), budget_module.Budget(4), []
    with shared.gate(owned(made)) as pool:
        first = pool.submit(calls.run, "a", most=1)
        calls.wait_started(1)
        assert published(shared) == 3
        fail["spare"] = True
        # The call would take a slot the helpers still read as spare, so it does not start.
        second = pool.submit(calls.run, "b", most=1)
        assert isinstance(second.exception(WAIT), OSError)
        assert calls.started == ["a"] and shared._used == 1 and published(shared) == 3
        # A slot that comes back and cannot be announced leaves fewer spare than could be.
        calls.release("a")
        assert first.result(WAIT) == "a"
        assert shared._used == 0 and published(shared) == 3
        fail["spare"] = False
        third = pool.submit(calls.run, "c", most=1)
        assert calls.wait_started(2)[1] == "c" and published(shared) == 3
        calls.release("c")
        assert third.result(WAIT) == "c"
    until(lambda: published(shared) == 4)
    with shared.slots() as free:
        assert free == 4


# --- a slot is a lock of the process that computes ---------------------------------------------


def test_a_slot_is_one_processs_at_a_time_and_free_when_its_holder_has_ended():
    cells = budget_module._Lent()
    cells.write(SPARE, 2)
    mine, context, others = budget_module.Spare(cells), multiprocessing.get_context("spawn"), []
    for _ in range(2):
        ours, theirs = context.Pipe()
        process = context.Process(
            target=cases.holder, args=(budget_module.Spare(cells), theirs), daemon=True
        )
        process.start()
        theirs.close()
        others.append((process, ours))

    def ask(index, word):
        others[index][1].send(word)
        return others[index][1].recv()

    try:
        # A process holds one slot however often it takes, and two more share the other.
        assert mine.take() and mine.take()
        assert ask(0, "take") is True and ask(1, "take") is False
        ask(0, "give")
        assert ask(1, "take") is True and ask(0, "take") is False
        # The number drops to one. The holder of the first slot keeps it. The holder of the
        # second has none when it asks again, which a helper does before its next call.
        cells.write(SPARE, 1)
        assert mine.take() is True and ask(1, "take") is False
        cells.write(SPARE, 2)
        assert ask(0, "take") is True  # the slot it gave up
        ask(0, "give")
        mine.give()
        assert ask(1, "take") is True and ask(0, "take") is True and mine.take() is False
        # A holder that dies frees its slot. The kernel does that, whatever the process was at.
        others[1][0].kill()
        others[1][0].join(WAIT)
        until(mine.take)
        assert ask(0, "take") is True  # and keeps its own
    finally:
        for process, channel in others:
            channel.close()
            process.join(WAIT)


def test_a_worker_hands_its_helpers_the_spare_slots_of_its_budget(machine, monkeypatch):
    assert budget_module.spare_slots() is None  # no budget started this process
    cells = budget_module._Lent()
    monkeypatch.setitem(budget_module._WORKER, "lent", functools.partial(cells.read, 0))
    assert isinstance(budget_module.spare_slots(), budget_module.Spare)
    monkeypatch.setitem(budget_module._WORKER, "lent", lambda: 2)  # told some other way
    assert budget_module.spare_slots() is None
    with pytest.raises(ValueError, match="started for work take CPU slots"):
        helpers.HelperPool(2, slots=budget_module.Spare(cells))
    # In a worker process of a gate, a call that may be lent helper processes has the
    # slots, and one of them is spare. A call that may not has none to hand on.
    shared, context = budget_module.Budget(3), multiprocessing.get_context("spawn")

    def own(lent=None):
        return ProcessPoolExecutor(max_workers=1, mp_context=context, **shared.pool_options(lent))

    with shared.gate(own) as pool:
        plain = pool.submit(cases.took)
        borrower = pool.submit(cases.took, most=2)
        assert plain.result(WAIT) is None and borrower.result(WAIT) is True
    with shared.slots() as free:
        assert free == 3


# --- in the pool a helper computes on a slot it takes, or hands the call back ------------------


def mine(scale):
    """What this process computes of ``cases.scaled``."""
    return lambda value: (scale * value, os.getpid())


def up(pool, count):
    """Have ``count`` helpers of ``pool`` run. They start for work and are given calls once
    they are up, so this maps a function only helpers compute until that many answer in one
    map. Returns their pids."""
    pool.install("up", cases.scaled, 1)
    deadline, pids = time.monotonic() + WAIT, set()
    while len(pids) < count:
        pids = {pid for _, pid in pool.map("up", range(4 * count))}
        assert time.monotonic() < deadline, "timed out"
    return pids


def test_a_helper_without_a_slot_computes_nothing_and_sets_nothing_up(tmp_path):
    switch, log = tmp_path / "slots", str(tmp_path / "log")
    switch.touch()
    with helpers.HelperPool(2, allowed=lambda: 2, slots=cases.Switch(str(switch))) as pool:
        pids = up(pool, 2)
        switch.unlink()  # no slot after this
        pool.install("scale", cases.scaled, 3, log)
        found = pool.map("scale", range(40), local=mine(3))
        assert found == [(3 * value, os.getpid()) for value in range(40)]
        assert cases.traced(log) == []  # no helper set the function up, none computed a call
        switch.touch()
        again = pool.map("scale", range(40), local=mine(3))
    assert [value for value, _ in again] == [3 * value for value in range(40)]
    assert pids <= {pid for _, pid in again}  # with slots both take part, from the first calls
    report = pool.report()
    assert report["clean"] and report["expected"] == 2 and report["failed"] is None
    assert [row["exit"] for row in report["helpers"]] == [0, 0]
    # A pool whose helpers never find a slot starts one and no more.
    with helpers.HelperPool(3, allowed=lambda: 3, slots=cases.Scripted("N")) as pool:
        pool.install("scale", cases.scaled, 3, log)
        for _ in range(3):
            found = pool.map("scale", range(40), local=mine(3))
            assert found == [(3 * value, os.getpid()) for value in range(40)]
            until(lambda: all(helper.channel.poll() or helper.ready for helper in pool._helpers))
    assert pool.report()["expected"] == 1 and pool.report()["clean"]


@pytest.fixture
def every_request(monkeypatch):
    """Split every request, in blocks of about forty pairs."""
    monkeypatch.setattr(score_helpers, "SPLIT_PAIRS", 0)
    monkeypatch.setattr(score_helpers, "SPLIT_SIZES", 0)
    monkeypatch.setattr(score_helpers, "MIN_BLOCK_PAIRS", 40)


@pytest.mark.parametrize("script", ["N", "YN", "NY", "NNY", "YYN", "YNNYNYYN"])
def test_results_are_the_same_whichever_calls_the_helpers_had_no_slot_for(
    tmp_path, every_request, script
):
    batches = [
        [{"x": x, "sleep": 0.002 if x < 9 else 0.0} for x in range(1, 25)],
        [{"x": x} for x in range(20, 45)] + [{"x": 4}, {"x": 9}],
        [{"x": x} for x in range(40, 70)] + [{"x": 11, "twin": True}],
    ]
    alone = helper_cases.stub_oracle()
    derived = [view(alone.derive_many(batch)) for batch in batches]
    scores, kept = scored(score_cases.StubSynthesis())
    chosen, trace, served = fallback(None)
    switch = tmp_path / "slots"
    switch.touch()
    # Three helpers that are up; then each has a slot, or none, as its script says.
    pool = helpers.HelperPool(3, allowed=lambda: 3, slots=cases.Scripted(script, str(switch)))
    try:
        up(pool, 3)
        switch.unlink()
        values = pool.map("up", range(90), local=mine(1))
        shared = helper_cases.stub_oracle()
        shared.use_helpers(pool)
        found = [view(shared.derive_many(batch)) for batch in batches]
        found_scores, found_kept = scored(score_cases.StubSynthesis(pool))
        selected = fallback(pool)
    finally:
        report = pool.close()
    assert [value for value, _ in values] == list(range(90))
    assert found == derived
    assert (shared.derived, shared.codegens) == (alone.derived, alone.codegens)
    assert list(shared.cache) == list(alone.cache)
    assert all(same_arrays(a, b) for a, b in zip(found_scores, scores)) and found_kept == kept
    assert selected[0] == chosen and selected[1] == trace and np.array_equal(selected[2], served)
    assert report["clean"] and report["expected"] == 3 and report["failed"] is None


@pytest.mark.parametrize("kind", ["started for work", "of a fixed size"])
def test_a_call_is_sent_ahead_only_if_the_pipe_is_certain_to_hold_it(monkeypatch, kind):
    spawn = multiprocessing.get_context("spawn")

    class Small:
        """A spawn context whose pipes hold 16 KiB in each direction."""

        Process = spawn.Process

        @staticmethod
        def Pipe():
            ends = spawn.Pipe()
            for end in ends:
                with socket.socket(fileno=os.dup(end.fileno())) as pipe:
                    pipe.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 * 1024)
            return ends

    monkeypatch.setattr(multiprocessing, "get_context", lambda _method: Small)
    if kind == "of a fixed size":
        pool = helpers.HelperPool(1)
    else:  # two may run and one is up, as when a library has just been lent a second
        pool = helpers.HelperPool(2, allowed=lambda: 2)
    found = []
    try:
        if kind == "started for work":
            up(pool, 1)
        pool.install("echo", helper_cases.echo, 1)
        # The first call and its result are larger than the pipe; the second is below the
        # size that goes ahead to a busy helper where a pipe holds it, and above this one's.
        values = [b"a" * 64 * 1024, b"b" * 24 * 1024, b"c"]
        assert pool._helpers[0].room < len(values[1]) < helpers.AHEAD_BYTES
        mapping = threading.Thread(
            target=lambda: found.extend(pool.map("echo", values)), daemon=True
        )
        mapping.start()
        mapping.join(WAIT)
        # Sent ahead, it would fill the pipe while the helper waits to send its first
        # result, and neither would move again.
        assert not mapping.is_alive() and [value for value, _ in found] == values
    finally:
        if not found:  # the map never ended, so its helpers are not waited for
            for helper in pool._helpers:
                helper.process.kill()
        pool.close()


def test_a_helper_computes_a_call_with_the_install_it_was_made_for(tmp_path):
    switch, log = tmp_path / "slots", str(tmp_path / "log")
    switch.touch()
    with helpers.HelperPool(1, allowed=lambda: 1, slots=cases.Switch(str(switch))) as pool:
        pool.install("scale", cases.scaled, 2, log)
        first = pool.map("scale", range(8))
        (helper,) = {pid for _, pid in first}
        assert first == [(2 * value, helper) for value in range(8)]
        # The next install reaches the helper with a call it has no slot for, so it sets
        # nothing up and computes nothing.
        switch.unlink()
        pool.install("scale", cases.scaled, 5, log)
        assert pool.map("scale", range(8), local=mine(5)) == [
            (5 * v, os.getpid()) for v in range(8)
        ]
        assert [line[0] for line in cases.traced(log)].count("S") == 1
        # With a slot it computes the calls of that install with it, not with the one it
        # had set up before.
        switch.touch()
        assert pool.map("scale", range(8)) == [(5 * value, helper) for value in range(8)]
        # It sits a whole request out and never sets that one up, because the calls it is
        # given next are of a later install.
        switch.unlink()
        pool.install("scale", cases.scaled, 7, log)
        assert pool.map("scale", range(8), local=mine(7)) == [
            (7 * v, os.getpid()) for v in range(8)
        ]
        switch.touch()
        pool.install("scale", cases.scaled, 11, log)
        assert pool.map("scale", range(8)) == [(11 * value, helper) for value in range(8)]
    lines = cases.traced(log)
    assert [line[0] for line in lines].count("S") == 3  # the installs it computed with
    assert {line[1] for line in lines} == {str(helper)}


@pytest.mark.parametrize("script", ["YY", "NY"])
def test_a_batch_that_a_lost_helper_fails_counts_nothing_of_what_the_owner_derived(
    tmp_path, script
):
    switch = tmp_path / "slots"
    switch.touch()
    pool = helpers.HelperPool(1, allowed=lambda: 1, slots=cases.Scripted(script, str(switch)))
    try:
        up(pool, 1)
        shared = helper_cases.stub_oracle()
        shared.use_helpers(pool)
        shared.derive_many([{"x": x} for x in range(1, 9)])  # a batch that is kept
        before = shared.derived, shared.codegens, list(shared.cache)
        switch.unlink()
        # The helper is given the first two genomes and dies of the second, after it has
        # derived the first ("YY") or handed it back for this process to derive ("NY").
        # This process has derived some of the others by then, more or fewer.
        batch = [{"x": 100}, {"x": 101, "die": True}]
        batch += [{"x": x, "sleep": 0.005} for x in range(102, 131)]
        with pytest.raises(helpers.HelperError, match="died while computing|is gone"):
            shared.derive_many(batch)
        # Nothing of the batch is kept or counted, whichever way it went.
        assert (shared.derived, shared.codegens, list(shared.cache)) == before
    finally:
        report = pool.close()
    assert report["failed"] is not None and not report["clean"]


def test_a_librarys_helpers_compute_only_on_spare_slots_of_its_budget(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import synth

    cells, log, out = budget_module._Lent(), str(tmp_path / "log"), tmp_path / "job"
    cells.write(0, 2)  # the budget lends the library two helper processes
    monkeypatch.setitem(budget_module._WORKER, "lent", functools.partial(cells.read, 0))

    def slow(value):
        time.sleep(0.002)
        return 3 * value, os.getpid()

    def synthesize(arch, label, layout, out_dir, *, progress, **options):
        """Maps on the library's pool, five of them once its helpers are up."""
        pool, deadline, rounds = options["helpers"], time.monotonic() + WAIT, 0
        pool.install("scale", cases.scaled, 3, log, 0.002)
        while rounds < 5:
            found = pool.map("scale", range(40), local=slow)
            assert [value for value, _ in found] == [3 * value for value in range(40)]
            rounds += bool(pool._helpers) and all(helper.ready for helper in pool._helpers)
            assert time.monotonic() < deadline, "timed out"
        return {"type": label, "layout": layout, "outcome": "built"}

    monkeypatch.setattr(synth, "synthesize", synthesize)
    # No slot of the budget is spare, so the library's helper is offered calls and computes
    # none, and no second one starts. The worker handed its pool the budget's slots.
    cells.write(SPARE, 0)
    record = driver._worker("stub", "a->a/a", "NN", str(out), [], {"helpers": driver.SPARE})
    assert record["outcome"] == "built" and cases.traced(log) == []
    assert record["file_read_audit"]["helpers_expected"] == 1
    assert record["file_read_audit"]["clean"] is True
    # With one slot spare its helpers compute, one at a time.
    cells.write(SPARE, 1)
    record = driver._worker("stub", "a->a/a", "NT", str(out), [], {"helpers": driver.SPARE})
    lines = cases.traced(log)
    assert record["outcome"] == "built" and cases.most_at_once(lines) == 1
    assert 1 <= record["file_read_audit"]["helpers_expected"] <= 2
    assert {line[1] for line in lines} <= {
        str(row["pid"]) for row in record["file_read_audit"]["helpers"]
    }


def test_the_helpers_of_two_pools_never_compute_on_more_slots_than_are_spare(tmp_path):
    cells, log, both = budget_module._Lent(), str(tmp_path / "log"), threading.Barrier(2)
    cells.write(SPARE, 2)

    def slow(value):
        time.sleep(0.002)
        return 3 * value, os.getpid()

    def run(_index):
        with helpers.HelperPool(3, allowed=lambda: 3, slots=budget_module.Spare(cells)) as pool:
            up(pool, 1)  # a helper of each pool is up before the calls that are traced
            pool.install("scale", cases.scaled, 3, log, 0.002)
            for _ in range(8):
                found = pool.map("scale", range(60), local=slow)
                assert [value for value, _ in found] == [3 * value for value in range(60)]
            both.wait(WAIT)
            # Both pools have computed everything and their helpers still run, and each has
            # given its slot back.
            until(lambda: unheld(cells, 2))
        return pool.report()

    running, reports, errors = threads(2, run)
    for thread in running:
        thread.join(WAIT)
    assert errors == [None, None] and not any(thread.is_alive() for thread in running)
    assert all(report["clean"] and report["failed"] is None for report in reports)
    lines = cases.traced(log)
    # Six helper processes computed on two slots, never more than two at once.
    assert 1 <= cases.most_at_once(lines) <= 2
    assert [line[0] for line in lines].count("B") == [line[0] for line in lines].count("E") > 0


def test_a_slot_one_pools_helper_leaves_idle_is_taken_by_anothers(tmp_path):
    cells, log = budget_module._Lent(), str(tmp_path / "log")
    cells.write(SPARE, 1)
    one = helpers.HelperPool(1, allowed=lambda: 1, slots=budget_module.Spare(cells))
    other = helpers.HelperPool(1, allowed=lambda: 1, slots=budget_module.Spare(cells))
    with one, other:
        pids = []
        for pool in (one, other, one, other):
            pool.install("scale", cases.scaled, 3, log, 0.001)
            found = pool.map("scale", range(8))  # only its helper computes, on the one slot
            assert [value for value, _ in found] == [3 * value for value in range(8)]
            pids.extend({pid for _, pid in found})
    # Each pool's helper computed in turn, on the slot the other's had left idle.
    assert len(pids) == 4 and pids[0] == pids[2] != pids[1] == pids[3]
    assert cases.most_at_once(cases.traced(log)) == 1


def test_a_helper_on_a_slot_that_is_spare_no_longer_gives_it_up_after_its_call(tmp_path):
    cells = budget_module._Lent()
    cells.write(SPARE, 1)
    started, go = str(tmp_path / "started"), str(tmp_path / "go")

    def local(_value):
        until(lambda: os.path.exists(started))  # the helper computes its first call
        cells.write(SPARE, 0)  # no slot is spare, as when a call is admitted
        Path(go).touch()
        return os.getpid()

    with helpers.HelperPool(1, allowed=lambda: 1, slots=budget_module.Spare(cells)) as pool:
        (helper,) = up(pool, 1)
        pool.install("wait", cases.waits, started, go)
        found = pool.map("wait", range(6), local=local)
        # The call it was computing ends on its slot. It hands back the call it held beside
        # that one and every later one, and this process computes them.
        assert found == [helper] + [os.getpid()] * 5
        cells.write(SPARE, 1)
        assert {pid for _, pid in pool.map("up", range(4))} == {helper}


@pytest.mark.parametrize("how", ["returns", "raises", "cancelled"])
def test_a_helpers_slot_is_its_own_until_it_has_computed_however_the_map_ends(tmp_path, how):
    cells, stop = budget_module._Lent(), threading.Event()
    cells.write(SPARE, 1)
    started, go = str(tmp_path / "started"), str(tmp_path / "go")

    def local(_value):
        until(lambda: os.path.exists(started))  # the helper computes, on the one slot
        if how == "raises":
            raise RuntimeError("the owner's own")
        if how == "cancelled":
            stop.set()
        else:
            Path(go).touch()
        return os.getpid()

    slots, other = budget_module.Spare(cells), budget_module.Spare(cells)
    pool = helpers.HelperPool(1, allowed=lambda: 1, slots=slots, cancelled=stop.is_set)
    try:
        up(pool, 1)
        pool.install("wait", cases.waits, started, go)
        if how == "returns":
            assert len(pool.map("wait", range(2), local=local)) == 2
        else:
            with pytest.raises(RuntimeError if how == "raises" else Cancelled):
                pool.map("wait", range(2), local=local)
            # The helper still computes on its slot, so the owner has nothing to give back.
            assert not other.take()
            Path(go).touch()
        until(other.take)  # it has computed, so the slot is free
        other.give()
    finally:
        report = pool.close()
    assert report["clean"] and [row["exit"] for row in report["helpers"]] == [0]


def test_the_helpers_of_an_owner_that_is_killed_keep_their_slots_until_they_stop(tmp_path):
    cells, started = budget_module._Lent(), str(tmp_path / "started")
    cells.write(SPARE, 1)
    other = budget_module.Spare(cells)
    process = multiprocessing.get_context("spawn").Process(
        target=cases.owner, args=(budget_module.Spare(cells), started)
    )
    process.start()
    try:
        until(lambda: os.path.exists(started) and Path(started).read_text())
        helper = int(Path(started).read_text())
        assert not other.take()  # the helper computes on the one slot
        process.kill()
        process.join(WAIT)
        # The slot is the helper's, not its owner's. The helper goes on until it sees that
        # its owner is gone (it looks every ten seconds here), and the slot is taken for as
        # long. A free slot means the helper has exited.
        took = other.take()
        if took:
            other.give()
            deadline = time.monotonic() + 1.0
            while not ended(helper) and time.monotonic() < deadline:
                time.sleep(0.01)
        assert not took or ended(helper)
        until(lambda: ended(helper))
        until(other.take)
    finally:
        process.kill()
        process.join(WAIT)


# --- a job on real library workers and helpers -------------------------------------------------


def test_a_job_whose_helpers_share_the_spare_slots_is_the_job_without_helpers(
    tmp_path, monkeypatch, machine
):
    meet = tmp_path / "meet"
    meet.mkdir()
    shared = budget_module.Budget(8)
    # Four libraries run on eight slots, so four are spare, and each library is lent two
    # helper processes. The twelve processes are alive together; the helpers take turns on
    # the four slots.
    steering = {"meet": [str(meet), 12]}
    result = job(tmp_path, monkeypatch, "shared", shared, driver.SPARE, steering, labels=("b",))
    root = Path(result["out_dir"])
    assert result["verdict"]["status"] == "checks_passed" and len(result["libraries"]) == 4
    assert len(os.listdir(meet)) >= 12 and len(spans(root, helper=False)) == 4
    assert 12 <= most_alive(spans(root)) <= 2 * 8
    alone = job(tmp_path, monkeypatch, "alone", budget_module.Budget(4), 0, labels=("b",))
    found, rows = without_helpers(harness.comparable(result, across_workers=True))
    assert found == harness.comparable(alone, across_workers=True)
    assert len(rows) == 4
    for expected, listed, failed in rows.values():
        assert 2 <= expected == len(listed) <= driver.SPARE_MOST and failed is None
        assert [row["exit"] for row in listed] == [0] * expected
    with shared.slots() as free:  # every slot is back, and no helper process is counted
        assert free == 8
    assert counted(shared) == 0


def test_the_processes_of_a_job_that_compute_never_outnumber_its_slots(
    tmp_path, monkeypatch, machine
):
    log, shared = str(tmp_path / "log"), budget_module.Budget(8)
    # Four libraries on eight slots, each lent helper processes, two for each spare slot.
    # Every library and every helper computes traced calls for a while, side by side.
    harness.install(monkeypatch, ("b",))
    monkeypatch.setattr(driver, "_worker", cases.worker)
    monkeypatch.setenv(wiring.STUB, "{}")
    monkeypatch.setenv(cases.TRACE, json.dumps([log, 150, 0.005]))
    result = driver.build_all(
        harness.ARCH,
        tmp_path / "traced" / "job",
        helpers=driver.SPARE,
        budget=shared,
        progress=lambda _message: None,
        attestation=lambda: GUARDED,
    )
    root = Path(result["out_dir"])
    assert result["verdict"]["status"] == "checks_passed" and len(result["libraries"]) == 4
    records = [json.loads(path.read_text()) for path in sorted(root.glob("*/record_*.json"))]
    workers = {str(record["file_read_audit"]["pid"]) for record in records}
    lines = cases.traced(log)
    # The four workers computed and helpers computed beside them, the helpers on the slots
    # no library held, never more than eight processes at once.
    assert len(workers) == 4 and workers < {line[1] for line in lines if line[0] == "B"}
    assert cases.most_at_once(lines) <= 8
    alone = job(tmp_path, monkeypatch, "alone", budget_module.Budget(4), 0, labels=("b",))
    found, _ = without_helpers(harness.comparable(result, across_workers=True))
    assert found == harness.comparable(alone, across_workers=True)
    with shared.slots() as free:
        assert free == 8
