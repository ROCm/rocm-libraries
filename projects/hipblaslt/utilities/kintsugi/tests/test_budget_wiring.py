# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The one budget lends the running libraries helper processes. The tests cover what it lends,
what a call leaves behind, and that the job is the same whatever was lent. They run with one
worker process for each CPU slot (``machine``), where the budget lends a helper process for each
spare slot; ``test_spare_slots`` has the helpers that share the spare slots.

The budget's accounting is tested on threads, the helper pool on real helper processes with
the stub generator and scorer, and jobs on real library workers with their helpers
(``budget_wiring_cases``). No generator, scorer or GPU."""

import asyncio
import contextlib
import copy
import ctypes
import dataclasses
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures import wait as wait_for
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pytest
from kintsugi.advisor.jobs import Cancelled
from kintsugi.advisor.zeroshot import budget as budget_module
from kintsugi.advisor.zeroshot import driver, guard, helpers, provenance, score_helpers, scoring
from kintsugi.mcp.server import Server

from . import budget_wiring_cases as cases
from . import helper_cases
from . import parallel_harness as harness
from . import score_cases
from . import zeroshot_fakes as fakes
from .test_budget import WAIT, Calls
from .test_discovery import gone, until

ARCH = "gfxX"  # a made-up architecture
SLEEPS = "import time; time.sleep(600)"
PR_SET_CHILD_SUBREAPER = 36  # linux/prctl.h
needs_proc = pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
needs_subreaper = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not Path("/proc/self/stat").exists(),
    reason="needs /proc and a Linux child subreaper",
)
GUARDED = {"status": "guarded", "violations": 0}


@pytest.fixture
def machine(monkeypatch):
    """A machine with 8 usable CPUs, plenty of memory and descriptors and no operator or Slurm
    setting, whose budget runs one worker process for each CPU slot, so a helper process for
    each spare slot."""
    monkeypatch.setattr(budget_module, "PROCESSES_PER_CPU", 1)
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


# --- the budget lends its free slots ---------------------------------------------------------


def counted(shared):
    """The worker processes ``shared`` counts, which are the slots its calls hold themselves
    and the helper processes it lent them."""
    return shared._used + shared._helpers


def owned(made):
    """A gate's executor factory, a thread for each call, that keeps what the budget hands
    the executor of each call. That is the reader of the helper processes it is lent, or None
    for a call that takes none."""

    def make(lent=None):
        made.append(lent)
        return ThreadPoolExecutor(1)

    return make


def test_free_slots_are_lent_once_the_owner_says_so_to_the_calls_that_hold_the_fewest(machine):
    calls, shared, made = Calls(), budget_module.Budget(6), []
    with shared.gate(owned(made)) as pool:
        futures = [pool.submit(calls.run, name, most=3) for name in "ab"]
        calls.wait_started(2)
        assert [lent() for lent in made] == [0, 0]  # more may still be submitted
        pool.lend()
        assert [lent() for lent in made] == [2, 2] and counted(shared) == 6
        # A call submitted at this point waits for one to end (memory has no room for its
        # worker), takes the first slot that frees, and is lent the others, since it holds
        # fewer than the call that still runs.
        late = pool.submit(calls.run, "c", most=3)
        assert not late.running() and sorted(calls.started) == ["a", "b"]
        calls.release("a")
        assert futures[0].result(WAIT) == "a"
        assert calls.wait_started(3)[2] == "c"
        until(lambda: made[2]() == 2)
        assert made[1]() == 2 and counted(shared) == 6
        calls.release("b", "c")
        assert [future.result(WAIT) for future in (*futures, late)] == list("abc")
    with shared.slots() as free:  # every slot came back, the lent ones with their calls
        assert free == 6


def test_a_waiting_request_stops_lending_and_takes_the_slots_that_free(machine):
    calls, shared, made = Calls(), budget_module.Budget(6), []
    with shared.gate(owned(made)) as pool:
        first = [pool.submit(calls.run, name, most=3) for name in "ab"]
        calls.wait_started(2)
        wide = pool.submit(calls.run, "wide", slots=5)  # four are free, so it waits
        pool.lend()
        assert [lent() for lent in made] == [0, 0]  # the free slots are the waiting call's
        calls.release("a")
        assert calls.wait_started(3)[2] == "wide"
        assert made[1]() == 0 and shared._used == 6  # b holds its one slot, wide five
        calls.release("wide")
        assert wide.result(WAIT) == "wide"
        until(lambda: made[1]() == 3)  # nothing waits, so b is lent up to its most
        assert counted(shared) == 4
        calls.release("b")
        assert [future.result(WAIT) for future in first] == list("ab")
    assert made[2] is None  # a call without a most has no reader and is lent nothing


def test_lending_stays_within_a_gates_limit_and_a_calls_most(machine):
    calls, shared, made = Calls(), budget_module.Budget(8), []
    with shared.gate(owned(made), 3) as pool:
        futures = [pool.submit(calls.run, name, most=3) for name in "ab"]
        calls.wait_started(2)
        pool.lend()
        assert [lent() for lent in made] == [1, 0]  # the gate may hold three slots
        with shared.slots() as rest:
            assert rest == 5
        calls.release("a", "b")
        assert [future.result(WAIT) for future in futures] == list("ab")
    made.clear()
    with shared.gate(owned(made)) as pool:
        alone = pool.submit(calls.run, "c", most=2)
        calls.wait_started(3)
        pool.lend()
        assert made[0]() == 2  # its most, with five slots free
        with shared.slots() as rest:
            assert rest == 5
        calls.release("c")
        assert alone.result(WAIT) == "c"


def test_lending_stops_while_the_owner_has_more_to_submit(machine):
    calls, shared, made = Calls(), budget_module.Budget(6), []
    with shared.gate(owned(made)) as pool:
        first = pool.submit(calls.run, "a", most=2)
        calls.wait_started(1)
        pool.lend()
        assert made[0]() == 2
        pool.lend(False)  # more is coming, so what is free stays free for it
        second = pool.submit(calls.run, "b", most=2)
        calls.wait_started(2)
        assert [lent() for lent in made] == [2, 0] and counted(shared) == 4
        pool.lend()
        assert [lent() for lent in made] == [2, 2] and counted(shared) == 6
        calls.release("a", "b")
        assert [first.result(WAIT), second.result(WAIT)] == ["a", "b"]


def test_a_slots_request_waits_for_a_lent_call_to_end_and_takes_what_it_frees(machine):
    calls, shared, made = Calls(), budget_module.Budget(4), []
    with shared.gate(owned(made)) as pool:
        futures = [pool.submit(calls.run, name, most=3) for name in "ab"]
        calls.wait_started(2)
        pool.lend()
        assert [lent() for lent in made] == [1, 1]
        granted, leave = [], threading.Event()

        def probing():
            with shared.slots() as count:
                granted.append(count)
                leave.wait(WAIT)

        thread = threading.Thread(target=probing)
        thread.start()
        until(lambda: len(shared._claims) == 1)  # it waits, since memory has no room for it
        calls.release("a")
        until(lambda: granted)
        # Both slots the call freed, taken together before any could be lent again.
        assert granted == [2] and made[1]() == 1 and counted(shared) == 4
        leave.set()
        thread.join(WAIT)
        until(lambda: made[1]() == 3)  # free again, and lent to the call that still runs
        calls.release("b")
        assert [future.result(WAIT) for future in futures] == list("ab")


def test_a_cancelled_gate_and_a_failed_start_give_back_every_slot(machine):
    calls, shared, made, waiting = Calls(), budget_module.Budget(4), [], []

    def leave():
        with pytest.raises(RuntimeError, match="stop"), shared.gate(owned(made)) as pool:
            pool.submit(calls.run, "running", most=3)
            calls.wait_started(1)
            pool.lend()
            waiting.append(pool.submit(calls.run, "waiting", slots=4))
            raise RuntimeError("stop")

    thread = threading.Thread(target=leave)
    thread.start()
    until(lambda: waiting and waiting[0].cancelled())
    thread.join(0.2)
    assert thread.is_alive() and made[0]() == 3  # the block waits for the call it lent to
    calls.release("running")
    thread.join(WAIT)
    assert not thread.is_alive() and calls.started == ["running"]
    with shared.slots() as free:
        assert free == 4

    def broken(lent=None):
        raise OSError("no process")

    with shared.gate(broken) as pool:
        pool.lend()
        futures = [pool.submit(print, index, most=2) for index in range(6)]
        assert all(isinstance(future.exception(WAIT), OSError) for future in futures)
    with shared.slots() as free:
        assert free == 4
    # Every call that may be lent slots gets a reader, however many came before it.
    made.clear()
    with shared.gate(owned(made)) as pool:
        pool.lend()
        futures = [pool.submit(int, index, most=1) for index in range(40)]
        assert [future.result(WAIT) for future in futures] == list(range(40))
    assert len(made) == 40 and None not in made
    with shared.slots() as free:
        assert free == 4


def test_only_a_gate_that_makes_its_executors_lends(machine):
    shared = budget_module.Budget(2)
    with ThreadPoolExecutor(1) as executor, shared.gate(executor) as pool:
        with pytest.raises(ValueError, match="makes an executor for each call"):
            pool.submit(int, 1, most=1)
        pool.lend()  # nothing it could lend to
        assert pool.submit(int, 3).result(WAIT) == 3


def test_a_worker_process_reads_what_its_call_is_lent(machine):
    shared = budget_module.Budget(3)
    context = multiprocessing.get_context("spawn")

    def own(lent=None):
        return ProcessPoolExecutor(max_workers=1, mp_context=context, **shared.pool_options(lent))

    assert budget_module.lent() == 0  # no budget started this process
    with shared.gate(own) as pool:
        plain = pool.submit(cases.lent_at_least, 0)
        borrower = pool.submit(cases.lent_at_least, 2, most=5)
        pool.lend()
        assert plain.result(WAIT) == 0  # a call without a most is lent nothing
        assert borrower.result(WAIT) == 2  # the free slot, then the one the other call freed
    with shared.slots() as free:
        assert free == 3


def test_a_gates_limit_of_zero_is_no_limit_and_a_bad_one_is_refused(machine):
    calls, shared = Calls(), budget_module.Budget(3)
    calls.release(*"abc")
    with ThreadPoolExecutor(3) as threads_, shared.gate(threads_, 0) as pool:
        futures = [pool.submit(calls.run, name) for name in "abc"]
        assert [future.result(WAIT) for future in futures] == list("abc")

    class Own(int):
        """An integer of a caller's own kind, so comparing it could run anything."""

    for bad in (-1, 1.5, True, "x", Own(2)):
        with pytest.raises(ValueError, match="worker limit"):
            shared.gate(ThreadPoolExecutor, bad)
        with pytest.raises(ValueError, match="worker limit"):
            budget_module.Gate(shared, ThreadPoolExecutor, bad)  # made without ``gate``
        with pytest.raises(ValueError, match="worker limit"):
            with shared.slots(bad):
                pass
    assert budget_module.Gate(shared, ThreadPoolExecutor, 0)._claim.limit is None
    assert budget_module.Gate(shared, ThreadPoolExecutor, 2)._claim.limit == 2
    assert budget_module.cap(None) is None and budget_module.cap(0) is None
    assert budget_module.cap(4) == 4
    for bad in ("", "3", False):  # a number; text that holds one is for the environment variable
        with pytest.raises(ValueError, match="worker limit"):
            budget_module.cap(bad)
        with pytest.raises(ValueError, match="worker limit"):
            budget_module.settings(bad, environ={})
        with pytest.raises(ValueError, match="worker limit"):
            budget_module.Budget(bad)
    assert budget_module.settings(0, environ={budget_module.LIMIT_VARIABLE: "3"})[0] == 3
    with shared.gate(ThreadPoolExecutor) as pool:
        for bad in (0, 1.5, True):  # a call holds whole slots
            with pytest.raises(ValueError, match="slots must be a positive integer"):
                pool.submit(int, 1, slots=bad)
        with pytest.raises(ValueError, match="most must be a non-negative integer"):
            pool.submit(int, 1, most=1.5)
    with shared.slots() as free:
        assert free == 3


def test_a_cell_that_cannot_be_made_or_written_costs_only_the_lending(machine, monkeypatch):
    calls, shared, made = Calls(), budget_module.Budget(4), []
    real = budget_module._Lent
    fail = {"make": True, "write": False}

    class Flaky(real):
        def __init__(self, inherited=None):
            if fail["make"]:
                raise OSError("too many open files")
            super().__init__(inherited)

        def write(self, cell, slots):
            if fail["write"]:
                raise OSError("no space left")
            super().write(cell, slots)

    monkeypatch.setattr(budget_module, "_Lent", Flaky)
    with shared.gate(owned(made)) as pool:
        # With no file for the cells, the call starts all the same, with nothing to be lent.
        first = pool.submit(calls.run, "a", most=3)
        calls.wait_started(1)
        pool.lend()
        assert made == [None] and shared._used == 1
        # With the file there and the next call's cell unwritable, the same happens.
        fail.update(make=False, write=True)
        second = pool.submit(calls.run, "b", most=3)
        calls.wait_started(2)
        assert made == [None, None] and shared._used == 2
        # With a cell that was written once and cannot be written again, its call is lent no
        # more, and nothing is charged for what its worker could not read.
        fail["write"] = False
        third = pool.submit(calls.run, "c", most=3)
        calls.wait_started(3)
        until(lambda: made[2]() == 1)  # the one free slot
        fail["write"] = True
        calls.release("a", "b")
        assert [first.result(WAIT), second.result(WAIT)] == ["a", "b"]
        # A process is counted before its call is told, so the one c could not be told of
        # stays counted for it, and c is lent no more.
        assert made[2]() == 1 and counted(shared) == 3
        # Its slots come back although its cell cannot be cleared.
        calls.release("c")
        assert third.result(WAIT) == "c"
    fail["write"] = False
    with shared.slots() as free:
        assert free == 4
    # The cell that could not be cleared is not handed to another call.
    made.clear()
    with shared.gate(owned(made)) as pool:
        futures = [pool.submit(calls.run, name, most=1) for name in "defg"]
        calls.wait_started(7)
        assert sum(lent is not None for lent in made) == 3
        calls.release(*"defg")
        assert [future.result(WAIT) for future in futures] == list("defg")
    with shared.slots() as free:
        assert free == 4


def test_a_request_that_fails_to_start_leaves_the_budget_running(machine):
    shared = budget_module.Budget(2)

    class Odd:
        """An executor whose futures cannot be watched."""

        def __init__(self, lent=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def submit(self, function, *arguments):
            return self

        def add_done_callback(self, callback):
            raise RuntimeError("no callbacks here")

    with shared.gate(Odd) as pool:
        futures = [pool.submit(int, index, most=1) for index in range(5)]
        assert all(isinstance(future.exception(WAIT), RuntimeError) for future in futures)
    with shared.gate(ThreadPoolExecutor) as pool:  # the budget still starts what it is given
        assert pool.submit(int, 7).result(WAIT) == 7
    with shared.slots() as free:
        assert free == 2


def test_a_calls_slots_are_free_when_its_future_is_done(machine):
    calls, shared, seen = Calls(), budget_module.Budget(1), []
    registered = threading.Event()

    def then(_future):
        with shared.slots() as free:  # on a budget of one slot, the call's own
            seen.append(free)

    def broken(lent=None):
        assert registered.wait(WAIT)
        raise OSError("no process")

    # The callback is there before the call ends, so it runs where the outcome is published.
    with shared.gate(lambda: ThreadPoolExecutor(1)) as pool:
        future = pool.submit(calls.run, "a")
        future.add_done_callback(then)
        calls.wait_started(1)
        calls.release("a")
        assert future.result(WAIT) == "a"
        until(lambda: seen == [1])
    with shared.gate(broken) as pool:
        future = pool.submit(calls.run, "never")
        future.add_done_callback(then)
        registered.set()
        assert isinstance(future.exception(WAIT), OSError)
        until(lambda: seen == [1, 1])

    # With one executor with one thread for every call, the callback of a call that ended
    # must not hold that thread while it waits for the slot the next call runs on.
    def after_the_next(_future):
        calls.wait_started(3)  # "c" holds the slot, on the executor's one thread
        then(_future)

    with ThreadPoolExecutor(1) as executor, shared.gate(executor) as pool:
        first = pool.submit(calls.run, "b")
        first.add_done_callback(after_the_next)
        second = pool.submit(calls.run, "c")
        calls.wait_started(2)
        calls.release("b")
        assert first.result(WAIT) == "b"
        assert calls.wait_started(3)[2] == "c"
        calls.release("c")
        assert second.result(WAIT) == "c"
        until(lambda: seen == [1, 1, 1])


# --- what a call leaves behind, and threads or a line that fail ------------------------------


@pytest.mark.parametrize("report", ["read", "unreadable"])
def test_what_a_dead_worker_left_running_keeps_its_slots_until_it_is_gone(
    tmp_path, monkeypatch, machine, report
):
    if not hasattr(os, "killpg"):
        pytest.skip("no process groups here")
    if report == "unreadable":  # the group is the worker's own number, known from its handle

        def unreadable(self, cell):
            raise OSError("input/output error")

        monkeypatch.setattr(budget_module._Lent, "read", unreadable)
    monkeypatch.setattr(driver, "GROUP_WAIT_S", 0.2)
    monkeypatch.setattr(budget_module, "QUARANTINE_POLL_S", 0.05)
    monkeypatch.setattr(driver, "_worker", cases.leave_a_tool)
    (tmp_path / "tools").mkdir()
    shared, cancel = budget_module.Budget(1), threading.Event()
    try:
        with driver.library_pool(shared) as submit:
            dead = submit(ARCH, "dies", "NN", tmp_path, (), {})
            assert isinstance(dead.exception(WAIT), BrokenProcessPool)
        # The build has the library's outcome and its block has ended, while the tool its
        # worker started still runs on the library's slot, which stays charged.
        (tool,) = [int(pid) for pid in os.listdir(tmp_path / "tools")]
        assert not gone([tool]) and shared.quarantined == 1 and shared._used == 1
        # A pool that is cancelled meanwhile is not held up by that slot. The thread that
        # watches the cancellation sets the event and nothing else. The library stays in
        # the line until its caller, waiting as the build's own loop does, leaves the
        # block, which cancels it on the caller's thread and waits for no quarantined slot.
        cancelled, seen = driver.library_pool(shared, cancelled=cancel.is_set), []
        with pytest.raises(Cancelled), cancelled as submit:
            held_up = submit(ARCH, "next", "NN", tmp_path, (), {})
            held_up.add_done_callback(
                lambda done: seen.append((done.cancelled(), threading.current_thread()))
            )
            cancel.set()
            assert list(driver._completed([held_up], submit.stopped)) == []
            assert submit.stopped() and not held_up.done() and seen == []
        assert seen == [(True, threading.current_thread())]
        assert not gone([tool]) and shared.quarantined == 1
        with driver.library_pool(shared) as submit:
            waiting = submit(ARCH, "next", "NN", tmp_path, (), {})
            assert not wait_for([waiting], 0.5).done and not waiting.running()
            assert not gone([tool]) and shared.quarantined == 1
            (tmp_path / "end").touch()  # the tool ends, the slot is free and the library starts
            assert waiting.result(WAIT) == "next"
        assert gone([tool]) and shared.quarantined == 0
    finally:
        (tmp_path / "end").touch()
    with shared.slots() as free:
        assert free == 1


@needs_proc
def test_a_process_that_exited_has_ended_though_nothing_reaped_it():
    child = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    try:
        until(lambda: budget_module.ended(child.pid))
        # Nothing has waited for it, so the kernel keeps its number, its group and its entry.
        os.kill(child.pid, 0)
        os.killpg(child.pid, 0)
        assert Path(f"/proc/{child.pid}").exists()
        assert gone([child.pid]) and budget_module.group_ended(child.pid)
        assert not driver._occupied(child.pid)
    finally:
        child.wait()
    assert gone([child.pid]) and not driver._occupied(child.pid)


def test_a_process_that_runs_or_is_stopped_has_not_ended():
    child = subprocess.Popen([sys.executable, "-c", SLEEPS], start_new_session=True)
    try:
        assert not budget_module.ended(child.pid) and not gone([child.pid])
        assert driver._occupied(child.pid) and not budget_module.group_ended(child.pid)
        os.kill(child.pid, signal.SIGSTOP)
        os.waitid(os.P_PID, child.pid, os.WSTOPPED | os.WNOWAIT)  # it has stopped after this
        assert not budget_module.ended(child.pid) and not gone([child.pid])
        assert driver._occupied(child.pid) and not budget_module.group_ended(child.pid)
    finally:
        child.kill()
        child.wait()
    assert gone([child.pid]) and not driver._occupied(child.pid)


@needs_proc
def test_a_group_is_occupied_by_what_runs_in_it_and_not_by_what_nothing_reaped():
    starts = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {SLEEPS!r}])"
    leader = subprocess.Popen([sys.executable, "-c", starts], start_new_session=True)
    try:
        until(lambda: budget_module.ended(leader.pid))  # nothing has waited for the leader
        # What it started runs in its group, and the leader that exited does not hide it.
        assert driver._occupied(leader.pid) and not budget_module.group_ended(leader.pid)
        os.killpg(leader.pid, signal.SIGKILL)
        until(lambda: not driver._occupied(leader.pid))
        os.killpg(leader.pid, 0)  # the kernel still knows the group, by the leader alone
        assert Path(f"/proc/{leader.pid}").exists() and budget_module.group_ended(leader.pid)
    finally:
        with contextlib.suppress(OSError):
            os.killpg(leader.pid, signal.SIGKILL)
        leader.wait()
    assert not driver._occupied(leader.pid)


@needs_subreaper
def test_a_dead_workers_tool_that_nothing_reaps_frees_its_slot_once_it_has_exited(
    tmp_path, monkeypatch, machine
):
    """This process adopts what its dead worker left running and does not wait for it, as
    the first process of a container may not."""

    def adopt_orphans(on):
        arguments = [ctypes.c_ulong(value) for value in (on, 0, 0, 0)]
        assert ctypes.CDLL(None).prctl(PR_SET_CHILD_SUBREAPER, *arguments) == 0

    monkeypatch.setattr(driver, "GROUP_WAIT_S", 0.2)
    monkeypatch.setattr(budget_module, "QUARANTINE_POLL_S", 0.05)
    monkeypatch.setattr(driver, "_worker", cases.leave_a_tool)
    (tmp_path / "tools").mkdir()
    shared = budget_module.Budget(1)
    adopt_orphans(1)
    try:
        with driver.library_pool(shared) as submit:
            dead = submit(ARCH, "dies", "NN", tmp_path, (), {})
            assert isinstance(dead.exception(WAIT), BrokenProcessPool)
        (tool,) = [int(pid) for pid in os.listdir(tmp_path / "tools")]
        assert not gone([tool]) and shared.quarantined == 1  # the tool runs on the slot
        (tmp_path / "end").touch()
        until(lambda: shared.quarantined == 0)
        # The tool has exited and waits for this process, which has not reaped it.
        os.kill(tool, 0)
        assert Path(f"/proc/{tool}").exists() and gone([tool])
        with shared.slots() as free:
            assert free == 1
    finally:
        (tmp_path / "end").touch()
        adopt_orphans(0)
        for pid in os.listdir(tmp_path / "tools"):
            with contextlib.suppress(ChildProcessError):
                os.waitpid(int(pid), 0)


def test_a_worker_its_executor_left_behind_is_ended_and_its_slot_comes_back(
    tmp_path, monkeypatch, machine
):
    from concurrent.futures import process

    if not hasattr(process, "_ExecutorManagerThread"):
        pytest.skip("this executor has no manager thread to fail")
    monkeypatch.setattr(driver, "_worker", cases.leave_a_tool)
    real, failing = threading.Thread.start, [1]

    def start(self):
        if failing and type(self).__name__ == "_ExecutorManagerThread":
            failing.clear()  # the worker is already spawned; nothing will give it work
            raise RuntimeError("can't start new thread")
        real(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    shared, before = budget_module.Budget(1), set(multiprocessing.active_children())
    with driver.library_pool(shared) as submit:
        stranded = submit(ARCH, "next", "NN", tmp_path, (), {})
        assert "can't start new thread" in str(stranded.exception(WAIT))
        # Its worker was ended and waited for through its own handle, so its exit is
        # confirmed and the slot is free. The next library runs on it.
        assert submit(ARCH, "next", "NN", tmp_path, (), {}).result(WAIT) == "next"
    assert not failing and shared.quarantined == 0
    # No worker is left to hold up the end of this process.
    assert set(multiprocessing.active_children()) <= before
    with shared.slots() as free:
        assert free == 1


def test_only_the_kernels_no_such_group_confirms_that_a_group_is_empty(monkeypatch):
    answers = {
        "there": None,
        "refused": PermissionError("not permitted"),
        "failed": OSError("input/output error"),
        "none": ProcessLookupError("no such process"),
    }
    asked = []

    def killpg(group, signal_):
        asked.append((group, signal_))
        if answers[group] is not None:
            raise answers[group]

    monkeypatch.setattr(os, "killpg", killpg, raising=False)
    found = {group: driver._occupied(group) for group in answers}
    # A query that succeeds, is refused or fails otherwise leaves the group's slots charged.
    assert found == {"there": True, "refused": True, "failed": True, "none": False}
    assert asked == [(group, 0) for group in answers]  # only asked, nothing is signalled


@pytest.mark.parametrize("fate", ["gone", "lost"])
def test_a_callback_that_waits_for_slots_cannot_hold_a_quarantined_slot(machine, monkeypatch, fate):
    monkeypatch.setattr(budget_module, "QUARANTINE_POLL_S", 0.01)
    monkeypatch.setattr(budget_module, "QUARANTINE_S", 1000.0 if fate == "gone" else 1.0)
    calls, shared, ended, seen = Calls(), budget_module.Budget(1), threading.Event(), []

    class Leaves(ThreadPoolExecutor):
        """An executor whose call leaves something running until ``ended`` is set."""

        def __init__(self):
            super().__init__(1)

        def left(self):
            return ended.is_set

    def then(_future):  # on the call's thread, as its outcome is published
        try:
            with shared.slots() as free:  # the one slot, which is quarantined
                seen.append(free)
        except RuntimeError as error:
            seen.append(str(error))

    with shared.gate(Leaves) as pool:
        future = pool.submit(calls.run, "a")
        future.add_done_callback(then)
        calls.wait_started(1)
        calls.release("a")
        assert future.result(WAIT) == "a"
    if fate == "gone":
        until(lambda: len(shared._claims) == 1)  # the callback waits for the slot
        assert seen == [] and shared.quarantined == 1
        ended.set()  # what the call left is gone, so the slot is free and the callback has it
        until(lambda: seen == [1])
        assert shared.quarantined == 0
    else:  # nothing confirms it, so the slot is lost and the callback's request fails
        until(lambda: seen)
        assert "could not be confirmed" in seen[0] and shared.quarantined == 1


def test_withdrawn_calls_are_cancelled_in_order_on_the_thread_that_withdraws(machine):
    calls, shared, seen = Calls(), budget_module.Budget(2), []

    def then(future):  # may ask the budget for a slot, and one is free
        with shared.slots(1) as free:
            seen.append((threading.current_thread(), future.cancelled(), second.cancelled(), free))

    with shared.gate(lambda: ThreadPoolExecutor(1), 1) as pool:
        running = pool.submit(calls.run, "running")
        calls.wait_started(1)
        first = pool.submit(calls.run, "first")
        second = pool.submit(calls.run, "second")
        first.add_done_callback(then)
        pool.withdraw()
        # In the order that leaving the block cancels them, the first before the second.
        assert seen == [(threading.current_thread(), True, False, 1)]
        assert first.cancelled() and second.cancelled()
        assert wait_for([first, second], WAIT).not_done == set()
        calls.release("running")
        assert running.result(WAIT) == "running"
    assert calls.started == ["running"]
    with shared.slots() as free:
        assert free == 2


def test_a_worker_handle_is_let_go_once_the_worker_is_waited_for():
    class Worker:
        """A process handle of a worker that has ended and was waited for."""

        pid, closed = None, False

        def is_alive(self):
            return False

        def close(self):
            self.closed = True

    worker = Worker()
    workers = [worker]
    assert driver._Library(None).left() is None  # an executor that started no process
    assert driver._Library(None, None, workers).left() is None
    # Its descriptors go with it. They are closed where that cannot disturb another thread
    # that starts a process (Python 3.12 on), and left to the collector before that.
    closes = sys.version_info >= (3, 12)
    assert workers == [] and worker.closed is closes
    # The helper pool lets its helpers go by the same rule, once their exit is recorded.
    pool = helpers.HelperPool(1)
    pool.install("echo", helper_cases.echo, 2)
    helper = pool._helpers[0]
    process = helper.process
    report = pool.close()
    assert report["clean"] and helper.exit == 0 and helper.process is None
    if closes:
        with pytest.raises(ValueError):
            process.is_alive()  # closed
    else:
        assert not process.is_alive()  # ended, and only let go


def test_a_worker_another_thread_waited_for_has_ended_though_its_handle_says_it_runs(monkeypatch):
    """A thread that starts a process waits for every child that has ended, so it can hold a
    worker's exit status before it records it. Here another thread is kept at that point."""
    if not hasattr(os, "killpg"):
        pytest.skip("no process groups here")
    process = multiprocessing.get_context("spawn").Process(target=cases.steering)
    other = threading.Thread(target=process.join)
    waited, record, convert = threading.Event(), threading.Event(), os.waitstatus_to_exitcode

    def held(status):
        if threading.current_thread() is other:
            waited.set()
            record.wait(WAIT)
        return convert(status)

    monkeypatch.setattr(os, "waitstatus_to_exitcode", held)
    process.start()
    other.start()
    try:
        assert waited.wait(WAIT)
        # The worker is gone, its handle cannot tell, and a wait on the handle gives nothing.
        assert process.is_alive() and budget_module.ended(process.pid)
        process.join(WAIT)
        assert process.is_alive()
        # Closing the library signals no process and reports no worker that did not end.
        workers = [process]
        assert driver._Library(None, None, workers).left() is None and workers == []
    finally:
        record.set()
        other.join(WAIT)
    assert not process.is_alive() and process.exitcode == 0


def test_a_worker_that_leads_no_reported_group_runs_nothing_of_its_library(monkeypatch):
    led, reported, ran = [], [], []
    monkeypatch.setattr(driver, "_UNLED", None)
    monkeypatch.setattr(os, "setpgid", lambda pid, group: led.append((pid, group)), raising=False)
    # In this process, as a test's pool of threads runs it, no group is asked for.
    driver._start_worker(None, ran.append, ("first",), reported.append)
    assert (led, reported, ran, driver._UNLED) == ([], [], ["first"], None)
    # In a worker process it leads a group and reports it before anything else.
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    driver._start_worker(None, ran.append, ("second",), reported.append)
    assert (led, reported, ran) == ([(0, 0)], [os.getpid()], ["first", "second"])
    driver._start_worker(None, ran.append, ("third",))  # not a library pool's, so no group either
    assert len(led) == 1 and ran == ["first", "second", "third"] and driver._UNLED is None

    def refuse(pid, group):
        raise PermissionError("not allowed")

    # It does not fail as it starts. It takes its call first, and fails there.
    for setpgid, report, why in (
        (refuse, reported.append, "PermissionError: not allowed"),
        (lambda pid, group: None, driver._unreported, "OSError: no file to report"),
    ):
        monkeypatch.setattr(os, "setpgid", setpgid)
        driver._start_worker(None, ran.append, ("started",), report)
        with pytest.raises(RuntimeError, match="leads no process group: " + why):
            driver._worker("an arch", "a type", "NN", "nowhere", [], {})
    assert reported == [os.getpid()] and ran[3:] == ["started", "started"]
    driver._start_worker(None)  # the next worker of this process starts clean
    assert driver._UNLED is None


@pytest.mark.parametrize("how", ["no file", "first worker"])
def test_a_real_worker_that_cannot_report_its_group_fails_its_library_and_no_other(tmp_path, how):
    if not hasattr(os, "killpg"):
        pytest.skip("no process groups here")
    out, results = tmp_path / "job", tmp_path / "results.json"
    out.mkdir()
    # In a process of its own, ended here if it does not end, because a worker that died
    # before it read its call could leave the pool waiting on it for ever.
    scenario = multiprocessing.get_context("spawn").Process(
        target=cases.unreported, args=(str(out), str(results), how)
    )
    scenario.start()
    scenario.join(2 * WAIT)
    ended = not scenario.is_alive()
    if not ended:
        scenario.kill()
        scenario.join()
    assert ended and scenario.exitcode == 0
    found = json.loads(results.read_text())
    # A worker read its call, large as it is, and failed there, with an error of the
    # library and not a broken pool; the slots are free.
    real, kind, text = found["a"]
    assert real is True and kind == "RuntimeError"
    assert found["quarantined"] == 0 and found["free"] == 2
    if how == "no file":
        # With nowhere to report a group, no library runs anything, and the one submitted once
        # the first had failed, on the one slot the pool may hold, fails as the first did.
        assert "leads no process group: OSError: no file to report" in text
        assert found["b"] == found["a"] and found["written"] == []
    else:  # only the first worker's report fails, and the library beside it is built
        assert "leads no process group: OSError: no space left" in text
        assert found["b"] == "built"
        assert "b" in found["written"] and "a" not in found["written"]


def test_a_cancelled_build_leaves_its_pool_though_its_queue_waits_for_quarantined_slots(
    tmp_path, monkeypatch, machine
):
    if not hasattr(os, "killpg"):
        pytest.skip("no process groups here")
    monkeypatch.setattr(driver, "GROUP_WAIT_S", 0.2)
    monkeypatch.setattr(budget_module, "QUARANTINE_POLL_S", 0.05)
    harness.install(monkeypatch, ("a",))
    monkeypatch.setattr(driver, "_worker", cases.dies_once)
    monkeypatch.setenv(cases.STUB, json.dumps({"dies": str(tmp_path)}))
    (tmp_path / "tools").mkdir()
    shared, cancel = budget_module.Budget(1), threading.Event()
    real, made, seen = driver.library_pool, [], []

    @contextlib.contextmanager
    def kept(*arguments):  # the build's pool, with the futures it hands out
        with real(*arguments) as submit:

            def spy(*call):
                made.append(submit(*call))
                made[-1].add_done_callback(
                    lambda done: seen.append((done.cancelled(), threading.current_thread()))
                )
                return made[-1]

            spy.lend, spy.stopped = submit.lend, submit.stopped
            yield spy

    def progress(message):
        if message.startswith("[1/"):  # the dead library's outcome; the others wait for its slot
            cancel.set()

    monkeypatch.setattr(driver, "library_pool", kept)
    try:
        with pytest.raises(Cancelled):
            driver.build_all(
                harness.ARCH,
                tmp_path / "job",
                helpers=0,
                budget=shared,
                cancelled=cancel.is_set,
                progress=progress,
                attestation=lambda: GUARDED,
            )
        # The build is over while the tool of its dead worker runs on, on the one slot.
        (tool,) = [int(pid) for pid in os.listdir(tmp_path / "tools")]
        assert not gone([tool]) and shared.quarantined == 1
        # The three libraries that waited for that slot never started. The build cancelled
        # them as it left its pool, on its own thread. Nothing of theirs ran on the thread
        # that watches the cancellation, which only sets the event.
        assert [future.cancelled() for future in made].count(True) == 3 and len(made) == 4
        here = threading.current_thread()
        assert [thread for cancelled, thread in seen if cancelled] == [here, here, here]
        until(lambda: len(seen) == 4)  # and the dead library's own, on its own thread
        assert all(thread.name != "kintsugi-cancel" for _, thread in seen)
        assert not list((tmp_path / "job").glob("a/record_*.json"))
    finally:
        (tmp_path / "end").touch()
    until(lambda: shared.quarantined == 0)  # the tool has ended, so the slot is back
    with shared.slots() as free:
        assert free == 1


def test_the_builds_loop_is_told_of_a_finished_call_before_the_calls_callbacks_have_run(machine):
    calls, shared, shown = Calls(), budget_module.Budget(2), threading.Event()
    waited, given = [], []

    def stopped():  # the loop asks before it waits, and this ends the calls
        calls.release("a", "b")
        return False

    with ThreadPoolExecutor(2) as threads, shared.gate(threads) as pool:
        futures = [pool.submit(calls.run, name) for name in "ab"]
        calls.wait_started(2)
        for future in futures:  # added first, so each waits for what only the loop's user does
            future.add_done_callback(lambda _done: waited.append(shown.wait(WAIT)))
        for future in driver._completed(futures, stopped):
            given.append(future.result())
            shown.set()  # as the build's line about a library
    until(lambda: len(waited) == 2)
    # Both calls were given though a callback of each was still waiting for the first.
    assert sorted(given) == ["a", "b"] and waited == [True, True]


def test_the_builds_loop_gives_a_library_its_caller_cancelled_while_it_waited(tmp_path, machine):
    shared, looks = budget_module.Budget(1), []

    def stopped():  # the pool is not stopped, so the loop has to give the library by itself
        looks.append(1)
        return len(looks) > 20

    with shared.slots():  # the one slot, which the library waits for
        with driver.library_pool(shared) as submit:
            library = submit(ARCH, "a", "NN", tmp_path, (), {})
            assert library.cancel()  # done, though whoever waits for it is not told yet
            assert list(driver._completed([library], stopped)) == [library]
            assert len(looks) < 4
    with shared.slots() as free:
        assert free == 1


class Untrue(OSError):
    """An error whose truth value cannot be asked."""

    def __bool__(self):
        raise RuntimeError("no truth value")


@dataclasses.dataclass(frozen=True)
class Frozen(Exception):
    """An error that takes no attribute."""

    reason: str = "its own"


@pytest.mark.parametrize("refused", ["truth", "context"])
def test_a_call_is_settled_and_published_whatever_its_errors_refuse(machine, caplog, refused):
    calls, shared, found = Calls(), budget_module.Budget(1), []

    class Stuck(ThreadPoolExecutor):
        """An executor that does not close, so nothing confirms that its worker ended."""

        failure = Untrue if refused == "truth" else OSError

        def __init__(self):
            super().__init__(1)

        def __exit__(self, *details):
            super().__exit__(*details)
            raise self.failure("the worker did not end")

    def scenario():
        with shared.gate(Stuck) as pool:
            if refused == "truth":  # the close fails with an error that has no truth value
                found.append(type(pool.submit(int, 7).exception(WAIT)))
            else:  # the call's own error takes no context, so the close failure is logged
                own = pool.submit(calls.run, "frozen", Frozen())
                calls.release("frozen")
                found.append(type(own.exception(WAIT)))

    thread = threading.Thread(target=scenario, daemon=True)
    thread.start()
    thread.join(2 * WAIT)
    # The outcome is there all the same and the gate's block is left, so the slot was settled.
    assert not thread.is_alive() and found == [Untrue if refused == "truth" else Frozen]
    assert ("did not close" in caplog.text) is (refused == "context")
    until(lambda: shared._lost == 1)  # nothing confirmed it free, so it is lost
    assert shared.quarantined == 1


@pytest.mark.parametrize("raised", [SystemExit, asyncio.CancelledError])
def test_a_probe_that_raises_anything_loses_its_slots_once(machine, monkeypatch, raised):
    monkeypatch.setattr(budget_module, "QUARANTINE_POLL_S", 0.01)
    shared, asked = budget_module.Budget(1), []

    class Leaves(ThreadPoolExecutor):
        """An executor whose call leaves something behind that cannot be asked about."""

        def __init__(self):
            super().__init__(1)

        def left(self):
            def nothing_left():
                asked.append(1)
                raise raised("the probe was ended")

            return nothing_left

    with shared.gate(Leaves) as pool:
        assert pool.submit(int, 7).result(WAIT) == 7  # published, and its block ends
    # Nothing confirmed the slot free and nothing will, so it is lost at once, and once.
    until(lambda: shared._lost == 1)
    assert asked == [1] and shared.quarantined == 1
    with pytest.raises(RuntimeError, match="could not be confirmed"), shared.slots():
        pass
    assert asked == [1] and shared._lost == 1


class Held:
    """In place of a budget's lock, one that knows the thread that holds it."""

    def __init__(self):
        self._lock, self.holder = threading.Lock(), None

    def acquire(self, blocking=True, timeout=-1):
        taken = self._lock.acquire(blocking, timeout)
        if taken:
            self.holder = threading.get_ident()
        return taken

    def release(self):
        self.holder = None
        self._lock.release()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *_):
        self.release()


def owned_by_a_caller(shared, lock):
    """``(Own, ran, made)``. ``Own`` is a class of objects of a caller's, which it submits or
    sets. Whatever is done to one, its finalizer included, notes in ``ran`` whether its
    thread holds ``lock``, the budget's, and asks the budget, which takes that lock, when
    it does not. ``made`` lists the names of the objects made."""
    ran, made = [], []

    def hook(name, then=None):
        under = lock.holder == threading.get_ident()
        ran.append((name, under or shared.cpus + shared.quarantined < 0))
        if then is not None:
            then()

    class Own:
        def __init__(self, name, truth=True, then=None, wait=None):
            self.name, self.truth, self.wait = name, truth, wait
            made.append(name)
            weakref.finalize(self, hook, f"{name}: let go", then)

        def __call__(self, *arguments):
            hook(f"{self.name}: called")
            if self.wait is not None:
                assert self.wait.wait(WAIT)
            return len(arguments)

        def __bool__(self):
            hook(f"{self.name}: truth")
            return self.truth

        def __index__(self):
            hook(f"{self.name}: index")
            return 1

        def __eq__(self, other):
            hook(f"{self.name}: compared")
            return self is other

        __lt__ = __gt__ = __le__ = __ge__ = __eq__

        def __hash__(self):
            hook(f"{self.name}: hashed")
            return id(self)

    return Own, ran, made


def test_nothing_of_a_callers_runs_or_is_let_go_of_under_the_budgets_lock(
    tmp_path, monkeypatch, machine
):
    monkeypatch.setattr(budget_module, "QUARANTINE_POLL_S", 0.01)
    monkeypatch.setattr(budget_module, "QUARANTINE_S", 2.0)
    shared, lock, done = budget_module.Budget(2), Held(), []
    shared._lock, shared._changed = lock, threading.Condition(lock)
    Own, ran, made = owned_by_a_caller(shared, lock)

    class Leaves(ThreadPoolExecutor):
        """An executor whose call leaves something running that never ends."""

        def __init__(self):
            super().__init__(1)

        def left(self):
            return lambda: False

    def scenario():
        calls, cancel, freed, go, lent = Calls(), *(threading.Event() for _ in "123"), []
        # What is not a number is refused where the call enters.
        for bad in ("limit", "wanted", "slots", "most"):
            with pytest.raises(ValueError), shared.gate(owned([])) as pool:
                if bad == "limit":
                    shared.gate(owned([]), Own("a limit"))
                elif bad == "wanted":
                    with shared.slots(Own("a count of slots")):
                        pass
                else:
                    pool.submit(int, 1, **{bad: Own(f"a call's {bad}")})
        # A call that runs and ends; lending is switched on and off while it runs, and it
        # is lent the free slot.
        with shared.gate(owned(lent)) as pool:
            ended = pool.submit(Own("a function", wait=go), Own("an argument"), most=1)
            until(lambda: ("a function: called", False) in ran)
            pool.lend(Own("lending on"))
            if lent[0] is not None:  # where a cell can be made, the free slot is lent to it
                until(lambda: lent[0]() == 1)
            pool.lend(Own("lending off", truth=False))
            go.set()
            assert ended.result(WAIT) == 1
        # A wide request waits behind a call that waits for the argument of one that ended.
        with ThreadPoolExecutor(2) as threads, shared.gate(threads) as pool:
            with shared.slots():  # both slots are held here, so the three calls line up
                first = pool.submit(freed.wait, WAIT)
                second = pool.submit(Own("a function that ended"), Own("its", then=freed.set))
                wide = pool.submit(int, 7, slots=2)
            assert (second.result(WAIT), first.result(WAIT), wide.result(WAIT)) == (1, True, 7)
        # A queued call is withdrawn as its caller leaves the block.
        with ThreadPoolExecutor(1) as threads:
            with pytest.raises(RuntimeError, match="stop"), shared.gate(threads, 1) as pool:
                running = pool.submit(calls.run, "running")
                calls.wait_started(1)
                queued = pool.submit(Own("a queued function"), Own("a queued argument"))
                raise RuntimeError("stop")
            assert queued.cancelled()
            calls.release("running")
            assert running.result(WAIT) == "running"
        # A cancelled pool, left as a build leaves it, with a library still queued.
        with shared.slots():
            pool = driver.library_pool(shared, cancelled=cancel.is_set)
            with pytest.raises(Cancelled), pool as submit:
                options = {"taken_uids": Own("a queued library's option")}
                library = submit(ARCH, "a", "NN", tmp_path, (), options)
                del options
                cancel.set()
                assert list(driver._completed([library], submit.stopped)) == []
            assert library.cancelled()
        # A call leaves something running for good. Its slot is quarantined, then lost, and
        # the request that cannot fit without it is failed.
        with shared.gate(Leaves) as pool:
            assert pool.submit(Own("a function that leaves"), Own("what it was given")).result(WAIT)
        with shared.gate(owned([])) as pool:
            stranded = pool.submit(Own("a stranded function"), Own("its argument"), slots=2)
            assert "could not be confirmed" in str(stranded.exception(WAIT))
        done.append(True)

    thread = threading.Thread(target=scenario, daemon=True)
    thread.start()
    thread.join(2 * WAIT)
    assert not thread.is_alive() and done == [True]  # nothing waited for the lock for ever
    # Everything the caller handed over was let go of, and none of its code, a finalizer
    # included, ran on a thread that held the budget's lock.
    until(lambda: {f"{name}: let go" for name in made} <= {name for name, _ in ran})
    assert [name for name, under in ran if under] == []
    assert len(made) == 17
    assert {name.split(": ")[1] for name, _ in ran} >= {"let go", "called", "truth"}


def test_a_dead_workers_quarantine_and_its_end_keep_the_rule_of_the_lock(
    tmp_path, monkeypatch, machine
):
    if not hasattr(os, "killpg"):
        pytest.skip("no process groups here")
    monkeypatch.setattr(driver, "GROUP_WAIT_S", 0.2)
    monkeypatch.setattr(budget_module, "QUARANTINE_POLL_S", 0.01)
    monkeypatch.setattr(driver, "_worker", cases.leave_a_tool)
    (tmp_path / "tools").mkdir()
    shared, lock, done = budget_module.Budget(2), Held(), []
    shared._lock, shared._changed = lock, threading.Condition(lock)
    Own, ran, made = owned_by_a_caller(shared, lock)

    def scenario():
        # A real worker dies with a tool of its own running, so its slot is quarantined.
        with driver.library_pool(shared) as submit:
            dead = submit(ARCH, "dies", "NN", tmp_path, (), {})
            assert isinstance(dead.exception(WAIT), BrokenProcessPool)
        (tool,) = [int(pid) for pid in os.listdir(tmp_path / "tools")]
        assert not gone([tool]) and shared.quarantined == 1
        # A call that needs both slots waits for that one, and runs once the tool has ended
        # and the slot is free again.
        with shared.gate(owned([])) as pool:
            wide = pool.submit(Own("a function that waited"), Own("its argument"), slots=2)
            assert not wait_for([wide], 0.3).done and shared.quarantined == 1
            (tmp_path / "end").touch()
            assert wide.result(WAIT) == 1
        assert shared.quarantined == 0 and gone([tool])
        done.append(True)

    thread = threading.Thread(target=scenario, daemon=True)
    thread.start()
    try:
        thread.join(2 * WAIT)
    finally:
        (tmp_path / "end").touch()  # whatever happened, the tool ends
    assert not thread.is_alive() and done == [True]
    until(lambda: {f"{name}: let go" for name in made} <= {name for name, _ in ran})
    assert [name for name, under in ran if under] == [] and len(made) == 2
    with shared.slots() as free:
        assert free == 2


@pytest.mark.parametrize("where", ["telling", "queued", "taken"])
def test_an_interrupted_submission_is_made_or_not_and_never_both(machine, monkeypatch, where):
    calls, shared, armed, done, closed, left = Calls(), budget_module.Budget(2), [], [], [], []
    tell, request = shared._changed.notify_all, shared._request

    class Counted(ThreadPoolExecutor):
        """A call's executor, which notes that the call's own thread closed it."""

        def __init__(self):
            super().__init__(1)

        def __exit__(self, *details):
            closed.append(1)
            return super().__exit__(*details)

    def interrupt():
        """Whether the submitting thread is interrupted here, which happens once."""
        mine = bool(armed) and armed[0] is threading.current_thread()
        if mine:
            armed.clear()
        return mine

    def notify_all():  # as the request tells of itself, queued and under the lock
        if where == "telling" and interrupt():
            raise KeyboardInterrupt
        return tell()

    def queue(*arguments, **options):  # once the request is in the line for good
        try:
            queued = request(*arguments, **options)
        except KeyboardInterrupt:  # before anything recovers, the line as the admission left it
            left.append(len(arguments[0].waiting))
            raise
        if where != "telling" and interrupt():
            if where == "taken":
                calls.wait_started(2)  # the starter has taken it, and it runs
            raise KeyboardInterrupt
        return queued

    monkeypatch.setattr(shared._changed, "notify_all", notify_all)
    monkeypatch.setattr(shared, "_request", queue)

    def scenario():
        # One slot for the gate unless the request is to be started, so it waits in the line.
        with shared.gate(Counted, 2 if where == "taken" else 1) as pool:
            running = pool.submit(calls.run, "a")
            calls.wait_started(1)
            armed.append(threading.current_thread())
            with pytest.raises(KeyboardInterrupt):
                pool.submit(calls.run, "b")
            # Decided once. Either it is made and holds its slot, or it is not made and
            # nothing of it is in the line or charged.
            done.append((shared._used, len(pool._claim.waiting)))
            calls.release("a", "b")
            assert running.result(WAIT) == "a"
        done.append((sorted(calls.started), len(closed)))

    thread = threading.Thread(target=scenario, daemon=True)
    thread.start()
    thread.join(2 * WAIT)
    # The gate's block was left, so every slot that was charged came back. A call that was
    # made ran, and its own thread ended it; one that was not made never ran.
    assert not thread.is_alive()
    assert done == ([(2, 0), (["a", "b"], 2)] if where == "taken" else [(1, 0), (["a"], 1)])
    assert left == ([0] if where == "telling" else [])  # the admission itself took it back
    with shared.slots() as free:
        assert free == 2


def test_a_withdrawal_lets_what_waited_behind_start_before_it_lets_go_of_its_requests(
    machine, monkeypatch
):
    calls, shared, started, seen = Calls(), budget_module.Budget(3), threading.Event(), []
    look, order = shared._look, []

    class Token:
        """An argument of the withdrawn request, with a finalizer."""

    def woken():  # the thread that starts requests is told to look again
        order.append("woken")
        return look()

    def let_go():
        order.append("let go")
        seen.append(started.wait(5))

    with ThreadPoolExecutor(3) as threads, shared.gate(threads) as other:
        first = other.submit(calls.run, "a")
        calls.wait_started(1)
        with shared.gate(threads) as pool:
            token = Token()
            weakref.finalize(token, let_go)
            wide = pool.submit(len, [token], slots=3)  # waits for every slot
            del token
            behind = other.submit(started.set)  # would fit, but the wide one is first in line
            assert not started.wait(0.3)
            monkeypatch.setattr(shared, "_look", woken)
        # Leaving the block withdrew the wide request. The one behind it was let start
        # before the request, and with it its argument, was let go of.
        assert order.index("woken") < order.index("let go") and order.count("let go") == 1
        assert wide.cancelled() and seen == [True]
        assert behind.result(WAIT) is None
        calls.release("a")
        assert first.result(WAIT) == "a"
    with shared.slots() as free:
        assert free == 3


def test_a_withdrawal_that_is_interrupted_still_ends_every_call_it_took_out_of_the_line(
    machine, monkeypatch
):
    calls, shared, armed, seen = Calls(), budget_module.Budget(1), [], []
    look = shared._look

    def interrupted():  # as the withdrawing thread wakes the starter, with the line detached
        if armed and armed[0] is threading.current_thread():
            armed.clear()
            raise KeyboardInterrupt
        return look()

    def parked():
        return sum(thread.name == "kintsugi-budget-call" for thread in threading.enumerate())

    monkeypatch.setattr(shared, "_look", interrupted)
    with ThreadPoolExecutor(1) as threads:
        pool = shared.gate(threads)
        running = pool.submit(calls.run, "running")
        calls.wait_started(1)
        before = parked()
        queued = [pool.submit(calls.run, name) for name in "xy"]
        for future in queued:
            future.add_done_callback(lambda done: seen.append(done.cancelled()))
        armed.append(threading.current_thread())
        with pytest.raises(KeyboardInterrupt):
            pool.withdraw()
        # Both had left the line. Both are cancelled, here and in their order, whoever
        # waits for them is told, and their own threads have ended.
        assert seen == [True, True] and not pool._claim.waiting
        assert wait_for(queued, timeout=WAIT).not_done == set()
        until(lambda: parked() <= before)
        calls.release("running")
        assert running.result(WAIT) == "running"
    assert calls.started == ["running"]
    with shared.slots() as free:
        assert free == 1


def test_the_builds_loop_does_not_enter_the_workers_event(tmp_path, monkeypatch, machine):
    shared, cancel, looping, found = budget_module.Budget(1), threading.Event(), [], []
    event = type(multiprocessing.get_context("spawn").Event())
    is_set = event.is_set

    def entered(self):
        """The event's entry, interrupted once its lock is taken, so nothing gives it back."""
        if looping and threading.current_thread() is looping[0]:
            self._cond.acquire()
            raise KeyboardInterrupt
        return is_set(self)

    monkeypatch.setattr(event, "is_set", entered)

    def scenario():
        with shared.slots():  # the one slot, so the library waits
            pool = driver.library_pool(shared, cancelled=cancel.is_set)
            with pytest.raises(Cancelled), pool as submit:
                library = submit(ARCH, "a", "NN", tmp_path, (), {})
                cancel.set()
                looping.append(threading.current_thread())
                found.append(list(driver._completed([library], submit.stopped)))
                looping.clear()
            found.append(library.cancelled())

    thread = threading.Thread(target=scenario, daemon=True)
    thread.start()
    thread.join(2 * WAIT)
    # The loop saw the cancellation without the event, and the block was left. The thread
    # that leaves it sets that event, and would wait for its lock for ever.
    assert not thread.is_alive() and found == [[], True]
    with shared.slots() as free:
        assert free == 1


def test_an_interrupt_of_the_command_cancels_its_build_and_is_raised_when_it_has_ended(
    tmp_path, monkeypatch, machine
):
    fakes.install(monkeypatch)
    monkeypatch.setattr(
        provenance, "base", lambda **_: {"server": provenance.server_mode(True, [])}
    )
    made, ran, during, usual = [], [], [], signal.getsignal(signal.SIGINT)
    plain = fakes.Pool.worker

    class Kept(budget_module.Budget):
        def __init__(self, *arguments):
            super().__init__(*arguments)
            made.append(self)

    def interrupts(arch, label, layout, out_dir, *rest):
        ran.append(layout)
        if len(ran) == 1:
            line = made[0]._claims
            # The other three are in the line, behind this library's slot, and the command waits.
            until(lambda: sum(len(claim.waiting) for claim in line) == 3)
            os.kill(os.getpid(), signal.SIGINT)  # Ctrl-C
            during.append(signal.getsignal(signal.SIGINT))
            # The build sees its flag and leaves its pool, so they leave the line.
            until(lambda: not line)
        return plain(arch, label, layout, out_dir, *rest)

    monkeypatch.setattr(budget_module, "raise_file_limit", lambda: None)
    monkeypatch.setattr(budget_module, "Budget", Kept)
    monkeypatch.setattr(fakes.Pool, "worker", interrupts)
    arguments = ["--arch", harness.ARCH, "--out", str(tmp_path / "job"), "--workers", "1"]
    with pytest.raises(KeyboardInterrupt) as raised:
        driver.main([*arguments, "--helpers", "0"])
    # The interrupt did not raise where it arrived. The command had its own handler in, the
    # build ended as a cancelled one does, with its other libraries never started, and the
    # interrupt was raised after that, with the usual handler back.
    assert during[0] is not usual and signal.getsignal(signal.SIGINT) is usual
    assert isinstance(raised.value.__cause__, Cancelled) and len(ran) == 1
    assert guard.active() is None
    with made[0].slots() as free:
        assert free == 1


def test_slots_nothing_confirms_free_are_lost_after_a_bound(machine, monkeypatch):
    monkeypatch.setattr(budget_module, "QUARANTINE_POLL_S", 0.01)
    monkeypatch.setattr(budget_module, "QUARANTINE_S", 2.0)
    calls, shared, asked = Calls(), budget_module.Budget(1), []

    class Leaves(ThreadPoolExecutor):
        """An executor whose call leaves something running that never ends."""

        def __init__(self):
            super().__init__(1)

        def left(self):
            def nothing_left():
                asked.append(1)
                return False

            return nothing_left

    with shared.gate(Leaves) as pool:
        assert pool.submit(int, 7).result(WAIT) == 7  # published, and its block ends
    assert shared.quarantined == 1
    with shared.gate(lambda: ThreadPoolExecutor(1)) as pool:
        waiting = pool.submit(calls.run, "next")
        # The slot is asked about and not given out. After the bound it is lost, and the
        # request that can then never start fails instead of waiting for ever.
        assert "could not be confirmed" in str(waiting.exception(WAIT))
    assert asked and calls.started == [] and shared.quarantined == 1


def test_a_call_whose_executor_does_not_close_fails_and_keeps_its_slots(machine):
    calls, shared = Calls(), budget_module.Budget(3)

    class Stuck(ThreadPoolExecutor):
        def __init__(self):
            super().__init__(1)

        def __exit__(self, *details):
            super().__exit__(*details)
            raise OSError("the worker did not end")

    class Unstarted(Stuck):
        """An executor that has a worker but no thread to manage it, so nothing closes it."""

        def submit(self, function, *arguments):
            raise RuntimeError("can't start new thread")

    with shared.gate(Stuck) as pool:
        future = pool.submit(calls.run, "a")
        calls.wait_started(1)
        wide = pool.submit(int, 1, slots=3)  # waits for every slot
        calls.release("a")
        # It gets no result, since nothing confirms that what it ran has ended.
        assert isinstance(future.exception(WAIT), OSError)
        # The request that can never start fails instead of waiting for ever.
        assert "could not be confirmed" in str(wide.exception(WAIT))
        # A call that failed by itself fails with its own error; the close comes second.
        own = pool.submit(calls.run, "b", ValueError("its own"))
        calls.release("b")
        error = own.exception(WAIT)
        assert isinstance(error, ValueError) and isinstance(error.__context__, OSError)
    with shared.gate(Unstarted) as pool:  # the first error is the one read here too
        assert "can't start new thread" in str(pool.submit(int, 7).exception(WAIT))
    # None of the three slots is given out again, and a request that cannot fit is refused.
    until(lambda: shared._lost == 3)
    assert shared.quarantined == 3
    with pytest.raises(RuntimeError, match="could not be confirmed"), shared.slots():
        pass
    with shared.gate(lambda: ThreadPoolExecutor(1)) as pool:
        with pytest.raises(RuntimeError, match="could not be confirmed"):
            pool.submit(int, 1)


def test_a_call_nothing_watches_holds_its_slot_until_it_has_ended(machine):
    calls, shared = Calls(), budget_module.Budget(1)

    def refuse(_callback):
        raise RuntimeError("no callbacks here")

    class Unwatched(ThreadPoolExecutor):
        def submit(self, function, *arguments):
            inner = super().submit(function, *arguments)
            calls.wait_started(1)  # it runs by this point, so it cannot be cancelled instead
            inner.add_done_callback = refuse
            return inner

    with Unwatched(1) as executor, shared.gate(executor) as pool:
        future = pool.submit(calls.run, "a")
        calls.wait_started(1)
        # It was submitted all the same. While it runs its slot is held and it has no outcome.
        assert not wait_for([future], 0.3).done and shared._used == 1
        calls.release("a")
        assert isinstance(future.exception(WAIT), RuntimeError)
    with shared.slots() as free:
        assert free == 1


@pytest.mark.parametrize("thread", ["kintsugi-budget", "kintsugi-budget-call"])
def test_a_request_whose_threads_cannot_start_is_not_made(machine, monkeypatch, thread):
    calls, shared, real, failing = Calls(), budget_module.Budget(1), threading.Thread.start, [1]

    def start(self):
        if failing and self.name == thread:
            failing.clear()
            raise RuntimeError("can't start new thread")
        real(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    with shared.gate(lambda: ThreadPoolExecutor(1)) as pool:
        with pytest.raises(RuntimeError, match="can't start new thread"):
            pool.submit(calls.run, "refused")  # its own thread, or the starter's
        made = pool.submit(calls.run, "made")  # the refused one is gone, so one call starts
        calls.wait_started(1)
        calls.release("made", "refused")
        assert made.result(WAIT) == "made"
    assert calls.started == ["made"]
    with shared.slots() as free:
        assert free == 1


def test_a_request_is_refused_in_one_step_while_another_arrives(machine, monkeypatch):
    calls, shared, real = Calls(), budget_module.Budget(1), threading.Thread.start
    failing, arrive, arrived, seen, made = [1], threading.Event(), threading.Event(), {}, []

    def start(self):
        if failing and self.name == "kintsugi-budget":
            failing.clear()
            # The request that is about to be refused is in the line. Another arrives at this
            # point. It is not made, and finds no line to start, before this one is out again.
            arrive.set()
            seen["line held"] = shared._lock.locked()
            seen["made meanwhile"] = arrived.wait(0.5)
            raise RuntimeError("can't start new thread")
        real(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    with shared.gate(lambda: ThreadPoolExecutor(1)) as pool:

        def another():
            assert arrive.wait(WAIT)
            made.append(pool.submit(calls.run, "made"))
            arrived.set()

        other = threading.Thread(target=another)
        other.start()
        with pytest.raises(RuntimeError, match="can't start new thread"):
            pool.submit(calls.run, "refused")
        other.join(WAIT)
        assert seen == {"line held": True, "made meanwhile": False} and len(made) == 1
        calls.wait_started(1)
        calls.release("made", "refused")
        assert made[0].result(WAIT) == "made"
    assert calls.started == ["made"]  # the refused request never ran
    with shared.slots() as free:
        assert free == 1


def test_a_line_that_cannot_be_read_fails_what_waits_and_the_next_request_starts(machine):
    calls, shared = Calls(), budget_module.Budget(1)
    real, failing = shared._next, []

    def flaky():
        if failing:
            raise failing.pop()
        return real()

    shared._next = flaky
    with shared.gate(lambda: ThreadPoolExecutor(1)) as pool:
        first = pool.submit(calls.run, "a")
        calls.wait_started(1)
        until(lambda: shared._starter is None)  # nothing waits, so the starter has ended
        failing.append(RuntimeError("the line cannot be read"))
        waiting = pool.submit(calls.run, "b")
        assert isinstance(waiting.exception(WAIT), RuntimeError)  # not left waiting
        assert shared._used == 1  # nothing was charged for it
        later = pool.submit(calls.run, "c")  # the next request gets a starter
        calls.release("a", "c")
        assert first.result(WAIT) == "a" and later.result(WAIT) == "c"
    assert calls.started == ["a", "c"]
    with shared.slots() as free:
        assert free == 1


def test_a_call_ends_on_its_own_thread_and_a_waiting_callback_holds_up_no_other(
    machine, monkeypatch
):
    calls, shared, seen, real = Calls(), budget_module.Budget(1), [], threading.Thread.start
    started = []

    def start(self):
        started.append(self.name)
        real(self)

    def then(_future):
        calls.wait_started(2)  # "b" then holds the one slot
        seen.append(threading.current_thread())
        with shared.slots() as free:  # waits for the slot "b" frees when it ends
            seen.append(free)

    monkeypatch.setattr(threading.Thread, "start", start)
    with ThreadPoolExecutor(2) as executor, shared.gate(executor) as pool:
        first = pool.submit(calls.run, "a")
        first.add_done_callback(then)
        second = pool.submit(calls.run, "b")
        second.add_done_callback(lambda _future: seen.append(threading.current_thread()))
        calls.wait_started(1)
        assert started.count("kintsugi-budget-call") == 2  # each call has its thread already
        del started[:]
        calls.release("a")
        assert first.result(WAIT) == "a" and calls.wait_started(2)[1] == "b"
        calls.release("b")
        # The end of "b" is not held up by the callback of "a", which waits for its slot.
        assert second.result(WAIT) == "b"
        until(lambda: len(seen) == 3)
    ended = [found for found in seen if isinstance(found, threading.Thread)]
    assert len(ended) == 2 and ended[0] is not ended[1] and 1 in seen
    assert {found.name for found in ended} == {"kintsugi-budget-call"}
    # No call needed a thread when it ended. At most a starter for the callback's request
    # and a thread of the executor's were started.
    assert "kintsugi-budget-call" not in started
    assert all(name.startswith(("kintsugi-budget", "ThreadPoolExecutor")) for name in started)
    with shared.slots() as free:
        assert free == 1


def test_a_wait_for_a_slot_can_be_cancelled(machine):
    shared, stop, outcome = budget_module.Budget(2), threading.Event(), []

    def probing():
        try:
            with shared.slots(cancelled=stop.is_set):
                outcome.append("held")
        except Cancelled:
            outcome.append("cancelled")

    with shared.slots() as held:
        assert held == 2
        thread = threading.Thread(target=probing)
        thread.start()
        until(lambda: len(shared._claims) == 1)  # it waits
        stop.set()
        thread.join(WAIT)
        assert outcome == ["cancelled"] and shared._claims == []
    # Cancelled already, so nothing is asked for, although every slot is free.
    with pytest.raises(Cancelled):
        with shared.slots(cancelled=stop.is_set):
            outcome.append("held")
    assert outcome == ["cancelled"] and shared._used == 0
    with shared.slots(cancelled=threading.Event().is_set) as free:
        assert free == 2


def test_the_entry_points_raise_the_descriptor_limit_to_what_the_cpus_need(monkeypatch):
    resource = pytest.importorskip("resource")
    limits, raised = {}, []
    monkeypatch.setattr(resource, "getrlimit", lambda _which: limits["now"])
    monkeypatch.setattr(resource, "setrlimit", lambda _which, value: raised.append(value))
    monkeypatch.setattr(budget_module, "_available", lambda: 512)
    needed = budget_module.RESERVED_FILES + 512 * budget_module.WORKER_FILES
    unlimited = resource.RLIM_INFINITY
    for now, expected in (
        ((1024, 1 << 20), [(needed, 1 << 20)]),  # what a worker on each of 512 CPUs holds open
        ((1024, 4096), [(4096, 4096)]),  # the hard limit at most
        ((1024, unlimited), [(needed, unlimited)]),
        ((needed, 1 << 20), []),  # enough already
        ((unlimited, unlimited), []),
    ):
        limits["now"] = now
        raised.clear()
        budget_module.raise_file_limit()
        assert raised == expected, now
    # The rule is the same. Under the raised limit the descriptors allow every CPU a worker.
    limits["now"] = (needed, 1 << 20)
    assert budget_module._files() == 512
    limits["now"] = (1024, 1 << 20)
    assert budget_module._files() == 112

    def refused(_which, _value):
        raise ValueError("not allowed")

    monkeypatch.setattr(resource, "setrlimit", refused)
    budget_module.raise_file_limit()  # a limit that cannot be raised stays as it is


# --- a helper pool that starts its helpers for work ------------------------------------------


def view(certificates):
    return [(c.legal, c.reasons, c.state, c.digest, c.genome) for c in certificates]


def brought_up(pool, count):
    """Have ``count`` helpers of ``pool`` run, and return their pids. Such a pool starts a
    helper for work and gives it calls once it is up, so this maps a function only helpers
    compute until that many have answered in one map."""
    pool.install("up", helper_cases.echo, 1)
    deadline, pids = time.monotonic() + WAIT, set()
    while len(pids) < count:
        pids = {pid for _, pid in pool.map("up", range(4 * count))}
        assert time.monotonic() < deadline, "timed out"
    return pids


def test_a_pool_that_grows_derives_what_a_library_without_helpers_derives():
    batches = [
        [{"x": x, "sleep": 0.01 if x < 6 else 0.0} for x in range(1, 25)],
        [{"x": x} for x in range(20, 45)] + [{"x": 4}, {"x": 9}],
        [{"x": x} for x in range(40, 70)] + [{"x": 11, "twin": True}],
    ]
    plain = helper_cases.stub_oracle()
    expected = [view(plain.derive_many(batch)) for batch in batches]
    lent = {"now": 0}
    pool = helpers.HelperPool(4, allowed=lambda: lent["now"])
    try:
        shared = helper_cases.stub_oracle()
        shared.use_helpers(pool)
        found = [view(shared.derive_many(batches[0]))]
        assert pool.report()["helpers"] == []  # lent nothing yet, so derived in this process
        lent["now"] = 2
        brought_up(pool, 2)
        found.append(view(shared.derive_many(batches[1])))
        assert len(pool.report()["helpers"]) == 2
        lent["now"] = 9  # more than the pool may ever run
        brought_up(pool, 4)
        found.append(view(shared.derive_many(batches[2])))
        assert len(pool.report()["helpers"]) == 4
        lent["now"] = 0
        assert pool.grow() == 4  # none stops before the pool closes
    finally:
        report = pool.close()
    assert found == expected
    assert (shared.derived, shared.codegens) == (plain.derived, plain.codegens)
    assert list(shared.cache) == list(plain.cache)
    # The late helpers were set up from the library's toolchain and ISA data (the stub
    # refuses to derive otherwise), and helpers derived. A certificate from a helper has no
    # Solution.
    assert any(c.legal and c.solution is None for c in shared.cache.values())
    assert report["clean"] and report["expected"] == 4 and report["failed"] is None
    assert [row["exit"] for row in report["helpers"]] == [0, 0, 0, 0]


def test_the_stub_harness_derives_the_same_record_on_a_pool_that_grows():
    batches = harness.stub_batches()
    expected = harness.derivation_record(harness.StubOracle("stub", {"x": 1}), batches)
    grows = iter([0, 1, 1, 3])
    pool = helpers.HelperPool(3, allowed=lambda: next(grows, 3))
    try:
        shared = cases.Oracle("stub", {"x": 1})
        shared.use_helpers(pool)
        derive = shared.derive_many

        def derive_many(batch):  # a helper starts for work, so bring up those that may run
            brought_up(pool, pool.grow())
            return derive(batch)

        shared.derive_many = derive_many
        assert harness.derivation_record(shared, batches) == expected
    finally:
        report = pool.close()
    assert report["clean"] and report["expected"] == len(report["helpers"]) == 3


def test_a_late_helper_is_given_the_latest_install_of_each_name():
    lent = {"now": 1}
    with helpers.HelperPool(3, allowed=lambda: lent["now"]) as pool:
        pool.install("echo", helper_cases.echo, 2)
        pool.install("other", helper_cases.echo, 10)
        # Such a pool starts none by itself, nor when it is asked how many may run.
        assert pool.grow() == 1 and pool.report()["helpers"] == []
        first = pool.map("echo", range(6))
        pool.install("echo", helper_cases.echo, 5)  # installed again, and only this one counts
        lent["now"] = 3
        assert pool.grow() == 3
        assert len(brought_up(pool, 3)) == 3  # the two more start for work
        echoed = pool.map("echo", range(30))
        other = pool.map("other", range(30))
        pids = {row["pid"] for row in pool.report()["helpers"]}
    assert [value for value, _ in first] == [2 * value for value in range(6)]
    assert [value for value, _ in echoed] == [5 * value for value in range(30)]
    assert [value for value, _ in other] == [10 * value for value in range(30)]
    # every helper took part, the two that started after the installs included
    assert len(pids) == 3 and {pid for _, pid in echoed} == {pid for _, pid in other} == pids


def test_helpers_outlive_the_thread_that_started_them():
    pool, started = helpers.HelperPool(2), []

    def start():
        pool.install("divide", cases.divide, 12)  # a pool of a fixed size starts its helpers
        started.append(len(pool.report()["helpers"]))

    thread = threading.Thread(target=start)
    thread.start()
    thread.join(WAIT)
    try:
        assert not thread.is_alive() and started == [2]
        # A helper watches its owner process, not the thread that started it. Both are
        # alive after that thread has ended, and compute.
        assert pool.map("divide", [1, 2, 3, 4, 6, 12]) == [12, 6, 4, 3, 2, 1]
    finally:
        report = pool.close()
    assert report["clean"] and [row["exit"] for row in report["helpers"]] == [0, 0]


def test_a_pool_without_a_helper_computes_in_its_owner_or_refuses():
    pool = helpers.HelperPool(2, allowed=lambda: 0)
    pool.install("echo", helper_cases.echo, 3)
    assert pool.grow() == 0
    assert pool.map("echo", range(5), local=lambda value: 3 * value) == [0, 3, 6, 9, 12]
    with pytest.raises(helpers.HelperError, match="no helper is running"):
        pool.map("echo", range(5))
    assert pool.map("echo", [7], local=lambda value: 3 * value) == [21]  # still usable
    assert pool.close() == {"expected": 0, "helpers": [], "failed": None, "clean": True}


def test_the_audit_of_a_pool_that_grew_lists_the_helpers_that_started(tmp_path):
    owner = guard.LibraryFree(allowed_roots=[tmp_path], log_path=tmp_path / "audit" / "a_NN.json")
    summary = {"file": str(owner.log_path), "violations": 0, "clean": True}
    note = tmp_path / "note.txt"
    note.write_text("abc")

    def size(path):
        return len(Path(path).read_bytes())

    lent = {"now": 0}
    pool = helpers.HelperPool(3, guard=owner, allowed=lambda: lent["now"])
    pool.install("size", helper_cases.reader)
    assert pool.map("size", [str(note)] * 3, local=size) == [3, 3, 3]
    assert not (tmp_path / "audit").exists()
    lent["now"] = 2
    assert pool.grow() == 2
    while len(pool.report()["helpers"]) < 2:  # a helper starts for work the others do not take
        assert pool.map("size", [str(note)] * 8) == [3] * 8
    assert pool.map("size", [str(note)] * 8, local=size) == [3] * 8
    report = pool.close()
    assert report["expected"] == 2 and report["clean"] and report["failed"] is None
    names = sorted(path.name for path in (tmp_path / "audit").iterdir())
    assert names == ["a_NN.helper-1.json", "a_NN.helper-2.json"]
    audit = helpers.fold(dict(summary), report)
    assert audit["helpers_expected"] == 2 and helpers.unaccounted(audit) is None


@pytest.mark.parametrize("what", ["process", "pipe"])
def test_a_helper_that_does_not_start_fails_the_pool_which_is_not_clean(monkeypatch, what):
    spawn, made = multiprocessing.get_context("spawn"), []

    class Context:
        @staticmethod
        def Pipe():
            if what == "pipe" and made:
                raise OSError("no more descriptors")
            return spawn.Pipe()

        @staticmethod
        def Process(**options):
            process = spawn.Process(**options)
            if what == "process" and made:  # the second helper

                def refuse():
                    raise OSError("no more processes")

                process.start = refuse
            made.append(process)
            return process

    monkeypatch.setattr(multiprocessing, "get_context", lambda _method: Context)
    lent = {"now": 1}
    pool = helpers.HelperPool(4, allowed=lambda: lent["now"])
    pool.install("echo", helper_cases.echo, 2)
    assert pool.grow() == 1
    # A helper starts for work, the first for this map and the second for the next one's.
    assert [value for value, _ in pool.map("echo", range(6))] == list(range(0, 12, 2))
    lent["now"] = 3
    with pytest.raises(helpers.HelperError, match="helper 2 did not start: no more "):
        pool.map("echo", range(8))
    with pytest.raises(helpers.HelperError, match="takes no more work"):
        pool.map("echo", [1, 2], local=lambda value: value)
    report = pool.close()
    # Two were tried, the third was not, the fourth was never allowed. The one that started
    # is audited, and the pool is not clean.
    assert report["expected"] == 2 and [row["exit"] for row in report["helpers"]] == [0]
    assert "helper 2 did not start" in report["failed"] and report["clean"] is False
    audit = helpers.fold({"violations": 0, "clean": True}, report)
    assert audit["clean"] is False and audit["helpers_expected"] == 2
    # The handle of a helper that was joined is let go, and closed from Python 3.12 on;
    # the helper keeps its pid, not the handle.
    if sys.version_info >= (3, 12):
        with pytest.raises(ValueError, match="closed"):
            made[0].is_alive()
    else:
        assert not made[0].is_alive()
    assert pool._helpers[0].process is None
    assert report["helpers"][0]["pid"] == pool._helpers[0].pid
    # A pool of a fixed size whose helpers cannot start, before anything is installed.
    fixed = helpers.HelperPool(2)
    with pytest.raises(helpers.HelperError, match="helper 1 did not start"):
        fixed.grow()
    assert fixed.close() == {
        "expected": 2,
        "helpers": [],
        "failed": fixed.report()["failed"],
        "clean": False,
    }


def test_a_call_that_fails_everywhere_fails_with_the_owners_own_error():
    with helpers.HelperPool(2) as pool:
        pool.install("divide", cases.divide, 12)
        # The first argument goes to a helper, where it raises; the owner then computes it
        # itself and fails as it does without helpers, so no helper is named in its error.
        with pytest.raises(ZeroDivisionError) as failure:
            pool.map("divide", [0, 1, 2, 3, 4, 6], local=lambda divisor: 12 // divisor)
        assert "helper" not in str(failure.value)
        with pytest.raises(helpers.HelperError, match="takes no more work"):
            pool.map("divide", [1, 2], local=lambda divisor: 12 // divisor)
    report = pool.report()
    # The helper that reported it is in the pool's report, and ended cleanly.
    assert "failed: ZeroDivisionError" in report["failed"] and report["clean"]
    assert report["failed"].startswith("helper ")
    # Two arguments fail, each in its own way. The error is the first one's, as when one
    # process computes them in order, although the owner starts with the last.
    with helpers.HelperPool(2) as pool:
        pool.install("divide", cases.divide, 12)
        with pytest.raises(ZeroDivisionError):
            pool.map("divide", [1, 0, 2, 3, 4, 6, "x"], local=lambda divisor: 12 // divisor)
    with helpers.HelperPool(1, allowed=lambda: 0) as pool:
        pool.install("divide", cases.divide, 12)
        with pytest.raises(ZeroDivisionError):
            pool.map("divide", [1, 0, 2, "x"], local=lambda divisor: 12 // divisor)
    # Without a function of its own the owner has only the helper's word.
    with helpers.HelperPool(1) as pool:
        pool.install("divide", cases.divide, 12)
        with pytest.raises(helpers.HelperError, match="helper 1 .* failed: ZeroDivisionError"):
            pool.map("divide", [0, 1])


def test_a_derivation_batch_that_fails_leaves_what_it_leaves_without_helpers():
    good = [{"a": 1, "b": b, "pad": 0} for b in range(1, 7)]
    poisons = ((harness.RAISE, RuntimeError), (cases.EXIT, SystemExit))
    # Two helpers, and a pool that may start two and has been lent none.
    for (poison, error), lent in ((p, n) for p in poisons for n in (None, 0)):
        bad = {"a": poison, "b": 1, "pad": 0}
        for batch in ([bad] + good, good + [bad], good[:3] + [bad] + good[3:]):
            alone = cases.Oracle(ARCH, {"label": "a", "layout": "NN"})
            with pytest.raises(error) as serial:
                alone.derive_many(batch)
            allowed = None if lent is None else (lambda: lent)
            with helpers.HelperPool(2, allowed=allowed) as pool:
                shared = cases.Oracle(ARCH, {"label": "a", "layout": "NN"})
                shared.use_helpers(pool)
                with pytest.raises(error) as failure:
                    shared.derive_many(batch)
            # The generator's own error, whoever was given the candidate, with the count of
            # the derivations up to it and the certificates before it, as in one process.
            assert type(failure.value) is type(serial.value) is error, (poison, batch)
            assert str(failure.value) == str(serial.value)
            assert (shared.derived, shared.codegens) == (alone.derived, alone.codegens)
            assert alone.derived == batch.index(bad) + 1 and list(shared.cache) == list(alone.cache)


# --- scoring on a pool that grows ------------------------------------------------------------

TILES = [1, 9, 2, 14, 3, 6, 20, 5, 11, 4, 8, 17, 0, 13, 7, 12, 10, 15, 16, 19, 18, 21, 22]


@pytest.fixture
def every_request(monkeypatch):
    """Split every request, in blocks of about forty pairs."""
    monkeypatch.setattr(score_helpers, "SPLIT_PAIRS", 0)
    monkeypatch.setattr(score_helpers, "SPLIT_SIZES", 0)
    monkeypatch.setattr(score_helpers, "MIN_BLOCK_PAIRS", 40)


def scored(synthesis, between=lambda: None):
    """What scoring four successive requests leaves behind. That is each one's arrays and
    launchable pairs, then the refusal counts in the order their reasons first appeared, the
    launch counts, the sizes seen in their order and the scorer's call count. ``between`` runs
    after each request."""
    kernels = score_cases.kernels(TILES)
    requests = [
        (kernels, score_cases.sizes(37)),
        (kernels[5:], score_cases.sizes(11, offset=4)),
        (kernels[::-1], score_cases.sizes(37)),
        (kernels[3:], score_cases.sizes(50, offset=2)),
    ]
    arrays = []
    for chosen, sizes in requests:
        found = synthesis._utility(chosen, sizes)
        arrays.append((*found, synthesis._launchable(found[1])))
        between()
    kept = (
        list(synthesis.refusals.items()),
        dict(synthesis.launch["kernel_sizes"]),
        list(synthesis.observed),
        synthesis.scorer.calls,
    )
    return arrays, kept


def same_arrays(left, right):
    return len(left) == len(right) and all(
        a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
        for a, b in zip(left, right)
    )


def test_scoring_is_the_same_on_a_pool_that_grows_between_requests(every_request):
    expected, kept = scored(score_cases.StubSynthesis())
    lent = {"now": 0}
    pool = helpers.HelperPool(4, allowed=lambda: lent["now"])
    started = []

    def lend_more():
        started.append(len(pool.report()["helpers"]))
        lent["now"] += 2
        brought_up(pool, min(4, lent["now"]))  # they start for work, here between requests

    try:
        found, found_kept = scored(score_cases.StubSynthesis(pool), lend_more)
    finally:
        report = pool.close()
    assert all(same_arrays(a, b) for a, b in zip(found, expected))
    assert found_kept == kept  # counts, and the order reasons and sizes first appeared in
    # In this process first, then on two helpers, then on four, so the blocks follow the pool.
    assert started == [0, 2, 4, 4]
    assert report["clean"] and report["expected"] == 4 and report["failed"] is None


def test_a_scoring_request_that_fails_fails_as_it_does_in_one_piece(every_request):
    kernels = score_cases.kernels(TILES[:9] + [cases.FAIL] + TILES[9:])
    sizes = score_cases.sizes(37)

    def failed(pool):
        synthesis = score_cases.StubSynthesis(pool, cases.FailingScorer)
        with pytest.raises(RuntimeError, match="the ranking failed") as failure:
            synthesis._utility(kernels, sizes)
        kept = dict(synthesis.refusals), dict(synthesis.launch["kernel_sizes"])
        return type(failure.value), str(failure.value), synthesis.scorer.calls, kept

    alone = failed(None)
    with helpers.HelperPool(2) as pool:
        # The scorer's own error and the calls of the kernels ranked before it, whichever
        # process was given the block. No helper is named, and no count of a block is kept.
        assert failed(pool) == alone
    assert alone[0] is RuntimeError and alone[2] == 9 * len(sizes)


def test_a_selection_step_that_fails_fails_as_its_trials_do_in_one_process(every_request):
    kernels = score_cases.kernels(TILES[:9] + [cases.FAIL] + TILES[9:])
    sizes = score_cases.sizes(40)
    rng = np.random.default_rng(3)
    admitted = rng.random((len(kernels), len(sizes))) < 0.5
    order = ([dict(kernel.state) for kernel in kernels], sizes, admitted)
    efficiency = rng.random(admitted.shape)
    candidates = list(range(1, len(kernels)))

    def failed(pool):
        scorer = cases.FailingScorer("stub", {"Type": "stub"})
        trials = score_helpers.Trials(pool, scorer, order, efficiency)
        with pytest.raises(RuntimeError, match="the ranking failed") as failure:
            list(trials.served([0], candidates))
        return type(failure.value), str(failure.value), scorer.calls

    alone = failed(None)
    with helpers.HelperPool(2) as pool:
        assert failed(pool) == alone
    assert alone[0] is RuntimeError and alone[2] == 9 * len(sizes)  # the ninth trial fails


def fallback(pool):
    """A fallback selection over kernels Origami rejects, which takes several greedy steps."""
    rng = np.random.default_rng(7)
    stub = score_cases.StubSynthesis(pool)
    stub.kernels = score_cases.kernels(TILES)
    stub.train = score_cases.sizes(60)
    shape = (len(stub.kernels), len(stub.train))
    stub.lat = np.full(shape, np.inf)
    stub.lat[:, :6] = rng.random((shape[0], 6))  # the sizes Origami does score
    stub.adm = rng.random(shape) < 0.4
    efficiency = np.where(stub.adm, rng.random(shape), 0.0)
    chosen, _, trace, served = stub.choose_fallback(list(range(shape[0])), efficiency)
    return chosen, trace, served


def test_the_fallback_selection_is_the_same_on_a_pool_that_grows_between_steps(every_request):
    chosen, trace, served = fallback(None)
    assert len(chosen) > 3
    # How many helpers may run is asked before a step is shared and as it is. The answer is
    # none at first, then one, then three. The trial function is installed once, at the first
    # step that may have a helper, and a helper is sent it with its first trial.
    grows = iter([0, 1])
    pool = helpers.HelperPool(3, allowed=lambda: next(grows, 3))
    grow = pool.grow

    def grown():  # a helper starts for work, so those a step may have are up before its trials
        count = grow()
        if count:
            most, pool.count = pool.count, count  # and no more than those, yet
            try:
                brought_up(pool, count)
            finally:
                pool.count = most
        return count

    pool.grow = grown
    try:
        found = fallback(pool)
        sent = [sorted(helper.given) for helper in pool._helpers]
    finally:
        report = pool.close()
    assert found[0] == chosen and found[1] == trace and np.array_equal(found[2], served)
    assert report["clean"] and report["expected"] == 3 and report["failed"] is None
    # The two that started after the trial function was installed were sent it, with trials.
    assert len(sent) == 3 and all("trial" in names for names in sent)


# --- a library's worker ----------------------------------------------------------------------


def stub_synthesis(monkeypatch, seen):
    """Replace ``synth.synthesize`` with one that derives a stub batch through its helpers."""
    from kintsugi.advisor.zeroshot import synth

    def synthesize(arch, label, layout, out_dir, *, progress, **options):
        seen.append(options)
        shared = helper_cases.stub_oracle()
        if "helpers" in options:
            shared.use_helpers(options["helpers"])
            # Every helper the library may run starts and computes, as in a long library.
            brought_up(options["helpers"], options["helpers"].grow())
        found = shared.derive_many([{"x": x} for x in range(1, 30)])
        progress("derived")
        return {"type": label, "layout": layout, "outcome": "built", "digests": view(found)}

    monkeypatch.setattr(synth, "synthesize", synthesize)


def test_a_spare_library_runs_the_helpers_it_is_lent_and_has_the_plain_audit_with_none(
    tmp_path, monkeypatch
):
    seen = []
    stub_synthesis(monkeypatch, seen)
    out = tmp_path / "job"
    plain = driver._worker("stub", "a->a/a", "NN", str(out), [], {})
    assert "helpers" not in seen[0]
    # Lent nothing, it has a pool without a helper and the record and audit of a library alone.
    monkeypatch.setitem(budget_module._WORKER, "lent", lambda: 0)
    alone = driver._worker("stub", "a->a/a", "NT", str(out), [], {"helpers": driver.SPARE})
    assert isinstance(seen[1]["helpers"], helpers.HelperPool)
    assert alone["outcome"] == "built" and alone["digests"] == plain["digests"]
    assert sorted(alone["file_read_audit"]) == sorted(plain["file_read_audit"])
    assert sorted(alone["written"]) == sorted(n.replace("NN", "NT") for n in plain["written"])
    names = sorted(path.name for path in (out / "audit").iterdir())
    assert names == ["a_a_a_NN.json", "a_a_a_NT.json"]
    # Lent two, which derive beside the worker and are in its audit.
    monkeypatch.setitem(budget_module._WORKER, "lent", lambda: 2)
    record = driver._worker("stub", "a->a/a", "TN", str(out), [], {"helpers": driver.SPARE})
    audit = record["file_read_audit"]
    assert record["outcome"] == "built" and record["digests"] == plain["digests"]
    assert audit["helpers_expected"] == 2 and audit["helpers_failed"] is None
    assert [row["exit"] for row in audit["helpers"]] == [0, 0] and audit["clean"] is True
    assert helpers.unaccounted(audit) is None
    assert sum(".helper-" in name for name in record["written"]) == 2
    # Lent more than a library can use, it runs the most a library is lent.
    monkeypatch.setitem(budget_module._WORKER, "lent", lambda: 99)
    record = driver._worker("stub", "a->a/a", "TT", str(out), [], {"helpers": driver.SPARE})
    assert record["file_read_audit"]["helpers_expected"] == driver.SPARE_MOST
    assert record["digests"] == plain["digests"]


# --- jobs on real library workers and helpers ------------------------------------------------

LABELS = ("a", "b")  # eight libraries


def job(tmp_path, monkeypatch, name, shared, mode=0, steering=None, labels=LABELS, **options):
    """A job of the stub libraries of ``labels`` on the budget ``shared``, each library in a
    worker process of its own with the helpers of ``mode`` (``build_all``'s ``helpers``)."""
    harness.install(monkeypatch, labels)
    monkeypatch.setattr(driver, "_worker", cases.worker)
    monkeypatch.setenv(cases.STUB, json.dumps(steering or {}))
    return driver.build_all(
        harness.ARCH,
        tmp_path / name / "job",
        helpers=mode,
        budget=shared,
        progress=lambda _message: None,
        attestation=lambda: GUARDED,
        **options,
    )


def without_helpers(found):
    """``harness.comparable`` of a job without what says how many helpers each library ran,
    which is the helper rows of its audits and the helper audit files among the files written
    and frozen. Returns it with those rows, by record."""
    found, rows = copy.deepcopy(found), {}
    for name, document in found.items():
        audit = document.get("file_read_audit") if isinstance(document, dict) else None
        if audit and "helpers" in audit:
            rows[name] = [audit.pop(key) for key in ("helpers_expected", "helpers")]
            rows[name].append(audit.pop("helpers_failed"))
    for name, part in (
        ("result", "written"),
        ("zero-shot-job.json", "written"),
        ("freeze.json", "records"),
    ):
        if part in found.get(name, {}):
            kept = {key: value for key, value in found[name][part].items() if ".helper-" not in key}
            found[name][part] = kept
    found["audits"] = [name for name in found["audits"] if ".helper-" not in name]
    return found, rows


def spans(root, helper=None):
    """When each process of a job was under its guard, from the audit it wrote. That is
    ``(started, stopped)`` of every library worker and every helper, or of the one kind."""
    return [
        (audit["started"], audit["stopped"])
        for path, audit in (
            (path, json.loads(path.read_text())) for path in sorted((root / "audit").glob("*.json"))
        )
        if helper is None or (".helper-" in path.name) is helper
    ]


def most_alive(intervals):
    """The most of ``intervals`` that overlap."""
    edges = [(start, 1) for start, _ in intervals] + [(stop, -1) for _, stop in intervals]
    alive = most = 0
    for _, step in sorted(edges):
        alive += step
        most = max(most, alive)
    return most


def test_a_job_is_the_same_for_any_helper_mode_and_budget(tmp_path, monkeypatch, machine):
    builds = {
        "alone": (0, 3),
        "two each": (2, 6),
        "spare, two slots": (driver.SPARE, 2),
        "spare, eight slots": (driver.SPARE, 8),
    }
    # One derivation of one library raises, in whichever process is given it.
    harness.steer(monkeypatch, failures={"b NT": "derive-raise"})
    results = {
        name: job(tmp_path, monkeypatch, name, budget_module.Budget(cpus), mode)
        for name, (mode, cpus) in builds.items()
    }
    assert results["alone"]["verdict"]["status"] == "checks_failed"
    rows = {(row["type"], row["layout"]): row for row in results["alone"]["libraries"]}
    assert len(rows) == 8 and [r["outcome"] for r in rows.values()].count("built") == 7
    # The library fails with the generator's error, whoever derived, and no helper is named.
    assert rows["b", "NT"]["error"] == "RuntimeError: stub: the derivation failed"
    # Its record is the partial one of a real synthesis. It has the stages it reached, with
    # what each derived, which the comparison below holds every build to.
    record = json.loads((Path(results["alone"]["out_dir"]) / "b/record_NT.json").read_text())
    stages = {stage["stage"]: stage for stage in record["timing"]["stages"]}
    assert stages["search"]["derivations"] > 0 and "sizes" in record
    # The budgets differ, so the worker count and the budget are left out. Nothing else is
    # (the stages of the job and of every library, with what each derived, are compared).
    reference, none = without_helpers(harness.comparable(results["alone"], across_workers=True))
    assert none == {}
    for name, (mode, cpus) in builds.items():
        found, rows = without_helpers(harness.comparable(results[name], across_workers=True))
        assert found == reference, name
        # The helper rows are compared apart. Every helper a library lists ended cleanly, a
        # count gave every library that many, and no library was lent more than its most.
        # Only the library whose derivation raised may say that a helper reported it.
        for record, (expected, listed, failed) in rows.items():
            assert expected == len(listed), name
            assert [row["exit"] for row in listed] == [0] * expected, name
            assert 1 <= expected <= driver.SPARE_MOST, name
            if record == "b/record_NT.json" and failed is not None:
                assert failed.startswith("helper ") and "the derivation failed" in failed, name
            else:
                assert failed is None, (name, record)
        if mode == 2:
            assert len(rows) == 8 and all(expected == 2 for expected, _, _ in rows.values())
        # live processes, libraries and helpers together, never outnumbered the slots
        assert most_alive(spans(Path(results[name]["out_dir"]))) <= cpus, name
        assert results[name]["options"] == results["alone"]["options"]


@pytest.mark.parametrize("where", ["first", "last"])
def test_a_generator_exit_fails_its_library_alike_with_and_without_helpers(
    tmp_path, monkeypatch, machine, where
):
    steering = {"exit": ["b NT", where]}
    builds = {"alone": (0, 4), "one each": (1, 8), "spare": (driver.SPARE, 8)}
    results = {
        name: job(
            tmp_path, monkeypatch, name, budget_module.Budget(cpus), mode, steering, labels=("b",)
        )
        for name, (mode, cpus) in builds.items()
    }
    # The exit is a failed library with the record of one, and the job goes on to its verdict.
    rows = {row["layout"]: row for row in results["alone"]["libraries"]}
    assert rows["NT"]["error"] == "RuntimeError: SystemExit: stub: the generator exited"
    assert results["alone"]["verdict"]["status"] == "checks_failed"
    assert [rows[layout]["outcome"] for layout in ("NN", "TN", "TT")] == ["built"] * 3
    record = json.loads((Path(results["alone"]["out_dir"]) / "b/record_NT.json").read_text())
    stages = {stage["stage"]: stage for stage in record["timing"]["stages"]}
    assert stages["seeds"]["derivations"] == (1 if where == "first" else 9) and "sizes" in record
    reference, none = without_helpers(harness.comparable(results["alone"], across_workers=True))
    assert none == {}
    for name in builds:
        found, listed = without_helpers(harness.comparable(results[name], across_workers=True))
        assert found == reference, name
        assert (name == "alone") is (listed == {}), name


def test_spare_slots_become_helpers_and_every_slot_is_used(tmp_path, monkeypatch, machine):
    meet = tmp_path / "meet"
    meet.mkdir()
    shared = budget_module.Budget(8)
    steering = {"meet": [str(meet), 8]}
    result = job(tmp_path, monkeypatch, "few", shared, driver.SPARE, steering, labels=("b",))
    root = Path(result["out_dir"])
    assert result["verdict"]["status"] == "checks_passed" and len(result["libraries"]) == 4
    # Four libraries on eight slots. Each was lent one, and the eight processes were alive
    # together, by the time each was under its guard. A library that outlives another is
    # lent the slots that one frees, with never more than eight processes for all that.
    assert len(os.listdir(meet)) >= 8
    assert len(spans(root, helper=False)) == 4 and len(spans(root, helper=True)) >= 4
    assert most_alive(spans(root)) == 8
    records = [json.loads(path.read_text()) for path in sorted(root.glob("*/record_*.json"))]
    lent = [record["file_read_audit"]["helpers_expected"] for record in records]
    assert all(1 <= count <= driver.SPARE_MOST for count in lent)
    with shared.slots() as free:  # every slot is back
        assert free == 8
    # The job is the one that libraries without helpers give, helper rows apart.
    alone = job(tmp_path, monkeypatch, "alone", budget_module.Budget(4), 0, labels=("b",))
    view = without_helpers(harness.comparable(result, across_workers=True))[0]
    assert view == harness.comparable(alone, across_workers=True)
    # With more libraries than slots, a library is lent a slot only when none waits for it.
    result = job(tmp_path, monkeypatch, "many", budget_module.Budget(3), driver.SPARE)
    root = Path(result["out_dir"])
    assert result["verdict"]["status"] == "checks_passed" and len(result["libraries"]) == 8
    assert most_alive(spans(root)) <= 3 and len(spans(root, helper=False)) == 8


def test_an_exact_helper_count_holds_its_slots_as_far_as_the_budget_has_them(
    tmp_path, monkeypatch, machine
):
    result = job(tmp_path, monkeypatch, "pairs", budget_module.Budget(4), 1, labels=("a",))
    root = Path(result["out_dir"])
    assert result["verdict"]["status"] == "checks_passed"
    # Each library holds two slots, for itself and its helper, so two libraries run at a time.
    assert len(spans(root, helper=True)) == len(spans(root, helper=False)) == 4
    assert most_alive(spans(root, helper=False)) <= 2 and most_alive(spans(root)) <= 4
    # A count the budget cannot hold keeps its meaning, so every library has its three helpers.
    # It holds every slot there is, so it runs alone, on more processes than slots.
    result = job(tmp_path, monkeypatch, "wide", budget_module.Budget(2), 3, labels=("b",))
    root = Path(result["out_dir"])
    assert result["verdict"]["status"] == "checks_passed" and len(result["libraries"]) == 4
    assert len(spans(root, helper=True)) == 12 and most_alive(spans(root, helper=False)) == 1
    with pytest.raises(ValueError, match="helpers must be"):
        job(tmp_path, monkeypatch, "word", budget_module.Budget(4), "all")
    assert not (tmp_path / "word").exists()
    assert driver.helper_slots(3) == 4 and driver.helper_slots(driver.SPARE) == 1


def test_a_worker_that_dies_takes_its_helpers_with_it_before_its_slots_are_free(
    tmp_path, monkeypatch, machine
):
    for name, mode in (("exact", 1), ("spare", driver.SPARE)):
        lingering = tmp_path / f"lingering-{name}"
        lingering.mkdir()
        shared = budget_module.Budget(8)
        steering = {"orphan": ["b NT", str(lingering)]}
        result = job(tmp_path, monkeypatch, name, shared, mode, steering, labels=("b",))
        # The worker ended itself while its helpers were computing something that never
        # ends. They are gone by the time the build has the library's outcome.
        pids = [int(pid) for pid in os.listdir(lingering)]
        assert pids and gone(pids), name
        rows = {row["layout"]: row for row in result["libraries"]}
        assert rows["NT"]["error"].startswith("worker: "), name
        assert result["file_read_audit"]["all_clean"] is False, name
        assert result["file_read_audit"]["worker_audits"] == 3, name  # the audits that exist
        saved = sorted(path.name for path in Path(result["out_dir"]).glob("b/record_*.json"))
        assert saved == ["record_NN.json", "record_TN.json", "record_TT.json"], name
        with shared.slots() as free:
            assert free == 8, name


def test_the_pool_decides_the_helpers_of_a_library_whatever_its_options_say(
    tmp_path, monkeypatch, machine
):
    fakes.install(monkeypatch)
    seen, real = [], fakes.Pool.worker

    def spy(arch, label, layout, out_dir, deny, options):
        seen.append(options.get("helpers", "none"))
        return real(arch, label, layout, out_dir, deny, options)

    monkeypatch.setattr(fakes.Pool, "worker", spy)
    shared = budget_module.Budget(4)
    for mode in (0, 2, driver.SPARE):
        with driver.library_pool(shared, helpers=mode) as submit:
            options = {"helpers": 4, "seed": 1}  # a caller's own count is not the pool's
            record = submit(harness.ARCH, "a", "NN", tmp_path / f"job-{mode}", [], options)
            assert record.result(WAIT)["outcome"] == "built"
            submit.lend()
    assert seen == ["none", 2, driver.SPARE]  # without helpers a worker is given no count
    with shared.slots() as free:
        assert free == 4


def test_a_build_without_a_cap_takes_zero_for_none_and_refuses_a_bad_one(
    tmp_path, monkeypatch, machine
):
    fakes.install(monkeypatch)
    result = driver.build_all(
        harness.ARCH,
        tmp_path / "job",
        workers=0,
        helpers=driver.SPARE,
        progress=lambda _message: None,
        attestation=lambda: GUARDED,
    )
    assert result["verdict"]["status"] == "checks_passed" and result["workers"] == 4
    for bad in (-1, 1.5):  # also with a budget of the caller's
        with pytest.raises(ValueError, match="positive integer"):
            driver.build_all(
                harness.ARCH, tmp_path / "bad", workers=bad, budget=budget_module.Budget(4)
            )
    assert not (tmp_path / "bad").exists()


def test_a_late_helper_that_dies_fails_its_library_as_one_of_an_exact_count_does(
    tmp_path, monkeypatch, machine
):
    outcomes = {}
    for name, mode in (("exact", 1), ("spare", driver.SPARE)):
        meet = tmp_path / f"meet-{name}"
        meet.mkdir()
        shared = budget_module.Budget(8)
        # The eight processes meet first, so every library has started a helper by then.
        steering = {"die": "a NT", "meet": [str(meet), 8]}
        result = job(tmp_path, monkeypatch, name, shared, mode, steering, labels=("a",))
        root = Path(result["out_dir"])
        records = {
            path.name: json.loads(path.read_text()) for path in sorted(root.glob("a/record_*.json"))
        }
        failed = records.pop("record_NT.json")
        assert failed["outcome"] == "failed", name
        assert failed["error"].startswith("HelperError: helper 1"), name
        audit = failed["file_read_audit"]
        # "died while computing", or "is gone" if it died before the next call was sent
        assert "helper 1 (pid" in audit["helpers_failed"], name
        assert audit["clean"] is False and audit["helpers"][0]["exit"] == 70, name
        # Only its own library fails. The others ended as they do beside a library that fails.
        for record in records.values():
            assert record["outcome"] == "built", name
            assert record["file_read_audit"]["clean"] is True, name
            assert record["file_read_audit"]["helpers_failed"] is None, name
        # A helper that left no clean audit withdraws the job.
        assert result["file_read_audit"]["all_clean"] is False, name
        assert result["verdict"]["status"] == "failed", name
        outcomes[name] = sorted((row["layout"], row["outcome"]) for row in result["libraries"])
        with shared.slots() as free:
            assert free == 8, name
    assert outcomes["spare"] == outcomes["exact"]


# --- the entry points ------------------------------------------------------------------------


def test_the_cli_and_the_mcp_build_lend_spare_slots_by_default(
    tmp_path, monkeypatch, capsys, machine
):
    seen = []

    def build_all(arch, out_dir, **options):
        seen.append(options)
        return {"arch": arch, "outcome": "built", "required_settings": {}}

    def stop(arch, out_dir, **options):
        seen.append(options)
        raise SystemExit(7)

    raised = []
    monkeypatch.setattr(driver, "build_all", stop)
    monkeypatch.setattr(budget_module, "raise_file_limit", lambda: raised.append(True))
    monkeypatch.setattr(
        provenance, "base", lambda **_: {"server": provenance.server_mode(True, [])}
    )
    for index, (arguments, mode) in enumerate(
        (
            ([], driver.SPARE),
            (["--helpers", "spare"], driver.SPARE),
            (["--helpers", "3", "--workers", "5"], 3),
            (["--helpers", "0", "--workers", "0"], 0),
            (["--helpers", "9"], 9),  # more than the CPUs hold, but the caller's own count
        )
    ):
        with pytest.raises(SystemExit) as stopped:
            driver.main(["--arch", ARCH, "--out", str(tmp_path / f"job{index}"), *arguments])
        assert stopped.value.code == 7 and seen[-1]["helpers"] == mode
    assert [options["workers"] for options in seen] == [None, None, 5, 0, None]
    assert len(raised) == 5  # the descriptor limit, before the budget is detected
    for arguments, words in (
        (["--helpers", "some"], "a count or spare"),
        (["--helpers", "-2"], "--helpers must not be negative"),
        (["--workers", "-1"], "worker limit"),
    ):
        with pytest.raises(SystemExit):
            driver.main(["--arch", ARCH, "--out", str(tmp_path / "refused"), *arguments])
        assert words in capsys.readouterr().err
        assert not (tmp_path / "refused").exists() and len(seen) == 5
    monkeypatch.setenv(budget_module.LIMIT_VARIABLE, "many")  # a bad setting of the operator's
    with pytest.raises(SystemExit):
        driver.main(["--arch", ARCH, "--out", str(tmp_path / "refused")])
    assert budget_module.LIMIT_VARIABLE in capsys.readouterr().err
    assert not (tmp_path / "refused").exists() and len(seen) == 5
    monkeypatch.delenv(budget_module.LIMIT_VARIABLE)

    monkeypatch.setattr(driver, "build_all", build_all)
    monkeypatch.setattr(scoring, "probe_native", fakes.probe(True))
    (tmp_path / "work").mkdir()
    server = Server(tmp_path / "work", library_free=True)
    monkeypatch.setattr(
        server.handlers, "_zero_shot_types", lambda *_a, **_k: ([{"type": "f16->f16/f32"}], [])
    )
    request = {"description": "an Origami library of fp16 for gfx1201", "wait_seconds": 30}
    built = server.handlers.call("kintsugi_build_library", request)
    assert built["state"] == "succeeded", built
    assert seen[-1]["helpers"] == driver.SPARE and seen[-1]["budget"] is server.budget
