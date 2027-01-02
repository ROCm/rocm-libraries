# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The CPU budget of zero-shot builds. The tests cover what bounds it, how builds share it, what
its workers may use, and that the driver's records are the same for any number of slots. CPU
fakes and stub workers; ``test_budget_synthesis`` compares real libraries."""

import contextlib
import functools
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import (
    CancelledError,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import budget as budget_module
from kintsugi.advisor.zeroshot import coverage, driver, oracle
from kintsugi.advisor.zeroshot import stages as stages_module
from kintsugi.mcp import server as server_module

from . import zeroshot_fakes as fakes
from .parallel_harness import stage_facts

ARCH = "gfx1201"
WAIT = 60  # seconds a test waits for a thread or an event before it fails
GUARDED = {"status": "guarded", "violations": 0}
LIMITED = dict.fromkeys(budget_module.THREAD_VARIABLES, "1")
DIES = "BUDGET_TEST_DIES"  # "type/layout" of the library whose stub worker dies
TOGETHER = "BUDGET_TEST_TOGETHER"  # stub workers that must be running at once before one ends
# A worker's environment as it was started with, and the threads of a process.
needs_environ = pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="needs /proc")
needs_tasks = pytest.mark.skipif(not Path("/proc/self/task").exists(), reason="needs /proc")


@pytest.fixture
def machine(monkeypatch):
    """A machine with 8 usable CPUs, plenty of memory and descriptors and no operator or Slurm
    setting (``fakes.machine``), and no stub worker told to die or to wait for others."""
    fakes.machine(monkeypatch)
    for name in (DIES, TOGETHER):
        monkeypatch.delenv(name, raising=False)


# --- detection ---------------------------------------------------------------------------


def detect(monkeypatch, environ=None, limit=None, available=8, memory_mb=1 << 20, files=None):
    monkeypatch.setattr(budget_module, "_available", lambda: available)
    monkeypatch.setattr(budget_module, "_memory_mb", lambda environ: memory_mb)
    monkeypatch.setattr(budget_module, "_files", lambda: files)
    return budget_module.detect(limit, environ=environ or {})


def test_the_default_budget_is_every_cpu_the_process_may_use(monkeypatch):
    found = detect(monkeypatch)
    assert (found["cpus"], found["bound_by"]) == (8, "available")
    assert found["limits"] == {
        "available": 8,
        "slurm": None,
        "operator": None,
        "memory": 2048,
        "files": None,
    }
    assert found["worker_memory_mb"] == budget_module.WORKER_MEMORY_MB
    assert found["threads_per_worker"] == 1


@pytest.mark.parametrize(
    "environ, cpus",
    [
        ({"SLURM_JOB_ID": "7", "SLURM_CPUS_PER_TASK": "2", "SLURM_CPUS_ON_NODE": "6"}, 2),
        ({"SLURM_JOB_ID": "7", "SLURM_CPUS_ON_NODE": "6"}, 6),
        ({"SLURM_JOB_ID": "7", "SLURM_CPUS_ON_NODE": "64"}, 8),
        # Left over from another shell. It is not a job, so not an allocation.
        ({"SLURM_CPUS_PER_TASK": "2"}, 8),
    ],
)
def test_a_slurm_allocation_caps_the_budget(monkeypatch, environ, cpus):
    found = detect(monkeypatch, environ)
    assert found["cpus"] == cpus
    assert found["bound_by"] == ("slurm" if cpus < 8 else "available")


def test_the_operator_limit_caps_the_budget_and_never_raises_it(monkeypatch):
    variable = budget_module.LIMIT_VARIABLE
    assert detect(monkeypatch, limit=3)["cpus"] == 3
    assert detect(monkeypatch, {variable: "5"})["bound_by"] == "operator"
    assert detect(monkeypatch, {variable: "5"}, limit=3)["limits"]["operator"] == 3
    assert detect(monkeypatch, {variable: "2"}, limit=3)["cpus"] == 2
    assert detect(monkeypatch, limit=64)["cpus"] == 8
    assert detect(monkeypatch, limit=0)["limits"]["operator"] is None  # as omitted
    for bad in ({variable: "0"}, {variable: "many"}, {variable: "-2"}):
        with pytest.raises(ValueError, match=variable):
            detect(monkeypatch, bad)
    for bad in (-1, 2.5, True, "x"):
        with pytest.raises(ValueError, match="worker limit"):
            detect(monkeypatch, limit=bad)


def test_memory_caps_the_budget_at_the_documented_figure_or_the_operators(monkeypatch):
    variable = budget_module.WORKER_MEMORY_VARIABLE
    found = detect(monkeypatch, memory_mb=3 * budget_module.WORKER_MEMORY_MB + 1)
    assert (found["cpus"], found["bound_by"]) == (3, "memory")
    found = detect(monkeypatch, {variable: "1024"}, memory_mb=4096)
    assert (found["cpus"], found["worker_memory_mb"]) == (4, 1024)
    assert detect(monkeypatch, memory_mb=1)["cpus"] == 1  # never less than one worker
    with pytest.raises(ValueError, match=variable):
        detect(monkeypatch, {variable: "lots"})


def test_memory_is_the_smallest_of_the_machine_the_cgroup_and_slurm(monkeypatch):
    monkeypatch.setattr(
        budget_module.os, "sysconf", lambda name: {"SC_PAGE_SIZE": 4096}.get(name, 1 << 22)
    )
    physical = (1 << 22) * 4096 // 2**20
    job = {"SLURM_JOB_ID": "7"}
    monkeypatch.setattr(budget_module, "_cgroup_memory_mb", lambda: None)
    assert budget_module._memory_mb({}) == physical
    assert budget_module._memory_mb({"SLURM_MEM_PER_NODE": "2048"}) == physical
    assert budget_module._memory_mb(dict(job, SLURM_MEM_PER_NODE="2048")) == 2048
    per_cpu = dict(job, SLURM_MEM_PER_CPU="512", SLURM_CPUS_ON_NODE="6")
    assert budget_module._memory_mb(per_cpu) == 3072
    assert budget_module._memory_mb(dict(job, SLURM_MEM_PER_NODE="0")) == physical  # no limit
    monkeypatch.setattr(budget_module, "_cgroup_memory_mb", lambda: 1024)
    assert budget_module._memory_mb({}) == 1024
    assert budget_module._memory_mb(dict(job, SLURM_MEM_PER_NODE="2048")) == 1024
    assert budget_module._memory_mb(dict(job, SLURM_MEM_PER_NODE="512")) == 512

    # On a platform that cannot tell its memory, the limits that are known stand, and with none
    # known memory does not bound the budget.
    def unknown(name):
        raise ValueError("unrecognized configuration name")

    monkeypatch.setattr(budget_module.os, "sysconf", unknown)
    monkeypatch.setattr(budget_module, "_available", lambda: 64)
    monkeypatch.setattr(budget_module, "_files", lambda: None)
    found = budget_module.detect(environ=dict(job, SLURM_MEM_PER_NODE="2048"))
    assert (found["cpus"], found["bound_by"], found["limits"]["memory"]) == (2, "memory", 2)
    monkeypatch.setattr(budget_module, "_cgroup_memory_mb", lambda: None)
    found = budget_module.detect(environ={})
    assert (found["cpus"], found["bound_by"], found["limits"]["memory"]) == (64, "available", None)


def test_a_container_memory_limit_caps_the_budget(monkeypatch, tmp_path):
    """A 1 GiB cgroup limit, read by TensileLite's own reader, leaves room for two workers."""
    parallel = pytest.importorskip("tensilelite.Common.Parallel")
    (tmp_path / "self").write_text("0::/job/step\n")
    (tmp_path / "root" / "job" / "step").mkdir(parents=True)
    (tmp_path / "root" / "memory.max").write_text("max\n")
    (tmp_path / "root" / "job" / "memory.max").write_text(f"{1 << 30}\n")
    (tmp_path / "root" / "job" / "step" / "memory.max").write_text("max\n")
    reader = functools.partial(
        parallel._cgroupMemoryLimit, root=str(tmp_path / "root"), selfCgroup=str(tmp_path / "self")
    )
    monkeypatch.setattr(parallel, "_cgroupMemoryLimit", reader)
    assert parallel._cgroupMemoryLimit() == 1 << 30  # the parent's limit, to the byte
    assert budget_module._cgroup_memory_mb() == 1024
    monkeypatch.setattr(budget_module, "_available", lambda: 24)
    monkeypatch.setattr(budget_module, "_files", lambda: None)
    monkeypatch.setattr(budget_module.os, "sysconf", lambda name: 1 << 16)  # far more than 1 GiB
    found = budget_module.detect(environ={})
    assert (found["cpus"], found["bound_by"], found["limits"]["memory"]) == (2, "memory", 2)


def test_without_the_generator_the_cpus_are_the_affinity_mask(monkeypatch):
    """The CPU count and the cgroup reader are TensileLite's. Without it the budget is the
    affinity mask, or the machine's CPUs where there is none. No container limit is read, so
    the memory is the machine's."""
    monkeypatch.setitem(sys.modules, "tensilelite.Common.Parallel", None)  # its import fails
    monkeypatch.setattr(budget_module, "_files", lambda: None)
    # 16 TiB of machine memory, so a cgroup limit, if one were read, would be the smaller.
    monkeypatch.setattr(budget_module.os, "sysconf", lambda name: 1 << 22)
    monkeypatch.setattr(
        budget_module.os, "sched_getaffinity", lambda pid: set(range(5)), raising=False
    )
    found = budget_module.detect(environ={})
    assert (found["cpus"], found["bound_by"]) == (5, "available")
    assert found["limits"]["memory"] == (1 << 24) // budget_module.WORKER_MEMORY_MB
    monkeypatch.delattr(budget_module.os, "sched_getaffinity")
    monkeypatch.setattr(budget_module.os, "cpu_count", lambda: 3)
    assert budget_module.detect(environ={})["cpus"] == 3
    monkeypatch.setattr(budget_module.os, "cpu_count", lambda: None)  # not known either
    assert budget_module.detect(environ={})["cpus"] == 1


def test_the_descriptor_limit_caps_the_budget(monkeypatch):
    resource, files = pytest.importorskip("resource"), budget_module._files
    monkeypatch.setattr(resource, "getrlimit", lambda _which: (1024, 4096))
    allowed = (1024 - budget_module.RESERVED_FILES) // budget_module.WORKER_FILES
    assert files() == allowed == 112
    found = detect(monkeypatch, available=256, files=allowed)
    assert (found["cpus"], found["bound_by"]) == (112, "files")
    monkeypatch.setattr(resource, "getrlimit", lambda _which: (resource.RLIM_INFINITY,) * 2)
    assert files() is None
    monkeypatch.setattr(resource, "getrlimit", lambda _which: (64, 64))
    assert files() == 1
    # Where there is no resource module (not POSIX) there is no limit to read, so none is assumed.
    monkeypatch.setattr(budget_module, "_files", files)
    monkeypatch.setattr(budget_module, "resource", None)
    found = budget_module.detect(environ={})
    assert (found["cpus"], found["bound_by"], found["limits"]["files"]) == (256, "available", None)


def test_the_real_machine_has_at_least_one_cpu():
    assert budget_module.cpus() >= 1
    assert budget_module.cpus(1) == 1
    # With the three probes of the machine unpatched, the budget is the smallest limit they
    # state, and ``bound_by`` names the first that states it.
    found = budget_module.detect(environ={})
    stated = {name: value for name, value in found["limits"].items() if value is not None}
    assert "available" in stated and set(stated) <= {"available", "memory", "files"}
    least = min(stated.values())
    assert found["cpus"] == max(1, least)
    assert found["bound_by"] == next(name for name, value in stated.items() if value == least)


def test_a_budget_checks_its_settings_at_once_and_detects_at_first_use(monkeypatch, machine):
    detected, real = [], budget_module.detect
    monkeypatch.setattr(budget_module, "detect", lambda *a: detected.append(a) or real(*a))
    with pytest.raises(ValueError, match="worker limit"):
        budget_module.Budget(-2)
    monkeypatch.setenv(budget_module.LIMIT_VARIABLE, "some")
    with pytest.raises(ValueError, match=budget_module.LIMIT_VARIABLE):
        budget_module.Budget()
    monkeypatch.delenv(budget_module.LIMIT_VARIABLE)
    idle = budget_module.Budget(3)
    assert not detected
    assert idle.cpus == 3 and idle.record["bound_by"] == "operator" and detected == [(3,)]
    assert idle.record["build_checks"] == 1
    assert (idle.workers(10), idle.workers(2), idle.workers(10, 2), idle.workers(0)) == (3, 2, 2, 1)


def test_build_checks_follow_the_budget(monkeypatch, machine):
    monkeypatch.setattr(budget_module, "_memory_mb", lambda environ: 1 << 30)
    for available, checks in ((1, 1), (47, 1), (48, 2), (1000, 41)):
        monkeypatch.setattr(budget_module, "_available", lambda: available)
        assert budget_module.Budget().record["build_checks"] == checks


# --- plain functions ---------------------------------------------------------------------


def test_shares_split_the_slots_and_count_the_owner():
    assert budget_module.shares(24, 36) == [1] * 36
    assert budget_module.shares(8, 8) == [1] * 8
    assert budget_module.shares(128, 36) == [4] * 20 + [3] * 16
    assert budget_module.shares(7, 3) == [3, 2, 2]
    assert budget_module.shares(8, 0) == []
    for cpus, count in ((128, 36), (1000, 138), (7, 3), (5, 5)):
        assert sum(budget_module.shares(cpus, count)) == cpus


def test_longest_first_keeps_the_order_of_equal_costs():
    tasks = [("a", 1), ("b", 3), ("c", 1), ("d", 3), ("e", 2)]
    ordered = budget_module.longest_first(tasks, lambda task: task[1])
    assert ordered == [("b", 3), ("d", 3), ("e", 2), ("a", 1), ("c", 1)]
    assert tasks[0] == ("a", 1)  # the plan is not reordered in place


def test_limit_threads_sets_every_variable_for_this_process_and_its_children(monkeypatch):
    for name in budget_module.THREAD_VARIABLES:
        monkeypatch.setenv(name, "7")
    budget_module.limit_threads()
    assert {name: os.environ[name] for name in budget_module.THREAD_VARIABLES} == LIMITED
    child = subprocess.run(["printenv", "OMP_NUM_THREADS"], capture_output=True, text=True)
    assert child.stdout.strip() == "1"


# --- the gate ----------------------------------------------------------------------------


class Calls:
    """Calls that block until released, with the most that ran at once."""

    def __init__(self):
        self.lock = threading.Lock()
        self.started = []
        self.events = {}
        self.running = self.peak = 0

    def event(self, name):
        with self.lock:
            return self.events.setdefault(name, threading.Event())

    def run(self, name, result=None):
        with self.lock:
            self.started.append(name)
            self.running += 1
            self.peak = max(self.peak, self.running)
        try:
            assert self.event(name).wait(WAIT), f"{name} was never released"
            if isinstance(result, Exception):
                raise result
            return name if result is None else result
        finally:
            with self.lock:
                self.running -= 1

    def wait_started(self, count):
        deadline = time.monotonic() + WAIT
        while len(self.started) < count:
            assert time.monotonic() < deadline, f"{len(self.started)} of {count} calls started"
            time.sleep(0.005)
        return list(self.started)

    def release(self, *names):
        for name in names:
            self.event(name).set()


def test_a_gate_never_runs_more_calls_than_the_budget_has_slots(machine):
    calls, shared = Calls(), budget_module.Budget(3)
    names = [f"call{index}" for index in range(10)]
    calls.release(*names)
    with ThreadPoolExecutor(8) as threads, shared.gate(threads) as pool:
        futures = {pool.submit(calls.run, name): name for name in names}
        assert {future.result(WAIT) for future in as_completed(futures, WAIT)} == set(names)
        assert all(future.result() == name for future, name in futures.items())
    assert calls.peak <= 3 and sorted(calls.started) == names
    # The same ten calls, held until released (above, each returns at once). Eight threads
    # are free, three calls run and the seven others have no slot yet.
    held = Calls()
    with ThreadPoolExecutor(8) as threads, shared.gate(threads) as pool:
        futures = [pool.submit(held.run, name) for name in names]
        assert sorted(held.wait_started(3)) == names[:3]
        assert [future.running() for future in futures] == [True] * 3 + [False] * 7
        held.release(*names)
        assert [future.result(WAIT) for future in futures] == names
    assert held.peak == 3 and sorted(held.started) == names


def test_a_gate_starts_calls_in_the_order_given_and_frees_slots_as_they_end(machine):
    calls, shared = Calls(), budget_module.Budget(2)
    with ThreadPoolExecutor(8) as threads, shared.gate(threads) as pool:
        futures = [pool.submit(calls.run, name) for name in "abcd"]
        assert calls.wait_started(2) == ["a", "b"]
        assert not futures[2].done() and not futures[2].running()
        calls.release("b")
        assert futures[1].result(WAIT) == "b"
        assert calls.wait_started(3) == ["a", "b", "c"]
        calls.release("a", "c", "d")
        assert [future.result(WAIT) for future in futures] == list("abcd")
    assert calls.peak == 2


def test_a_free_slot_goes_to_the_build_that_holds_the_fewest(machine):
    calls, shared = Calls(), budget_module.Budget(2)
    with ThreadPoolExecutor(8) as threads:
        with shared.gate(threads) as first, shared.gate(threads) as second:
            ahead = [first.submit(calls.run, f"first{index}") for index in range(4)]
            calls.wait_started(2)
            behind = [second.submit(calls.run, f"second{index}") for index in range(2)]
            calls.release("first0")
            # first holds one slot and second none, so second's call starts before first's next.
            assert calls.wait_started(3)[2] == "second0"
            calls.release("second0")
            assert calls.wait_started(4)[3] == "second1"
            calls.release(*(f"first{index}" for index in range(1, 4)), "second1")
            assert [future.result(WAIT) for future in ahead + behind]
    assert calls.peak == 2


def test_builds_take_turns_on_one_slot(machine):
    """Both builds hold nothing when the only slot comes free. The one served longer ago goes."""
    calls, shared = Calls(), budget_module.Budget(1)
    with ThreadPoolExecutor(4) as threads:
        with shared.gate(threads) as first, shared.gate(threads) as second:
            futures = [first.submit(calls.run, name) for name in "abcd"]
            calls.wait_started(1)
            futures += [second.submit(calls.run, name) for name in ("second0", "second1")]
            order = ["a", "second0", "b", "second1", "c", "d"]
            for count, name in enumerate(order, 1):
                assert calls.wait_started(count)[-1] == name
                calls.release(name)
            assert sorted(future.result(WAIT) for future in futures) == sorted(order)
    assert calls.peak == 1


def test_a_gate_limit_leaves_slots_to_other_builds(machine):
    calls, shared = Calls(), budget_module.Budget(4)
    with ThreadPoolExecutor(8) as threads, shared.gate(threads, 1) as pool:
        futures = [pool.submit(calls.run, name) for name in "abc"]
        calls.wait_started(1)
        with shared.slots() as free:
            assert free == 3
        calls.release(*"abc")
        assert [future.result(WAIT) for future in futures] == list("abc")
    assert calls.peak == 1


def test_a_call_can_hold_several_slots(machine):
    calls, shared = Calls(), budget_module.Budget(4)
    with ThreadPoolExecutor(8) as threads, shared.gate(threads) as pool:
        wide = pool.submit(calls.run, "wide", slots=3)
        narrow = [pool.submit(calls.run, name) for name in "ab"]
        assert calls.wait_started(2) == ["wide", "a"]
        calls.release("a")
        assert calls.wait_started(3)[2] == "b"
        calls.release("wide", "b")
        assert [future.result(WAIT) for future in [wide, *narrow]] == ["wide", "a", "b"]
        # More than the budget has is cut to the budget instead of waiting forever.
        calls.release("all")
        assert pool.submit(calls.run, "all", slots=99).result(WAIT) == "all"


def test_a_call_that_does_not_fit_keeps_the_calls_behind_it_waiting(machine):
    """Three slots are free and "wide" needs four. "b", behind it, would fit and does not
    start, and a block of slots takes one only, leaving the others to the build that waits."""
    calls, shared = Calls(), budget_module.Budget(4)
    with ThreadPoolExecutor(8) as threads, shared.gate(threads) as pool:
        first = pool.submit(calls.run, "a")
        calls.wait_started(1)
        wide = pool.submit(calls.run, "wide", slots=4)
        behind = pool.submit(calls.run, "b")
        with shared.slots() as free:
            assert free == 1
            assert calls.started == ["a"] and not wide.running() and not behind.running()
        calls.release("a")
        assert calls.wait_started(2) == ["a", "wide"]
        assert first.result(WAIT) == "a" and not behind.running()
        calls.release("wide", "b")
        assert [future.result(WAIT) for future in (wide, behind)] == ["wide", "b"]
    assert calls.started == ["a", "wide", "b"] and calls.peak == 1


def test_a_failed_call_reports_its_error_and_frees_its_slot(machine):
    calls, shared = Calls(), budget_module.Budget(1)
    calls.release("bad", "good")
    with ThreadPoolExecutor(2) as threads, shared.gate(threads) as pool:
        bad = pool.submit(calls.run, "bad", KeyError("lost"))
        good = pool.submit(calls.run, "good")
        assert isinstance(bad.exception(WAIT), KeyError)
        assert good.result(WAIT) == "good"


def test_a_pool_that_refuses_a_call_fails_that_call_only(machine):
    class Broken:
        def submit(self, function, *args):
            raise BrokenProcessPool("a worker died")

    shared = budget_module.Budget(1)
    with shared.gate(Broken()) as pool:
        futures = [pool.submit(print, index) for index in range(3)]
        assert all(isinstance(f.exception(WAIT), BrokenProcessPool) for f in futures)
    with shared.slots() as free:  # every slot came back
        assert free == 1
    # With one executor per call, made by the gate, the one that refuses its call is closed
    # and the slot comes back the same way.
    closed = []

    class PerCall(Broken):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            closed.append(self)
            return False

    with shared.gate(PerCall) as pool:
        futures = [pool.submit(print, index) for index in range(3)]
        assert all(isinstance(f.exception(WAIT), BrokenProcessPool) for f in futures)
    assert len(closed) == 3 and len({id(made) for made in closed}) == 3
    with shared.slots() as free:
        assert free == 1


def test_leaving_a_gate_cancels_what_has_not_started_and_tells_who_waits(machine):
    calls, shared = Calls(), budget_module.Budget(1)
    with ThreadPoolExecutor(2) as threads:
        with pytest.raises(RuntimeError, match="stop"):
            with shared.gate(threads) as pool:
                running = pool.submit(calls.run, "running")
                waiting = [pool.submit(calls.run, name) for name in "xy"]
                calls.wait_started(1)
                raise RuntimeError("stop")
        assert all(future.cancelled() for future in waiting)
        # A consumer that waits on the cancelled calls is told at once, not left waiting.
        assert wait(waiting, timeout=5).not_done == set()
        assert set(as_completed(waiting, timeout=5)) == set(waiting)
        calls.release("running", "x", "y")
        assert running.result(WAIT) == "running"
    assert calls.started == ["running"]
    with shared.slots() as free:
        assert free == 1


def test_a_call_cancelled_while_it_waits_never_runs_and_passes_its_slot_on(machine):
    calls, shared = Calls(), budget_module.Budget(1)
    with ThreadPoolExecutor(2) as threads, shared.gate(threads) as pool:
        running, dropped, last = (pool.submit(calls.run, name) for name in "abc")
        calls.wait_started(1)
        assert dropped.cancel()  # it has no slot yet, so its caller may take it back
        calls.release(*"abc")
        assert (running.result(WAIT), last.result(WAIT)) == ("a", "c")
        assert dropped.cancelled()
    assert calls.started == ["a", "c"]
    with shared.slots() as free:  # the slot granted to the cancelled call came back
        assert free == 1


def test_a_call_its_executor_drops_reports_that_and_frees_its_slot(machine):
    """Both calls hold a slot, and the executor has one thread. Closed with its queue
    cancelled, it drops the second call, whose future must end and whose slot must come back."""
    calls, shared, queued = Calls(), budget_module.Budget(2), threading.Event()

    class OneThread(ThreadPoolExecutor):
        def submit(self, function, name):
            future = super().submit(function, name)
            if name == "b":
                queued.set()
            return future

    with OneThread(1) as threads, shared.gate(threads) as pool:
        first, second = pool.submit(calls.run, "a"), pool.submit(calls.run, "b")
        assert queued.wait(WAIT) and calls.wait_started(1) == ["a"]
        threads.shutdown(wait=False, cancel_futures=True)
        assert isinstance(second.exception(WAIT), CancelledError)
        calls.release("a")
        assert first.result(WAIT) == "a"
    assert calls.started == ["a"]
    with shared.slots() as free:  # the thread has ended, so both slots are back
        assert free == 2


def test_slots_feed_a_plain_worker_count(machine):
    shared = budget_module.Budget(4)
    with shared.slots() as everything:
        assert everything == 4
    with shared.slots(2) as some, shared.slots() as rest:
        assert (some, rest) == (2, 2)
    calls = Calls()
    with ThreadPoolExecutor(8) as threads, shared.gate(threads) as pool:
        futures = [pool.submit(calls.run, name) for name in "abcd"]
        calls.wait_started(4)
        waited = []

        def discovery():
            with shared.slots() as granted:  # waits for a library to end
                waited.append(granted)

        thread = threading.Thread(target=discovery)
        thread.start()
        thread.join(0.2)
        assert thread.is_alive() and not waited
        calls.release("c")
        thread.join(WAIT)
        assert waited == [1]
        calls.release(*"abd")
        assert [future.result(WAIT) for future in futures] == list("abcd")


class Inline:
    """An executor that runs each call inside ``submit``, as the job tests' fake pool does."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def submit(self, function, *args):
        future = Future()
        future.set_result(function(*args))
        return future


@pytest.mark.parametrize("pool", [Inline(), Inline], ids=["one executor", "one per call"])
def test_a_synchronous_pool_does_not_recurse(machine, pool):
    """Each call starts from the budget's loop, not from the previous call's callback."""
    shared, count = budget_module.Budget(2), 3000
    with shared.gate(pool) as gate:
        futures = [gate.submit(int, index) for index in range(count)]
        assert [future.result(WAIT) for future in futures] == list(range(count))


def test_a_gate_that_makes_executors_closes_each_before_its_slot_is_free(machine):
    """One executor per call, never more open than the budget has slots, none left open."""
    lock, counts = threading.Lock(), {"open": 0, "most": 0, "made": 0}

    class Own(ThreadPoolExecutor):
        def __init__(self):
            super().__init__(1)
            with lock:
                counts["made"] += 1
                counts["open"] += 1
                counts["most"] = max(counts["most"], counts["open"])

        def __exit__(self, *details):
            closed = super().__exit__(*details)
            with lock:
                counts["open"] -= 1
            return closed

    shared = budget_module.Budget(3)
    with shared.gate(Own) as pool:
        futures = [pool.submit(time.sleep, 0.01) for _ in range(12)]
        assert [future.result(WAIT) for future in futures] == [None] * 12
    assert counts == {"open": 0, "most": 3, "made": 12}
    with shared.slots() as free:
        assert free == 3


def test_leaving_a_gate_that_makes_executors_waits_for_the_running_calls(machine):
    calls, shared = Calls(), budget_module.Budget(1)
    closed = []

    class Own(ThreadPoolExecutor):
        def __exit__(self, *details):
            super().__exit__(*details)
            closed.append(True)

    def leave():
        with shared.gate(lambda: Own(1)) as pool:
            pool.submit(calls.run, "running")
            calls.wait_started(1)

    thread = threading.Thread(target=leave)
    thread.start()
    calls.wait_started(1)
    thread.join(0.2)
    assert thread.is_alive() and not closed  # the block does not end under a running call
    calls.release("running")
    thread.join(WAIT)
    assert not thread.is_alive() and closed == [True]


# --- worker processes --------------------------------------------------------------------


def _pool(shared, workers=1):
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        **shared.pool_options(),
    )


def _started():
    """A worker's thread variables as it was started with."""
    names = [name.encode() for name in budget_module.THREAD_VARIABLES]
    pairs = (item.partition(b"=") for item in Path("/proc/self/environ").read_bytes().split(b"\0"))
    return {name.decode(): value.decode() for name, _, value in pairs if name in names}


def _running():
    """A worker's thread variables as it runs, and whether it has the build-check slots."""
    running = {name: os.environ.get(name) for name in budget_module.THREAD_VARIABLES}
    return running, budget_module._WORKER["build_checks"] is not None


def _environment():
    """A worker's thread variables as it was started with, and as it runs."""
    return (_started(), *_running())


def _solve():
    """The threads of this process before and after a minimum-cover solve, and its record."""
    import warnings

    import numpy as np
    from kintsugi.advisor.zeroshot import select

    before = len(os.listdir("/proc/self/task"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = select.minimum_cover(np.eye(10), 0.5)
    return before, len(os.listdir("/proc/self/task")), found


def _check(directory, count, hold, together=1):
    """One build check's (start, end), entered once ``count`` workers are waiting for it and
    left ``hold`` seconds after ``together`` checks are inside at once (half of ``WAIT`` at
    most, so that checks made to take turns still end and are seen not to overlap)."""
    directory = Path(directory)
    (directory / f"ready-{os.getpid()}").touch()
    deadline = time.monotonic() + WAIT
    while len(list(directory.glob("ready-*"))) < count and time.monotonic() < deadline:
        time.sleep(0.01)
    with budget_module.build_check_slot():
        started = time.monotonic()
        (directory / f"inside-{os.getpid()}").touch()
        deadline = started + WAIT / 2
        while len(list(directory.glob("inside-*"))) < together and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(hold)
        return started, time.monotonic()


def _check_and_die(directory):
    """Take the build-check slot, wait until another worker is waiting for it, and die."""
    directory = Path(directory)
    with budget_module.build_check_slot():
        (directory / "held").touch()
        deadline = time.monotonic() + WAIT
        while not list(directory.glob("ready-*")) and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.3)  # time for the other worker to block on the slot
        os._exit(70)


def _exit_or_return(dies, value):
    if dies:
        os._exit(70)
    time.sleep(0.05)
    return value


def _present(directory, pattern):
    deadline = time.monotonic() + WAIT
    while not list(Path(directory).glob(pattern)):
        assert time.monotonic() < deadline, f"{pattern} never appeared"
        time.sleep(0.01)


@needs_environ
def test_a_worker_inherits_the_limits_of_a_process_that_set_them(machine, monkeypatch):
    """The server and the driver CLI limit their own environment at start. A worker spawned
    after that has one thread per math library from its first instruction."""
    for name in budget_module.THREAD_VARIABLES:
        monkeypatch.setenv(name, "1")
    shared = budget_module.Budget(2)
    with shared.gate(lambda: _pool(shared)) as pool:
        started, running, throttled = pool.submit(_environment).result(WAIT)
    assert started == LIMITED == running and throttled


@needs_environ
def test_spawning_workers_never_changes_this_process_environment(machine, monkeypatch):
    """A caller that did not limit itself keeps its settings at every moment. A subprocess an
    unrelated thread starts while workers are spawned sees them. The workers limit themselves."""
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    seen, done = [], threading.Event()

    def unrelated():
        while not done.is_set():
            child = subprocess.run(["printenv", "OMP_NUM_THREADS"], capture_output=True, text=True)
            seen.append(child.stdout.strip())

    thread = threading.Thread(target=unrelated)
    thread.start()
    try:
        shared = budget_module.Budget(2)
        with shared.gate(lambda: _pool(shared)) as pool:
            futures = [pool.submit(_environment) for _ in range(6)]
            found = [future.result(WAIT) for future in futures]
    finally:
        done.set()
        thread.join(WAIT)
    assert seen and set(seen) == {"7"}
    assert os.environ["OMP_NUM_THREADS"] == "7" and "OPENBLAS_NUM_THREADS" not in os.environ
    for started, running, throttled in found:
        assert started.get("OMP_NUM_THREADS") == "7"  # inherited as it is
        assert running == LIMITED and throttled  # limited by the worker's initializer


@needs_tasks
def test_the_solver_stays_on_one_thread_in_a_worker(machine, monkeypatch):
    """HiGHS starts a thread for every other CPU unless told otherwise; a worker has one CPU."""
    pytest.importorskip("scipy")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    shared = budget_module.Budget(1)
    with shared.gate(lambda: _pool(shared)) as pool:
        before, after, found = pool.submit(_solve).result(WAIT)
    assert (before, after) == (1, 1)
    assert found == {
        "floor": 0.5,
        "sizes": 10,
        "unreachable_sizes": 0,
        "lp_lower_bound": 10.0,
        "lp_lower_bound_kernels": 10,
        "integer_kernels": 10,
        "integer_status": "optimal",
        "integer_bound": 10.0,
        "integer_gap": 0.0,
    }


ENTRY = """
import os, sys
from kintsugi.advisor.zeroshot import driver
from kintsugi.mcp import server

def report(*_, **__):
    print("threads", os.environ.get("OPENBLAS_NUM_THREADS"), file=sys.stderr)
    raise SystemExit(7)

driver.build_all = report
server.Server.serve = report
sys.exit({call})
"""


@pytest.mark.parametrize(
    "call, threads",
    [
        ("driver.main(['--arch', 'gfxX', '--out', 'cli'])", "1"),
        ("server.main(['--work-dir', 'free', '--no-existing-logic', '--no-require-masks'])", "1"),
        ("server.main(['--work-dir', 'plain'])", "None"),  # reads the logic tree, so left alone
    ],
)
def test_the_entry_points_limit_their_own_threads(tmp_path, call, threads):
    """The driver CLI and a library-free server set the limits once, at start, for themselves
    and every worker and tool they start."""
    environ = {k: v for k, v in os.environ.items() if k not in budget_module.THREAD_VARIABLES}
    # The child starts in an empty directory. Without a PYTHONPATH of its own it gets this
    # process's import path.
    environ.setdefault("PYTHONPATH", os.pathsep.join(path for path in sys.path if path))
    done = subprocess.run(
        [sys.executable, "-c", ENTRY.format(call=call)],
        cwd=tmp_path,
        env=environ,
        capture_output=True,
        text=True,
        timeout=WAIT,
    )
    assert done.returncode == 7, done.stderr[-2000:]
    assert f"threads {threads}" in done.stderr


def test_a_worker_that_dies_fails_its_pools_calls_and_frees_every_slot(machine):
    """One executor for every call. It tells the gate about the death from a callback it runs
    under its own lock; the calls still waiting must then be refused, not left waiting."""
    shared = budget_module.Budget(2)
    with _pool(shared, 2) as processes, shared.gate(processes) as pool:
        futures = [pool.submit(_exit_or_return, index == 1, index) for index in range(8)]
        outcomes = [future.exception(WAIT) for future in futures]
        late = pool.submit(_exit_or_return, False, 8)  # the pool is already broken
        assert isinstance(late.exception(WAIT), BrokenProcessPool)
    assert isinstance(outcomes[1], BrokenProcessPool)
    for index, (future, outcome) in enumerate(zip(futures, outcomes)):
        assert isinstance(outcome, BrokenProcessPool) or future.result() == index
    with shared.slots() as free:
        assert free == 2


def test_a_worker_that_dies_fails_only_its_own_call(machine):
    """With one executor per call, as a build runs its libraries, the others are not touched."""
    shared = budget_module.Budget(2)
    with shared.gate(lambda: _pool(shared)) as pool:
        futures = [pool.submit(_exit_or_return, index in (1, 4), index) for index in range(8)]
        outcomes = [future.exception(WAIT) for future in futures]
    assert [index for index, outcome in enumerate(outcomes) if outcome is not None] == [1, 4]
    assert all(isinstance(outcomes[index], BrokenProcessPool) for index in (1, 4))
    assert [future.result() for future in futures if not future.exception()] == [0, 2, 3, 5, 6, 7]
    with shared.slots() as free:
        assert free == 2


def _most_at_once(intervals):
    events = sorted([(start, 1) for start, _ in intervals] + [(end, -1) for _, end in intervals])
    running = most = 0
    for _, change in events:
        running += change
        most = max(most, running)
    return most


@pytest.mark.parametrize(
    "cpus_per_check, most, memfd",
    [
        pytest.param(
            budget_module.BUILD_CHECK_CPUS, 1, True, id=f"{budget_module.BUILD_CHECK_CPUS}-1"
        ),
        pytest.param(1, 4, True, id="1-4"),
        # Without memfd_create the slots are bytes of an unnamed temporary file.
        pytest.param(
            budget_module.BUILD_CHECK_CPUS,
            1,
            False,
            id=f"{budget_module.BUILD_CHECK_CPUS}-1-temporary-file",
        ),
    ],
)
def test_build_checks_wait_their_turn_and_all_run(
    machine, monkeypatch, tmp_path, cpus_per_check, most, memfd
):
    monkeypatch.setattr(budget_module, "BUILD_CHECK_CPUS", cpus_per_check)
    if not memfd:
        monkeypatch.delattr(os, "memfd_create", raising=False)
    shared = budget_module.Budget(4)
    assert shared.record["build_checks"] == most
    with shared.gate(lambda: _pool(shared)) as pool:
        futures = [pool.submit(_check, str(tmp_path), 4, 0.3, most) for _ in range(4)]
        intervals = [future.result(WAIT) for future in futures]
    assert len(intervals) == 4  # none skipped
    # Four checks become ready together and each stays until ``most`` are inside, so the
    # throttle decides how many overlap.
    assert _most_at_once(intervals) == most


def test_a_slow_build_check_keeps_the_others_waiting(machine, tmp_path):
    """However long the holder takes, nobody enters beside it."""
    shared = budget_module.Budget(4)
    with shared.gate(lambda: _pool(shared)) as pool:
        slow = pool.submit(_check, str(tmp_path), 1, 2.0)
        _present(tmp_path, "ready-*")
        quick = [pool.submit(_check, str(tmp_path), 1, 0.01) for _ in range(3)]
        intervals = [future.result(WAIT) for future in [slow, *quick]]
    assert _most_at_once(intervals) == 1
    assert all(start >= intervals[0][1] for start, _ in intervals[1:])


def test_a_worker_that_dies_in_a_build_check_frees_the_slot(machine, tmp_path):
    """The slot of a dead holder goes to the worker that was waiting for it, and stays usable."""
    shared = budget_module.Budget(2)
    assert shared.record["build_checks"] == 1
    with shared.gate(lambda: _pool(shared)) as pool:
        holder = pool.submit(_check_and_die, str(tmp_path))
        _present(tmp_path, "held")
        waiting = pool.submit(_check, str(tmp_path), 1, 0.01)
        assert isinstance(holder.exception(WAIT), BrokenProcessPool)
        started, ended = waiting.result(WAIT)
        later = pool.submit(_check, str(tmp_path), 1, 0.01).result(WAIT)
    assert started <= ended <= later[0]


def test_a_build_check_runs_at_once_in_a_process_no_budget_started(monkeypatch, tmp_path):
    assert budget_module._WORKER["build_checks"] is None
    ran = []
    with budget_module.build_check_slot():
        ran.append(True)
    assert ran
    # The product's own check, with no slot to wait for, runs once and reports its verdict.
    commands = []

    def run(command, **_):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, "Keep 2 solutions\nReject 0 solutions\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    found = oracle.logic_check(tmp_path / "x.yaml", ARCH)
    assert (found["status"], found["keep"], found["reject"]) == ("accepted", 2, 0)
    assert len(commands) == 1 and str(tmp_path / "x.yaml") in commands[0]


def test_the_logic_check_holds_a_build_check_slot_while_it_runs(monkeypatch, tmp_path):
    class Slots:
        held = False

        @contextlib.contextmanager
        def slot(self):
            self.held = True
            try:
                yield
            finally:
                self.held = False

    slots = Slots()
    monkeypatch.setitem(budget_module._WORKER, "build_checks", slots)

    def run(command, **_):
        assert slots.held, "the check ran without its slot"
        return subprocess.CompletedProcess(command, 0, "Keep 2 solutions\nReject 0 solutions\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    found = oracle.logic_check(tmp_path / "x.yaml", ARCH)
    assert (found["status"], found["keep"], found["reject"]) == ("accepted", 2, 0)
    assert not slots.held


# --- jobs --------------------------------------------------------------------------------

LABELS = ("a", "b", "c")


def install(monkeypatch, pool, labels=LABELS, modelled=()):
    """The job fakes with ``pool`` as the driver's pool; ``modelled`` labels get
    matrix-instruction libraries. The owners of the axes are cleared so that an earlier test's
    owners do not have the fake forms probed again."""
    fakes.install(monkeypatch, labels=labels)
    monkeypatch.setattr(coverage, "_VARIANT_OWNERS", {})
    for row in coverage._MATRIX[ARCH]:
        for verdict in row["layouts"].values():
            verdict["ranked_by_origami"] = row["type"] in modelled
    monkeypatch.setattr(driver, "ProcessPoolExecutor", pool)


def threads(calls=None, delay=lambda label, layout: 0.0):
    """A pool of threads that runs the fake worker, ``delay`` seconds late."""
    work = fakes.worker()

    def run(arch, label, layout, *rest):
        if calls is not None:
            calls.release((label, layout))
            calls.run((label, layout), True)
        time.sleep(delay(label, layout))
        return work(arch, label, layout, *rest)

    class Threads(ThreadPoolExecutor):
        def __init__(self, max_workers=None, **_):
            super().__init__(max_workers)

        def submit(self, function, *args):
            return super().submit(run, *args)

    return Threads


def build(directory, **options):
    with fakes.session(directory):
        return driver.build_all(
            ARCH,
            directory / "job",
            progress=lambda _m: None,
            attestation=lambda: GUARDED,
            **options,
        )


def job_stages(timing):
    """A job's or a library's stage record as two worker counts must agree on it. It holds
    ``stage_facts`` and, beside it, the processes each stage and the whole run started. The
    synthesis stage of a job runs as many workers at once as the job has, so that one count is
    left out."""
    found = stage_facts(timing)
    for stage in found["stages"]:
        if stage["stage"] == "synthesis":
            del stage["workers"]
    found["processes_started"] = [
        *((stage["stage"], stage["processes_started"]) for stage in timing["stages"]),
        ("total", timing["total"]["processes_started"]),
    ]
    return found


def comparable(result, root):
    """A job without what two runs of one request may differ in. That is the worker count, the
    budget, the elapsed time and what the stage timing measures, the hashes of the records and
    audits the workers wrote, which name the job directory and the worker's process (``sealed``
    checks them against the files), and the freeze digest, which covers the job record."""
    job = json.loads(json.dumps(result, default=str).replace(str(root), "ROOT"))
    for name in ("workers", "cpu_budget", "elapsed_s"):
        del job[name]
    job["timing"] = job_stages(job["timing"])
    job["written"] = {
        name: sha256 if name.endswith(".yaml") else "names its job directory and process"
        for name, sha256 in job["written"].items()
    }
    if "freeze" in job:
        del job["freeze"]["digest"]
    return job


def sealed(result, directory, withdrawn=False):
    """Check that every hash the job reports, and has in its record, is the hash of the file
    its worker wrote, and return how many it reports. The logic files of a ``withdrawn`` job
    have left their place."""
    saved = json.loads((directory / "job" / "zero-shot-job.json").read_text())
    assert saved["written"] == result["written"]
    for name, sha256 in result["written"].items():
        path = directory / "job" / name
        if withdrawn and name.endswith(".yaml"):
            assert not path.exists(), name
        else:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256, name
    return len(result["written"])


def files(directory, processes=False):
    """Every file a job wrote, by relative path, in a comparable form. The job record is as
    ``comparable`` gives it and, for workers in ``processes`` of their own, records and audits
    are without the process id. The freeze's own two files hash the job record and are left
    out."""
    found = {}
    for path in sorted((directory / "job").rglob("*")):
        name = str(path.relative_to(directory))
        if not path.is_file() or path.name in ("freeze.json", "FROZEN"):
            continue
        text = path.read_text().replace(str(directory), "ROOT")
        if path.name == "zero-shot-job.json":
            found[name] = comparable(json.loads(text), "ROOT")
        elif path.suffix == ".json":
            content = json.loads(text)
            if processes and path.parent.name == "audit":
                del content["pid"]
            elif processes and path.name.startswith("record_"):
                del content["file_read_audit"]["pid"]
            found[name] = content
        else:
            found[name] = text
    return found


def test_a_job_is_the_same_for_any_worker_count_and_completion_order(
    tmp_path, monkeypatch, machine
):
    planned = [(label, layout) for label in LABELS for layout in coverage.LAYOUTS]
    late = {task: 0.002 * (len(planned) - index) for index, task in enumerate(planned)}
    jobs = {}
    for name, workers, delay in (
        ("one", 1, lambda *task: 0.0),
        ("three", 3, lambda *task: late[task]),  # the last planned finishes first
        ("eight", 8, lambda *task: late[task]),
        ("default", None, lambda *task: 0.002 * (hash(task) % 7)),
    ):
        install(monkeypatch, threads(delay=delay), modelled=("b",))
        (tmp_path / name).mkdir()
        result = build(tmp_path / name, workers=workers)
        assert result["verdict"]["status"] == "checks_passed", result["verdict"]
        assert result["workers"] == min(len(planned), workers or 8)
        assert [(row["type"], row["layout"]) for row in result["libraries"]] == planned
        assert sealed(result, tmp_path / name) == 3 * len(planned)  # record, audit, library
        jobs[name] = (comparable(result, tmp_path / name), files(tmp_path / name))
    assert len(jobs["one"][1]) > 2 * len(planned)  # records, audits, libraries, scope, job
    for name in ("three", "eight", "default"):
        assert jobs[name] == jobs["one"], name


def test_a_job_starts_the_longest_libraries_first_and_lists_them_as_planned(
    tmp_path, monkeypatch, machine
):
    calls = Calls()
    install(monkeypatch, threads(calls), modelled=("b", "c"))
    result = build(tmp_path, workers=1)
    layouts = list(coverage.LAYOUTS)
    assert calls.started == [(label, layout) for label in "bca" for layout in layouts]
    assert [(row["type"], row["layout"]) for row in result["libraries"]] == [
        (label, layout) for label in "abc" for layout in layouts
    ]
    assert calls.peak == 1


def test_a_job_records_its_budget(tmp_path, monkeypatch, machine):
    install(monkeypatch, threads())
    result = build(tmp_path, workers=3)
    assert result["workers"] == 3
    assert result["cpu_budget"]["cpus"] == 3 and result["cpu_budget"]["bound_by"] == "operator"
    assert result["cpu_budget"]["limits"] == {
        "available": 8,
        "slurm": None,
        "operator": 3,
        "memory": 2048,
        "files": None,
    }
    assert result["cpu_budget"]["threads_per_worker"] == 1
    assert result["cpu_budget"]["build_checks"] == 1
    saved = json.loads((tmp_path / "job" / "zero-shot-job.json").read_text())
    assert saved["cpu_budget"] == result["cpu_budget"]


def test_builds_of_one_process_share_one_budget(tmp_path, monkeypatch, machine):
    """Two builds at once on a 2-slot budget. Never more than two libraries run, and the
    second build gets a slot as soon as the first frees one."""
    calls, shared = Calls(), budget_module.Budget(2)
    work = fakes.worker()

    def run(arch, label, layout, out_dir, *rest):
        record = work(arch, label, layout, out_dir, *rest)
        return calls.run((Path(out_dir).parent.name, label, layout), record)

    class Threads(ThreadPoolExecutor):
        def __init__(self, max_workers=None, **_):
            super().__init__(max_workers)

        def submit(self, function, *args):
            return super().submit(run, *args)

    install(monkeypatch, Threads, labels=("a", "b"))
    results = {}

    def job(name):
        (tmp_path / name).mkdir()
        results[name] = driver.build_all(
            ARCH,
            tmp_path / name / "job",
            budget=shared,
            progress=lambda _m: None,
            attestation=lambda: GUARDED,
        )

    with fakes.session(tmp_path):
        first = threading.Thread(target=job, args=("first",))
        first.start()
        calls.wait_started(2)
        second = threading.Thread(target=job, args=("second",))
        second.start()
        deadline = time.monotonic() + WAIT
        while len(shared._claims) < 2:  # the second build is waiting for a slot
            assert time.monotonic() < deadline
            time.sleep(0.005)
        calls.release(calls.started[0])
        assert calls.wait_started(3)[2][0] == "second"
        for index in range(3, 16):
            calls.release(*calls.wait_started(index))
        calls.release(*calls.wait_started(16))
        first.join(WAIT)
        second.join(WAIT)
    assert calls.peak == 2 and len(calls.started) == 16
    for name in ("first", "second"):
        assert results[name]["verdict"]["status"] == "checks_passed", results[name]["verdict"]
        assert results[name]["cpu_budget"]["cpus"] == 2 and results[name]["workers"] == 2


def stub_worker(arch, label, layout, out_dir, deny, options):
    """A library worker for real worker processes. It returns the fake's record and leaves a
    note of the thread variables it was started with (None without /proc) and runs with, of
    when it ran, and of the library it wrote, hashed here. The worker of the library ``DIES``
    names dies; the others end once ``TOGETHER`` of them have begun (after ``WAIT`` at most, so
    that workers made to take turns still end and are seen not to overlap)."""
    if os.environ.get(DIES) == f"{label}/{layout}":
        os._exit(70)
    directory, began = Path(out_dir).parent, time.monotonic()
    (directory / f"began-{os.getpid()}").touch()
    together, deadline = int(os.environ.get(TOGETHER, "1")), began + WAIT
    while len(list(directory.glob("began-*"))) < together and time.monotonic() < deadline:
        time.sleep(0.01)
    record = fakes.worker()(arch, label, layout, out_dir, deny, options)
    time.sleep(0.05)
    running, throttled = _running()
    logic = Path(record["logic_file"])
    note = {
        "pid": os.getpid(),
        "started": _started() if Path("/proc/self/environ").exists() else None,
        "running": running,
        "throttled": throttled,
        "ran": [began, time.monotonic()],
        "library": [
            logic.relative_to(out_dir).as_posix(),
            hashlib.sha256(logic.read_bytes()).hexdigest(),
        ],
    }
    (directory / f"worker-{label}-{layout}.json").write_text(json.dumps(note))
    return record


@needs_environ
def test_a_job_on_real_worker_processes_is_the_same_for_one_and_three(
    tmp_path, monkeypatch, machine
):
    """A caller that left its threads alone, and one that limited them as the driver CLI and
    a library-free server do at start. Each worker starts with the caller's variables, runs
    limited either way, and the job is the same."""
    install(monkeypatch, ProcessPoolExecutor, labels=("a", "b"))
    monkeypatch.setattr(driver, "_worker", stub_worker)
    for variable in budget_module.THREAD_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    jobs = {}
    for name, workers, limited in (
        ("one", 1, False),
        ("three", 3, False),
        ("one limited", 1, True),
        ("three limited", 3, True),
    ):
        if limited:
            for variable in budget_module.THREAD_VARIABLES:
                monkeypatch.setenv(variable, "7")  # undone after the test
            budget_module.limit_threads()
        monkeypatch.setenv(TOGETHER, str(workers))
        (tmp_path / name).mkdir()
        result = build(tmp_path / name, workers=workers)
        assert result["verdict"]["status"] == "checks_passed", result["verdict"]
        notes = [json.loads(path.read_text()) for path in (tmp_path / name).glob("worker-*.json")]
        # Every library has a worker process of its own, none of them this one.
        assert len({note["pid"] for note in notes} - {os.getpid()}) == len(notes) == 8
        assert all(note["running"] == LIMITED and note["throttled"] for note in notes)
        inherited = LIMITED if limited else {"OMP_NUM_THREADS": "7"}
        assert all(note["started"] == inherited for note in notes)
        # The first ``workers`` of them stayed until all had begun, so as many ran at once as
        # the job has workers, and never more.
        assert _most_at_once([note["ran"] for note in notes]) == workers
        assert sealed(result, tmp_path / name) == 3 * len(notes)
        synthesis = next(s for s in result["timing"]["stages"] if s["stage"] == "synthesis")
        assert synthesis["libraries"] == 8 and synthesis["workers"] == workers
        counted = stages_module.launched() is not None  # not before Python 3.12
        assert synthesis["processes_started"] == (8 if counted else None)
        jobs[name] = (comparable(result, tmp_path / name), files(tmp_path / name, processes=True))
    for name in ("three", "one limited", "three limited"):
        assert jobs[name] == jobs["one"], name


def test_a_worker_that_dies_fails_its_own_library_for_any_worker_count(
    tmp_path, monkeypatch, machine
):
    """The dead worker's library is the one failure, at one worker and at four. The job, which
    withdraws every library for the missing audit, is the same."""
    install(monkeypatch, ProcessPoolExecutor, labels=("a", "b"))
    monkeypatch.setattr(driver, "_worker", stub_worker)
    monkeypatch.setenv(DIES, "a/NT")
    planned = [(label, layout) for label in ("a", "b") for layout in coverage.LAYOUTS]
    jobs = {}
    for name, workers in (("one", 1), ("four", 4)):
        (tmp_path / name).mkdir()
        result = build(tmp_path / name, workers=workers)
        errors = [(row["type"], row["layout"], row["error"]) for row in result["libraries"]]
        failed = [found for found in errors if found[2]]
        assert [found[:2] for found in failed] == [("a", "NT")], errors
        assert failed[0][2].startswith("worker: BrokenProcessPool")
        assert len(list((tmp_path / name).glob("worker-*.json"))) == 7  # the others all ran
        # The seven report their record, audit and library; the dead worker reports nothing.
        assert sealed(result, tmp_path / name, withdrawn=True) == 3 * 7
        survivors = [task for task in planned if task != ("a", "NT")]
        assert set(result["written"]) == {
            found
            for label, layout in survivors
            for found in (
                f"{label}/record_{layout}.json",
                f"audit/{label}_{layout}.json",
                f"{label}/{ARCH}_{layout}.yaml",
            )
        }
        # Each library's hash is the one its worker took of the file before it was withdrawn.
        notes = [json.loads(path.read_text()) for path in (tmp_path / name).glob("worker-*.json")]
        libraries = {
            found: sha256 for found, sha256 in result["written"].items() if "yaml" in found
        }
        assert libraries == dict(note["library"] for note in notes) and len(libraries) == 7
        # The records and audits of the seven, the scope and the job record, as files.
        documents = files(tmp_path / name, processes=True)
        documents = {found: text for found, text in documents.items() if found.endswith(".json")}
        reported = {f"job/{found}" for found in result["written"] if found.endswith(".json")}
        assert set(documents) == reported | {"job/scope.json", "job/zero-shot-job.json"}
        assert documents["job/scope.json"] == result["scope"]
        jobs[name] = (comparable(result, tmp_path / name), documents)
    assert jobs["four"] == jobs["one"]


def test_live_worker_processes_never_outnumber_the_slots_of_overlapping_builds(
    tmp_path, monkeypatch, machine
):
    """Two builds at once on two slots. A worker's memory is its slot's until it has exited."""
    install(monkeypatch, ProcessPoolExecutor, labels=("a", "b"))
    monkeypatch.setattr(driver, "_worker", stub_worker)
    shared, results, most, done = budget_module.Budget(2), {}, [0], threading.Event()
    assert not multiprocessing.active_children()

    def sample():
        while not done.is_set():
            most[0] = max(most[0], len(multiprocessing.active_children()))
            time.sleep(0.002)

    def job(name):
        (tmp_path / name).mkdir()
        results[name] = driver.build_all(
            ARCH,
            tmp_path / name / "job",
            budget=shared,
            progress=lambda _m: None,
            attestation=lambda: GUARDED,
        )

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        with fakes.session(tmp_path):
            jobs = [threading.Thread(target=job, args=(name,)) for name in ("first", "second")]
            for thread in jobs:
                thread.start()
            for thread in jobs:
                thread.join(2 * WAIT)
    finally:
        done.set()
        sampler.join(WAIT)
    assert most[0] == 2
    assert not multiprocessing.active_children()
    for name in ("first", "second"):
        assert results[name]["verdict"]["status"] == "checks_passed", results[name]["verdict"]


# --- the server --------------------------------------------------------------------------


def test_the_server_option_is_the_operators(monkeypatch, capsys, machine):
    assert server_module.arguments([]).cpu_budget is None
    assert server_module.arguments(["--cpu-budget", "6"]).cpu_budget == 6
    for bad in ("0", "-3", "many"):
        with pytest.raises(SystemExit):
            server_module.arguments(["--cpu-budget", bad])
    assert "--cpu-budget" in capsys.readouterr().err
    monkeypatch.setenv(budget_module.WORKER_MEMORY_VARIABLE, "0")
    with pytest.raises(SystemExit):
        server_module.arguments([])
    assert budget_module.WORKER_MEMORY_VARIABLE in capsys.readouterr().err
    # Each refusal is in its own words, since the usage text names the option whatever was wrong.
    monkeypatch.delenv(budget_module.WORKER_MEMORY_VARIABLE)
    with pytest.raises(SystemExit):
        server_module.arguments(["--cpu-budget", "0"])
    assert "error: --cpu-budget must be a positive integer" in capsys.readouterr().err
    monkeypatch.setenv(budget_module.LIMIT_VARIABLE, "many")
    with pytest.raises(SystemExit):
        server_module.arguments([])
    refused = f"error: {budget_module.LIMIT_VARIABLE} must be a positive integer, not 'many'"
    assert refused in capsys.readouterr().err


def test_a_bad_setting_stops_a_build_before_anything_is_written(tmp_path, monkeypatch, machine):
    install(monkeypatch, threads())
    monkeypatch.setattr(coverage, "matrix", lambda *_: pytest.fail("discovery ran"))
    for bad in ({"workers": -1}, {"environ": "0"}):
        if "environ" in bad:
            monkeypatch.setenv(budget_module.LIMIT_VARIABLE, bad.pop("environ"))
        with pytest.raises(ValueError, match="positive integer"):
            driver.build_all(ARCH, tmp_path / "job", **bad)
    assert not (tmp_path / "job").exists()


def test_every_build_of_a_server_draws_on_its_budget(tmp_path, monkeypatch, machine):
    install(monkeypatch, threads())
    seen = []
    real = driver.build_all
    monkeypatch.setattr(
        driver, "build_all", lambda *a, **k: seen.append(k["budget"]) or real(*a, **k)
    )
    request = {
        "description": f"an Origami library of every data type for {ARCH}",
        "wait_seconds": WAIT,
    }
    with fakes.session(tmp_path):
        server = fakes.server(tmp_path, cpu_budget=2)
        jobs = [server.handlers.call("kintsugi_build_library", dict(request)) for _ in range(2)]
    assert seen == [server.budget, server.budget] and server.budget.cpus == 2
    for job in jobs:
        assert job["state"] == "succeeded", job
        assert job["result"]["cpu_budget"]["limits"]["operator"] == 2
        assert job["result"]["workers"] == 2
