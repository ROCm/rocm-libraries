# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Per-stage time, CPU, memory and process records of a zero-shot build (``kintsugi.stages/1``).

A ``Stages`` recorder splits a run into consecutive laps. ``lap(name)`` ends the open stage and
starts the next, ``close()`` ends the last one, ``record()`` returns the list. Each stage holds:

- ``wall_s`` is the elapsed time on the monotonic clock;
- ``cpu_s`` is the user and system CPU of this process, every thread included;
- ``thread_cpu_s`` is the CPU of the thread that recorded the stage;
- ``children_cpu_s`` is the CPU of descendant processes that ended and were waited for in the
  stage;
- ``peak_rss_mb`` and ``children_peak_rss_mb`` are the largest resident set of this process, and
  of any waited-for descendant, so far (the kernel keeps no per-stage peak);
- ``processes_started`` counts the processes this process started with ``subprocess`` or
  ``multiprocessing`` (pool workers included), counted when the launch returns, so a launch
  that fails is not counted and a worker that dies later is;
- ``native_processes_started`` is always None. Processes that native code starts (rocisa's
  assembler runs) cannot be counted from inside the process; their CPU is in
  ``children_cpu_s`` once they are waited for;
- ``workers`` is the number of library or probe processes the stage may run at once (1 for a
  serial stage, and for a job's ``gate`` and ``freeze``, whose check processes are not counted);
- the change in each counter ``counting`` registered (for synthesis, generator derivations and
  scorer calls).

A measurement the platform cannot give is None. Those are the children and memory figures
without the ``resource`` module, and ``processes_started`` before Python 3.12 (it needs
``sys.monitoring``). Process-wide figures include every thread, so concurrent jobs in one
server share them.

``producer`` records what a result that is computed once and then reused cost where it was
computed; ``produced`` reports it to every run that used it.
"""

from __future__ import annotations

import functools
import importlib
import os
import sys
import threading
import time

try:
    import resource
except ImportError:  # not a POSIX system
    resource = None

SCHEMA = "kintsugi.stages/1"
# The standard library functions that return once a child process has started.
_LAUNCHERS = (
    ("subprocess", "Popen", "_execute_child"),
    ("multiprocessing.popen_fork", "Popen", "_launch"),
    ("multiprocessing.popen_spawn_posix", "Popen", "_launch"),
    ("multiprocessing.popen_forkserver", "Popen", "_launch"),
)
_STATE = {"watching": None, "launched": 0}
_PRODUCED = {}
_LOCK = threading.Lock()


def _watch():
    """Count each normal return of a launch function; False where that cannot be observed."""
    monitoring = getattr(sys, "monitoring", None)
    if monitoring is None:
        return False
    codes = set()
    for module, owner, name in _LAUNCHERS:
        try:
            codes.add(getattr(getattr(importlib.import_module(module), owner), name).__code__)
        except (ImportError, AttributeError):
            continue
    # 0, 1, 2 and 5 are the debugger's, coverage's, the profiler's and the optimizer's.
    tool = next((i for i in (4, 3) if monitoring.get_tool(i) is None), None)
    if tool is None or not codes:
        return False

    def returned(_code, _offset, _value):
        with _LOCK:
            _STATE["launched"] += 1

    monitoring.use_tool_id(tool, "kintsugi.stages")
    monitoring.register_callback(tool, monitoring.events.PY_RETURN, returned)
    for code in codes:
        monitoring.set_local_events(tool, code, monitoring.events.PY_RETURN)
    return True


def launched():
    """Processes this process has started with ``subprocess`` or ``multiprocessing`` since the
    first call, or None where launches cannot be observed."""
    with _LOCK:
        if _STATE["watching"] is None:
            _STATE["watching"] = _watch()
        return _STATE["launched"] if _STATE["watching"] else None


def cpus():
    """``{"machine", "affinity", "available"}``, which are the CPUs of the machine, the CPUs this
    process may run on and TensileLite's ``availableCPUCount`` (the affinity limited by the
    cgroup quota and ``KUBE_CPU_REQUEST``). None for a figure that cannot be read here."""
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    try:
        from tensilelite.Common.Parallel import availableCPUCount

        available = availableCPUCount()
    except ImportError:
        available = None
    return {"machine": os.cpu_count(), "affinity": affinity, "available": available}


def _snapshot(counters=None):
    found = {
        "t": time.monotonic(),
        "cpu": time.process_time(),
        "thread": time.thread_time(),
        "children": None,
        "rss": None,
        "children_rss": None,
        "launched": launched(),
        "counters": counters() if counters is not None else {},
    }
    if resource is not None:
        own = resource.getrusage(resource.RUSAGE_SELF)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        found.update(
            children=children.ru_utime + children.ru_stime,
            rss=own.ru_maxrss,
            children_rss=children.ru_maxrss,
        )
    return found


def _megabytes(kilobytes):
    if kilobytes is None:
        return None
    # ru_maxrss is in kilobytes on Linux, bytes on macOS
    return round(kilobytes / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def _change(start, end, places=3):
    return None if start is None or end is None else round(end - start, places)


def _span(start, end):
    return {
        "wall_s": _change(start["t"], end["t"]),
        "cpu_s": _change(start["cpu"], end["cpu"]),
        "thread_cpu_s": _change(start["thread"], end["thread"]),
        "children_cpu_s": _change(start["children"], end["children"]),
        "peak_rss_mb": _megabytes(end["rss"]),
        "children_peak_rss_mb": _megabytes(end["children_rss"]),
        "processes_started": _change(start["launched"], end["launched"], None),
        "native_processes_started": None,
        **{name: value - start["counters"].get(name, 0) for name, value in end["counters"].items()},
    }


class Stages:
    """Consecutive stages of one run, timed from construction; ``first`` names a stage that
    starts with it."""

    def __init__(self, first=None):
        self.start = _snapshot()
        self.stages = []
        self._open = None
        self._counters = None
        if first is not None:
            self._open = ({"stage": first, "workers": 1}, self.start)

    def counting(self, counters):
        """Record per stage the change of ``counters()``, a mapping of names to integers that
        only grow. A stage open when this is called counts from zero."""
        self._counters = counters

    def lap(self, name, *, workers=1, **facts):
        """End the open stage and start ``name``. ``facts`` (JSON values) are kept with it."""
        now = _snapshot(self._counters)
        self._end(now)
        self._open = (dict(stage=name, workers=workers, **facts), now)

    def note(self, **facts):
        """Add ``facts`` to the open stage (a count known only when it ends)."""
        if self._open is not None:
            self._open[0].update(facts)

    def close(self):
        """End the open stage, if any."""
        self._end(_snapshot(self._counters))

    def _end(self, now):
        if self._open is not None:
            entry, began = self._open
            self.stages.append({**entry, **_span(began, now)})
            self._open = None

    def elapsed(self):
        """Monotonic seconds since the recorder was created."""
        return round(time.monotonic() - self.start["t"], 3)

    def record(self):
        """The ``kintsugi.stages/1`` record, with the closed stages and the total since the
        start. The open stage, if any, is not included."""
        return {
            "schema": SCHEMA,
            "clock": "monotonic",
            "cpus": cpus(),
            "stages": [dict(entry) for entry in self.stages],
            "total": _span(self.start, _snapshot(self._counters)),
        }


def producer(function):
    """Decorate ``function(kind, key, compute, ...)``, which returns a result that is then
    reused. The wrapper records what the call cost, and whether ``compute`` ran or a stored
    result was read."""

    @functools.wraps(function)
    def run(kind, key, compute, *rest, **options):
        ran = []

        def computed():
            ran.append(True)
            return compute()

        recorder = Stages(kind)
        result = function(kind, key, computed, *rest, **options)
        recorder.close()
        cost = {k: v for k, v in recorder.stages[0].items() if k not in ("stage", "workers")}
        with _LOCK:
            _PRODUCED[kind, key] = (dict(cost, computed=bool(ran)), time.monotonic())
        return result

    return run


def produced(key, since=None):
    """``{kind: cost}`` of every result of ``key`` a ``producer`` recorded in this process.
    ``in_run`` is whether it was produced after the recorder ``since`` started; a result
    produced earlier (by another request of the same server) cost this run nothing."""
    with _LOCK:
        found = {kind: entry for (kind, owner), entry in _PRODUCED.items() if owner == key}
    return {
        kind: dict(cost, in_run=since is not None and at >= since.start["t"])
        for kind, (cost, at) in sorted(found.items())
    }
