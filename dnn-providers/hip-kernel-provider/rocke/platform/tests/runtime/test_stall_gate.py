# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Staged timing: one stalled event pair per call, as hipDNN's benchmark times.

The fake-gate tests need no GPU: they pin the order of one sample (arm, start
event, the call, stop event, release, wait) and what happens when the call
raises or the watchdog had to release the gate, and that no garbage
collection runs inside a sample. The last tests run on a GPU when there is
one: a real wait on a real stream, released by the host and, for a call that
blocks the host, by the watchdog.
"""

from __future__ import annotations

import gc
import weakref

import pytest
from rocke.runtime import hip_module
from rocke.runtime.stall_gate import (
    StallTimeout,
    time_launches_direct,
    time_launches_ext,
    time_launches_staged,
)
from rocke.tests.gpu import current_device_arch

_STREAM = 5


class _FakeEvent:
    def __init__(self, log, name):
        self._log = log
        self._name = name

    def record(self, stream):
        self._log.append(f"record:{self._name}")

    def synchronize(self):
        self._log.append(f"sync:{self._name}")

    def elapsed_to(self, other):
        return 2.0

    def destroy(self):
        self._log.append(f"destroy:{self._name}")


class _FakeRuntime:
    def __init__(self):
        self.log: list[str] = []
        self._events = 0

    def sync(self):
        self.log.append("device_sync")

    def wait_stream(self, stream):
        self.log.append("wait_stream")

    def event(self):
        self._events += 1
        return _FakeEvent(self.log, "start" if self._events == 1 else "stop")


class _FakeGate:
    def __init__(self, log, timeout_on=None):
        self._log = log
        self._arms = 0
        self._timeout_on = timeout_on

    def arm(self, stream):
        self._arms += 1
        self._log.append("arm")

    def release(self):
        self._log.append("release")

    def timed_out(self):
        return self._arms == self._timeout_on

    def close(self):
        self._log.append("close")


def _fn(log, raise_on=None):
    calls = [0]

    def fn():
        calls[0] += 1
        log.append("fn")
        if calls[0] == raise_on:
            raise RuntimeError("launch failed")

    return fn


def test_every_call_is_its_own_stalled_sample():
    rt = _FakeRuntime()
    gate = _FakeGate(rt.log)
    out = time_launches_staged(
        _fn(rt.log), warmup=1, iters=2, stream=_STREAM, gate=gate, runtime=rt
    )
    one = ["arm", "record:start", "fn", "record:stop", "release", "sync:stop"]
    assert rt.log == ["device_sync"] + one * 3 + [
        "destroy:start",
        "destroy:stop",
        "wait_stream",
    ]
    # The warmup sample is discarded; a caller's gate is not closed.
    assert out == [2.0, 2.0]


def test_a_raise_releases_and_drains_before_it_propagates():
    rt = _FakeRuntime()
    gate = _FakeGate(rt.log)
    with pytest.raises(RuntimeError, match="launch failed"):
        time_launches_staged(
            _fn(rt.log, raise_on=2), warmup=0, iters=3, gate=gate, runtime=rt
        )
    tail = rt.log[rt.log.index("fn", rt.log.index("fn") + 1) :]
    assert tail[:3] == ["fn", "release", "device_sync"]
    assert "close" not in rt.log


def test_a_watchdog_release_invalidates_the_measurement():
    rt = _FakeRuntime()
    gate = _FakeGate(rt.log, timeout_on=2)
    with pytest.raises(StallTimeout):
        time_launches_staged(_fn(rt.log), warmup=0, iters=3, gate=gate, runtime=rt)
    assert rt.log.count("fn") == 2
    assert rt.log[-3:] == ["device_sync", "destroy:start", "destroy:stop"]


class _Cycle:
    """An object that only the cyclic garbage collector can free."""

    def __init__(self):
        self.itself = self


def test_no_automatic_collection_runs_inside_a_sample():
    """A collection that frees device memory inside a sample would block the
    host on the stalled stream; garbage from before the call waits until the
    samples are over."""
    rt = _FakeRuntime()
    cycle = _Cycle()
    freed = weakref.ref(cycle)
    del cycle
    assert freed() is not None
    seen = []

    def fn():
        seen.append((freed() is not None, gc.isenabled()))

    time_launches_staged(fn, warmup=1, iters=2, gate=_FakeGate(rt.log), runtime=rt)
    assert seen == [(True, False)] * 3
    assert gc.isenabled()


@pytest.mark.parametrize("caller_enabled", [True, False])
def test_the_callers_collector_setting_survives_a_raise(caller_enabled):
    rt = _FakeRuntime()
    if not caller_enabled:
        gc.disable()
    try:
        with pytest.raises(RuntimeError, match="launch failed"):
            time_launches_staged(
                _fn(rt.log, raise_on=1),
                warmup=0,
                iters=1,
                gate=_FakeGate(rt.log),
                runtime=rt,
            )
        assert gc.isenabled() == caller_enabled
    finally:
        gc.enable()


# How many ``s_sleep 127`` the busy kernel runs. Each lasts about 64 * 127
# clocks, so even at 3 GHz the kernel runs for about 0.17 ms, many ticks of the
# GPU event timer. A kernel that does nothing can finish inside one tick, and
# its timed launch then reads 0.
_BUSY_KERNEL_SLEEPS = 64


def _busy_launch():
    """A launch factory for a kernel that sleeps for a measurable time on the
    current GPU (keywords go to ``prepare_launch``), or skip when there is no
    GPU or no kernel can be built."""
    import struct

    from rocke.runtime.hip_module import Runtime

    arch = current_device_arch()
    try:
        from rocke.runtime.comgr import build_hsaco_from_llvm_ir
    except Exception as e:  # noqa: BLE001  # pragma: no cover - environment dependent
        pytest.skip(f"comgr unavailable: {e}")
    ir = (
        'target triple = "amdgcn-amd-amdhsa"\n'
        "declare void @llvm.amdgcn.s.sleep(i32)\n"
        "define amdgpu_kernel void @busy(ptr addrspace(1) %p) {\n"
        "entry:\n"
        "  br label %sleep\n"
        "sleep:\n"
        "  %slept = phi i32 [ 0, %entry ], [ %next, %sleep ]\n"
        "  call void @llvm.amdgcn.s.sleep(i32 127)\n"
        "  %next = add i32 %slept, 1\n"
        f"  %done = icmp eq i32 %next, {_BUSY_KERNEL_SLEEPS}\n"
        "  br i1 %done, label %exit, label %sleep\n"
        "exit:\n"
        "  ret void\n"
        "}\n"
    )
    try:
        hsaco, _timings = build_hsaco_from_llvm_ir(ir, isa=f"amdgcn-amd-amdhsa--{arch}")
    except Exception as e:  # noqa: BLE001  # pragma: no cover - environment dependent
        pytest.skip(f"cannot build a kernel here: {e}")
    rt = Runtime()
    fn = rt.load_module(hsaco).get_function("busy")
    return rt, lambda **kw: rt.prepare_launch(
        fn, (1, 1, 1), (64, 1, 1), struct.pack("<Q", 0), **kw
    )


def test_direct_times_every_call_with_no_gate():
    """Same per-sample shape as staged timing, minus every gate step."""
    rt = _FakeRuntime()
    out = time_launches_direct(
        _fn(rt.log), warmup=1, iters=2, stream=_STREAM, runtime=rt
    )
    one = ["record:start", "fn", "record:stop", "sync:stop"]
    assert rt.log == ["device_sync"] + one * 3 + [
        "destroy:start",
        "destroy:stop",
        "wait_stream",
    ]
    assert out == [2.0, 2.0]


def test_direct_a_raise_drains_before_it_propagates():
    rt = _FakeRuntime()
    with pytest.raises(RuntimeError, match="launch failed"):
        time_launches_direct(_fn(rt.log, raise_on=2), warmup=0, iters=3, runtime=rt)
    assert rt.log[-3:] == ["device_sync", "destroy:start", "destroy:stop"]


def test_ext_binds_once_and_times_every_call_with_no_marker_packets():
    """The events ride on the launch itself: no record, one wait per sample."""
    rt = _FakeRuntime()
    bound = []

    def bind(start, stop):
        bound.append((start, stop))
        return _fn(rt.log)

    out = time_launches_ext(bind, warmup=1, iters=2, stream=_STREAM, runtime=rt)
    assert len(bound) == 1
    one = ["fn", "sync:stop"]
    assert rt.log == ["device_sync"] + one * 3 + [
        "destroy:start",
        "destroy:stop",
        "wait_stream",
    ]
    assert out == [2.0, 2.0]


def test_ext_a_raise_drains_before_it_propagates():
    rt = _FakeRuntime()
    with pytest.raises(RuntimeError, match="launch failed"):
        time_launches_ext(
            lambda start, stop: _fn(rt.log, raise_on=2),
            warmup=0,
            iters=3,
            runtime=rt,
        )
    assert rt.log[-3:] == ["device_sync", "destroy:start", "destroy:stop"]


class _HandleEvent:
    """An event whose handle ``prepare_launch`` passes on untouched."""

    def __init__(self):
        self.handle = hip_module._HipEventHandle(None)


def _runtime_recording_ext_launches(monkeypatch):
    """A bare :class:`Runtime` whose ``hipExtModuleLaunchKernel`` is a recorder."""
    launched = []
    monkeypatch.setattr(
        hip_module, "_hipExtModuleLaunchKernel", lambda *a: launched.append(a) or 0
    )
    monkeypatch.setattr(hip_module, "_check", lambda rc, name: None)
    return hip_module.Runtime.__new__(hip_module.Runtime), launched


def test_prepare_launch_with_events_enqueues_one_ext_launch(monkeypatch):
    rt, launched = _runtime_recording_ext_launches(monkeypatch)
    start, stop = _HandleEvent(), _HandleEvent()
    enqueue = rt.prepare_launch(
        object(),
        (2, 1, 1),
        (64, 1, 1),
        b"\x01\x02",
        stream=_STREAM,
        events=(start, stop),
    )
    assert launched == []  # preparing enqueues nothing
    enqueue()
    enqueue()
    assert len(launched) == 2
    args = launched[0]
    assert [a.value for a in args[1:4]] == [2 * 64, 1, 1]  # global size in threads
    assert args[-3] is start.handle and args[-2] is stop.handle


def test_prepare_launch_events_may_leave_a_side_unrecorded(monkeypatch):
    rt, launched = _runtime_recording_ext_launches(monkeypatch)
    stop = _HandleEvent()
    rt.prepare_launch(object(), (1, 1, 1), (64, 1, 1), b"", events=(None, stop))()
    assert launched[0][-2] is stop.handle
    assert launched[0][-3].p is None  # the start side is the null event


def test_prepare_launch_events_refuse_a_cluster(monkeypatch):
    rt, launched = _runtime_recording_ext_launches(monkeypatch)
    with pytest.raises(ValueError, match="events cannot time a cluster launch"):
        rt.prepare_launch(
            object(),
            (1, 1, 1),
            (64, 1, 1),
            b"",
            events=(_HandleEvent(), _HandleEvent()),
            cluster=(1, 1, 1),
        )
    assert launched == []


@pytest.mark.gpu
def test_real_ext_times_every_call():
    _rt, prep = _busy_launch()
    out = time_launches_ext(
        lambda start, stop: prep(events=(start, stop)), warmup=2, iters=5
    )
    assert len(out) == 5
    assert all(ms > 0 for ms in out)


@pytest.mark.gpu
def test_real_ext_spans_a_multi_kernel_sequence():
    """Start on the first launch's packet, stop on the last's: the sample
    spans the whole sequence, and is never shorter than one launch."""
    _rt, prep = _busy_launch()

    def bind(start, stop):
        first = prep(events=(start, None))
        middle = prep()
        last = prep(events=(None, stop))

        def run():
            first()
            middle()
            last()

        return run

    seq = time_launches_ext(bind, warmup=2, iters=9)
    one = time_launches_ext(
        lambda start, stop: prep(events=(start, stop)), warmup=2, iters=9
    )
    assert len(seq) == 9
    assert sorted(seq)[4] > sorted(one)[4]


@pytest.mark.gpu
def test_real_ext_refuses_a_cluster_launch():
    rt, prep = _busy_launch()
    start, stop = rt.event(), rt.event()
    try:
        with pytest.raises(ValueError, match="cluster"):
            prep(events=(start, stop), cluster=(1, 1, 1))
    finally:
        start.destroy()
        stop.destroy()


@pytest.mark.gpu
def test_real_direct_times_every_call():
    _rt, prep = _busy_launch()
    run = prep()
    out = time_launches_direct(run, warmup=2, iters=5)
    assert len(out) == 5
    assert all(ms > 0 for ms in out)


@pytest.mark.gpu
def test_real_gate_times_every_call():
    """Each call gets its own reading, and each reading covers the kernel: the
    kernel runs far longer than one timer tick, so a reading of 0 means the
    event pair did not bracket the launch."""
    _rt, prep = _busy_launch()
    run = prep()
    out = time_launches_staged(run, warmup=2, iters=5)
    assert len(out) == 5
    assert all(ms > 0 for ms in out), out


@pytest.mark.gpu
def test_real_watchdog_unblocks_a_call_that_waits_on_the_stalled_stream():
    from rocke.runtime.stall_gate import StallGate

    rt, prep = _busy_launch()
    run = prep()

    def blocking():
        run()
        rt.stream_sync(0)

    with StallGate(timeout_s=0.2) as gate:
        with pytest.raises(StallTimeout):
            time_launches_staged(blocking, warmup=0, iters=1, gate=gate)
        # The gate stays usable after a timeout.
        assert len(time_launches_staged(run, warmup=0, iters=2, gate=gate)) == 2


@pytest.mark.gpu
def test_real_device_free_inside_the_call_is_a_stall_timeout():
    from rocke.runtime.launcher import DeviceMem
    from rocke.runtime.stall_gate import StallGate

    _rt, prep = _busy_launch()
    run = prep()
    buffers = [DeviceMem(256)]

    def run_then_free():
        run()
        buffers.clear()

    with StallGate(timeout_s=0.2) as gate, pytest.raises(StallTimeout):
        time_launches_staged(run_then_free, warmup=0, iters=1, gate=gate)


@pytest.mark.gpu
def test_real_garbage_holding_device_memory_is_not_freed_inside_a_sample():
    """The call allocates enough containers for an automatic young-generation
    collection, which would free the cycle's buffer on the stalled stream."""
    from rocke.runtime.launcher import DeviceMem
    from rocke.runtime.stall_gate import StallGate

    _rt, prep = _busy_launch()
    run = prep()
    alive_inside = []
    with StallGate(timeout_s=0.2) as gate:
        # Start the collector's counts at zero, so the cycle below is still in
        # the young generation when the sample runs.
        gc.collect()
        cycle = _Cycle()
        cycle.buffer = DeviceMem(256)
        freed = weakref.ref(cycle)
        del cycle

        def run_under_collection_pressure():
            run()
            # Each new cycle is one more container towards the threshold.
            for _ in range(2 * gc.get_threshold()[0]):
                _Cycle()
            alive_inside.append(freed() is not None)

        time_launches_staged(
            run_under_collection_pressure, warmup=0, iters=1, gate=gate
        )
    assert alive_inside == [True]
    gc.collect()
    assert freed() is None
