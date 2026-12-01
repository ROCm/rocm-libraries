# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Kernel timing: the sum of the GPU durations of every launch of a call.

The fake-runtime tests need no GPU: they pin that a recording routes the
module's launch and fill entry points through the recorder and restores them,
that a launch is re-expressed in global work size, that a fill is charged
without the empty-pair cost, and that a call launching nothing is refused.
The last test runs on a GPU when there is one.
"""

from __future__ import annotations

import ctypes
import os

import pytest
from rocke.runtime import hip_module as hm
from rocke.runtime import kernel_timing as kt

_GPU = pytest.mark.skipif(not os.path.exists("/dev/kfd"), reason="needs an AMD GPU")


class _FakeEvent:
    def __init__(self, rt, ms):
        self._rt = rt
        self._ms = ms
        self.handle = None

    def record(self, stream):
        self._rt.log.append("record")

    def synchronize(self):
        pass

    def elapsed_to(self, other):
        return self._ms

    def destroy(self):
        self._rt.destroyed += 1


class _FakeRuntime:
    def __init__(self, ms=1.0):
        self.log: list = []
        self.destroyed = 0
        self.ms = ms

    def event(self):
        return _FakeEvent(self, self.ms)

    def sync(self):
        self.log.append("device_sync")

    def wait_stream(self, stream):
        self.log.append("wait_stream")


def test_recording_swaps_the_entry_points_and_restores_them(monkeypatch):
    saved = (hm._hipModuleLaunchKernel, hm._hipMemsetAsync, hm._hipDrvLaunchKernelEx)
    rec = kt.KernelRecorder(_FakeRuntime())
    with rec.recording():
        assert hm._hipModuleLaunchKernel == rec._launch
        assert hm._hipMemsetAsync == rec._memset
        with pytest.raises(RuntimeError, match="cluster"):
            hm._hipDrvLaunchKernelEx(None, None, None, None)
    assert (
        hm._hipModuleLaunchKernel,
        hm._hipMemsetAsync,
        hm._hipDrvLaunchKernelEx,
    ) == saved


def test_a_launch_goes_out_in_global_work_size(monkeypatch):
    seen = []
    monkeypatch.setattr(kt, "_hipExtModuleLaunchKernel", lambda *a: seen.append(a) or 0)
    rec = kt.KernelRecorder(_FakeRuntime())
    u = ctypes.c_uint
    rc = rec._launch(
        "fn", u(4), u(2), u(1), u(256), u(1), u(1), u(64), ctypes.c_void_p(7), None, "x"
    )
    assert rc == 0 and rec.kinds == ["kernel"]
    a = seen[0]
    assert [v.value for v in a[1:7]] == [1024, 2, 1, 256, 1, 1]
    assert a[7].value == 64 and a[10] == "x"


def test_take_sums_kernels_and_charges_fills_without_the_pair_cost():
    rt = _FakeRuntime(ms=1.5)
    rec = kt.KernelRecorder(rt)
    rec.pair_cost_ms = 1.0
    rec._orig_memset = lambda *a: 0
    rec._pair("kernel")
    rec._pair("kernel")
    rec._memset(None, 0, 4, ctypes.c_void_p(0))
    assert rec.kinds == ["kernel", "kernel", "memset"]
    assert rec.take() == pytest.approx(1.5 + 1.5 + 0.5)
    assert rec.kinds == [] and rec.take() == 0.0


def test_a_call_that_launches_nothing_is_refused():
    rt = _FakeRuntime()
    with pytest.raises(RuntimeError, match="launched nothing"):
        kt.time_launches_kernels(lambda: None, warmup=0, iters=1, runtime=rt)
    assert rt.log[-1] == "device_sync"  # drained before raising


def test_samples_are_per_call_and_warmup_is_discarded(monkeypatch):
    rt = _FakeRuntime(ms=0.25)
    monkeypatch.setattr(kt, "_roctx", lambda: False)

    def fn():
        hm._hipMemsetAsync(None, 0, 4, ctypes.c_void_p(0))

    monkeypatch.setattr(hm, "_hipMemsetAsync", lambda *a: 0)
    out = kt.time_launches_kernels(fn, warmup=2, iters=3, runtime=rt, tag="k|x")
    # Each fill: 0.25 bracketed, less the 0.25 an empty pair measures.
    assert out == [0.0, 0.0, 0.0]
    assert rt.log.count("wait_stream") == 5


@_GPU
def test_a_fill_is_timed_on_the_device():
    rt = hm.Runtime()
    buf = rt.alloc(1 << 20)
    try:
        out = kt.time_launches_kernels(
            lambda: rt.memset_async(buf, 0, 1 << 20, 0), warmup=1, iters=5, runtime=rt
        )
    finally:
        rt.free(buf)
    assert len(out) == 5 and all(0.0 <= ms < 1.0 for ms in out)
