# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``use_runtime`` routes the launcher module's runtime calls to another object,
and ``observe_launches`` hands each launch a launcher accepts to an observer.

A harness that records launches without a GPU hands the launcher a recorder for
the length of a ``with`` block and records each accepted launch from its launch
record. These tests need no GPU: the recorder is a plain object with the
methods the calls under test use.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import rocke.runtime.launcher as launcher


class _Recorder:
    """The Runtime methods ``synchronize_and_release`` and a fenced
    :class:`~rocke.runtime.launcher.KernelLauncher` call make, recorded."""

    def __init__(self) -> None:
        self.syncs = 0
        self.launches: list[bytes] = []

    def sync(self) -> None:
        self.syncs += 1

    def load_module(self, blob: bytes) -> SimpleNamespace:
        return SimpleNamespace(get_function=lambda name: name, unload=lambda: None)

    def launch_blocking(self, fn, grid, block, args, **_) -> None:
        self.launches.append(bytes(args))

    def prepare_launch(self, fn, grid, block, args, **_):
        return lambda: self.launches.append(bytes(args))


_SIGNATURE = [{"name": "count", "type": "i32"}]
_CONFIG = launcher.LaunchConfig(grid=(1, 1, 1), block=(64, 1, 1))


def _recorded_launcher(recorder: _Recorder) -> launcher.KernelLauncher:
    with launcher.use_runtime(recorder):
        return launcher.KernelLauncher(hsaco=b"", kernel_name="k", signature=_SIGNATURE)


def test_calls_inside_the_scope_reach_the_given_runtime():
    recorder = _Recorder()
    with launcher.use_runtime(recorder):
        launcher.synchronize_and_release()
    assert recorder.syncs == 1


def test_the_previous_runtime_is_back_after_the_scope_and_after_a_raise():
    outer, inner = _Recorder(), _Recorder()
    with launcher.use_runtime(outer):
        with pytest.raises(RuntimeError, match="body failed"):
            with launcher.use_runtime(inner):
                launcher.synchronize_and_release()
                raise RuntimeError("body failed")
        launcher.synchronize_and_release()
    assert (outer.syncs, inner.syncs) == (1, 1)


def test_another_thread_does_not_see_the_scope():
    recorder, seen = _Recorder(), []
    with launcher.use_runtime(recorder):
        worker = threading.Thread(
            target=lambda: seen.append(launcher._runtime_override.get())
        )
        worker.start()
        worker.join()
    assert seen == [None]


def test_a_call_hands_the_observer_its_launch_record_then_launches():
    recorder, seen = _Recorder(), []
    kernel = _recorded_launcher(recorder)
    config = launcher.LaunchConfig(grid=(3, 1, 1), block=(64, 1, 1), shared_bytes=16)
    with launcher.use_runtime(recorder):
        with launcher.observe_launches(seen.append):
            kernel({"count": 7}, config=config)
        kernel({"count": 8}, config=config)
    assert seen == [
        launcher.LaunchRecord(
            kernel_name="k",
            hsaco=b"",
            signature=tuple(_SIGNATURE),
            values={"count": 7},
            kernarg=recorder.launches[0],
            grid=(3, 1, 1),
            block=(64, 1, 1),
            cluster=None,
            shared_bytes=16,
            stream=0,
        )
    ]
    assert len(recorder.launches) == 2


def test_a_bind_is_observed_once_when_it_binds():
    recorder, seen = _Recorder(), []
    kernel = _recorded_launcher(recorder)
    with (
        launcher.use_runtime(recorder),
        launcher.observe_launches(seen.append),
    ):
        run = kernel.bind({"count": 5}, config=_CONFIG)
        assert [record.values for record in seen] == [{"count": 5}]
        run()
        run()
    assert len(seen) == 1
    assert recorder.launches == [seen[0].kernarg] * 2


@pytest.mark.parametrize("path", ["call", "bind"])
def test_a_refused_launch_is_not_observed(path):
    recorder, seen = _Recorder(), []
    kernel = _recorded_launcher(recorder)
    with (
        launcher.use_runtime(recorder),
        launcher.observe_launches(seen.append),
        pytest.raises(KeyError, match="missing kernel arg 'count'"),
    ):
        getattr(kernel, "bind" if path == "bind" else "__call__")({}, config=_CONFIG)
    assert (seen, recorder.launches) == ([], [])


def test_a_launch_of_an_unloaded_launcher_is_refused_unobserved():
    """The last refusal of a launch (the kernel was unloaded) comes before the
    observer sees it."""
    recorder, seen = _Recorder(), []
    kernel = _recorded_launcher(recorder)
    kernel.unload()
    with (
        launcher.use_runtime(recorder),
        launcher.observe_launches(seen.append),
        pytest.raises(RuntimeError, match="was unloaded"),
    ):
        kernel({"count": 1}, config=_CONFIG)
    assert seen == []


def test_the_previous_observer_is_back_after_the_scope_and_after_a_raise():
    outer, inner = [], []
    recorder = _Recorder()
    kernel = _recorded_launcher(recorder)
    with (
        launcher.use_runtime(recorder),
        launcher.observe_launches(outer.append),
    ):
        with (
            pytest.raises(RuntimeError, match="body failed"),
            launcher.observe_launches(inner.append),
        ):
            kernel({"count": 1}, config=_CONFIG)
            raise RuntimeError("body failed")
        kernel({"count": 2}, config=_CONFIG)
    assert [record.values for record in inner] == [{"count": 1}]
    assert [record.values for record in outer] == [{"count": 2}]


def test_another_thread_does_not_see_the_observer():
    seen = []
    with launcher.observe_launches(lambda record: None):
        worker = threading.Thread(
            target=lambda: seen.append(launcher._launch_observer.get())
        )
        worker.start()
        worker.join()
    assert seen == [None]
