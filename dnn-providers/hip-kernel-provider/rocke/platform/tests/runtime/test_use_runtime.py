# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``use_runtime`` routes the launcher module's runtime calls to another object,
and ``observe_launcher_calls`` shows each launcher call to an observer.

A harness that records launches without a GPU (the dense attention A/B driver's
dry run) hands the launcher a recorder for the length of a ``with`` block, and
reads from the observed calls which argument each kernarg slot holds. These
tests need no GPU: the recorder is a plain object with the methods the calls
under test use.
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
        return SimpleNamespace(get_function=lambda name: name)

    def launch_blocking(self, fn, grid, block, args, **_) -> None:
        self.launches.append(bytes(args))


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


def test_a_launcher_call_shows_the_observer_its_signature_and_values_then_launches():
    recorder, seen = _Recorder(), []
    kernel = _recorded_launcher(recorder)
    with launcher.use_runtime(recorder):
        with launcher.observe_launcher_calls(lambda *call: seen.append(call)):
            kernel({"count": 7}, config=_CONFIG)
        kernel({"count": 8}, config=_CONFIG)
    assert seen == [(tuple(_SIGNATURE), {"count": 7})]
    assert len(recorder.launches) == 2


def test_a_refused_launch_is_not_observed():
    recorder, seen = _Recorder(), []
    kernel = _recorded_launcher(recorder)
    with (
        launcher.use_runtime(recorder),
        launcher.observe_launcher_calls(lambda *call: seen.append(call)),
        pytest.raises(KeyError, match="missing kernel arg 'count'"),
    ):
        kernel({}, config=_CONFIG)
    assert (seen, recorder.launches) == ([], [])


def test_the_previous_observer_is_back_after_the_scope_and_after_a_raise():
    outer, inner = [], []
    recorder = _Recorder()
    kernel = _recorded_launcher(recorder)
    with (
        launcher.use_runtime(recorder),
        launcher.observe_launcher_calls(lambda *call: outer.append(call)),
    ):
        with (
            pytest.raises(RuntimeError, match="body failed"),
            launcher.observe_launcher_calls(lambda *call: inner.append(call)),
        ):
            kernel({"count": 1}, config=_CONFIG)
            raise RuntimeError("body failed")
        kernel({"count": 2}, config=_CONFIG)
    assert [values for _, values in inner] == [{"count": 1}]
    assert [values for _, values in outer] == [{"count": 2}]


def test_another_thread_does_not_see_the_observer():
    seen = []
    with launcher.observe_launcher_calls(lambda *call: None):
        worker = threading.Thread(
            target=lambda: seen.append(launcher._launcher_call_observer.get())
        )
        worker.start()
        worker.join()
    assert seen == [None]
