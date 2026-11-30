# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``use_runtime`` routes the launcher module's runtime calls to another object.

A harness that records launches without a GPU (the dense attention A/B driver's
dry run) hands the launcher a recorder for the length of a ``with`` block. These
tests need no GPU: the recorder is a plain object with the one method the call
under test uses.
"""

from __future__ import annotations

import threading

import pytest
import rocke.runtime.launcher as launcher


class _Recorder:
    """The Runtime method ``synchronize_and_release`` calls, recorded."""

    def __init__(self) -> None:
        self.syncs = 0

    def sync(self) -> None:
        self.syncs += 1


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
