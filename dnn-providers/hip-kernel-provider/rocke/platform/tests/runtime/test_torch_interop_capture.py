# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""capture_without_gc: the collector stays paused while any capture is open."""

from __future__ import annotations

import gc
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from rocke.runtime import torch_interop


@pytest.fixture
def log(monkeypatch):
    entries = []

    @contextmanager
    def graph(g, **kw):
        entries.append(("enter", g, kw, gc.isenabled()))
        yield
        entries.append(("exit", g, gc.isenabled()))

    fake = SimpleNamespace(cuda=SimpleNamespace(graph=graph))
    monkeypatch.setattr(torch_interop, "_require_torch", lambda: fake)
    was_enabled = gc.isenabled()
    gc.enable()
    yield entries
    if not was_enabled:
        gc.disable()


def test_collector_paused_inside_capture_and_restored(log):
    with torch_interop.capture_without_gc("g", stream="s"):
        assert not gc.isenabled()
    assert gc.isenabled()
    assert log == [("enter", "g", {"stream": "s"}, False), ("exit", "g", False)]


def test_collector_restored_when_the_capture_raises(log):
    with pytest.raises(RuntimeError):
        with torch_interop.capture_without_gc("g"):
            raise RuntimeError("capture failed")
    assert gc.isenabled()


def test_collector_left_off_when_it_was_off(log):
    gc.disable()
    with torch_interop.capture_without_gc("g"):
        pass
    assert not gc.isenabled()


def test_overlapping_captures_keep_the_collector_paused(log):
    # Nested captures in one thread: the outer one ending must not resume the
    # collector while the inner one is still open.
    outer = torch_interop.capture_without_gc("a")
    inner = torch_interop.capture_without_gc("b")
    outer.__enter__()
    inner.__enter__()
    outer.__exit__(None, None, None)
    assert not gc.isenabled()
    inner.__exit__(None, None, None)
    assert gc.isenabled()


def test_captures_overlapping_across_threads_keep_the_collector_paused(log):
    # The collector is process-wide, so a capture ending in one thread must not
    # resume it while another thread's capture is still open.
    a_inside, b_inside, a_done = (threading.Event() for _ in range(3))
    seen = {}

    def thread_a():
        with torch_interop.capture_without_gc("a"):
            a_inside.set()
            assert b_inside.wait(5)
        a_done.set()

    def thread_b():
        assert a_inside.wait(5)
        with torch_interop.capture_without_gc("b"):
            b_inside.set()
            assert a_done.wait(5)
            seen["after_a_exit"] = gc.isenabled()

    threads = [threading.Thread(target=thread_a), threading.Thread(target=thread_b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert seen == {"after_a_exit": False}
    assert gc.isenabled()
