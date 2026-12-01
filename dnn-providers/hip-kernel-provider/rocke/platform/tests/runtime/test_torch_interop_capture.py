# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""capture_without_gc: the collector stays paused while any capture is open."""

from __future__ import annotations

import gc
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
    # Captures in two threads overlap the same way: the first to end must not
    # resume the collector while the other is still open.
    outer = torch_interop.capture_without_gc("a")
    inner = torch_interop.capture_without_gc("b")
    outer.__enter__()
    inner.__enter__()
    outer.__exit__(None, None, None)
    assert not gc.isenabled()
    inner.__exit__(None, None, None)
    assert gc.isenabled()
