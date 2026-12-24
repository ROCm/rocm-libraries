# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``Runtime.capture_graph`` and ``Graph``: a stream's work recorded once and
replayed with one host call, the capture ended on every exit, and the graph's
hold on what it was captured from. The refusal of the null stream needs no GPU;
the rest runs on one and skips without it. One add-one kernel is compiled once
for the module.
"""

from __future__ import annotations

import contextlib
import gc
import weakref

import numpy as np
import pytest
from rocke.core.ir import I32, IRBuilder, PtrType
from rocke.helpers.spec import sig_param
from rocke.runtime.device_array import DeviceArray
from rocke.runtime.hip_module import HipError, Runtime
from rocke.runtime.packing import pack_args
from rocke.tests.gpu import current_device_arch

LANES = 64


def _add_one_kernel():
    """One block adds 1 to ``Y[tid]``: every replay of a launch shows in ``Y``."""
    b = IRBuilder("graph_capture_add_one")
    y = b.param("Y", PtrType(I32, "global"))
    tid = b.thread_id_x()
    b.global_store(
        y, tid, b.add(b.global_load(y, tid, I32, align=4), b.const_i32(1)), align=4
    )
    b.ret()
    return b.kernel


@pytest.fixture(scope="module")
def add_one():
    """``(runtime, function)``: the add-one kernel, compiled and loaded once."""
    arch = current_device_arch()
    from rocke.helpers.compile import compile_kernel

    artifact = compile_kernel(_add_one_kernel(), arch=arch)
    runtime = Runtime()
    module = runtime.load_module(artifact.hsaco)
    return runtime, module.get_function(artifact.kernel_name)


@pytest.fixture
def stream(add_one):
    runtime, _ = add_one
    handle = runtime.create_stream()
    yield handle
    runtime.destroy_stream(handle)


def _launch_on(add_one, counts: DeviceArray, stream: int):
    """A prepared launch of the add-one kernel over ``counts`` on ``stream``."""
    runtime, function = add_one
    kernarg = pack_args([sig_param("Y", "i32")], {"Y": counts})
    return runtime.prepare_launch(
        function, (1, 1, 1), (LANES, 1, 1), kernarg, stream=stream
    )


def _counts() -> DeviceArray:
    return DeviceArray(np.zeros(LANES, dtype=np.int32))


def test_capture_refuses_the_null_stream():
    with pytest.raises(ValueError, match=r"capture_graph failed - stream=0, expected"):
        Runtime().capture_graph(0, lambda: None)


@pytest.mark.gpu
def test_gpu_a_graph_replays_its_recorded_launches_on_any_stream(add_one, stream):
    runtime, _ = add_one
    counts = _counts()
    launch = _launch_on(add_one, counts, stream)

    def three_launches():
        for _ in range(3):
            launch()

    graph = runtime.capture_graph(stream, three_launches)
    other = runtime.create_stream()
    try:
        runtime.wait_stream(stream)
        assert (counts.values() == 0).all()  # recorded, not run
        graph.launch(stream)
        graph.launch(stream)
        runtime.wait_stream(stream)
        assert (counts.values() == 6).all()
        graph.launch(other)  # the recorded addresses, from another stream
        runtime.wait_stream(other)
        assert (counts.values() == 9).all()
        graph.launch(0)  # and from the null stream
        runtime.wait_stream(0)
        assert (counts.values() == 12).all()
    finally:
        graph.destroy()
        runtime.destroy_stream(other)


@pytest.mark.gpu
def test_gpu_an_enqueue_that_raises_ends_the_capture(add_one, stream):
    runtime, _ = add_one
    counts = _counts()
    launch = _launch_on(add_one, counts, stream)

    def fails_after_a_launch():
        launch()
        raise KeyError("enqueue failed")

    with pytest.raises(KeyError, match="enqueue failed"):
        runtime.capture_graph(stream, fails_after_a_launch)
    launch()  # the stream executes again; the discarded recording never ran
    runtime.wait_stream(stream)
    assert (counts.values() == 1).all()


@pytest.mark.gpu
def test_gpu_a_device_wait_inside_the_capture_is_a_hip_error(add_one):
    runtime, _ = add_one
    refused = runtime.create_stream()
    try:
        with pytest.raises(HipError, match="hipStreamSynchronize"):
            runtime.capture_graph(refused, lambda: runtime.stream_sync(refused))
    finally:
        # HIP may leave the stream in its invalidated capture state, where the
        # drain of destroy_stream fails too; the stream is destroyed either way.
        with contextlib.suppress(HipError):
            runtime.destroy_stream(refused)


@pytest.mark.gpu
def test_gpu_the_graph_holds_its_enqueue_until_destroy(add_one, stream):
    runtime, _ = add_one
    counts = _counts()
    launch = _launch_on(add_one, counts, stream)
    held = weakref.ref(launch)
    graph = runtime.capture_graph(stream, launch)
    del launch
    gc.collect()
    assert held() is not None and not graph.destroyed
    graph.launch(stream)
    runtime.wait_stream(stream)
    graph.destroy()
    gc.collect()
    assert held() is None and graph.destroyed
    graph.destroy()  # a second release does nothing
    with pytest.raises(RuntimeError, match=r"Graph.launch failed - graph=destroyed"):
        graph.launch(stream)
    assert (counts.values() == 1).all()
