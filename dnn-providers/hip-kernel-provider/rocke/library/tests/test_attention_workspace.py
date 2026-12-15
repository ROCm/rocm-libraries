# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host checks for split-KV scratch ownership and the unified graph captures,
independent of GPU scheduling.

Torch tensors keep torch's stream and allocator: those checks stand in a fake
``torch`` module and a Q typed as a torch tensor. Other arrays launch on the
HIP stream given, with scratch of their own kind and no torch context."""

import gc
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
from kernels.common import attention_unified as au


@pytest.fixture
def runtime(monkeypatch):
    state = SimpleNamespace(stream=17, capturing=False, allocations=[])

    @contextmanager
    def stream_context(stream):
        previous = state.stream
        state.stream = stream.cuda_stream
        try:
            yield
        finally:
            state.stream = previous

    def empty(shape, *, dtype, device):
        tensor = SimpleNamespace(shape=shape, device=device, stream=state.stream)
        state.allocations.append(tensor)
        return tensor

    torch = SimpleNamespace(
        float32="float32",
        empty=empty,
        cuda=SimpleNamespace(
            device=lambda device: nullcontext(),
            stream=stream_context,
            ExternalStream=lambda stream, device: SimpleNamespace(cuda_stream=stream),
            current_stream=lambda device=None: SimpleNamespace(
                cuda_stream=state.stream
            ),
            is_current_stream_capturing=lambda: state.capturing,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: "gfx942")
    monkeypatch.setattr(au, "_enable_3d_graph_replay", lambda problem, arch: False)
    # Emulate the old prepared workspace cache as well: the regression must
    # catch callers consulting it, rather than merely checking a new helper.
    shared = tuple(empty((1,), dtype="float32", device="cuda:0") for _ in range(3))
    prepared = SimpleNamespace(workspace=lambda *args: shared)
    monkeypatch.setattr(au, "_get_3d_pipeline", lambda *args, **kwargs: prepared)
    return state


class _TorchQ:
    """A Q the runner treats as a torch tensor (only its type's module and its
    device are read)."""

    __module__ = "torch"
    device = "cuda:0"


@pytest.fixture
def collector_on():
    # A collection inside a capture can invalidate it (see capture_without_gc),
    # so the captures below must see the collector off even when it is on.
    was_enabled = gc.isenabled()
    gc.enable()
    yield
    if not was_enabled:
        gc.disable()


def _arguments():
    problem = au.UnifiedAttentionProblem(
        total_q=1,
        num_seqs=1,
        num_query_heads=4,
        num_kv_heads=1,
        head_size=64,
        block_size=16,
        max_seqlen_q=1,
        max_seqlen_k=65,
        dtype="fp16",
        target_ctas=8,
    )
    return {
        "problem": problem,
        "q": _TorchQ(),
        "k": object(),
        "v": object(),
        "out": object(),
        "cu_seqlens_q": object(),
        "seqused_k": object(),
        "softmax_scale": 0.125,
        "block_table": object(),
        "softcap": 0.0,
        "sinks": None,
        "bt_stride": 5,
        "warmup": 0,
        "attempts": 1,
    }


@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize("stream", [0, 29])
def test_workspace_uses_effective_stream(runtime, monkeypatch, stream, capturing):
    runtime.capturing = capturing
    calls = []
    monkeypatch.setattr(
        au, "_launch_3d_pipeline", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    au._run_3d_tiled(**_arguments(), stream=stream)
    args, kwargs = calls[0]
    expected_stream = stream or 17
    assert args[3] == expected_stream
    assert kwargs["capturing"] is capturing
    for name in ("segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr"):
        assert args[1][name].stream == expected_stream
        assert args[1][name] is args[2][name]
    assert runtime.stream == 17


@pytest.mark.parametrize("second_stream", [17, 29])
def test_interleaved_invocations_do_not_alias(runtime, monkeypatch, second_stream):
    arguments = _arguments()
    first_output = arguments["out"]
    second_output = object()
    calls = []

    def launch(prepared, segment, reduce, stream, *, capturing):
        calls.append((segment, reduce))
        # Suspend A between segment and reduce while B uses the same shape
        # and input objects. Shared scratch or mutable bindings corrupt A.
        segment["segm_output_ptr"].partial = reduce["output_ptr"]
        if len(calls) == 1:
            au._run_3d_tiled(**dict(arguments, out=second_output), stream=second_stream)
        assert reduce["output_ptr"] is segment["segm_output_ptr"].partial

    monkeypatch.setattr(au, "_launch_3d_pipeline", launch)
    au._run_3d_tiled(**arguments, stream=17)
    assert calls[0][1]["output_ptr"] is first_output
    assert calls[1][1]["output_ptr"] is second_output
    for name in ("segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr"):
        assert calls[0][0][name] is not calls[1][0][name]


@pytest.mark.parametrize("mode", ["fenced", "unfenced", "capture"])
def test_pipeline_drains_only_after_completion(monkeypatch, mode):
    from rocke.runtime.launcher import LaunchConfig, _resolved_fence, no_fence

    operations = []

    def pipeline(values, configs, *, stream):
        operations.append(("launch", stream, _resolved_fence(configs[-1].fence)))
        return "completed"

    prepared = SimpleNamespace(
        pipeline=pipeline,
        seg_config=LaunchConfig(grid=(1, 1, 1), block=(64, 1, 1)),
        red_config=LaunchConfig(grid=(1, 1, 1), block=(64, 1, 1)),
    )
    monkeypatch.setattr(
        au,
        "release_retained_for_stream",
        lambda stream: operations.append(("release", stream)),
    )
    with no_fence() if mode == "unfenced" else nullcontext():
        result = au._launch_3d_pipeline(
            prepared, {}, {}, 29, capturing=mode == "capture"
        )
    assert result == "completed"
    assert operations == (
        [("launch", 29, True), ("release", 29)]
        if mode == "fenced"
        else [("launch", 29, False)]
    )


def test_prepared_eager_reuses_only_owned_workspace(runtime, monkeypatch):
    calls = []
    monkeypatch.setattr(au, "_launch_3d_pipeline", lambda *a, **kw: calls.append(a))
    monkeypatch.setattr(au, "wait_stream_and_release", lambda stream: None)
    owner = au.Attention3DExecution()
    start = len(runtime.allocations)
    for _ in range(50):
        au._run_3d_tiled(**_arguments(), execution=owner, use_graph=False)
    assert len(runtime.allocations) - start == 3
    assert all(call[1]["segm_output_ptr"] is owner._workspace[0] for call in calls)
    other = au.Attention3DExecution()
    au._run_3d_tiled(**_arguments(), execution=other, use_graph=False)
    assert all(a is not b for a, b in zip(owner._workspace, other._workspace))
    runtime.capturing = True
    runtime.stream = 41
    au._run_3d_tiled(**_arguments(), execution=owner, stream=17, use_graph=False)
    assert calls[-1][3] == 41
    assert calls[-1][1]["segm_output_ptr"] is not owner._workspace[0]
    runtime.capturing = False
    owner.close()
    assert owner._workspace is None
    with pytest.raises(RuntimeError, match="closed"):
        au._run_3d_tiled(**_arguments(), execution=owner, use_graph=False)
    other.close()


def test_prepared_rejects_changed_geometry_and_stream(runtime, monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr(au, "_launch_3d_pipeline", lambda *a, **kw: None)
    owner = au.Attention3DExecution()
    args = _arguments()
    au._run_3d_tiled(**args, execution=owner, use_graph=False)
    with pytest.raises(ValueError, match="prepare again"):
        au._run_3d_tiled(**args, execution=owner, stream=29, use_graph=False)
    args["problem"] = replace(args["problem"], max_seqlen_k=128)
    with pytest.raises(ValueError, match="prepare again"):
        au._run_3d_tiled(**args, execution=owner, use_graph=False)


def test_prepared_pair_cannot_interleave(runtime, monkeypatch):
    owner = au.Attention3DExecution()
    calls = []

    def launch(*args, **kwargs):
        calls.append(args)
        with pytest.raises(RuntimeError, match="already submitting"):
            au._run_3d_tiled(**_arguments(), execution=owner, use_graph=False)

    monkeypatch.setattr(au, "_launch_3d_pipeline", launch)
    au._run_3d_tiled(**_arguments(), execution=owner, use_graph=False)
    assert len(calls) == 1


@pytest.mark.parametrize("owned", [False, True])
def test_graph_churn_bounds_resources_and_waits_before_eviction(
    runtime, monkeypatch, owned, collector_on
):
    from collections import OrderedDict

    torch = sys.modules["torch"]
    operations = []
    collector_at_capture = []

    class Graph:
        def replay(self):
            operations.append(("replay", self))

    @contextmanager
    def graph_context(graph):
        collector_at_capture.append(gc.isenabled())
        previous = runtime.stream
        runtime.stream = 41
        runtime.capturing = True
        try:
            yield
        finally:
            runtime.capturing = False
            runtime.stream = previous

    torch.cuda.CUDAGraph = Graph
    torch.cuda.graph = graph_context
    graphs = OrderedDict()
    monkeypatch.setattr(au, "_3D_GRAPHS", graphs)
    monkeypatch.setattr(au, "_3D_GRAPH_CAPACITY", 2)
    monkeypatch.setattr(au, "_enable_3d_graph_replay", lambda p, arch: True)
    monkeypatch.setattr(au, "_launch_3d_pipeline", lambda *a, **kw: None)

    def wait(stream):
        operations.append(("wait", stream, tuple(graphs.values())))

    monkeypatch.setattr(au, "wait_stream_and_release", wait)
    retained = []
    monkeypatch.setattr(
        au, "retain_for_stream", lambda stream, entry: retained.append(entry)
    )
    owner = au.Attention3DExecution() if owned else None
    resident = owner._graphs if owned else graphs
    args = _arguments()
    with au.no_fence():
        au._run_3d_tiled(**args, execution=owner)
        entry = next(iter(resident.values()))
        count = len(runtime.allocations)
        au._run_3d_tiled(**args, execution=owner)
        assert len(runtime.allocations) == count
        assert next(iter(resident.values())) is entry
        assert operations[-1] == ("replay", entry.graph)
        assert retained[-1] is entry
        for _ in range(20):
            args["k"] = object()  # equivalent fresh view identity misses
            au._run_3d_tiled(**args, execution=owner)
            assert len(resident) <= (1 if owned else 2)
            # 3 graph-private workspace tensors + 11 held arguments (incl. the
            # additive_bias slot, held even when it is None).
            assert all(len(e.refs) == 14 for e in resident.values())
    assert any(op[0] == "wait" and op[1] == 17 for op in operations)
    assert all(e.stream == 17 for e in resident.values())
    assert collector_at_capture and not any(collector_at_capture)
    if owned:
        owner.close()
    else:
        au.clear_attention_3d_graph_cache()
    assert not resident


def test_2d_graph_capture_pauses_the_collector(runtime, monkeypatch, collector_on):
    torch = sys.modules["torch"]
    launches = []
    collector_at_capture = []

    class Graph:
        def replay(self):
            launches.append("replay")

    @contextmanager
    def graph_context(graph):
        collector_at_capture.append(gc.isenabled())
        yield

    torch.cuda.CUDAGraph = Graph
    torch.cuda.graph = graph_context
    monkeypatch.setattr(au, "_2D_GRAPHS", {})
    monkeypatch.setattr(au, "_2D_GRAPH_REFS", {})
    monkeypatch.setattr(
        au, "supports_native_unified_attention_tiled", lambda problem, arch: (True, "")
    )
    monkeypatch.setattr(au, "_tiled_cache_key", lambda problem, arch: "key")
    monkeypatch.setattr(
        au,
        "_get_2d_launcher",
        lambda problem, key, *, arch: lambda values, *, config: launches.append(
            "launch"
        ),
    )
    monkeypatch.setattr(
        au,
        "_get_2d_launch_meta",
        lambda problem, key, *, arch: SimpleNamespace(
            grid=(1, 1, 1), block=(64, 1, 1), kv_addr_limit=0
        ),
    )
    monkeypatch.setattr(au, "_attn_values", lambda **kwargs: {})
    args = _arguments()
    for name in ("warmup", "attempts"):
        del args[name]
    result = au._run_2d_graphed(
        **args,
        alibi_slopes=None,
        qq_bias=None,
        qq_bias_stride_0=0,
        additive_bias=None,
        additive_bias_batch_stride=0,
        additive_bias_head_stride=0,
        additive_bias_sq_stride=0,
        k_scale=1.0,
        v_scale=1.0,
        out_scale=1.0,
        stream=17,
    )
    assert result is None
    assert launches == ["launch", "launch", "replay"]
    assert collector_at_capture == [False]
    assert gc.isenabled()


def test_other_arrays_launch_on_the_given_stream_without_torch(monkeypatch):
    """A non-torch Q never touches torch: the scratch is allocated of Q's kind
    and the pair launches on the stream given (0 stays the HIP null stream)."""
    from rocke.runtime import device_array
    from rocke.tests.host_arrays import HostArray

    monkeypatch.setitem(sys.modules, "torch", None)  # any torch import fails
    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: "gfx942")
    monkeypatch.setattr(au, "_enable_3d_graph_replay", lambda problem, arch: True)
    monkeypatch.setattr(au, "_get_3d_pipeline", lambda *args, **kwargs: None)
    scratch = []

    def workspace(shape, dtype, *, like):
        scratch.append((dtype, like))
        return HostArray(shape, dtype)

    monkeypatch.setattr(device_array, "device_workspace", workspace)
    calls = []
    monkeypatch.setattr(
        au, "_launch_3d_pipeline", lambda *args, **kwargs: calls.append(args)
    )
    q = HostArray((1, 4, 64), "fp16")
    for stream in (0, 29):
        au._run_3d_tiled(**dict(_arguments(), q=q), stream=stream)
        assert calls[-1][3] == stream
    assert scratch == [("fp32", q)] * 6
