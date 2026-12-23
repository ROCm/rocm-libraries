# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The dense SDPA binding's data movement.

The kernel is replaced by a stand-in that reads only what the binding hands
it -- contiguous ``[B, S, H, D]`` Q/K/V and the additive bias -- and writes O
(and LSE) through the same arrays, computing attention with
``sdpa_reference`` using the request's band and scale. Comparing the
written-back O and LSE with the case-table oracle then checks the layout
copies, the bias hand-off and the write-back for every layout. The
arrays are rocKE ``DeviceArray`` s, so the binding's copies run on the current
GPU, whatever its arch; no kernel is built. The kernels themselves are checked
by ``test_dense_sdpa_numeric.py``.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from rocke.numeric.sdpa_reference import hipdnn_left_to_window, sdpa_reference
from rocke.runtime.device_array import DeviceArray, array_info
from rocke.tests.gpu import current_device_arch

from dispatch.sdpa.bind_dense import _DensePlan, sdpa_dense_admits, sdpa_dense_bind
from dispatch.sdpa.common import SdpaBias
from tests.sdpa import cases as C
from tests.sdpa import helpers as H
from tests.sdpa.binding_harness import (
    bind_tensors,
    created_stream,
    host_float64,
    outputs,
    strided_array,
    write_values,
)
from tests.sdpa.request_bridge import request_from_case
from tests.sdpa.request_cases import bhsd, make_request, packed

# The arch the requests are admitted for; the copies run on any GPU.
ARCH = "gfx950"

pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def _skip_without_a_gpu():
    current_device_arch()


def fake_kernel(plan, req):
    """Attention over exactly the tensors the binding prepared."""
    kt = plan.kernel_tensors()
    b, s_q = kt["q"].shape[:2]
    s_kv = kt["k"].shape[1]
    bias = kt.get("attn_bias")

    def flat(array):
        return host_float64(array).reshape(-1, *array.shape[2:])

    o, lse = sdpa_reference(
        flat(kt["q"]),
        flat(kt["k"]),
        flat(kt["v"]),
        scale=float(req.scale),
        bias=None if bias is None else host_float64(bias),
        left_bound=hipdnn_left_to_window(req.left_bound),
        right_bound=req.right_bound,
        top_left=req.diagonal == "top_left",
        q_offsets=np.arange(b + 1) * s_q,
        kv_offsets=np.arange(b + 1) * s_kv,
    )
    write_values(kt["out"], o.reshape(kt["out"].shape))
    if "lse" in kt:
        # The reference's LSE is (B * S_q, H); the kernel's is (B, H, S_q, 1).
        write_values(kt["lse"], lse.reshape(b, s_q, -1).transpose(0, 2, 1)[..., None])


_CASES = [
    c
    for c in C.all_cases()
    if ARCH in c.archs
    and ("smoke" in c.tags or "full" in c.tags)
    and c.cost <= 2e7
    and sdpa_dense_admits(request_from_case(c, ARCH))[0]
]


def test_the_table_covers_the_layouts():
    assert {c.layout for c in _CASES} >= {
        "bhsd",
        "bshd",
        "strided_bshd",
        "strided_bhsd",
        "mixed",
    }
    assert any(c.emit_lse for c in _CASES)
    assert {c.bias.layout for c in _CASES if c.bias} >= {"contiguous", "row_padded"}


@pytest.mark.parametrize("case", _CASES, ids=[c.id for c in _CASES])
def test_binding_moves_data_faithfully(case):
    req = request_from_case(case, ARCH)
    inputs = H.materialize(case)
    tensors = bind_tensors(case, H.to_device_arrays(inputs), req)

    plan = _DensePlan(req, tensors)
    plan.pack()
    fake_kernel(plan, req)
    plan.unpack()

    o, lse = outputs(case, tensors, req)
    assert H.compare(case, o, lse, H.evaluate(inputs)) == []


@pytest.mark.parametrize("layout,inplace", [(None, True), (bhsd, False)])
def test_contiguous_bshd_operands_are_used_in_place(layout, inplace):
    req = make_request(d=64, **({"layout": layout} if layout else {}))
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    plan = _DensePlan(req, tensors)
    assert (not plan.copied) is inplace
    if inplace:
        assert plan.views["q"].data_ptr() == tensors["q"].data_ptr()
        assert plan.views["o"].data_ptr() == tensors["o"].data_ptr()


def test_non_contiguous_stats_are_written_back():
    req = replace(make_request(d=64), stats=packed((2, 4, 8, 1), "fp32"))
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    # NaN everywhere, so an LSE that is not written back stays NaN.
    base = DeviceArray(np.full((2, 4, 8, 2), np.nan, np.float32))
    # The request's shape, but not contiguous: every other element of base.
    tensors["stats"] = base.view((2, 4, 8, 1), base.stride())
    req = replace(req, stats=replace(req.stats, strides=base.stride()))
    plan = _DensePlan(req, tensors)
    assert plan.lse is not plan.stats
    plan.pack()
    fake_kernel(plan, req)
    plan.unpack()
    written = base.values()
    assert np.all(np.isfinite(written[..., 0]))
    assert np.all(np.isnan(written[..., 1]))  # the elements between are untouched


def test_a_tensor_that_disagrees_with_the_request_is_refused():
    req = make_request(d=64)  # BSHD
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    tensors["q"] = strided_array(bhsd(2, 4, 8, 64))  # the request's dims, BHSD strides
    with pytest.raises(ValueError, match="strides"):
        _DensePlan(req, tensors)


def test_misaligned_contiguous_bshd_operands_fall_back_to_a_workspace_copy():
    """The dense kernels declare 16-byte-aligned Q/K/V/O pointers. A
    contiguous BSHD operand that starts at an unaligned element must not be
    used in place -- it has to copy through the allocated workspace buffer
    instead."""
    req = make_request(d=64)
    tensors = {
        n: strided_array(getattr(req, n), misaligned=True) for n in ("q", "k", "v", "o")
    }
    plan = _DensePlan(req, tensors)
    assert plan.copied == {"q", "k", "v", "o"}
    for name in ("q", "k", "v", "o"):
        assert plan.views[name].data_ptr() % 16 == 0


@pytest.fixture
def current_stream():
    """A real stream that stands in as the current one: the binding queues its
    copies on it."""
    with created_stream() as stream:
        yield stream


def _bind_with_a_fake_launch(monkeypatch, current):
    """``sdpa_dense_bind`` with the current stream faked as
    ``current`` and the inner dense binding replaced by a recorder of the
    stream it got."""
    from rocke.dispatch.core import TorchBinding

    from dispatch.attention import bindings
    from dispatch.sdpa import bind_shared

    streams = []
    monkeypatch.setattr(
        bindings,
        "bind_dense_attention_torch",
        lambda *a, **kw: TorchBinding(
            launch=lambda *, stream: streams.append(stream),
            grid=(1, 1, 1),
            block=(1, 1, 1),
        ),
    )
    monkeypatch.setattr(bind_shared, "resolve_stream", lambda s, device=None: current)
    req = make_request(d=64)
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    return sdpa_dense_bind(req, tensors), streams


@pytest.mark.parametrize("named", [None, 0, True], ids=["unset", "zero", "named"])
def test_launch_runs_on_the_current_stream(monkeypatch, current_stream, named):
    """Graph capture names the current stream by handle; that is the stream
    the binding packs on, so it is honored, not refused."""
    binding, streams = _bind_with_a_fake_launch(monkeypatch, current_stream)
    binding.launch(stream=current_stream if named is True else named)
    assert streams == [current_stream]


def test_launch_rejects_a_stream_other_than_the_current_one(
    monkeypatch, current_stream
):
    """Pack and unpack run on the current stream and the workspace belongs to
    it, so launching the kernel alone on another stream would race."""
    binding, streams = _bind_with_a_fake_launch(monkeypatch, current_stream)
    with pytest.raises(NotImplementedError, match="cannot honor stream=123456"):
        binding.launch(stream=123456)
    assert streams == []


def test_launch_rejects_an_unknown_keyword(monkeypatch, current_stream):
    binding, streams = _bind_with_a_fake_launch(monkeypatch, current_stream)
    with pytest.raises(TypeError):
        binding.launch(grid=(1, 1, 1))
    assert streams == []


def test_stats_of_another_dtype_are_refused():
    """FP32 stats requested: FP16 ones would get the LSE silently narrowed."""
    req = replace(make_request(d=64), stats=packed((2, 4, 8, 1), "fp32"))
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    tensors["stats"] = DeviceArray.zeros(req.stats.dims, "fp16")
    with pytest.raises(ValueError, match="stats must be fp32"):
        _DensePlan(req, tensors)


def _biased(dims=(2, 4, 8, 8)):
    """A request with a bias of ``dims`` and its arrays, the bias among them."""
    req = replace(make_request(d=64), bias=SdpaBias(packed(dims)))
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    tensors["bias"] = DeviceArray(
        np.random.default_rng(0).standard_normal(dims, np.float32)
    )
    return req, tensors


def test_the_bias_reaches_the_kernel_in_place_as_attn_bias():
    req, tensors = _biased()
    assert _DensePlan(req, tensors).kernel_tensors()["attn_bias"] is tensors["bias"]
    plain = make_request(d=64)
    plain_tensors = {n: strided_array(getattr(plain, n)) for n in ("q", "k", "v", "o")}
    assert "attn_bias" not in _DensePlan(plain, plain_tensors).kernel_tensors()


def test_a_bias_of_lower_rank_is_right_aligned_in_place():
    req, tensors = _biased((8, 8))
    bias = _DensePlan(req, tensors).kernel_tensors()["attn_bias"]
    assert bias.shape == (1, 1, 8, 8)
    assert bias.data_ptr() == tensors["bias"].data_ptr()


def test_bind_hands_the_bias_to_the_dense_binding(monkeypatch):
    seen = {}

    def record(probe, spec, tensors, **kwargs):
        seen.update(probe=probe, tensors=tensors)
        return SimpleNamespace(grid=(1, 1, 1), block=(1, 1, 1))

    monkeypatch.setattr(
        "dispatch.attention.bindings.bind_dense_attention_torch", record
    )
    req, tensors = _biased()
    sdpa_dense_bind(req, tensors)
    assert seen["probe"].use_attn_bias
    assert seen["tensors"]["attn_bias"] is tensors["bias"]


def test_a_request_with_a_bias_needs_the_bias_array():
    req, tensors = _biased()
    del tensors["bias"]
    with pytest.raises(ValueError, match="tensors has no 'bias'"):
        _DensePlan(req, tensors)


# id -> (the bias array given for a (2, 4, 8, 8) fp32 request, message regex)
_BAD_BIAS = {
    "dtype": (lambda: DeviceArray.zeros((2, 4, 8, 8), "fp16"), "bias must be fp32"),
    "shape": (
        lambda: DeviceArray.zeros((2, 4, 8, 4), "fp32"),
        "not the request's dims",
    ),
    "strides": (
        lambda: DeviceArray.zeros((2, 4, 8, 8), "fp32").view(
            (2, 4, 8, 8), (256, 64, 1, 8)
        ),
        "not the request's strides",
    ),
}


@pytest.mark.parametrize("case", list(_BAD_BIAS))
def test_a_bias_that_disagrees_with_the_request_is_refused(case):
    make, match = _BAD_BIAS[case]
    req, tensors = _biased()
    tensors["bias"] = make()
    with pytest.raises(ValueError, match=match):
        _DensePlan(req, tensors)


def test_a_bias_that_shares_memory_with_o_is_refused():
    """The kernels write O while other workgroups still read the bias.

    Reachable through ``sdpa_dense_bind``, where this check is the only guard:
    the overlap test compares byte spans, not dtypes, so an fp16 O and an fp32
    bias aliasing one allocation (a reinterpreting view, or two tensor UIDs with
    overlapping device pointers) pass the gate. ``test_dense_sdpa_wiring.py``
    runs that mixed-dtype case without a GPU. Here the request is fp32 only
    because one ``DeviceArray`` cannot back two dtypes."""
    req = make_request(d=64, dtype="fp32")
    shared = DeviceArray.zeros((req.o.strides[0] * 2,), "fp32")
    tensors = {n: strided_array_fp32(getattr(req, n)) for n in ("q", "k", "v")}
    tensors["o"] = shared.view(req.o.dims, req.o.strides)
    req = replace(req, bias=SdpaBias(packed((2, 4, 8, 8))))
    tensors["bias"] = shared.view((2, 4, 8, 8))
    with pytest.raises(ValueError, match="shares memory with o"):
        _DensePlan(req, tensors)


def test_a_bias_on_another_device_is_refused():
    """``require_one_device`` covers the bias: a stand-in array that claims the
    next device must be refused before anything is read."""
    from rocke.tests.host_arrays import HostArray

    req, tensors = _biased()
    other = array_info(tensors["q"]).device + 1
    tensors["bias"] = HostArray((2, 4, 8, 8), "fp32", device=other)
    with pytest.raises(ValueError, match="expected an array on device"):
        _DensePlan(req, tensors)


def strided_array_fp32(desc) -> DeviceArray:
    total = 1 + sum((n - 1) * s for n, s in zip(desc.dims, desc.strides))
    return DeviceArray.zeros((total,), "fp32").view(desc.dims, desc.strides)
