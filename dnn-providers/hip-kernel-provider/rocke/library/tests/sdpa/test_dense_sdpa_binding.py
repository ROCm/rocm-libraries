# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The dense SDPA binding's data movement, on CPU.

The kernel is replaced by a stand-in that reads only what the binding hands
it -- contiguous ``[B, S, H, D]`` Q/K/V and the additive bias -- and writes O
(and LSE) through the same tensors, computing attention with
``sdpa_reference`` using the request's band and scale. Comparing the
written-back O and LSE with the case-table oracle then checks the layout
copies, the bias hand-off and the write-back for every layout. The
kernels themselves are checked on GPU by ``test_dense_sdpa_numeric.py``.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rocke.numeric.sdpa_reference import hipdnn_left_to_window, sdpa_reference

from dispatch.sdpa.bind_dense import _DensePlan, sdpa_dense_admits, sdpa_dense_bind
from dispatch.sdpa.common import SdpaBias
from tests.sdpa import cases as C
from tests.sdpa import helpers as H
from tests.sdpa.binding_harness import bind_tensors, outputs, strided_tensor
from tests.sdpa.request_bridge import request_from_case
from tests.sdpa.request_cases import bhsd, make_request, packed

ARCH = "gfx950"


def fake_kernel(plan, req):
    """Attention over exactly the tensors the binding prepared."""
    kt = plan.kernel_tensors()
    b, s_q = kt["q"].shape[:2]
    s_kv = kt["k"].shape[1]
    bias = kt.get("attn_bias")

    def flat(t):
        return t.reshape(-1, *t.shape[2:]).double().numpy()

    o, lse = sdpa_reference(
        flat(kt["q"]),
        flat(kt["k"]),
        flat(kt["v"]),
        scale=float(req.scale),
        bias=None if bias is None else bias.double().numpy(),
        left_bound=hipdnn_left_to_window(req.left_bound),
        right_bound=req.right_bound,
        top_left=req.diagonal == "top_left",
        q_offsets=np.arange(b + 1) * s_q,
        kv_offsets=np.arange(b + 1) * s_kv,
    )
    kt["out"].copy_(torch.from_numpy(o).view(kt["out"].shape).to(kt["out"].dtype))
    if "lse" in kt:
        # The reference's LSE is (B * S_q, H); the kernel's is (B, H, S_q, 1).
        lse = torch.from_numpy(lse).view(b, s_q, -1).transpose(1, 2)
        kt["lse"].copy_(lse[..., None].float())


_CASES = [
    c
    for c in C.all_cases()
    if ARCH in c.archs
    and ("smoke" in c.tags or "full" in c.tags)
    and c.cost <= 2e7
    and sdpa_dense_admits(request_from_case(c, ARCH))[0]
]


def test_the_cpu_table_covers_the_layouts():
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
    tensors = bind_tensors(case, H.to_torch(inputs, device="cpu"), req)

    plan = _DensePlan(req, tensors)
    plan.pack()
    fake_kernel(plan, req)
    plan.unpack()

    o, lse = outputs(case, tensors, req)
    assert H.compare(case, o, lse, H.evaluate(inputs)) == []


@pytest.mark.parametrize("layout,inplace", [(None, True), (bhsd, False)])
def test_contiguous_bshd_operands_are_used_in_place(layout, inplace):
    req = make_request(d=64, **({"layout": layout} if layout else {}))
    tensors = {n: strided_tensor(getattr(req, n)) for n in ("q", "k", "v", "o")}
    plan = _DensePlan(req, tensors)
    assert (not plan.copied) is inplace
    if inplace:
        assert plan.views["q"].data_ptr() == tensors["q"].data_ptr()
        assert plan.views["o"].data_ptr() == tensors["o"].data_ptr()


def test_non_contiguous_stats_are_written_back():
    req = replace(make_request(d=64), stats=packed((2, 4, 8, 1), "fp32"))
    tensors = {n: strided_tensor(getattr(req, n)) for n in ("q", "k", "v", "o")}
    base = torch.full((2, 4, 8, 2), 7.0)
    tensors["stats"] = base[..., :1]  # the request's shape, but not contiguous
    req = replace(req, stats=replace(req.stats, strides=tuple(base[..., :1].stride())))
    plan = _DensePlan(req, tensors)
    assert plan.lse is not plan.stats
    plan.pack()
    fake_kernel(plan, req)
    plan.unpack()
    assert torch.all(torch.isfinite(base[..., 0]))
    assert torch.all(base[..., 1] == 7.0)


def test_a_tensor_that_disagrees_with_the_request_is_refused():
    req = make_request(d=64)  # BSHD
    tensors = {n: strided_tensor(getattr(req, n)) for n in ("q", "k", "v", "o")}
    tensors["q"] = torch.empty_strided(
        req.q.dims, bhsd(2, 4, 8, 64).strides, dtype=torch.float16
    )
    with pytest.raises(ValueError, match="strides"):
        _DensePlan(req, tensors)


def test_misaligned_contiguous_bshd_operands_fall_back_to_a_workspace_copy():
    """The dense kernels declare 16-byte-aligned Q/K/V/O pointers. A
    contiguous BSHD operand that starts at an unaligned element must not be
    used in place -- it has to copy through the allocated workspace buffer
    instead."""
    req = make_request(d=64)
    tensors = {
        n: strided_tensor(getattr(req, n), misaligned=True)
        for n in ("q", "k", "v", "o")
    }
    plan = _DensePlan(req, tensors)
    assert plan.copied == {"q", "k", "v", "o"}
    for name in ("q", "k", "v", "o"):
        assert plan.views[name].data_ptr() % 16 == 0


def _bind_with_a_fake_launch(monkeypatch, current=4242):
    """``sdpa_dense_bind`` on CPU, with Torch's current stream faked as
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
    tensors = {n: strided_tensor(getattr(req, n)) for n in ("q", "k", "v", "o")}
    return sdpa_dense_bind(req, tensors), streams


@pytest.mark.parametrize("stream", [None, 0, 4242], ids=["unset", "zero", "named"])
def test_launch_runs_on_the_current_stream(monkeypatch, stream):
    """Graph capture names the current stream by handle; that is the stream
    the binding packs on, so it is honored, not refused."""
    binding, streams = _bind_with_a_fake_launch(monkeypatch)
    binding.launch(stream=stream)
    assert streams == [4242]


def test_launch_rejects_a_stream_other_than_the_current_one(monkeypatch):
    """Pack and unpack run on the current stream and the workspace belongs to
    it, so launching the kernel alone on another stream would race."""
    binding, streams = _bind_with_a_fake_launch(monkeypatch)
    with pytest.raises(NotImplementedError, match="cannot honor stream=123456"):
        binding.launch(stream=123456)
    assert streams == []


def test_launch_rejects_an_unknown_keyword(monkeypatch):
    binding, streams = _bind_with_a_fake_launch(monkeypatch)
    with pytest.raises(TypeError):
        binding.launch(grid=(1, 1, 1))
    assert streams == []


def test_stats_of_another_dtype_are_refused():
    """FP32 stats requested: FP16 ones would get the LSE silently narrowed."""
    req = replace(make_request(d=64), stats=packed((2, 4, 8, 1), "fp32"))
    tensors = {n: strided_tensor(getattr(req, n)) for n in ("q", "k", "v", "o")}
    tensors["stats"] = torch.zeros(req.stats.dims, dtype=torch.float16)
    with pytest.raises(ValueError, match="stats must be torch.float32"):
        _DensePlan(req, tensors)


def _biased(dims=(2, 4, 8, 8)):
    """A request with a bias of ``dims`` and its tensors, the bias among them."""
    req = replace(make_request(d=64), bias=SdpaBias(packed(dims)))
    tensors = {n: strided_tensor(getattr(req, n)) for n in ("q", "k", "v", "o")}
    tensors["bias"] = torch.randn(dims)
    return req, tensors


def test_the_bias_reaches_the_kernel_in_place_as_attn_bias():
    req, tensors = _biased()
    assert _DensePlan(req, tensors).kernel_tensors()["attn_bias"] is tensors["bias"]
    plain = make_request(d=64)
    plain_tensors = {n: strided_tensor(getattr(plain, n)) for n in ("q", "k", "v", "o")}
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


def test_a_request_with_a_bias_needs_the_bias_tensor():
    req, tensors = _biased()
    del tensors["bias"]
    with pytest.raises(ValueError, match="tensors has no 'bias'"):
        _DensePlan(req, tensors)


# id -> (the bias tensor given for a (2, 4, 8, 8) fp32 request, message regex)
_BAD_BIAS = {
    "dtype": (
        lambda: torch.zeros(2, 4, 8, 8, dtype=torch.float16),
        "must be torch.float32",
    ),
    "shape": (lambda: torch.zeros(2, 4, 8, 4), "tensor shape"),
    "strides": (lambda: torch.zeros(2, 4, 8, 8).transpose(2, 3), "tensor strides"),
    "device": (
        lambda: torch.zeros(2, 4, 8, 8, device="meta"),
        "expected a tensor on cpu",
    ),
}


@pytest.mark.parametrize("case", list(_BAD_BIAS))
def test_a_bias_that_disagrees_with_the_request_is_refused(case):
    make, match = _BAD_BIAS[case]
    req, tensors = _biased()
    tensors["bias"] = make()
    with pytest.raises(ValueError, match=match):
        _DensePlan(req, tensors)
