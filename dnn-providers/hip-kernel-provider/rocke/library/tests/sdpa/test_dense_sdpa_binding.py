# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The dense SDPA binding's data movement.

The kernel is replaced by a stand-in that reads only what the binding hands
it -- contiguous ``[B, S, H, D]`` Q/K/V -- and writes O (and LSE) through the
same arrays, computing attention with ``sdpa_reference`` using the request's
band and scale. Comparing the written-back O and LSE with the case-table
oracle then checks the layout copies and write-back for every layout. The
arrays are rocKE ``DeviceArray`` s, so the binding's copies run on the current
GPU, whatever its arch; no kernel is built. The kernels themselves are checked
by ``test_dense_sdpa_numeric.py``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from rocke.numeric.sdpa_reference import hipdnn_left_to_window, sdpa_reference
from rocke.runtime.device_array import DeviceArray
from rocke.tests.gpu import current_device_arch

from dispatch.sdpa.bind_dense import _DensePlan, sdpa_dense_admits, sdpa_dense_bind
from tests.sdpa import cases as C
from tests.sdpa import helpers as H
from tests.sdpa.binding_harness import (
    AliasArray,
    bind_tensors,
    created_stream,
    host_float64,
    outputs,
    strided_array,
    write_values,
)
from tests.sdpa.request_bridge import request_from_case
from tests.sdpa.request_cases import (
    bhsd,
    explicit_dropout,
    make_request,
    packed,
    seeded_dropout,
)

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

    def flat(array):
        return host_float64(array).reshape(-1, *array.shape[2:])

    o, lse = sdpa_reference(
        flat(kt["q"]),
        flat(kt["k"]),
        flat(kt["v"]),
        scale=float(req.scale),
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


# --- dropout: what reaches the dense binding ------------------------------------


def _bind_dropout(monkeypatch, current, req, tensors):
    """``sdpa_dense_bind`` with the current stream faked as ``current`` and the
    inner dense binding replaced by a recorder of the probe it was bound with and each launch's keywords.
    """
    from rocke.dispatch.core import TorchBinding

    from dispatch.attention import bindings
    from dispatch.sdpa import bind_shared

    probes, calls = [], []

    def bind(probe, spec, kernel_tensors, **kw):
        probes.append((probe, spec, kernel_tensors))
        return TorchBinding(
            launch=lambda **kw: calls.append(kw), grid=(1, 1, 1), block=(1, 1, 1)
        )

    monkeypatch.setattr(bindings, "bind_dense_attention_torch", bind)
    monkeypatch.setattr(bind_shared, "resolve_stream", lambda s, device=None: current)
    return sdpa_dense_bind(req, tensors), probes, calls


def _dropout_tensors(req, **rng):
    return {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")} | rng


def test_dropout_probability_reaches_the_spec_and_seed_each_launch(
    monkeypatch, current_stream
):
    req = make_request(d=64, dropout=seeded_dropout(0.3, by_value=True))
    tensors = _dropout_tensors(req, dropout_seed=5, dropout_offset=6)
    binding, probes, calls = _bind_dropout(monkeypatch, current_stream, req, tensors)
    probe, spec, kernel_tensors = probes[0]
    assert probe.dropout_p == 0.3 and spec.kernel_spec.dropout
    # Read per launch, so they are not bound into the kernel tensors.
    assert not {"dropout_seed", "dropout_offset"} & set(kernel_tensors)
    binding.launch()
    tensors["dropout_seed"] = 9
    binding.launch()
    assert [(c["dropout_seed"], c["dropout_offset"]) for c in calls] == [(5, 6), (9, 6)]


def test_device_dropout_offset_of_another_dtype_is_refused_at_bind(
    monkeypatch, current_stream
):
    req = make_request(d=64, dropout=seeded_dropout())
    tensors = _dropout_tensors(
        req,
        dropout_seed=DeviceArray(np.array([1], np.int64)),
        dropout_offset=DeviceArray(np.array([2], np.int32)),
    )
    with pytest.raises(ValueError, match="dropout_offset must be i64"):
        _bind_dropout(monkeypatch, current_stream, req, tensors)


@pytest.mark.parametrize(
    "name", ["q", "k", "v", "o", "stats", "dropout_seed", "dropout_offset"]
)
def test_rng_dump_overlapping_a_callers_array_is_refused_at_bind(
    monkeypatch, current_stream, name
):
    """The inner binding sees the kernel's arrays, which may be workspaces in
    place of the caller's: the caller's are checked at bind."""
    req = make_request(
        d=64, dropout=seeded_dropout(0.3), stats=packed((2, 4, 8, 1), "fp32")
    )
    req = replace(req, dropout=replace(req.dropout, rng_dump=packed((2, 4, 8, 8))))
    tensors = _dropout_tensors(
        req,
        stats=DeviceArray(np.zeros((2, 4, 8, 1), np.float32)),
        dropout_seed=DeviceArray(np.array([5], np.int64)),
        dropout_offset=DeviceArray(np.array([6], np.int64)),
    )
    tensors["rng_dump"] = AliasArray(tensors[name], (2, 4, 8, 8))
    with pytest.raises(ValueError, match=f"rng_dump overlaps {name}"):
        _bind_dropout(monkeypatch, current_stream, req, tensors)


@pytest.mark.parametrize("name", ["dropout_mask", "dropout_scale"])
def test_rng_dump_overlapping_a_mask_form_array_is_refused(name):
    """No request has both an rng_dump and the explicit mask form; the arrays a
    caller passes anyway are still checked."""
    from kernels.common.attention_dropout_dump import check_dropout_dump

    from dispatch.sdpa.bind_shared import dropout_dump_others

    array = DeviceArray(np.ones((2, 1, 8, 8), np.float32))
    with pytest.raises(ValueError, match=f"rng_dump overlaps {name}"):
        check_dropout_dump(
            AliasArray(array, (2, 4, 8, 8)), others=dropout_dump_others({name: array})
        )


def test_explicit_mask_reaches_the_spec_and_each_launch(monkeypatch, current_stream):
    req = make_request(d=64, dropout=explicit_dropout((2, 1, 8, 8), by_value=False))
    mask = DeviceArray(np.ones((2, 1, 8, 8), np.float32))
    scale = DeviceArray(np.array([1.25], np.float32))
    tensors = _dropout_tensors(req, dropout_mask=mask, dropout_scale=scale)
    binding, probes, calls = _bind_dropout(monkeypatch, current_stream, req, tensors)
    probe, spec, kernel_tensors = probes[0]
    assert probe.dropout_mask and probe.dropout_p == 0.0
    assert spec.kernel_spec.dropout_mask and not spec.kernel_spec.dropout
    # Read per launch, so they are not bound into the kernel tensors.
    assert not {"dropout_mask", "dropout_scale"} & set(kernel_tensors)
    binding.launch()
    (call,) = calls
    assert call["dropout_mask"] is mask and call["dropout_scale"] is scale
    assert not {"dropout_seed", "dropout_offset"} & set(call)
