# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Cross-lane default for paged sliding-window prefill (host only).

An unpinned paged (or unspecified layout) request in the measured cohort is
routed to the paged dense grid body; one condition outside the cohort keeps the
unified route. The routed result binds the unified paged operands, adapted to
the dense runner, so the caller's tensors do not change.
"""

from __future__ import annotations

import dataclasses
from unittest import mock

import pytest

from dispatch.attention import AttentionRequest, bindings, dispatch_attention
from dispatch.attention.paged_dense_route import (
    PAGED_DENSE_ROUTE_CANDIDATE,
    routes_paged_dense,
)

from ._fake_paged_tensors import stand_in

_SQ, _HQ, _HKV, _D, _BS = 4096, 32, 8, 128, 64
_DENSE = frozenset(PAGED_DENSE_ROUTE_CANDIDATE.values())


def _request(arch, **overrides):
    fields = dict(
        batch=1,
        nhead_q=_HQ,
        nhead_k=_HKV,
        seqlen_q=_SQ,
        seqlen_k=_SQ,
        hdim_q=_D,
        hdim_v=_D,
        arch=arch,
        mask_type=1,
        dtype="bf16",
        sliding_window=4096,
        kv_block_size=_BS,
        num_cus=256 if arch == "gfx950" else 304,
    )
    fields.update(overrides)
    return AttentionRequest(**fields)


# In the cohort on both arches: the corners of the measured box.
_ROUTED = [
    dict(),
    dict(layout="paged"),
    dict(dtype="fp16"),
    dict(seqlen_q=512, seqlen_k=512, sliding_window=128, nhead_q=128),
    dict(
        seqlen_q=512, seqlen_k=512, hdim_q=64, hdim_v=64, sliding_window=256, nhead_q=64
    ),
    dict(seqlen_q=2048, seqlen_k=2048, kv_block_size=16),
    dict(seqlen_q=16384, seqlen_k=16384),
]

# One condition outside the cohort each, on both arches.
_NEAR_MISSES = {
    "batch2": dict(batch=2),
    "sq_lt_skv": dict(seqlen_q=2048),
    "short": dict(seqlen_q=256, seqlen_k=256),
    "long": dict(seqlen_q=32768, seqlen_k=32768),
    "no_window": dict(sliding_window=0),
    "narrow_window": dict(sliding_window=64),
    "wide_window": dict(sliding_window=8192),
    "no_mask": dict(mask_type=0, sliding_window=0),
    "bottom_right": dict(mask_type=2),
    "sinks": dict(use_sinks=True),
    "lse": dict(emit_lse=True),
    "mha": dict(nhead_q=8),
    "gqa32": dict(nhead_q=256),
    "d256": dict(hdim_q=256, hdim_v=256),
    "dense_layout": dict(layout="dense"),
    "pinned_unified": dict(algorithm="unified_2d"),
}


@pytest.mark.parametrize("arch", sorted(PAGED_DENSE_ROUTE_CANDIDATE))
@pytest.mark.parametrize("overrides", _ROUTED)
def test_cohort_routes_to_paged_dense(arch, overrides):
    req = _request(arch, **overrides)
    result = dispatch_attention(req)
    assert result.candidate.name == PAGED_DENSE_ROUTE_CANDIDATE[arch]
    assert result.request.layout == "paged"
    assert result.spec.kernel_spec.paged
    # The route is the candidate's default spec, reproducible by pinning it.
    pinned = dispatch_attention(
        dataclasses.replace(
            req,
            layout="paged",
            algorithm=result.candidate.algorithm,
            spec_id=result.candidate.spec_id,
        )
    )
    assert pinned.kernel_id == result.kernel_id


@pytest.mark.parametrize("arch", sorted(PAGED_DENSE_ROUTE_CANDIDATE))
@pytest.mark.parametrize("name", sorted(_NEAR_MISSES))
def test_near_miss_keeps_its_route(arch, name):
    req = _request(arch, **_NEAR_MISSES[name])
    assert not routes_paged_dense(req)
    if name == "dense_layout":
        return  # the contiguous dense auto-pin, not this route
    result = dispatch_attention(req)
    assert result.candidate.name not in _DENSE
    assert result.request.layout == req.layout


@pytest.mark.parametrize("seqlen", [8192, 16384])
@pytest.mark.parametrize("block", [16, 32])
def test_gfx942_small_pages_at_long_lengths_stay_unified(seqlen, block):
    req = _request("gfx942", seqlen_q=seqlen, seqlen_k=seqlen, kv_block_size=block)
    assert not routes_paged_dense(req)
    assert dispatch_attention(req).candidate.name not in _DENSE
    # gfx950 routes the same problem, and gfx942 routes it below 8192 rows.
    assert routes_paged_dense(dataclasses.replace(req, arch="gfx950"))
    assert routes_paged_dense(
        dataclasses.replace(req, seqlen_q=seqlen // 2 - 1, seqlen_k=seqlen // 2 - 1)
    )


def test_other_arches_are_not_routed():
    assert not routes_paged_dense(_request("gfx1201"))


@pytest.mark.parametrize(
    "flag", ["use_softcap", "use_alibi", "use_qq_bias", "use_fp8", "seqused_q"]
)
def test_unserved_features_are_not_routed(flag):
    # Requests no window candidate may serve; the predicate alone refuses them.
    assert not routes_paged_dense(_request("gfx950", **{flag: True}))


def _packed(shape):
    return stand_in(shape, "bf16")


def _i32(values):
    return stand_in((len(values),), "i32", values)


def _unified_operands(arch, **changes):
    pages = _SQ // _BS
    cache = stand_in((pages, _BS, _HKV, _D), "bf16")
    tensors = {
        "q": _packed((_SQ, _HQ, _D)),
        "k": cache,
        "v": cache,
        "out": _packed((_SQ, _HQ, _D)),
        "cu_seqlens_q": _i32([0, _SQ]),
        "seqused_k": _i32([_SQ]),
        "block_table": stand_in((1, pages), "i32", [list(range(pages))]),
        "softcap": 0.0,
        "sinks": None,
        "problem": object(),
    }
    tensors.update(changes)
    return tensors


def _host_view(array, shape, strides):
    # A host stand-in cannot be viewed on the device; describe the view instead.
    return stand_in(shape, array.dtype, strides=strides)


def _launch(result, tensors, bind_kw=None, launch_kw=None):
    seen = {}
    with mock.patch.object(
        bindings, "_dense_runner", return_value=lambda **kw: seen.update(kw)
    ), mock.patch("rocke.runtime.device_array.strided_view", _host_view):
        result.bind_torch(tensors, **(bind_kw or {})).launch(**(launch_kw or {}))
    return seen


@pytest.mark.parametrize("arch", sorted(PAGED_DENSE_ROUTE_CANDIDATE))
def test_routed_result_binds_the_unified_operands(arch):
    result = dispatch_attention(_request(arch))
    tensors = _unified_operands(arch)
    seen = _launch(result, tensors, dict(softmax_scale=0.25, k_scale=1.0))
    assert seen["q"].shape == seen["out"].shape == (1, _SQ, _HQ, _D)
    assert seen["q"].info().strides == (_SQ * _HQ * _D, _HQ * _D, _D, 1)
    assert seen["block_tables"] is tensors["block_table"]
    assert seen["kv_lens"] is tensors["seqused_k"]
    assert "cu_seqlens_q" not in seen
    assert seen["scale"] == 0.25
    assert seen["validate_paged"] is True
    assert seen["spec"].num_kv_blocks == _SQ // _BS
    # A launch-time scale, under either name.
    assert _launch(result, tensors, launch_kw=dict(softmax_scale=0.5))["scale"] == 0.5
    # Skipping the value checks also skips the cu_seqlens_q values.
    skipped = _launch(
        result,
        _unified_operands(arch, cu_seqlens_q=_i32([0, 1])),
        dict(unsafe_skip_paged_value_validation=True),
    )
    assert skipped["validate_paged"] is False


@pytest.mark.parametrize("arch", sorted(PAGED_DENSE_ROUTE_CANDIDATE))
@pytest.mark.parametrize(
    "changes, match",
    [
        (dict(cu_seqlens_q=_i32([0, 1])), "cu_seqlens_q must be"),
        (dict(cu_seqlens_q=_i32([0, 1, 2])), "cu_seqlens_q must have shape"),
        (dict(kv_lens=_i32([_SQ])), "not both"),
        (dict(block_table=None), "need block_table"),
        (dict(q=_packed((1, _SQ, _HQ, _D))), "q must be packed"),
        (dict(sinks=_i32([0])), "sinks"),
        (dict(softcap=30.0), "softcap"),
    ],
)
def test_unified_operands_are_checked(arch, changes, match):
    result = dispatch_attention(_request(arch))
    with pytest.raises(ValueError, match=match):
        _launch(result, _unified_operands(arch, **changes))


@pytest.mark.parametrize("arch", sorted(PAGED_DENSE_ROUTE_CANDIDATE))
@pytest.mark.parametrize(
    "bind_kw, launch_kw, match",
    [
        (dict(scale=0.5, softmax_scale=0.5), None, "both scale and softmax_scale"),
        (dict(k_scale=2.0), None, "k_scale"),
        (None, dict(cu_seqlens_q=_i32([0, _SQ])), "cu_seqlens_q"),
        (None, dict(softcap=0.0), "softcap"),
    ],
)
def test_unified_options_are_checked(arch, bind_kw, launch_kw, match):
    result = dispatch_attention(_request(arch))
    with pytest.raises(TypeError, match=match):
        _launch(result, _unified_operands(arch), bind_kw, launch_kw)
