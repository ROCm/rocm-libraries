# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``dispatch.sdpa.bind_dense``: routing onto the dense attention candidates.

Every case uses a real ``SdpaRequest`` built from ``request_cases.py``, at
lengths the dense kernels take without an on-chip ragged path (S a multiple
of 256). Decline-reason assertions check the feature name the caller can act
on.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from rocke.tests.host_arrays import HostArray

from dispatch.sdpa.bind_dense import (
    _DECLINED,
    _DensePlan,
    SDPA_DENSE_FEATURES,
    _dense_candidates,
    sdpa_dense_admits,
    sdpa_dense_candidates,
)
from dispatch.sdpa.common import (
    SDPA_FEATURES,
    SdpaBias,
    SdpaDropout,
    SdpaFp8,
    SdpaTensor,
)
from tests.sdpa.request_cases import (
    bhsd,
    bshd,
    make_request,
    packed,
    paged,
    ragged_offset,
)

ARCHES = ("gfx942", "gfx950")
S = 256


class _At(HostArray):
    """A host-only array claiming the memory ``offset_bytes`` past ``base``'s
    first byte, in any dtype: the aliasing a caller can hand over."""

    def __init__(self, base, shape, dtype, *, offset_bytes=0, **kwargs):
        super().__init__(shape, dtype, **kwargs)
        self._at = base.info().data_ptr + offset_bytes

    def info(self):
        return replace(super().info(), data_ptr=self._at)


def _dense_request(arch="gfx950", d=128, dtype="fp16", s_q=S, s_kv=S, **overrides):
    return make_request(arch=arch, d=d, dtype=dtype, s_q=s_q, s_kv=s_kv, **overrides)


def _ragged(t):
    return replace(
        t, ragged_offset=ragged_offset(t.dims[0]), ragged_offset_multiplier=t.strides[2]
    )


def _declined(req):
    ok, reason = sdpa_dense_admits(req)
    assert not ok
    assert sdpa_dense_candidates(req) == ()
    return reason


# gfx942's D128 dense candidates in registry order: the tuned default, then the
# hipDNN ingestor's grids (14908). hqswz_aot does not serve these shapes.
_GFX942_D128_DENSE = (
    "attention_gfx942_dense",
    "attention_gfx942_dense_btminor_aot",
    "attention_gfx942_dense_persist_aot",
    "attention_gfx942_dense_qbminor",
)


def _admitted(req):
    ok, reason = sdpa_dense_admits(req)
    assert ok, reason
    names = sdpa_dense_candidates(req)
    assert names
    return names


# --- every feature is carried or declined ------------------------------------


def test_every_sdpa_feature_is_classified_exactly_once():
    declined = frozenset(_DECLINED)
    assert SDPA_DENSE_FEATURES | declined == SDPA_FEATURES
    assert not SDPA_DENSE_FEATURES & declined


def test_decline_reasons_start_with_their_feature():
    for feature, reason in _DECLINED.items():
        assert reason.startswith(f"{feature}: "), feature


_BASE = _dense_request(right_bound=0)
_LENS = packed((2, 1, 1, 1), "int32")
_DECLINED_CASES = {
    "kv_heads_differ": _dense_request(h_q=8, h_k=2, h_v=4),
    "d_v_differs": _dense_request(d_v=64),
    "dtype_mixed": replace(_BASE, o=bshd(2, 4, S, 128, "fp32")),
    "compute_dtype": replace(_BASE, compute_dtype="fp16"),
    "scale_tensor": replace(_BASE, scale_source="tensor", scale_tensor=packed((1,))),
    "alibi": replace(_BASE, alibi=True),
    "sinks": replace(_BASE, sink_token=packed((1, 4, 1, 1))),
    "padded": replace(_BASE, padding_mask=True, seq_len_q=_LENS, seq_len_kv=_LENS),
    "ragged": replace(
        _BASE,
        q=_ragged(_BASE.q),
        k=_ragged(_BASE.k),
        v=_ragged(_BASE.v),
        o=_ragged(_BASE.o),
    ),
    "dropout": replace(_BASE, dropout=SdpaDropout(0.1)),
    "paged": paged(_BASE),
    "block_mask": replace(_BASE, block_mask=packed((2, 4, 1, 1), "uint8")),
    "fp8": _dense_request(dtype="fp8_e4m3", fp8=SdpaFp8(descale_q=packed((1,)))),
    "fp8_s_o": _dense_request(
        dtype="fp8_e4m3", fp8=SdpaFp8(descale_q=packed((1,)), scale_o=packed((1,)))
    ),
    "max_sum_exp": replace(
        _BASE, max=packed((2, 4, S, 1)), sum_exp=packed((2, 4, S, 1))
    ),
}


def test_every_declined_feature_has_a_case():
    assert set(_DECLINED_CASES) == set(_DECLINED)


@pytest.mark.parametrize("feature", sorted(_DECLINED_CASES))
def test_declined_feature_is_declined_with_a_declined_features_reason(feature):
    req = _DECLINED_CASES[feature]
    assert feature in req.features()
    reason = _declined(req)
    assert reason.split(":")[0] in req.features() & set(_DECLINED)


# A NOT_YET_IMPLEMENTED decline names an implementation shortcut with its own
# follow-on (a reference oracle, a schema), not a permanent kernel/ABI limit.
# Same set as the unified gate (bind_shared.declined_table shares the
# wording): nothing about the dense hardware or ABI rules out alibi either, so
# it is tagged here too, not called permanent.
_NOT_YET_IMPLEMENTED_FEATURES = {
    "scale_tensor",
    "alibi",
    "sinks",
    "dropout",
    "paged",
    "block_mask",
    "fp8",
    "fp8_s_o",
}


@pytest.mark.parametrize("feature", sorted(_NOT_YET_IMPLEMENTED_FEATURES))
def test_shortcut_declines_are_tagged_not_yet_implemented(feature):
    assert "NOT_YET_IMPLEMENTED" in _DECLINED[feature]


@pytest.mark.parametrize(
    "feature", sorted(set(_DECLINED) - _NOT_YET_IMPLEMENTED_FEATURES)
)
def test_permanent_declines_are_not_tagged_not_yet_implemented(feature):
    assert "NOT_YET_IMPLEMENTED" not in _DECLINED[feature]


# --- arch ---------------------------------------------------------------------


def test_unknown_arch_declines():
    assert "arch" in _declined(_dense_request(arch="gfx000"))


def test_arch_without_a_dense_candidate_declines():
    assert "no dense candidate for arch" in _declined(_dense_request(arch="gfx1151"))


# --- value checks on carried hints -------------------------------------------


def test_mma_core_mode_matching_the_dtype_is_admitted():
    _admitted(replace(_BASE, mma_core_mode="fp16"))


def test_mma_core_mode_other_than_the_dtype_is_declined():
    assert _declined(replace(_BASE, mma_core_mode="fp32")).startswith("mma_core_mode:")


def test_implementation_composite_is_declined():
    assert _declined(replace(_BASE, implementation="composite")).startswith(
        "implementation_hint:"
    )


@pytest.mark.parametrize(
    "pin",
    [
        {"algorithm": "attention_dense_grid"},
        {"spec_id": "gfx950_dense_grid"},
        {"tuning_id": "t0"},
        {"tuning_knobs": (("block_m", 128),)},
    ],
    ids=["algorithm", "spec_id", "tuning_id", "tuning_knobs"],
)
def test_dispatch_pin_is_declined(pin):
    """The binding picks the dense variant itself, so a pin would be ignored."""
    assert _declined(replace(_BASE, **pin)).startswith("dispatch_pin:")


@pytest.mark.parametrize("scale", [2.0**5, 2.0**-70])
def test_gfx950_scale_outside_the_kernel_range_is_declined(scale):
    """The gfx950 dense kernel takes a scale in [2^-64, 2^4]; an
    ``AttentionRequest`` cannot carry the scale, so the gate checks it."""
    assert _declined(replace(_BASE, scale=scale)).startswith("scale:")


def test_non_finite_scale_is_declined():
    assert _declined(replace(_BASE, scale=float("nan"))).startswith("scale:")


# --- carried features --------------------------------------------------------


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("d", (64, 128))
@pytest.mark.parametrize("dtype", ("fp16", "bf16"))
def test_causal_top_left_is_admitted(arch, d, dtype):
    _admitted(_dense_request(arch=arch, d=d, dtype=dtype, right_bound=0))


@pytest.mark.parametrize("arch", ARCHES)
def test_full_attention_is_admitted_at_equal_lengths(arch):
    _admitted(_dense_request(arch=arch))


@pytest.mark.parametrize("arch", ARCHES)
def test_top_left_window_is_admitted(arch):
    _admitted(_dense_request(arch=arch, left_bound=64, right_bound=0))


@pytest.mark.parametrize("arch", ARCHES)
def test_lse_is_admitted(arch):
    _admitted(replace(_BASE, arch=arch, stats=packed((2, 4, S, 1))))


@pytest.mark.parametrize(
    "req",
    [
        _dense_request(right_bound=0, layout=bhsd),
        replace(_BASE, k=bhsd(2, 4, S, 128)),
        replace(_BASE, o=bhsd(2, 4, S, 128)),
        replace(
            _BASE,
            q=replace(
                _BASE.q, strides=(_BASE.q.strides[0] + 64,) + _BASE.q.strides[1:]
            ),
        ),
        replace(_BASE, q=replace(_BASE.q, alignment=4)),
        _dense_request(h_q=8, h_k=2, right_bound=0),
    ],
    ids=[
        "bhsd",
        "kv_layout_differs",
        "o_layout_differs",
        "batch_stride",
        "unaligned",
        "gqa",
    ],
)
def test_layouts_and_gqa_are_admitted(req):
    _admitted(req)


# --- bias --------------------------------------------------------------------


def _biased(tensor, arch="gfx950"):
    return _dense_request(arch=arch, right_bound=0, bias=SdpaBias(tensor))


def _bias_reaching(max_idx):
    """A ``(2, 4, S, S)`` bias whose largest element index is ``max_idx``."""
    tail = 3 * S * S + (S - 1) * S + (S - 1)
    return SdpaTensor("fp32", (2, 4, S, S), (max_idx - tail, S * S, S, 1))


_BIAS_ADMITTED = {
    "full": packed((2, 4, S, S)),
    "batch_head_broadcast": packed((1, 1, S, S)),
    "per_key": packed((1, 1, 1, S)),
    "head_broadcast": packed((2, 1, S, S)),
    "row_padded": SdpaTensor(
        "fp32", (2, 4, S, S), (4 * S * (S + 8), S * (S + 8), S + 8, 1)
    ),
    "expanded": SdpaTensor("fp32", (2, 4, S, S), (0, 0, S, 1)),
}


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("bias", _BIAS_ADMITTED.values(), ids=list(_BIAS_ADMITTED))
def test_an_fp32_bias_is_admitted_by_the_candidates_that_declare_attn_bias(arch, bias):
    req = _biased(bias, arch)
    assert "bias" in req.features()
    declaring = {
        c.name
        for c in _dense_candidates(arch)
        if "attn_bias" in c.capability.supports_features
    }
    assert set(_admitted(req)) <= declaring


# id -> (bias, text its decline reason must carry, whether the decline is a
# NOT_YET_IMPLEMENTED binding shortcut rather than a kernel limit)
_BIAS_DECLINED = {
    "fp16": (
        packed((2, 4, S, S), "fp16"),
        "fp32 bias in place; fp16 is not converted",
        True,
    ),
    "bf16": (
        packed((2, 4, S, S), "bf16"),
        "fp32 bias in place; bf16 is not converted",
        True,
    ),
    "key_broadcast": (
        packed((2, 4, S, 1)),
        f"key dim must equal seqlen_kv={S}, got 1",
        True,
    ),
    # A [B, H, S_kv, S_q] tensor transposed to [B, H, S_q, S_kv].
    "key_stride": (
        SdpaTensor("fp32", (2, 4, S, S), (4 * S * S, S * S, 1, S)),
        "contiguous along Skv",
        True,
    ),
    "past_i32": (
        _bias_reaching(2**31),
        "exceeds the kernels' i32 bias addressing",
        False,
    ),
}


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize(
    "bias,why,shortcut", _BIAS_DECLINED.values(), ids=list(_BIAS_DECLINED)
)
def test_a_bias_the_kernels_cannot_read_in_place_is_declined_with_its_reason(
    arch, bias, why, shortcut
):
    reason = _declined(_biased(bias, arch))
    assert reason.startswith("bias: ")
    assert why in reason
    assert ("NOT_YET_IMPLEMENTED" in reason) == shortcut


def test_the_i32_bias_limit_is_on_the_largest_element_index():
    _admitted(_biased(_bias_reaching(2**31 - 1)))


def test_a_ragged_bias_is_declined_as_ragged():
    assert _declined(_biased(_ragged(packed((2, 4, S, S))))).startswith("ragged:")


# --- band ----------------------------------------------------------------------


def test_gfx950_bottom_right_causal_is_admitted_on_the_grid_body():
    """Only the grid body runs a moving bottom-right diagonal."""
    req = _dense_request(s_q=S, s_kv=2 * S, right_bound=0, diagonal="bottom_right")
    names = _admitted(req)
    assert all("persist" not in n for n in names)


def test_gfx942_bottom_right_causal_is_admitted():
    """gfx942's dense candidates serve a moving bottom-right diagonal."""
    req = _dense_request(
        arch="gfx942", s_q=S, s_kv=2 * S, right_bound=0, diagonal="bottom_right"
    )
    assert _admitted(req) == _GFX942_D128_DENSE


def test_gfx950_bottom_right_window_with_unequal_lengths_is_declined():
    """The dense body anchors windows top-left."""
    req = _dense_request(
        s_q=S, s_kv=2 * S, left_bound=64, right_bound=0, diagonal="bottom_right"
    )
    _declined(req)


def test_gfx950_lookahead_band_is_admitted():
    _admitted(_dense_request(left_bound=64, right_bound=2))


# --- the candidates' own rules decide ----------------------------------------


def test_gfx942_non_tile_multiple_length_is_declined_with_the_kernels_reason():
    """No length rule here: the reason is the gfx942 kernel's own."""
    reason = _declined(_dense_request(arch="gfx942", s_q=200, s_kv=200, right_bound=0))
    assert "attention_gfx942_dense" in reason


def test_unsupported_head_size_is_declined_with_the_kernels_reason():
    reason = _declined(_dense_request(d=32, right_bound=0))
    assert "head_size" in reason


# --- choice and consistency --------------------------------------------------


def test_gfx950_launches_the_first_variant_in_registry_order():
    names = _admitted(_BASE)
    assert names[0] == "attention_gfx950_dense_grid"


def test_gfx942_launches_the_tuned_default_first():
    """The tuned default leads registry order, so it is the one launched."""
    assert _admitted(replace(_BASE, arch="gfx942")) == _GFX942_D128_DENSE


def test_candidates_is_empty_exactly_when_admits_is_false():
    cases = [
        _dense_request(d=32),
        paged(_BASE),
        _dense_request(arch="gfx942", s_q=200, s_kv=200),
        replace(_BASE, algorithm="attention_dense_grid"),
        _BASE,
        replace(_BASE, arch="gfx942"),
    ]
    for req in cases:
        ok, _ = sdpa_dense_admits(req)
        assert bool(sdpa_dense_candidates(req)) == ok


# --- the bias must not share memory with a caller-owned output ---------------
#
# The check compares byte spans, not dtypes, so an fp16 O and an fp32 bias that
# alias one allocation pass the gate and reach ``_DensePlan``, which is the only
# guard. Host-only arrays stand in for the device ones: no GPU or torch.


@pytest.fixture
def host_plan(monkeypatch):
    """``_DensePlan`` over host arrays: the views and workspaces it would take
    from the device are host stand-ins at the same address."""
    monkeypatch.setattr(
        "dispatch.sdpa.bind_dense.strided_view",
        lambda array, shape, strides: _At(
            array, shape, array.info().dtype, strides=strides
        ),
    )
    monkeypatch.setattr(
        "dispatch.sdpa.bind_dense.device_workspace",
        lambda shape, dtype, *, like: HostArray(shape, dtype),
    )
    return _DensePlan


def _host(desc):
    return HostArray(desc.dims, desc.dtype, strides=desc.strides)


def _biased_request(layout, **overrides):
    req = _dense_request(
        layout=layout, bias=SdpaBias(packed((2, 4, S, S))), **overrides
    )
    assert sdpa_dense_admits(req)[0]
    return req


def _tensors(req):
    tensors = {n: _host(getattr(req, n)) for n in ("q", "k", "v", "o")}
    if req.stats is not None:
        tensors["stats"] = _host(req.stats)
    return tensors


def _bias_over(base, offset_bytes=0):
    return _At(base, (2, 4, S, S), "fp32", offset_bytes=offset_bytes)


# O is used in place for a BSHD request and copied through a workspace for BHSD.
@pytest.mark.parametrize("layout", [bshd, bhsd], ids=["o_in_place", "o_copied"])
def test_a_bias_over_o_is_refused(host_plan, layout):
    req = _biased_request(layout)
    tensors = _tensors(req)
    tensors["bias"] = _bias_over(tensors["o"])
    with pytest.raises(ValueError, match="bias shares memory with o"):
        host_plan(req, tensors)


@pytest.mark.parametrize("layout", [bshd, bhsd], ids=["o_in_place", "o_copied"])
def test_a_bias_overlapping_o_by_one_element_is_refused(host_plan, layout):
    req = _biased_request(layout)
    tensors = _tensors(req)
    start, end = tensors["o"].info().byte_span()
    tensors["bias"] = _bias_over(tensors["o"], offset_bytes=end - start - 2)
    with pytest.raises(ValueError, match="bias shares memory with o"):
        host_plan(req, tensors)


@pytest.mark.parametrize("layout", [bshd, bhsd], ids=["o_in_place", "o_copied"])
def test_a_bias_after_o_is_accepted(host_plan, layout):
    """The control: the same arrays, the bias starting at O's end, build."""
    req = _biased_request(layout)
    tensors = _tensors(req)
    start, end = tensors["o"].info().byte_span()
    tensors["bias"] = _bias_over(tensors["o"], offset_bytes=end - start)
    assert host_plan(req, tensors).bias is tensors["bias"]


@pytest.mark.parametrize("layout", [bshd, bhsd], ids=["o_in_place", "o_copied"])
def test_a_bias_over_the_stats_is_refused(host_plan, layout):
    req = _biased_request(layout, stats=packed((2, 4, S, 1)))
    tensors = _tensors(req)
    tensors["bias"] = _bias_over(tensors["stats"])
    with pytest.raises(ValueError, match="bias shares memory with stats"):
        host_plan(req, tensors)
