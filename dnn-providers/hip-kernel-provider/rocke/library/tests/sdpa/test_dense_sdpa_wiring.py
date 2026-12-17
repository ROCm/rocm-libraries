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

from dispatch.sdpa.bind_dense import (
    _DECLINED,
    _dense_served,
    SDPA_DENSE_FEATURES,
    _dense_candidates,
    sdpa_dense_admits,
    sdpa_dense_candidates,
)
from dispatch.sdpa.bind_shared import to_attention_request
from dispatch.sdpa.common import (
    SDPA_FEATURES,
    SdpaBias,
    SdpaFp8,
)
from tests.sdpa.request_cases import (
    DROPOUT_VALUE_REFUSALS,
    bhsd,
    bshd,
    make_request,
    packed,
    paged,
    ragged_offset,
    dropout_dump_refusals,
    dropout_mask_refusals,
    explicit_dropout,
    seeded_dropout,
)

ARCHES = ("gfx942", "gfx950")
S = 256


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


@pytest.mark.parametrize("arch", ARCHES)
def test_bias_declines_do_not_deny_that_dense_candidates_declare_attn_bias(arch):
    """The shared bias text says no candidate declares additive-bias support. Some
    dense candidates do (``attn_bias``); the refusal is this binding's, so the dense
    text must not deny it, and must stop saying "declare" if none ever does."""
    assert any(
        "attn_bias" in c.capability.supports_features for c in _dense_candidates(arch)
    )
    for feature in ("bias", "bias_broadcast"):
        assert "no dense candidate declares" not in _DECLINED[feature]


_BASE = _dense_request(right_bound=0)
_LENS = packed((2, 1, 1, 1), "int32")
_DECLINED_CASES = {
    "kv_heads_differ": _dense_request(h_q=8, h_k=2, h_v=4),
    "d_v_differs": _dense_request(d_v=64),
    "dtype_mixed": replace(_BASE, o=bshd(2, 4, S, 128, "fp32")),
    "compute_dtype": replace(_BASE, compute_dtype="fp16"),
    "scale_tensor": replace(_BASE, scale_source="tensor", scale_tensor=packed((1,))),
    "bias": replace(_BASE, bias=SdpaBias(packed((2, 4, S, S)))),
    "bias_broadcast": replace(_BASE, bias=SdpaBias(packed((S, S)))),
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
# wording): nothing about the dense hardware or ABI rules out bias/alibi
# either, so they are tagged here too, not called permanent.
_NOT_YET_IMPLEMENTED_FEATURES = {
    "scale_tensor",
    "bias",
    "bias_broadcast",
    "alibi",
    "sinks",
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


# --- dropout -----------------------------------------------------------------


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("by_value", [False, True], ids=["device", "by_value"])
def test_seeded_dropout_is_served_by_a_dropout_spec(arch, by_value):
    req = replace(_BASE, arch=arch, dropout=seeded_dropout(0.2, by_value=by_value))
    _admitted(req)
    served, _ = _dense_served(req)
    for _, probe, spec in served:
        assert probe.dropout_p == 0.2
        assert spec.kernel_spec.dropout


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize(
    "group",
    [
        pytest.param(seeded_dropout(), id="seeded"),
        pytest.param(explicit_dropout((2, 4, S, S)), id="mask"),
    ],
)
def test_dropout_with_lse_and_causal_is_served(arch, group):
    req = replace(
        _BASE, arch=arch, right_bound=0, stats=packed((2, 4, S, 1)), dropout=group
    )
    _admitted(req)


def test_by_value_int32_seed_and_offset_are_served():
    """hipDNN's INT32 seed and offset: by value, the host widens them."""
    req = replace(
        _BASE, dropout=seeded_dropout(by_value=True, seed="int32", offset="int32")
    )
    _admitted(req)


def test_seeded_dropout_with_an_rng_dump_is_served():
    _admitted(
        replace(_BASE, dropout=replace(seeded_dropout(), rng_dump=packed((2, 4, S, S))))
    )


@pytest.mark.parametrize("why", sorted(dropout_dump_refusals(_BASE))[:1])
def test_rng_dump_the_launch_cannot_write_is_declined(why):
    group, fragment = dropout_dump_refusals(_BASE)[why]
    reason = _declined(replace(_BASE, dropout=group))
    assert reason.startswith("dropout: ") and fragment in reason, reason


@pytest.mark.parametrize("why", sorted(DROPOUT_VALUE_REFUSALS)[:1])
def test_dropout_the_kernels_cannot_take_is_declined(why):
    group, fragment = DROPOUT_VALUE_REFUSALS[why]
    reason = _declined(replace(_BASE, dropout=group))
    assert reason.startswith("dropout: ") and fragment in reason, reason


# --- explicit dropout mask ----------------------------------------------------


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize(
    "mask_dims", [(2, 4, S, S), (1, 4, S, S), (2, 1, S, S), (1, 1, S, S)]
)
@pytest.mark.parametrize("by_value", [False, True], ids=["device", "by_value"])
def test_explicit_mask_is_served_by_a_mask_spec(arch, mask_dims, by_value):
    req = replace(
        _BASE, arch=arch, dropout=explicit_dropout(mask_dims, by_value=by_value)
    )
    _admitted(req)
    served, _ = _dense_served(req)
    for _, probe, spec in served:
        assert probe.dropout_mask and probe.dropout_p == 0.0
        assert spec.kernel_spec.dropout_mask and not spec.kernel_spec.dropout


def test_explicit_mask_with_a_zero_probability_stays_a_mask_request():
    """hipDNN's p = 0 rule reads a mask as a dropout request still."""
    req = replace(
        _BASE, dropout=replace(explicit_dropout((2, 4, S, S)), probability=0.0)
    )
    _admitted(req)
    assert to_attention_request(req).dropout_mask


def test_seed_without_a_probability_has_no_attention_request():
    """The gates decline it; the translator must not read it as dropout off."""
    req = replace(_BASE, dropout=replace(seeded_dropout(), probability=None))
    assert req.dropout is not None
    with pytest.raises(ValueError, match="^dropout without a probability or a mask"):
        to_attention_request(req)


@pytest.mark.parametrize("why", sorted(dropout_mask_refusals(_BASE))[:1])
def test_explicit_mask_the_kernels_cannot_take_is_declined(why):
    group, feature, fragment = dropout_mask_refusals(_BASE)[why]
    reason = _declined(replace(_BASE, dropout=group))
    assert reason.startswith(f"{feature}: ") and fragment in reason, reason


def test_rng_dump_array_without_its_descriptor_is_refused():
    from dispatch.sdpa.bind_shared import dropout_dump_input

    with pytest.raises(ValueError, match="the request has no rng_dump"):
        dropout_dump_input(_BASE, {"rng_dump": object()})
