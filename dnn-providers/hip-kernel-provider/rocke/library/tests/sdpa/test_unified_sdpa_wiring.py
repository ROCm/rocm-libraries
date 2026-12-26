# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``dispatch.sdpa.bind_unified``: routing onto the unified attention candidates.

Every case uses a real ``SdpaRequest`` built from ``request_cases.py``.
Decline-reason assertions check the feature name the caller can act on.
"""

from __future__ import annotations

import itertools
import tracemalloc
from dataclasses import replace

import numpy as np
import pytest

from rocke.tests.host_arrays import HostArray

from dispatch.attention import attention_problem
from dispatch.sdpa.bind_dense import sdpa_dense_admits
from dispatch.sdpa.bind_shared import (
    dropout_launch_inputs,
    kept_keys,
    to_attention_request,
)
from dispatch.sdpa.bind_unified import (
    _DECLINED,
    _lengths,
    SDPA_UNIFIED_FEATURES,
    sdpa_unified_admits,
    sdpa_unified_candidates,
)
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

UNIFIED_HEAD_SIZES = (64, 128, 256)
ARCHES = ("gfx942", "gfx950")


def _unified_request(arch="gfx950", d=128, dtype="fp16", **overrides):
    return make_request(arch=arch, d=d, dtype=dtype, **overrides)


def _ragged(t):
    return replace(
        t, ragged_offset=ragged_offset(t.dims[0]), ragged_offset_multiplier=t.strides[2]
    )


def _declined(req):
    ok, reason = sdpa_unified_admits(req)
    assert not ok
    assert sdpa_unified_candidates(req) == ()
    return reason


def _admitted(req):
    ok, reason = sdpa_unified_admits(req)
    assert ok, reason
    assert sdpa_unified_candidates(req)


# --- every feature is carried or declined ------------------------------------


def test_every_sdpa_feature_is_classified_exactly_once():
    declined = frozenset(_DECLINED)
    assert SDPA_UNIFIED_FEATURES | declined == SDPA_FEATURES
    assert not SDPA_UNIFIED_FEATURES & declined


def test_decline_reasons_start_with_their_feature():
    for feature, reason in _DECLINED.items():
        assert reason.startswith(f"{feature}: "), feature


_BASE = _unified_request()
_DECODE = _unified_request(s_q=1, s_kv=64)
_DECLINED_CASES = {
    "kv_heads_differ": _unified_request(h_q=8, h_k=2, h_v=4),
    "dtype_mixed": replace(_BASE, o=bshd(2, 4, 8, 128, "fp32")),
    "compute_dtype": replace(_BASE, compute_dtype="fp16"),
    "scale_tensor": replace(_BASE, scale_source="tensor", scale_tensor=packed((1,))),
    "alibi": replace(_BASE, alibi=True),
    "sinks": replace(_BASE, sink_token=packed((1, 4, 1, 1))),
    "paged": paged(_BASE),
    "block_mask": replace(_BASE, block_mask=packed((2, 4, 1, 1), "uint8")),
    "fp8": _unified_request(dtype="fp8_e4m3", fp8=SdpaFp8(descale_q=packed((1,)))),
    "fp8_s_o": _unified_request(
        dtype="fp8_e4m3", fp8=SdpaFp8(descale_q=packed((1,)), scale_o=packed((1,)))
    ),
    "max_sum_exp": replace(
        _DECODE, max=packed((2, 4, 1, 1)), sum_exp=packed((2, 4, 1, 1))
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
_NOT_YET_IMPLEMENTED_FEATURES = {
    "scale_tensor",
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


# --- additive bias -------------------------------------------------------------


def _biased(dims=(2, 4, 8, 8), dtype="fp32", **overrides):
    return _unified_request(bias=SdpaBias(packed(dims, dtype)), **overrides)


@pytest.mark.parametrize("dims", [(2, 4, 8, 8), (1, 1, 8, 8), (8, 8), (2, 4, 1, 8)])
@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
def test_a_bias_is_admitted_on_gfx950(dims, dtype):
    req = _biased(dims, dtype)
    assert {"bias"} <= req.features()
    _admitted(req)


def test_a_broadcast_bias_is_carried():
    req = _biased((8, 8))
    assert {"bias", "bias_broadcast"} <= req.features()
    _admitted(req)


def test_a_bias_with_lse_and_a_causal_band_is_admitted():
    _admitted(_biased(stats=packed((2, 4, 8, 1), "fp32"), right_bound=0))


def test_a_bias_is_declined_on_gfx942():
    _admitted(_unified_request(arch="gfx942", right_bound=0))
    assert "bias" in _declined(_biased(arch="gfx942", right_bound=0))


@pytest.mark.parametrize("dtype", ["bool", "int32", "fp8_e4m3"])
def test_a_bias_that_cannot_become_f32_is_declined(dtype):
    req = _biased((2, 4, 8, 8), dtype)
    assert {"bias"} <= req.features()
    assert _declined(req).startswith("bias: ")


def test_a_ragged_bias_is_declined_as_not_yet_implemented():
    # Nothing in the hardware or the ABI rules a ragged bias out: the kernels' bias
    # address just has no per-sequence offset yet.
    t = packed((2, 4, 8, 8), "fp32")
    reason = _declined(_unified_request(bias=SdpaBias(_ragged(t))))
    assert reason.startswith("bias: NOT_YET_IMPLEMENTED: a ragged bias is not carried")


def test_a_bias_past_the_i32_addressing_is_declined():
    req = _biased((2, 4, 8, 2**28), s_kv=2**28)
    assert "bias" in _declined(req)


def test_the_translated_request_carries_the_bias():
    from dispatch.sdpa.bind_shared import to_attention_request

    assert to_attention_request(_biased()).use_attn_bias is True
    assert to_attention_request(_unified_request()).use_attn_bias is False


# --- head_dim / arch validity ------------------------------------------------


def test_unsupported_head_dim_reports_head_dim_before_a_feature_gap():
    req = paged(_unified_request(d=32))
    assert "head_dim" in _declined(req)


def test_unknown_arch_declines():
    assert "arch" in _declined(_unified_request(arch="gfx000"))


# --- value checks on carried hints -------------------------------------------


def test_mma_core_mode_matching_the_dtype_is_admitted():
    _admitted(replace(_BASE, mma_core_mode="fp16"))


def test_mma_core_mode_other_than_the_dtype_is_declined():
    assert _declined(replace(_BASE, mma_core_mode="fp32")).startswith("mma_core_mode:")


def test_implementation_unified_is_admitted():
    _admitted(replace(_BASE, implementation="unified"))


def test_implementation_composite_is_declined():
    assert _declined(replace(_BASE, implementation="composite")).startswith(
        "implementation_hint:"
    )


# The gfx942 4-warp bodies mask declined positions with -1e30 and *then*
# multiply by the scale: a zero scale brings masked positions back to logit 0
# and a negative one makes them the largest, so the gate admits only a finite,
# positive scale. Torch-free, so CI runs it.
_BAD_SCALES = (0.0, -1.0, float("nan"), float("inf"), float("-inf"))


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("scale", _BAD_SCALES, ids=[str(s) for s in _BAD_SCALES])
def test_non_positive_or_non_finite_scale_is_declined(arch, scale):
    req = _unified_request(arch=arch, right_bound=0, scale=scale)
    assert _declined(req).startswith("scale:")


@pytest.mark.parametrize("arch", ARCHES)
def test_positive_finite_scale_is_admitted(arch):
    _admitted(_unified_request(arch=arch, right_bound=0, scale=0.5))


def test_padding_mask_without_seq_len_tensors_is_declined():
    assert _declined(replace(_BASE, padding_mask=True)).startswith("padded:")


@pytest.mark.parametrize(
    "pin",
    [
        {"algorithm": "unified_2d"},
        {"algorithm": "no_such_algorithm"},
        {"spec_id": "no_such_spec"},
        {"tuning_id": "t0"},
        {"tuning_knobs": (("block_m", 64),)},
    ],
    ids=["algorithm", "unknown_algorithm", "spec_id", "tuning_id", "tuning_knobs"],
)
def test_dispatch_pin_is_declined(pin):
    """The unified launch takes no pin, so a pinned request would run unpinned."""
    assert _declined(replace(_BASE, **pin)).startswith("dispatch_pin:")


# --- carried features --------------------------------------------------------


@pytest.mark.parametrize("d", UNIFIED_HEAD_SIZES)
@pytest.mark.parametrize("dtype", ("fp16", "bf16"))
def test_full_attention_is_admitted_on_gfx950(d, dtype):
    _admitted(_unified_request(arch="gfx950", d=d, dtype=dtype))


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("d", UNIFIED_HEAD_SIZES)
@pytest.mark.parametrize("dtype", ("fp16", "bf16"))
def test_causal_is_admitted(arch, d, dtype):
    _admitted(_unified_request(arch=arch, d=d, dtype=dtype, right_bound=0))


@pytest.mark.parametrize(
    "req",
    [
        _unified_request(layout=bhsd),
        replace(_BASE, k=bhsd(2, 4, 8, 128)),
        replace(_BASE, o=bhsd(2, 4, 8, 128)),
        replace(
            _BASE,
            q=replace(
                _BASE.q, strides=(_BASE.q.strides[0] + 64,) + _BASE.q.strides[1:]
            ),
        ),
        replace(_BASE, q=replace(_BASE.q, alignment=4)),
    ],
    ids=["bhsd", "kv_layout_differs", "o_layout_differs", "batch_stride", "unaligned"],
)
def test_layouts_are_admitted(req):
    _admitted(req)


def test_padded_is_admitted():
    lens = packed((2, 1, 1, 1), "int32")
    _admitted(replace(_BASE, padding_mask=True, seq_len_q=lens, seq_len_kv=lens))


def test_ragged_is_admitted():
    _admitted(
        replace(
            _BASE,
            q=_ragged(_BASE.q),
            k=_ragged(_BASE.k),
            v=_ragged(_BASE.v),
            o=_ragged(_BASE.o),
        )
    )


def test_causal_bottom_right_is_admitted():
    _admitted(_unified_request(s_q=4, s_kv=8, right_bound=0, diagonal="bottom_right"))


def test_sliding_window_is_admitted():
    _admitted(replace(_BASE, left_bound=4, right_bound=0))


def test_lse_is_admitted_on_a_decode_shape():
    """A decode shape (one query token) reaches the split-KV (3D) path, which
    writes LSE on gfx942/gfx950."""
    req = replace(_unified_request(s_q=1, s_kv=4096), stats=packed((2, 4, 1, 1)))
    _admitted(req)
    assert sdpa_unified_candidates(req) == ("attention_unified_3d",)


def test_lse_is_admitted_on_a_prefill_shape_via_tiled_2d():
    """A prefill shape reaches the tiled 2D path, which also writes LSE on
    gfx942/gfx950 (``_reject_lse`` in ``kernels/common/attention_unified.py``
    gates both paths, not only split-KV)."""
    req = replace(_BASE, stats=packed((2, 4, 8, 1)))
    _admitted(req)
    assert sdpa_unified_candidates(req) == ("attention_unified_2d",)


# --- seq_len_* host validation (torch-free, so CI runs it) ----------------------
# ``seq_len_q`` / ``seq_len_kv`` become cu_seqlens_q / seqused_k, which bound the
# kernel's Q and K/V reads; ``_lengths`` reaches ``validate_lengths`` before any
# launch. The range/count rule itself is covered in ``tests/test_sdpa_seqlen.py``.


class _Plain:
    lengths = None


@pytest.mark.parametrize(
    "key,given,extent,match",
    [
        ("seq_len_q", [2, 1], 1, r"every length must satisfy 0 <= len <= 1"),
        ("seq_len_q", [-1, 1], 1, "every length must be >= 0"),
        ("seq_len_q", [1, 1, 1], 1, "expected 2 per-batch lengths, got 3"),
        ("seq_len_kv", [17, 16], 16, r"every length must satisfy 0 <= len <= 16"),
        ("seq_len_kv", [-1, 16], 16, "every length must be >= 0"),
        ("seq_len_kv", [16], 16, "expected 2 per-batch lengths, got 1"),
    ],
)
def test_invalid_seq_len_is_refused(key, given, extent, match):
    with pytest.raises(ValueError, match=f"{key}: .*{match}|{key}: {match}"):
        _lengths(given, key, _Plain(), 2, extent)


@pytest.mark.parametrize(
    "module",
    ["bind_shared", "bind_unified", "bind_dense", "hipdnn", "common"],
)
def test_sdpa_module_all_names_resolve(module):
    import importlib

    mod = importlib.import_module(f"dispatch.sdpa.{module}")
    assert [n for n in mod.__all__ if not hasattr(mod, n)] == []
    assert len(mod.__all__) == len(set(mod.__all__))


def test_valid_seq_len_and_defaults():
    assert _lengths([1, 3], "seq_len_q", _Plain(), 2, 4) == [1, 3]
    assert _lengths(None, "seq_len_q", _Plain(), 2, 4) == [4, 4]


def test_seq_len_past_the_ragged_lengths_is_refused():
    class RaggedK:
        lengths = [8, 16]

    with pytest.raises(ValueError, match="exceeds the ragged lengths"):
        _lengths([16, 16], "seq_len_kv", RaggedK(), 2, 16)


# --- hipDNN's left_bound ------------------------------------------------------


@pytest.mark.parametrize("left_bound", (1, 4, 63, 64))
def test_sliding_window_keeps_exactly_left_bound_keys(left_bound):
    """hipDNN's ``left_bound = L`` keeps exactly the L keys ending at the
    diagonal, not FlashAttention's ``window = W`` keeping W + 1. The request
    translation must hand the attention candidates that same L, so a
    reintroduced ``+ 1`` there fails here (the oracle's own conversion alone
    would not notice).
    """
    from dispatch.sdpa.bind_shared import to_attention_request
    from rocke.numeric.sdpa_reference import hipdnn_left_to_window, keep

    s_kv = 128
    req = _unified_request(
        s_q=1, s_kv=s_kv, left_bound=left_bound, right_bound=0, diagonal="bottom_right"
    )
    window = hipdnn_left_to_window(left_bound)
    oracle_kept = [
        k for k in range(s_kv) if keep(0, k, 1, s_kv, "bottom_right", window, 0)
    ]
    assert len(oracle_kept) == left_bound
    assert to_attention_request(req).sliding_window == left_bound
    first, last = kept_keys(s_q=1, s_kv=s_kv, top_left=False, left=window, right=0)
    assert (first[0], last[0]) == (oracle_kept[0], oracle_kept[-1])


# --- band faithfulness -------------------------------------------------------


def test_gfx942_full_attention_is_declined():
    """gfx942's unified kernels serve NO_MASK with the bottom-right causal body
    (see ``normalize_band``), so full attention would come back causal."""
    reason = _declined(_unified_request(arch="gfx942"))
    assert reason.startswith("band:")
    assert "full attention" in reason


def test_gfx942_full_attention_decode_is_admitted():
    """With one query row, bottom-right causal keeps every key."""
    _admitted(_unified_request(arch="gfx942", s_q=1, s_kv=4096))


def test_gfx942_ragged_full_attention_decode_is_admitted():
    base = _unified_request(arch="gfx942", s_q=1, s_kv=64)
    _admitted(
        replace(
            base,
            q=_ragged(base.q),
            k=_ragged(base.k),
            v=_ragged(base.v),
            o=_ragged(base.o),
        )
    )


def test_gfx942_noncausal_band_is_declined():
    req = replace(_unified_request(arch="gfx942"), left_bound=3, right_bound=1)
    assert _declined(req).startswith("band:")


def test_gfx950_noncausal_band_is_admitted():
    _admitted(replace(_BASE, left_bound=3, right_bound=1))


# Arches outside the attention layer's band dispatch: the unified problem is
# always built bottom-right causal there, whatever band the request names.
NON_BAND_ARCHES = ("gfx1151", "gfx1201", "gfx90a", "gfx1100")


@pytest.mark.parametrize("arch", NON_BAND_ARCHES)
@pytest.mark.parametrize(
    "bounds", [{"right_bound": 0}, {"left_bound": 3, "right_bound": 0}]
)
def test_non_band_arch_top_left_with_unequal_lengths_is_declined(arch, bounds):
    req = _unified_request(arch=arch, s_q=4, s_kv=8, **bounds)
    assert _declined(req).startswith("band:")


@pytest.mark.parametrize("arch", NON_BAND_ARCHES)
def test_non_band_arch_bottom_right_causal_is_admitted(arch):
    _admitted(
        _unified_request(
            arch=arch, s_q=4, s_kv=8, right_bound=0, diagonal="bottom_right"
        )
    )


@pytest.mark.parametrize("arch", NON_BAND_ARCHES)
def test_non_band_arch_square_top_left_causal_is_admitted(arch):
    """At ``s_q == s_kv`` with fixed lengths the two diagonals coincide."""
    _admitted(_unified_request(arch=arch, right_bound=0))


@pytest.mark.parametrize("arch", NON_BAND_ARCHES)
def test_non_band_arch_full_attention_is_declined(arch):
    assert "full attention" in _declined(_unified_request(arch=arch))


def _dense_keep(s_q, s_kv, top_left, left, right):
    q = np.arange(s_q)[:, None]
    k = np.arange(s_kv)[None, :]
    d = q + (0 if top_left else s_kv - s_q)
    keep = np.ones((s_q, s_kv), dtype=bool)
    if right >= 0:
        keep &= k <= d + right
    if left >= 0:
        keep &= k >= d - left
    return keep


def test_kept_keys_matches_the_dense_mask():
    for s_q, s_kv, top_left, left, right in itertools.product(
        (1, 3, 8), (1, 5, 8), (True, False), (-1, 0, 2, 9), (-1, 0, 1, 9)
    ):
        first, last = kept_keys(s_q, s_kv, top_left, left, right)
        keep = _dense_keep(s_q, s_kv, top_left, left, right)
        k = np.arange(s_kv)[None, :]
        assert np.array_equal(keep, (k >= first[:, None]) & (k <= last[:, None])), (
            s_q,
            s_kv,
            top_left,
            left,
            right,
        )


def test_long_context_band_check_is_not_quadratic():
    """gfx942 resolves square top-left causal to bottom-right, so the gate
    compares kept keys; at 128k a dense mask would need tens of GiB."""
    req = _unified_request(arch="gfx942", s_q=131072, s_kv=131072, right_bound=0)
    tracemalloc.start()
    try:
        _admitted(req)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 64 << 20, peak


# --- d=256 -------------------------------------------------------------------


@pytest.mark.parametrize("arch", ARCHES)
def test_d256_decode_reaches_the_dedicated_decode_candidate(arch):
    """``attention_d256_decode`` serves gfx942 decode as well as gfx950."""
    req = _unified_request(arch=arch, d=256, dtype="bf16", s_q=1, s_kv=4096)
    _admitted(req)
    assert "attention_d256_decode" in sdpa_unified_candidates(req)


def _gfx942_d256_fast(req) -> bool:
    from dispatch.attention.common import attention_problem
    from dispatch.sdpa.bind_shared import to_attention_request
    from kernels.common.attention_unified import _d256_gfx942_fast

    return _d256_gfx942_fast(attention_problem(to_attention_request(req)), "gfx942")


def test_gfx942_bf16_d256_prefill_lands_in_the_fast_cohort():
    """gfx942 has no dedicated d=256 prefill candidate; its fast path is the
    ``_d256_gfx942_fast`` cohort inside ``attention_unified_2d``, so assert
    the cohort itself rather than the generic candidate's name."""
    req = _unified_request(arch="gfx942", d=256, dtype="bf16", right_bound=0)
    _admitted(req)
    assert _gfx942_d256_fast(req)


def test_gfx942_d256_outside_the_fast_cohort_is_still_admitted():
    """A sliding window drops the request out of the fast cohort onto the
    default builder. The binding defers to the registry, which still serves it."""
    req = _unified_request(
        arch="gfx942", d=256, dtype="bf16", left_bound=4, right_bound=0
    )
    assert not _gfx942_d256_fast(req)
    _admitted(req)


# --- shared-gate consistency -------------------------------------------------


def test_candidates_is_empty_exactly_when_admits_is_false():
    cases = [
        _unified_request(d=32),
        paged(_BASE),
        replace(_BASE, stats=packed((2, 4, 8, 1))),
        _unified_request(arch="gfx942"),
        _unified_request(arch="gfx1151", s_q=4, s_kv=8, right_bound=0),
        replace(_BASE, algorithm="unified_2d"),
        _BASE,
    ]
    for req in cases:
        ok, _ = sdpa_unified_admits(req)
        assert bool(sdpa_unified_candidates(req)) == ok


def test_candidates_are_unified_route_candidates_in_priority_order():
    from dispatch.attention import ATTENTION_ROUTE_REGISTRY

    req = _unified_request(arch="gfx942", d=256, dtype="bf16", s_q=1, s_kv=4096)
    names = sdpa_unified_candidates(req)
    by_name = {c.name: c for c in ATTENTION_ROUTE_REGISTRY.candidates()}
    priorities = [by_name[n].priority for n in names]
    assert priorities == sorted(priorities)
    assert all(by_name[n].algorithm != "unified_tuning" for n in names)


# --- dropout -----------------------------------------------------------------

# Bottom-right causal: the one band gfx942's unified kernels compute.
_CAUSAL = replace(_BASE, right_bound=0, diagonal="bottom_right")
_LENS = packed((2, 1, 1, 1), "int32")
_VARLEN = {
    "padded": replace(_CAUSAL, padding_mask=True, seq_len_q=_LENS, seq_len_kv=_LENS),
    "ragged": replace(
        _CAUSAL,
        q=_ragged(_BASE.q),
        k=_ragged(_BASE.k),
        v=_ragged(_BASE.v),
        o=_ragged(_BASE.o),
    ),
}


_GROUPS = [
    pytest.param(seeded_dropout(), id="seeded"),
    pytest.param(explicit_dropout(), id="mask"),
]


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("by_value", [False, True], ids=["device", "by_value"])
def test_seeded_dropout_is_admitted(arch, by_value):
    req = replace(_CAUSAL, arch=arch, dropout=seeded_dropout(0.2, by_value=by_value))
    _admitted(req)
    attn = to_attention_request(req)
    assert attn.dropout_p == 0.2
    assert attention_problem(attn).dropout


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("group", _GROUPS)
def test_dropout_with_lse_is_admitted(arch, group):
    req = _unified_request(
        arch=arch, right_bound=0, stats=packed((2, 4, 8, 1)), dropout=group
    )
    _admitted(req)


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("length_mode", sorted(_VARLEN))
@pytest.mark.parametrize("group", _GROUPS)
def test_varlen_dropout_is_admitted_here_and_declined_by_dense(
    arch, length_mode, group
):
    """Dense SDPA takes one length per batch, so unified serves padded and
    ragged dropout (seeded or explicit mask), with the mask over the declared
    extents."""
    req = replace(_VARLEN[length_mode], arch=arch, dropout=group)
    _admitted(req)
    ok, reason = sdpa_dense_admits(req)
    assert not ok and reason.startswith(f"{length_mode}: ")
    problem = attention_problem(to_attention_request(req))
    assert (problem.max_seqlen_q, problem.max_seqlen_k) == (req.s_q, req.s_kv)


def test_seeded_dropout_with_an_rng_dump_is_served():
    _admitted(
        replace(_BASE, dropout=replace(seeded_dropout(), rng_dump=packed((2, 4, 8, 8))))
    )


@pytest.mark.parametrize("why", sorted(dropout_dump_refusals(_BASE)))
def test_rng_dump_the_launch_cannot_write_is_declined(why):
    group, fragment = dropout_dump_refusals(_BASE)[why]
    reason = _declined(replace(_BASE, dropout=group))
    assert reason.startswith("dropout: ") and fragment in reason, reason


@pytest.mark.parametrize("why", sorted(DROPOUT_VALUE_REFUSALS))
def test_dropout_the_kernels_cannot_take_is_declined(why):
    group, fragment = DROPOUT_VALUE_REFUSALS[why]
    reason = _declined(replace(_BASE, dropout=group))
    assert reason.startswith("dropout: ") and fragment in reason, reason


def test_no_dropout_request_translates_to_dropout_off():
    assert to_attention_request(_BASE).dropout_p == 0.0


# --- explicit dropout mask ----------------------------------------------------


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("mask_dims", [(2, 4, 8, 8), (1, 4, 8, 8), (1, 1, 8, 8)])
@pytest.mark.parametrize("by_value", [False, True], ids=["device", "by_value"])
def test_explicit_mask_is_admitted(arch, mask_dims, by_value):
    req = replace(
        _CAUSAL, arch=arch, dropout=explicit_dropout(mask_dims, by_value=by_value)
    )
    _admitted(req)
    attn = to_attention_request(req)
    assert attn.dropout_mask and attn.dropout_p == 0.0
    problem = attention_problem(attn)
    assert problem.dropout_mask and not problem.dropout


@pytest.mark.parametrize("why", sorted(dropout_mask_refusals(_BASE)))
def test_explicit_mask_the_kernels_cannot_take_is_declined(why):
    group, feature, fragment = dropout_mask_refusals(_BASE)[why]
    reason = _declined(replace(_BASE, dropout=group))
    assert reason.startswith(f"{feature}: ") and fragment in reason, reason


def test_explicit_mask_on_an_arch_without_it_is_declined():
    req = replace(_CAUSAL, arch="gfx1151", dropout=explicit_dropout())
    _declined(req)


# --- dropout_launch_inputs: what a launch reads ------------------------------


def _launch_inputs(group, **given):
    return dropout_launch_inputs(replace(_BASE, dropout=group), given)


def test_by_value_seed_and_offset_are_ints_and_int32_widens():
    group = seeded_dropout(by_value=True, seed="int64", offset="int32")
    got = _launch_inputs(group, dropout_seed=2**40 + 3, dropout_offset=-5)
    assert got == {"dropout_seed": 2**40 + 3, "dropout_offset": -5}
    assert all(type(v) is int for v in got.values())


def test_device_seed_and_offset_pass_through_as_arrays():
    seed, offset = HostArray((1,), "i64"), HostArray((1,), "i64")
    got = _launch_inputs(seeded_dropout(), dropout_seed=seed, dropout_offset=offset)
    assert got["dropout_seed"] is seed and got["dropout_offset"] is offset


def test_no_dropout_ignores_seed_and_offset():
    """At probability 0 hipDNN reads neither, so they may still be passed."""
    assert dropout_launch_inputs(_BASE, {"dropout_seed": 1, "dropout_offset": 2}) == {}


@pytest.mark.parametrize(
    "group, given, match",
    [
        (
            seeded_dropout(by_value=True),
            {"dropout_seed": 1},
            "dropout_offset: the request has dropout",
        ),
        (
            seeded_dropout(by_value=True),
            {"dropout_seed": 1.0, "dropout_offset": 2},
            "must be an int, got float",
        ),
        (
            seeded_dropout(by_value=True),
            {"dropout_seed": True, "dropout_offset": 2},
            "must be an int, got bool",
        ),
        (
            seeded_dropout(by_value=True, seed="int32"),
            {"dropout_seed": 2**31, "dropout_offset": 2},
            "does not fit the request's INT32",
        ),
        (
            seeded_dropout(by_value=True),
            {"dropout_seed": 2**63, "dropout_offset": 2},
            "does not fit the request's INT64",
        ),
        (
            seeded_dropout(),
            {
                "dropout_seed": HostArray((1,), "i32"),
                "dropout_offset": HostArray((1,), "i64"),
            },
            "dropout_seed must be i64",
        ),
    ],
    ids=["missing", "float", "bool", "int32_range", "int64_range", "device_dtype"],
)
def test_launch_inputs_the_request_does_not_describe_are_refused(group, given, match):
    with pytest.raises(ValueError, match=match):
        _launch_inputs(group, **given)


def test_explicit_mask_inputs_pass_through_and_a_by_value_scale_is_a_float():
    mask = HostArray((1, 4, 8, 8), "fp32")
    got = _launch_inputs(
        explicit_dropout((1, 4, 8, 8)), dropout_mask=mask, dropout_scale=2
    )
    assert got["dropout_mask"] is mask
    assert got["dropout_scale"] == 2.0 and type(got["dropout_scale"]) is float
    assert "dropout_p" not in got and "dropout_seed" not in got


def test_explicit_mask_device_scale_passes_through_as_an_array():
    mask, scale = HostArray((2, 4, 8, 8), "fp32"), HostArray((1,), "fp32")
    got = _launch_inputs(
        explicit_dropout(by_value=False), dropout_mask=mask, dropout_scale=scale
    )
    assert got["dropout_scale"] is scale


@pytest.mark.parametrize(
    "by_value, given, match",
    [
        (
            True,
            {"dropout_mask": HostArray((2, 4, 8, 8), "fp32")},
            "pass tensors\\['dropout_scale'\\]",
        ),
        (True, {"dropout_scale": 1.0}, "pass tensors\\['dropout_mask'\\]"),
        (
            True,
            {"dropout_mask": HostArray((2, 4, 8, 8), "fp16"), "dropout_scale": 1.0},
            "dropout_mask must be fp32",
        ),
        (
            True,
            {"dropout_mask": HostArray((1, 4, 8, 8), "fp32"), "dropout_scale": 1.0},
            "is not the request's dims",
        ),
        (
            True,
            {"dropout_mask": HostArray((2, 4, 8, 8), "fp32"), "dropout_scale": True},
            "must be a real number, got bool",
        ),
        (
            True,
            {
                "dropout_mask": HostArray((2, 4, 8, 8), "fp32"),
                "dropout_scale": HostArray((1,), "fp32"),
            },
            "must be a real number",
        ),
        (
            False,
            {
                "dropout_mask": HostArray((2, 4, 8, 8), "fp32"),
                "dropout_scale": HostArray((1,), "fp16"),
            },
            "dropout_scale must be fp32",
        ),
    ],
    ids=[
        "scale_missing",
        "mask_missing",
        "mask_dtype",
        "mask_shape",
        "bool",
        "array_by_value",
        "scale_dtype",
    ],
)
def test_explicit_mask_inputs_the_request_does_not_describe_are_refused(
    by_value, given, match
):
    with pytest.raises(ValueError, match=match):
        _launch_inputs(explicit_dropout(by_value=by_value), **given)
