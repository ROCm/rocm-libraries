# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``SdpaRequest``: features, normalization, validation, and the case table."""

from __future__ import annotations

import importlib
import json
import re
from collections import Counter
from dataclasses import dataclass, fields, is_dataclass, replace

import pytest

import dispatch.sdpa as sdpa_family
from dispatch.sdpa import (
    SDPA_DIM_VOCABULARY,
    SDPA_FEATURES,
    SDPA_REGISTRY,
    SdpaBias,
    SdpaDropout,
    SdpaFp8,
    SdpaPaged,
    SdpaRequest,
    SdpaTensor,
    dispatch_sdpa_all,
    registered_sdpa_combos,
    sdpa_sweep_space,
)
from rocke.dispatch.core import (
    Capability,
    CandidateRegistry,
    DispatchResult,
    KernelCandidate,
    stable_json_hash,
)
from rocke.tests.bool_flags import bool_flag_refusal
from tests.sdpa.request_cases import (
    CASES,
    bhsd,
    bshd,
    make_request,
    packed,
    ragged_offset,
)

BASE = CASES["dense_bshd"]


# --- case table ---------------------------------------------------------------


def test_case_table_covers_every_feature():
    reported = frozenset().union(*(req.features() for req in CASES.values()))
    assert reported == SDPA_FEATURES


@pytest.mark.parametrize("name", sorted(CASES))
def test_case_reports_only_declared_features(name):
    assert CASES[name].features() <= SDPA_FEATURES


@pytest.mark.parametrize("name", sorted(CASES))
def test_normalized_round_trips(name):
    req = CASES[name]
    payload = json.loads(json.dumps(req.normalized()))
    rebuilt = SdpaRequest.from_normalized(payload)
    assert rebuilt == req
    assert stable_json_hash(rebuilt.normalized()) == stable_json_hash(payload)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("dense_bshd", {"layout_bshd"}),
        ("dense_bhsd", {"layout_bhsd"}),
        ("gqa", {"layout_bshd", "gqa"}),
        ("mqa", {"layout_bshd", "gqa"}),
        ("kv_heads_differ", {"layout_bshd", "gqa", "kv_heads_differ"}),
        ("causal_tl", {"layout_bshd", "causal_tl"}),
        ("causal_br_square", {"layout_bshd", "causal_tl"}),
        ("causal_br", {"layout_bshd", "causal_br"}),
        ("window_causal", {"layout_bshd", "window"}),
        ("window_br", {"layout_bshd", "window", "window_br"}),
        ("noncausal_window", {"layout_bshd", "window", "noncausal_window"}),
        ("window_left_only", {"layout_bshd", "window", "noncausal_window"}),
        ("bias_full", {"layout_bshd", "bias"}),
        ("bias_broadcast", {"layout_bshd", "bias", "bias_broadcast"}),
        ("padding_mask_only", {"layout_bshd", "padded"}),
        ("fp8", {"layout_bshd", "fp8", "dtype_mixed"}),
        ("fp8_s_o", {"layout_bshd", "fp8", "fp8_s_o"}),
        (
            "strided",
            {"layout_strided", "kv_layout_differs", "o_layout_differs", "batch_stride"},
        ),
        ("batch_stride", {"layout_bshd", "batch_stride"}),
        ("d_stride", {"layout_bshd", "kv_layout_differs", "d_stride", "batch_stride"}),
        ("scale_default", {"layout_bshd"}),
        ("causal_br_lse", {"layout_bshd", "causal_br", "lse"}),
    ],
)
def test_case_features(name, expected):
    assert CASES[name].features() == frozenset(expected)


# --- every row of the coverage table changes features() or normalized() --------

# (row, case, decline feature). A row with no feature is supported by some
# kernel today; the test then shows the field still reaches normalized().
COVERAGE_ROWS = [
    ("Q/K/V/O fp16, bf16", "bf16", None),
    ("fp32 compute", "compute_fp16", "compute_dtype"),
    ("General strides", "strided", "layout_strided"),
    ("Free batch stride", "batch_stride", "batch_stride"),
    ("d_stride != 1", "d_stride", "d_stride"),
    ("GQA/MQA (h_k == h_v)", "gqa", "gqa"),
    ("h_k != h_v", "kv_heads_differ", "kv_heads_differ"),
    ("d_qk != d_v", "d_v_differs", "d_v_differs"),
    ("Scale value", "scale_default", None),
    ("Scale tensor", "scale_tensor", "scale_tensor"),
    ("Causal top-left", "causal_tl", "causal_tl"),
    ("Causal bottom-right", "causal_br", "causal_br"),
    ("Window band", "window_causal", "window"),
    ("Window with right > 0", "noncausal_window", "noncausal_window"),
    ("Bias tensor", "bias_full", "bias"),
    ("Bias broadcast", "bias_broadcast", "bias_broadcast"),
    ("ALiBi", "alibi", "alibi"),
    ("Padding (SEQ_LEN_*)", "padded", "padded"),
    ("Ragged", "ragged", "ragged"),
    ("Stats (LSE)", "lse", "lse"),
    ("Max, Sum_exp", "max_sum_exp", "max_sum_exp"),
    ("Dropout", "dropout", "dropout"),
    ("Dropout mask", "dropout_mask", "dropout_mask"),
    ("Dropout scale", "dropout_scale", "dropout_scale"),
    ("RNG dump", "rng_dump", "rng_dump"),
    ("Paged KV", "paged", "paged"),
    ("Block mask", "block_mask", "block_mask"),
    ("Sink token", "sinks", "sinks"),
    ("FP8 q/k/v descale", "fp8", "fp8"),
    ("FP8 S/O scale, amax", "fp8_s_o", "fp8_s_o"),
    ("mma_core_mode", "mma_core_mode", "mma_core_mode"),
    ("implementation unified", "implementation_unified", "implementation_hint"),
    ("implementation composite", "implementation_composite", "implementation_hint"),
]


@pytest.mark.parametrize(
    "case, feature", [r[1:] for r in COVERAGE_ROWS], ids=[r[0] for r in COVERAGE_ROWS]
)
def test_coverage_row_is_represented(case, feature):
    req = CASES[case]
    assert req.normalized() != BASE.normalized()
    if feature is not None:
        assert feature in req.features()
        assert feature not in BASE.features()


# --- normalization --------------------------------------------------------------


def test_minus_one_is_unbounded_and_is_kept():
    req = replace(BASE, left_bound=-1, right_bound=-1)
    assert (req.left_bound, req.right_bound) == (-1, -1)
    assert req.features() == BASE.features()


@pytest.mark.parametrize(
    "left, right", [(-2, -1), (-1, -2), (-7, -2), (-4, 0), (0, -1), (0, 0)]
)
def test_bounds_outside_hipdnn_domain_are_rejected(left, right):
    """hipDNN throws for a bound < -1 and for ``left_bound = 0``; neither may read
    as unbounded (``0 - 1`` is the unbounded ``-1`` in a FlashAttention window)."""
    with pytest.raises(
        ValueError, match=r"left_bound must be -1 \(unbounded\) or >= 1"
    ):
        replace(BASE, left_bound=left, right_bound=right)


@pytest.mark.parametrize("arch", ["GFX950", " gfx950 ", "gfx950:sramecc+:xnack-"])
def test_arch_is_canonical(arch):
    """A target-ID spelling is the same arch, so Capability's exact match admits it."""
    req = replace(BASE, arch=arch)
    assert req.arch == "gfx950"
    cap = Capability(arches=("gfx950",), supports_features=BASE.features())
    assert cap.check(req) == (True, "ok")


@pytest.mark.parametrize(
    "field, empty, populated, feature",
    [
        ("fp8", SdpaFp8(), SdpaFp8(descale_q=packed((1,))), "fp8"),
        (
            "dropout",
            SdpaDropout(0.0),
            SdpaDropout(0.0, mask=packed((2, 4, 8, 8), "uint8")),
            "dropout",
        ),
    ],
)
def test_empty_group_is_absent(field, empty, populated, feature):
    """A group with nothing set requests nothing, so a candidate that declines the
    feature must still admit it; any populated field keeps the feature."""
    req = replace(BASE, **{field: empty})
    assert getattr(req, field) is None
    assert req == BASE and req.normalized() == BASE.normalized()
    assert feature in replace(BASE, **{field: populated}).features()


@pytest.mark.parametrize("probability", [0.0, 0])
def test_zero_probability_with_seed_and_offset_is_no_dropout(probability):
    """hipDNN reads no seed or offset at probability 0 and computes the graph
    without dropout (SdpaSemanticsRegister, "Probability 0"), so it is the same
    request as the one without dropout."""
    rng = packed((1,), "int64")
    req = replace(BASE, dropout=SdpaDropout(probability, seed=rng, offset=rng))
    assert req.dropout is None and req == BASE
    assert req.normalized() == BASE.normalized()


def test_dropout_group_with_nothing_set_is_absent():
    assert replace(BASE, dropout=SdpaDropout(None)).dropout is None


@pytest.mark.parametrize("form", ["mask", "scale", "rng_dump"])
def test_zero_probability_with_a_mask_scale_or_dump_stays_dropout(form):
    tensor = packed((2, 4, 8, 8)) if form != "scale" else packed((1,))
    req = replace(BASE, dropout=SdpaDropout(0.0, **{form: tensor}))
    assert req.dropout is not None and "dropout" in req.features()


def test_empty_paged_group_is_absent():
    assert replace(BASE, paged=SdpaPaged()).paged is None


def test_tuning_knobs_are_part_of_the_identity():
    """A pinned configuration is ``tuning_id`` plus its knobs, as on AttentionRequest."""
    pinned = replace(BASE, tuning_id="x@abc", tuning_knobs={"num_warps": 4, "bn": 64})
    assert pinned.tuning_knobs == (("bn", 64), ("num_warps", 4))
    assert pinned.normalized() != replace(BASE, tuning_id="x@abc").normalized()
    payload = json.loads(json.dumps(pinned.normalized()))
    assert SdpaRequest.from_normalized(payload) == pinned


@pytest.mark.parametrize(
    "knobs, error, match",
    [
        ({"bn": [64]}, TypeError, "not a JSON scalar"),
        ([("bn", 64), ("bn", 32)], ValueError, "sets 'bn' twice"),
        (["bn"], ValueError, "not a \\(name, value\\) pair"),
    ],
)
def test_malformed_tuning_knobs_are_rejected(knobs, error, match):
    with pytest.raises(error, match=match):
        replace(BASE, tuning_knobs=knobs)


@pytest.mark.parametrize("name", ["padded", "ragged", "paged"])
def test_bottom_right_on_per_sequence_lengths_moves(name):
    """Equal max extents do not make a per-sequence bottom-right diagonal top-left.

    The offset is ``s_kv[b] - s_q[b]``, so a top-left-only kernel would mask
    batches whose lengths differ wrongly.
    """
    base = CASES[name]
    assert base.s_q == base.s_kv
    causal = replace(base, diagonal="bottom_right", left_bound=-1, right_bound=0)
    assert "causal_br" in causal.features()
    assert "causal_tl" not in causal.features()
    window = replace(base, diagonal="bottom_right", left_bound=2, right_bound=0)
    assert "window_br" in window.features()


# --- ragged and alignment cover every operand, not only Q/K/V/O ----------------


def _f32(dims, ragged=False, dtype="fp32", **kw):
    strides = [1]
    for d in reversed(dims[1:]):
        strides.insert(0, strides[0] * d)
    if ragged:
        kw["ragged_offset"] = ragged_offset(dims[0])
    return SdpaTensor(dtype, dims, tuple(strides), **kw)


def _i32(dims, **kw):
    return _f32(dims, dtype="int32", **kw)


@pytest.mark.parametrize(
    "changes, match",
    [
        (
            {"paged": SdpaPaged(max_seq_len_kv=8)},
            "max_seq_len_kv is only valid with paged K/V",
        ),
        (
            {
                "k": replace(BASE.k, dims=(5, 4, 4, 16), strides=(256, 64, 16, 1)),
                "paged": SdpaPaged(page_table_k=_i32((2, 1, 2, 1))),
                "seq_len_q": _i32((2, 1, 1, 1)),
            },
            "paged K/V needs seq_len_q and seq_len_kv",
        ),
        ({"seq_len_q": _i32((3, 1, 1, 1))}, r"seq_len_q must have dims \[B, 1, 1, 1\]"),
        ({"seq_len_kv": _f32((2, 1, 1, 1))}, "seq_len_kv must be int32"),
        (
            {"sink_token": _f32((1, 2, 1, 1))},
            r"sink_token must have dims \[1, H_q, 1, 1\]",
        ),
        ({"sink_token": _f32((1, 4, 1, 1), dtype="fp16")}, "sink_token must be fp32"),
    ],
)
def test_sdpa_fwd_node_operand_rules(changes, match):
    """SdpaFwdNode's paging, seq-len and sink rules hold for a direct Python caller too."""
    with pytest.raises(ValueError, match=match):
        replace(BASE, **changes)


# name -> a request field holding that operand, built from BASE (B=2, H=4, S=8)
_AUX_OPERANDS = {
    "bias": lambda **kw: {"bias": SdpaBias(_f32((1, 1, 8, 8), **kw))},
    "block_mask": lambda **kw: {"block_mask": _f32((2, 1, 8, 8), **kw)},
    "sink_token": lambda **kw: {"sink_token": _f32((1, 4, 1, 1), **kw)},
    "seq_len_q": lambda **kw: {"seq_len_q": _i32((2, 1, 1, 1), **kw)},
    "seq_len_kv": lambda **kw: {"seq_len_kv": _i32((2, 1, 1, 1), **kw)},
    "stats": lambda **kw: {"stats": _f32((2, 4, 8, 1), **kw)},
    "max": lambda **kw: {"max": _f32((2, 4, 8, 1), **kw)},
    "sum_exp": lambda **kw: {"sum_exp": _f32((2, 4, 8, 1), **kw)},
}


@pytest.mark.parametrize("operand", sorted(_AUX_OPERANDS))
def test_ragged_auxiliary_operand_reports_ragged(operand):
    assert "ragged" not in replace(BASE, **_AUX_OPERANDS[operand]()).features()
    req = replace(BASE, **_AUX_OPERANDS[operand](ragged=True))
    assert "ragged" in req.features()


@pytest.mark.parametrize("operand", sorted(_AUX_OPERANDS))
def test_underaligned_auxiliary_operand_reports_unaligned(operand):
    assert "unaligned" not in replace(BASE, **_AUX_OPERANDS[operand]()).features()
    req = replace(BASE, **_AUX_OPERANDS[operand](alignment=2))
    assert "unaligned" in req.features()


def test_by_value_operand_is_exempt_from_alignment():
    """hipDNN gives a pass-by-value scalar alignment 0: it is a host pointer."""
    scale = _f32((1,), by_value=True, alignment=0)
    req = replace(BASE, scale_source="tensor", scale_tensor=scale)
    assert "unaligned" not in req.features()
    # A device-buffer scale tensor with the same alignment is under-aligned.
    device = replace(scale, by_value=False)
    assert (
        "unaligned"
        in replace(BASE, scale_source="tensor", scale_tensor=device).features()
    )


def _walk_tensors(value):
    # An SdpaTensor is itself a dataclass, so its ragged offset is walked too.
    if isinstance(value, SdpaTensor):
        yield value
    if is_dataclass(value) and not isinstance(value, type):
        for f in fields(value):
            yield from _walk_tensors(getattr(value, f.name))


@pytest.mark.parametrize("name", sorted(CASES))
def test_operands_cover_every_tensor_on_the_request(name):
    """A tensor field added to the request or to a group (bias, dropout, paged,
    fp8) but missing from ``_operands`` would be invisible to ragged/unaligned."""
    req = CASES[name]
    assert Counter(req._operands()) == Counter(_walk_tensors(req))


@pytest.mark.parametrize("source", ["default", "tensor"])
def test_scale_is_one_unless_baked(source):
    extra = {"scale_tensor": packed((1,))} if source == "tensor" else {}
    req = replace(BASE, scale_source=source, scale=0.125, **extra)
    assert req.scale == 1.0


def test_baked_scale_of_one_is_the_default_source():
    """One meaning, one spelling: hipDNN reads an unset scale as 1.0."""
    baked = replace(BASE, scale_source="value", scale=1.0)
    default = replace(BASE, scale_source="default")
    assert baked.scale_source == "default" and baked == default
    assert baked.normalized() == default.normalized()
    # Any other baked value keeps its source.
    assert replace(BASE, scale_source="value", scale=0.5).scale_source == "value"


def test_bias_rank_and_broadcast_strides_have_one_spelling():
    rank2 = SdpaBias(packed((8, 8)))
    rank4 = SdpaBias(packed((1, 1, 8, 8)))
    assert rank2 == rank4
    assert rank2.tensor.dims == (1, 1, 8, 8)
    assert rank2.tensor.strides == (0, 0, 8, 1)


def test_bias_size_one_target_is_not_broadcast():
    req = make_request(b=1, bias=SdpaBias(packed((1, 4, 8, 8))))
    assert "bias" in req.features()
    assert "bias_broadcast" not in req.features()


def test_size_one_axes_ignore_strides():
    # B == 1 and H == 1: neither the batch nor the head stride means anything.
    q = SdpaTensor("fp16", (1, 1, 8, 16), (999, 7, 16, 1))
    req = make_request(b=1, h_q=1, h_k=1, q=q)
    assert req.features() == {"layout_bshd"}


def test_ragged_batch_stride_is_ignored():
    req = CASES["ragged"]
    q = replace(req.q, strides=(12345,) + req.q.strides[1:])
    assert "batch_stride" not in replace(req, q=q).features()


def test_dims_vocabulary():
    req = make_request(h_q=8, h_k=2, h_v=4, s_q=4, s_kv=8, d=16, d_v=8)
    assert tuple(req.dims()) == SDPA_DIM_VOCABULARY
    assert req.dims() == {
        "batch": 2,
        "h_q": 8,
        "h_k": 2,
        "h_v": 4,
        "s_q": 4,
        "s_kv": 8,
        "d_qk": 16,
        "d_v": 8,
        "gqa_ratio": 4,
    }


# --- validation: only what the frontend (or a Python caller) could break ------


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"q": packed((2, 4, 8))}, "q must be rank 4"),
        ({"k": bshd(3, 4, 8, 16)}, "batch mismatch"),
        ({"k": bshd(2, 4, 8, 32)}, "head dim mismatch"),
        ({"v": bshd(2, 4, 9, 16)}, "seq_kv mismatch"),
        ({"k": bshd(2, 3, 8, 16), "v": bshd(2, 3, 8, 16)}, "divisible"),
        ({"o": bshd(2, 4, 8, 8)}, "O dims"),
        ({"scale_source": "tensor"}, "needs scale_tensor"),
        ({"scale_tensor": packed((1,))}, "mutually exclusive"),
        (
            {"scale_source": "tensor", "scale_tensor": packed((2,))},
            "volume 1",
        ),
        ({"bias": SdpaBias(packed((8, 4)))}, "s_kv dim"),
        ({"bias": SdpaBias(packed((4, 8)))}, "s_q dim"),
        ({"bias": SdpaBias(packed((2, 2, 8, 8)))}, "h_q dim"),
        ({"diagonal": "center"}, "diagonal"),
        ({"implementation": "fast"}, "implementation"),
        ({"compute_dtype": "fp12"}, "compute dtype"),
        ({"mma_core_mode": "fp12"}, "mma_core_mode"),
        # bool("false") is True: coercing would turn the flag on.
        (
            {"alibi": "false"},
            re.escape(bool_flag_refusal("alibi", "false", what="SdpaRequest")),
        ),
        (
            {"padding_mask": 0},
            re.escape(bool_flag_refusal("padding_mask", 0, what="SdpaRequest")),
        ),
    ],
)
def test_malformed_requests_are_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        replace(BASE, **overrides)


def test_bias_rank_above_four_is_rejected():
    with pytest.raises(ValueError, match="bias rank"):
        SdpaBias(packed((1, 2, 4, 8, 8)))


def test_tensor_rejects_mismatched_strides():
    with pytest.raises(ValueError, match="differ in rank"):
        SdpaTensor("fp16", (2, 4), (4,))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        # int() would turn these into (1,) / (0,): different memory accesses.
        ({"dims": (1.75,), "strides": (1,)}, "dims must be an integer"),
        ({"dims": (2,), "strides": (-0.5,)}, "strides must be an integer"),
        ({"dims": (True,), "strides": (1,)}, "dims must be an integer"),
        ({"alignment": 16.5}, "alignment must be an integer"),
        ({"alignment": -4}, "alignment must be non-negative"),
        ({"ragged_offset_multiplier": 2.5}, "ragged_offset_multiplier must be an"),
    ],
)
def test_tensor_rejects_non_integer_metadata(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SdpaTensor(**{"dtype": "fp32", "dims": (2,), "strides": (1,), **kwargs})


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"dims": (2, 0)}, "dims must be positive"),
        ({"dims": (2, -4)}, "dims must be positive"),
        ({"strides": (4, -1)}, "strides must be non-negative"),
        # A truthy "false" would exempt a device buffer from the alignment check.
        (
            {"by_value": "false"},
            re.escape(bool_flag_refusal("by_value", "false", what="SdpaTensor")),
        ),
        (
            {"by_value": 1},
            re.escape(bool_flag_refusal("by_value", 1, what="SdpaTensor")),
        ),
    ],
)
def test_tensor_rejects_invalid_metadata(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SdpaTensor(**{"dtype": "fp32", "dims": (2, 4), "strides": (4, 1), **kwargs})


@pytest.mark.parametrize(
    "kwargs, match",
    [
        # Zero would turn every packed segment into an empty one.
        (
            {"ragged_offset": ragged_offset(2), "ragged_offset_multiplier": 0},
            "must be >= 1",
        ),
        # hipDNN's frontend rejects a multiplier with no ragged offset.
        ({"ragged_offset_multiplier": 4}, "needs a ragged_offset"),
        ({"ragged_offset": packed((3, 1, 1, 1), "fp32")}, "ragged_offset dtype"),
        ({"ragged_offset": ragged_offset(3)}, "B \\+ 1 = 3"),
        (
            {
                "ragged_offset": replace(
                    ragged_offset(2), ragged_offset=ragged_offset(3)
                )
            },
            "itself be ragged",
        ),
    ],
)
def test_tensor_rejects_invalid_ragged_offsets(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SdpaTensor("fp16", (2, 4, 8, 16), (512, 16, 64, 1), **kwargs)


def test_ragged_offset_descriptor_is_part_of_the_identity():
    """int32 and int64 offsets need different loads, so they are different requests."""
    req = CASES["ragged"]
    wide = replace(req, q=replace(req.q, ragged_offset=ragged_offset(2, "int64")))
    assert wide != req
    assert wide.normalized() != req.normalized()
    assert wide.q.ragged_offset in wide._operands()
    payload = json.loads(json.dumps(wide.normalized()))
    assert SdpaRequest.from_normalized(payload) == wide


def test_underaligned_ragged_offset_reports_unaligned():
    req = CASES["ragged"]
    offset = replace(ragged_offset(2), alignment=2)
    assert "unaligned" not in req.features()
    assert (
        "unaligned" in replace(req, q=replace(req.q, ragged_offset=offset)).features()
    )


def test_ragged_bias_below_rank_four_is_rejected():
    """Padding a ragged bias would move its batch axis off its B + 1 offsets."""
    bias = SdpaTensor("fp32", (8, 8), (8, 1), ragged_offset=ragged_offset(8))
    with pytest.raises(ValueError, match="ragged bias must be rank 4"):
        SdpaBias(bias)


@pytest.mark.parametrize(
    "bounds", [{"left_bound": -1.75}, {"left_bound": 2.5}, {"right_bound": 0.0}]
)
def test_non_integer_bounds_are_rejected(bounds):
    """``int(-1.75)`` is the unbounded -1, so a direct caller would get no mask."""
    with pytest.raises(ValueError, match="must be an integer"):
        replace(BASE, **bounds)


def test_valid_but_unimplemented_is_not_an_error():
    # Every decline-only case constructs; the decline is a feature, not a raise.
    for name in ("alibi", "dropout", "paged", "block_mask", "sinks", "fp8_s_o"):
        assert CASES[name].features() - BASE.features()


@pytest.mark.parametrize(
    "module", ["dispatch.sdpa", "dispatch.sdpa.common", "dispatch.sdpa.hipdnn"]
)
def test_every_all_entry_resolves(module):
    """A stale ``__all__`` name breaks ``from module import *``."""
    mod = importlib.import_module(module)
    assert [name for name in mod.__all__ if not hasattr(mod, name)] == []


# --- sweep/dispatch entry points (SDPA_REGISTRY has no candidate yet) ----------


@pytest.mark.parametrize("name", sorted(CASES))
def test_empty_registry_reports_nothing(name):
    assert isinstance(SDPA_REGISTRY, CandidateRegistry)
    assert SDPA_REGISTRY.candidates() == ()
    req = CASES[name]
    assert registered_sdpa_combos(req) == ()
    assert tuple(sdpa_sweep_space(req)) == ()
    assert dispatch_sdpa_all(req) == ()


@dataclass(frozen=True)
class _ProbeSpec:
    tile: int = 64


def _probe_registry():
    """A registry holding one candidate that admits every request."""
    reg = CandidateRegistry("sdpa", dim_vocabulary=SDPA_DIM_VOCABULARY)
    reg.register(
        KernelCandidate(
            name="probe",
            family="sdpa",
            algorithm="probe",
            spec_id="probe",
            abi_version="probe/v1",
            priority=0,
            _supports=lambda req: (True, "ok"),
            select_spec=lambda req: _ProbeSpec(),
            signature=lambda spec: (),
            grid=lambda spec, req: (1, 1, 1),
            block=lambda spec: (64, 1, 1),
            sweep_space=lambda req: (_ProbeSpec(64), _ProbeSpec(128)),
            capability=Capability(arches=(BASE.arch,), supports_features=SDPA_FEATURES),
        )
    )
    return reg


def test_entry_points_delegate_to_the_registry(monkeypatch):
    """A candidate registered in SDPA_REGISTRY is reached without other changes,
    and dispatch_sdpa_all returns DispatchResults keyed by the sdpa_fwd op."""
    monkeypatch.setattr(sdpa_family, "SDPA_REGISTRY", _probe_registry())
    combos = registered_sdpa_combos(BASE)
    assert [(c.name, spec.tile) for c, spec in combos] == [
        ("probe", 64),
        ("probe", 128),
    ]
    assert [spec.tile for spec in sdpa_sweep_space(BASE)] == [64, 128]
    results = dispatch_sdpa_all(BASE)
    assert results and all(isinstance(r, DispatchResult) for r in results)
    assert {r.kernel_id.op for r in results} == {"sdpa_fwd"}
    assert {r.kernel_id.abi_version for r in results} == {"probe/v1"}


@pytest.mark.parametrize("bad", ["not a request", replace(BASE, op="sdpa_bwd")])
def test_request_errors_short_circuit_before_the_registry(monkeypatch, bad):
    monkeypatch.setattr(sdpa_family, "SDPA_REGISTRY", _probe_registry())
    for fn in (registered_sdpa_combos, sdpa_sweep_space, dispatch_sdpa_all):
        assert tuple(fn(bad)) == ()


# --- Capability.check gates on the request --------------------------------------


def test_capability_admits_and_declines_with_reason():
    cap = Capability(
        arches=("gfx950",),
        dtypes=("fp16", "bf16"),
        supports_features=frozenset({"layout_bshd", "gqa", "causal_tl", "causal_br"}),
    )
    assert cap.check(CASES["gqa"]) == (True, "ok")
    ok, why = cap.check(CASES["bias_broadcast"])
    assert not ok and "bias" in why
    ok, why = cap.check(CASES["fp8"])
    assert not ok and "fp8_e4m3" in why
    ok, why = cap.check(make_request(layout=bhsd))
    assert not ok and "layout_bhsd" in why
