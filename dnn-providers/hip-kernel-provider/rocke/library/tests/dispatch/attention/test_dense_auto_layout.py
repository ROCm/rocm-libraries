# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Auto dispatch of contiguous-layout (``layout='dense'``) requests (host only).

An unpinned request that declares contiguous tensors and has more than one
query row gets the dense kernel's default body; paged / unspecified layouts keep
the unified route, and single-row requests take the strided decode kernel. One
packed sequence (``layout='ragged'``, ``batch=1``) is served by the same dense
bodies: the tests at the end cover its routing, its refusals and its binding.
"""

import dataclasses
import importlib
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from dispatch.attention import ATTENTION_REGISTRY, AttentionRequest, dispatch_attention
from dispatch.attention.bindings import _dense_views_of_packed_sequence


def _request(arch, **overrides):
    fields = dict(
        batch=1,
        nhead_q=32,
        nhead_k=8,
        seqlen_q=4096,
        seqlen_k=4096,
        hdim_q=128,
        hdim_v=128,
        arch=arch,
        mask_type=1,
        dtype="bf16",
        kv_block_size=64,
        num_cus=256 if arch == "gfx950" else 304,
        layout="dense",
    )
    fields.update(overrides)
    return AttentionRequest(**fields)


@pytest.mark.parametrize(
    "overrides, candidate",
    [
        # Enough work for the persistent grid, plain causal D128 tile multiples.
        ({}, "attention_gfx950_dense_persist_widedma"),
        # Persistent window or sinks D128 tile multiples also take wide DMA.
        ({"sliding_window": 1024}, "attention_gfx950_dense_persist_widedma"),
        ({"use_sinks": True}, "attention_gfx950_dense_persist_widedma"),
        ({"use_sinks": True, "mask_type": 0}, "attention_gfx950_dense_persist_widedma"),
        # Near misses keep the plain persistent body: no causal band, a window
        # without the causal band (with or without sinks), LSE output, D64.
        ({"mask_type": 0}, "attention_gfx950_dense_persist"),
        ({"sliding_window": 1024, "mask_type": 0}, "attention_gfx950_dense_persist"),
        (
            {"sliding_window": 1024, "use_sinks": True, "mask_type": 0},
            "attention_gfx950_dense_persist",
        ),
        ({"sliding_window": 1024, "emit_lse": True}, "attention_gfx950_dense_persist"),
        ({"use_sinks": True, "emit_lse": True}, "attention_gfx950_dense_persist"),
        ({"hdim_q": 64, "hdim_v": 64}, "attention_gfx950_dense_persist"),
        (
            {"hdim_q": 64, "hdim_v": 64, "use_sinks": True},
            "attention_gfx950_dense_persist",
        ),
        # Too few work items for 256 persistent CTAs: plain causal D128 still
        # takes wide DMA (at the half-height tile); anything else takes grid.
        ({"seqlen_q": 512, "seqlen_k": 512}, "attention_gfx950_dense_persist_widedma"),
        (
            {"seqlen_q": 512, "seqlen_k": 512, "sliding_window": 128},
            "attention_gfx950_dense_grid",
        ),
        (
            {"seqlen_q": 512, "seqlen_k": 512, "use_sinks": True},
            "attention_gfx950_dense_grid",
        ),
        (
            {"seqlen_q": 512, "seqlen_k": 512, "hdim_q": 64, "hdim_v": 64},
            "attention_gfx950_dense_grid",
        ),
        (
            {"seqlen_q": 512, "seqlen_k": 512, "mask_type": 0},
            "attention_gfx950_dense_grid",
        ),
        # The moving bottom-right diagonal runs only on the grid body.
        (
            {"seqlen_q": 512, "seqlen_k": 8192, "mask_type": 2},
            "attention_gfx950_dense_grid",
        ),
    ],
)
def test_gfx950_dense_layout_picks_default_body(overrides, candidate):
    result = dispatch_attention(_request("gfx950", **overrides))
    assert result.candidate.name == candidate
    assert result.spec.path == "dense"
    # The selection is the candidate's default spec, reproducible by pinning it.
    pinned = dispatch_attention(
        dataclasses.replace(
            _request("gfx950", **overrides),
            algorithm=result.candidate.algorithm,
            spec_id=result.candidate.spec_id,
        )
    )
    assert pinned.spec.kernel_spec == result.spec.kernel_spec


@pytest.mark.parametrize(
    "overrides, block_m",
    [
        # 2 query blocks x 128 heads fill the 256 persistent CTAs exactly: the
        # causal wide-DMA tile halves, with or without sinks.
        ({}, 128),
        ({"use_sinks": True}, 128),
        # Non-causal sinks keep the shared tile: no causal KV loop to halve.
        ({"use_sinks": True, "mask_type": 0}, 256),
    ],
)
def test_gfx950_wide_dma_halves_the_tile_only_when_causal(overrides, block_m):
    req = _request("gfx950", seqlen_q=512, seqlen_k=512, nhead_q=128, **overrides)
    result = dispatch_attention(req)
    assert result.candidate.name == "attention_gfx950_dense_persist_widedma"
    assert result.spec.kernel_spec.block_m == block_m


_D64 = {"hdim_q": 64, "hdim_v": 64, "nhead_q": 64}


@pytest.mark.parametrize(
    "overrides, candidate, block_m, num_persistent",
    [
        # Short sinks prefill: the 128-row tile; head_size 64 on the grid body
        # under either mask, causal head_size 128 on wide DMA with 2 CTAs per CU.
        (
            {**_D64, "use_sinks": True, "seqlen_q": 2048, "seqlen_k": 2048},
            "attention_gfx950_dense_grid",
            128,
            512,
        ),
        (
            {
                **_D64,
                "use_sinks": True,
                "mask_type": 0,
                "seqlen_q": 1024,
                "seqlen_k": 1024,
            },
            "attention_gfx950_dense_grid",
            128,
            512,
        ),
        (
            {"use_sinks": True, "nhead_q": 128, "seqlen_q": 2048, "seqlen_k": 2048},
            "attention_gfx950_dense_persist_widedma",
            128,
            512,
        ),
        # Near misses keep the previous picks: longer, non-causal head_size 128,
        # a masking window, LSE, or no sinks.
        (
            {**_D64, "use_sinks": True},
            "attention_gfx950_dense_persist",
            256,
            256,
        ),
        (
            {
                "use_sinks": True,
                "mask_type": 0,
                "nhead_q": 128,
                "seqlen_q": 2048,
                "seqlen_k": 2048,
            },
            "attention_gfx950_dense_persist_widedma",
            256,
            256,
        ),
        (
            {
                **_D64,
                "use_sinks": True,
                "sliding_window": 1024,
                "seqlen_q": 2048,
                "seqlen_k": 2048,
            },
            "attention_gfx950_dense_persist",
            128,
            512,
        ),
        (
            {
                **_D64,
                "use_sinks": True,
                "emit_lse": True,
                "seqlen_q": 2048,
                "seqlen_k": 2048,
            },
            "attention_gfx950_dense_persist",
            256,
            256,
        ),
        (
            {"nhead_q": 128, "seqlen_q": 2048, "seqlen_k": 2048},
            "attention_gfx950_dense_persist_widedma",
            256,
            256,
        ),
        # Lengths that are not a multiple of the 128-row tile, or unequal.
        (
            {**_D64, "use_sinks": True, "seqlen_q": 1984, "seqlen_k": 1984},
            "attention_gfx950_dense_persist",
            256,
            256,
        ),
        (
            {**_D64, "use_sinks": True, "seqlen_q": 1024, "seqlen_k": 2048},
            "attention_gfx950_dense_persist",
            256,
            256,
        ),
    ],
)
def test_gfx950_short_sinks_prefill_default(
    overrides, candidate, block_m, num_persistent
):
    result = dispatch_attention(_request("gfx950", **overrides))
    assert result.candidate.name == candidate
    spec = result.spec.kernel_spec
    assert (spec.block_m, spec.num_persistent) == (block_m, num_persistent)


def test_gfx950_short_sinks_cohort_excludes_unmeasured_operands():
    # No dense candidate serves these with D64 sinks, so check the predicate.
    from dispatch.attention.gfx950_dense import _short_sinks_cohort

    fields = {**_D64, "use_sinks": True, "seqlen_q": 2048, "seqlen_k": 2048}
    assert _short_sinks_cohort(_request("gfx950", **fields))
    for extra in (
        {"use_fp8": True},
        {"use_attn_bias": True},
        {"hdim_v": 128},
    ):
        assert not _short_sinks_cohort(_request("gfx950", **{**fields, **extra})), extra


@pytest.mark.parametrize(
    "overrides, candidate, block_m",
    [
        # Past the grid's CTA cap the persistent bodies keep the window tile...
        ({}, "attention_gfx950_dense_persist_widedma", 128),
        # ...but not with LSE output or without the causal band, which were not
        # measured there.
        ({"emit_lse": True}, "attention_gfx950_dense_persist", 256),
        ({"mask_type": 0}, "attention_gfx950_dense_persist", 256),
    ],
)
def test_gfx950_persistent_window_tile_past_the_cta_cap(overrides, candidate, block_m):
    # 16 query blocks x 128 heads x 4 batches = 8192 shared-tile CTAs, over the
    # 8 per CU cap.
    req = _request("gfx950", batch=4, nhead_q=128, sliding_window=1024, **overrides)
    result = dispatch_attention(req)
    assert result.candidate.name == candidate
    assert result.spec.kernel_spec.block_m == block_m


def test_gfx942_dense_layout_picks_dense():
    result = dispatch_attention(_request("gfx942"))
    assert result.candidate.name == "attention_gfx942_dense"
    assert result.spec.path == "dense"


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_unspecified_layout_keeps_unified(arch):
    result = dispatch_attention(_request(arch, layout="auto"))
    assert result.spec.path in ("2d", "3d")


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_single_query_row_is_routed_to_strided_decode(arch):
    result = dispatch_attention(_request(arch, seqlen_q=1, mask_type=0))
    assert result.candidate.name == "attention_strided_decode"


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_dense_refusal_does_not_fall_back_to_another_kernel(arch):
    # The dense kernels have no head-size-256 body, and no other CDNA kernel
    # serves contiguous tensors.
    with pytest.raises(ValueError):
        dispatch_attention(_request(arch, hdim_q=256, hdim_v=256))


def test_explicit_pin_is_unchanged():
    req = _request(
        "gfx950", algorithm="attention_dense_grid", spec_id="gfx950_dense_grid"
    )
    assert dispatch_attention(req).candidate.name == "attention_gfx950_dense_grid"


def test_fp8_dense_layout_auto_pins_to_the_grid_body():
    """An unpinned fp8 request that declares contiguous tensors gets the dense
    fp8 kernel.

    This IS a routing change: before fp8 was a declared feature the same request
    was refused outright, because no candidate served it. It is confined to
    ``layout='dense'`` (see the companion test), where asking for contiguous
    tensors already means asking for the dense kernel. fp8 is grid-only, so the
    persistent bodies the bf16 request would win do not admit it.
    """
    result = dispatch_attention(_request("gfx950", use_fp8=True))
    assert result.candidate.name == "attention_gfx950_dense_grid"
    assert result.spec.kernel_spec.kv_storage_dtype == "fp8e4m3"


def test_fp8_keeps_the_unified_route_off_the_dense_layout():
    """The fp8 auto-pin above is scoped to ``layout='dense'``.

    Only ``auto`` is checked: ``paged`` and the unset layout are refused for
    every dtype on this path, so they say nothing about fp8 either way.
    """
    result = dispatch_attention(_request("gfx950", use_fp8=True, layout="auto"))
    assert result.candidate.name == "attention_unified_2d"


# --- One packed sequence (layout='ragged', batch=1) -------------------------


def _packed(arch, **overrides):
    return _request(arch, layout="ragged", **overrides)


def _dense_candidates(arch):
    found = [
        candidate
        for candidate in ATTENTION_REGISTRY.candidates()
        if arch in candidate.capability.arches
        and str(candidate.algorithm).startswith("attention_dense")
    ]
    assert found
    return found


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"mask_type": 0},
        {"sliding_window": 1024},
        {"use_sinks": True},
        {"seqlen_q": 8192, "seqlen_k": 8192},
        {"seqlen_q": 512, "seqlen_k": 4096, "mask_type": 2},
    ],
)
def test_packed_single_sequence_gets_the_dense_layout_selection(arch, overrides):
    dense = dispatch_attention(_request(arch, **overrides))
    packed = dispatch_attention(_packed(arch, **overrides))
    assert packed.candidate.name == dense.candidate.name
    assert packed.spec.path == "dense"
    assert packed.spec.kernel_spec == dense.spec.kernel_spec
    # The request keeps stating the caller's tensors; the binding adapts to them.
    assert packed.request.layout == "ragged"


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_packed_several_sequences_are_refused_with_the_dense_reason(arch):
    request = _packed(arch, batch=5, seqlen_q=4096, seqlen_k=4096)
    # Unpinned dispatch says why, not "pin an opt-in candidate": the dense reason, as the
    # implementation gap it is (NOT_YET_IMPLEMENTED), not as a kernel limit.
    with pytest.raises(ValueError, match="no dense candidate admits") as unpinned:
        dispatch_attention(request)
    assert "NOT_YET_IMPLEMENTED" in str(unpinned.value)
    assert "one packed sequence" in str(unpinned.value) and "batch=5" in str(
        unpinned.value
    )
    assert "opt-in" not in str(unpinned.value)
    for candidate in _dense_candidates(arch):
        pin = dataclasses.replace(
            request, algorithm=candidate.algorithm, spec_id=candidate.spec_id
        )
        admitted, why = candidate.admits(pin)
        assert not admitted, candidate.name
        assert "one packed sequence" in why and "batch=5" in why, (candidate.name, why)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"emit_lse": True}, "an LSE output"),
        ({"use_attn_bias": True}, "an additive bias"),
    ],
)
def test_packed_refuses_what_has_no_packed_dense_form(arch, overrides, reason):
    # The grid body serves both features for dense tensors (gfx950), so the
    # refusal is the packed form's, not a capability gap.
    name = {"gfx942": "attention_gfx942_dense", "gfx950": "attention_gfx950_dense_grid"}
    candidate = ATTENTION_REGISTRY.get(name[arch])
    request = _packed(arch, **overrides)
    assert candidate.admits(
        dataclasses.replace(
            _request(arch, **overrides),
            algorithm=candidate.algorithm,
            spec_id=candidate.spec_id,
        )
    )[0]
    admitted, why = candidate.admits(
        dataclasses.replace(
            request, algorithm=candidate.algorithm, spec_id=candidate.spec_id
        )
    )
    assert not admitted and reason in why and "NOT_YET_IMPLEMENTED" in why
    with pytest.raises(ValueError, match="no dense candidate admits") as unpinned:
        dispatch_attention(request)
    assert reason in str(unpinned.value) and "opt-in" not in str(unpinned.value)


def test_packed_refuses_fp8_kv_where_the_dense_layout_serves_it():
    # The gfx950 grid body serves fp8 K/V for dense tensors; packed K/V has no form.
    candidate = ATTENTION_REGISTRY.get("attention_gfx950_dense_grid")

    def pin(request):
        return dataclasses.replace(
            request, algorithm=candidate.algorithm, spec_id=candidate.spec_id
        )

    assert candidate.admits(pin(_request("gfx950", use_fp8=True)))[0]
    admitted, why = candidate.admits(pin(_packed("gfx950", use_fp8=True)))
    assert not admitted and "fp8 K/V" in why and "NOT_YET_IMPLEMENTED" in why
    with pytest.raises(ValueError, match="fp8 K/V"):
        dispatch_attention(_packed("gfx950", use_fp8=True))


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_packed_seqused_q_request_stays_refused(arch):
    with pytest.raises(ValueError, match="seqused_q"):
        dispatch_attention(_packed(arch, seqused_q=True))


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_packed_single_row_is_refused_by_the_candidates_not_decoded(arch):
    # Decode routing is for layout='dense' only; a packed row is refused as a
    # wiring gap, by the candidate's own precheck (pinned and unpinned alike).
    request = _packed(arch, seqlen_q=1, seqlen_k=1, mask_type=0)
    with pytest.raises(ValueError, match="no dense candidate admits") as unpinned:
        dispatch_attention(request)
    assert "NOT_YET_IMPLEMENTED" in str(unpinned.value)
    assert "one query row" in str(unpinned.value)
    for candidate in _dense_candidates(arch):
        pin = dataclasses.replace(
            request, algorithm=candidate.algorithm, spec_id=candidate.spec_id
        )
        admitted, why = candidate.admits(pin)
        assert not admitted, candidate.name
        assert "NOT_YET_IMPLEMENTED" in why and "one query row" in why, (
            candidate.name,
            why,
        )


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_only_dense_candidates_declare_ragged_on_the_dense_arches(arch):
    # The dense refusals run in dispatch_attention only after the registry finds
    # no candidate; a non-dense candidate declaring layout_ragged here would
    # serve what they refuse, so this fails when one is added, to revisit them.
    ragged = {
        candidate.name
        for candidate in ATTENTION_REGISTRY.candidates()
        if arch in candidate.capability.arches
        and "layout_ragged" in candidate.capability.supports_features
    }
    assert ragged == {c.name for c in _dense_candidates(arch)}


@pytest.mark.parametrize("single_row", [False, True])
def test_other_arches_keep_their_packed_route(single_row):
    # Arches with no dense kernel are not touched by the dense scan.
    overrides = {"seqlen_q": 1, "seqlen_k": 1, "mask_type": 0} if single_row else {}
    result = dispatch_attention(_packed("gfx1151", **overrides, num_cus=0))
    expected = (
        "attention_rdna_wmma_decode" if single_row else "attention_rdna_wmma_prefill"
    )
    assert result.candidate.name == expected


class _Packed:
    """Host-only stand-in for a packed device array (the two methods of
    ``DescribedArray``) with a row-major ``stride()``. ``reads`` counts host
    reads of its values."""

    def __init__(self, shape, dtype="torch.bfloat16", values=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.base = None
        self._values = values
        self.reads = 0

    def stride(self):
        strides, step = [], 1
        for extent in reversed(self.shape):
            strides.append(step)
            step *= extent
        return tuple(reversed(strides))

    def info(self):
        raise NotImplementedError("the binding reads values, not layouts")

    def values(self):
        self.reads += 1
        return np.asarray(self._values)


def _packed_tensors(sq=4096, sk=4096, hq=32, hkv=8, d=128):
    return {
        "q": _Packed((sq, hq, d)),
        "out": _Packed((sq, hq, d)),
        "k": _Packed((sk, hkv, d)),
        "v": _Packed((sk, hkv, d)),
        "cu_seqlens_q": _Packed((2,), "torch.int32", [0, sq]),
        "cu_seqlens_k": _Packed((2,), "torch.int32", [0, sk]),
    }


_RUNNER_MODULE = {
    "gfx942": "kernels.gfx942.attention_dense",
    "gfx950": "kernels.gfx950.attention_dense",
}


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_packed_binding_runs_the_dense_runner_on_one_row_views(arch):
    result = dispatch_attention(_packed(arch))
    tensors = _packed_tensors()
    seen = {}
    runner = importlib.import_module(_RUNNER_MODULE[arch])

    def strided_view(array, shape, strides):
        view = _Packed(shape, array.dtype)
        view.base, view.strides = array, tuple(strides)
        return view

    with mock.patch.object(
        runner, "run_attention_dense_torch", lambda **kw: seen.update(kw)
    ), mock.patch("rocke.runtime.device_array.strided_view", strided_view):
        binding = result.bind_torch(tensors)
        reads = [tensors[name].reads for name in ("cu_seqlens_q", "cu_seqlens_k")]
        binding.launch()
    for name in ("q", "k", "v", "out"):
        assert seen[name].shape == (1, *tensors[name].shape)
        assert seen[name].base is tensors[name]
        # The new leading axis steps over the whole packed tensor.
        packed = tensors[name]
        assert seen[name].strides == (
            packed.shape[0] * packed.stride()[0],
            *packed.stride(),
        )
    # The packing is dropped: the dense runner takes no cu_seqlens for one row.
    assert not {"cu_seqlens_q", "cu_seqlens_k", "cu_seqlens_kv"} & set(seen)
    # The pair is read once each, at bind time; launching reads no host values.
    assert reads == [1, 1]
    assert [tensors[name].reads for name in ("cu_seqlens_q", "cu_seqlens_k")] == reads


def _without(name):
    return lambda tensors: tensors.pop(name)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (_without("cu_seqlens_k"), "needs tensors cu_seqlens_k"),
        (_without("q"), "needs tensors q"),
        (
            lambda t: t.update(q=_Packed((4000, 32, 128))),
            r"q must be the packed \[4096, heads, head_size\]",
        ),
        (
            lambda t: t.update(q=_Packed((4096, 32 * 128))),
            r"q must be the packed \[4096, heads, head_size\]",
        ),
        (
            lambda t: t.update(k=_Packed((1, 4096, 8, 128))),
            r"k must be the packed \[4096, heads, head_size\]",
        ),
        (
            lambda t: t.update(cu_seqlens_q=_Packed((2,), "torch.int32", [0, 100])),
            r"cu_seqlens_q must be \[0, 4096\]",
        ),
        (
            lambda t: t.update(cu_seqlens_k=_Packed((3,), "torch.int32", [0, 1, 4096])),
            r"cu_seqlens_k must have shape \[2\]",
        ),
        (
            lambda t: t.update(cu_seqlens_q=_Packed((2,), "torch.float32", [0, 4096])),
            "cu_seqlens_q dtype must be int32",
        ),
    ],
)
@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_packed_binding_validates_the_packing_at_bind_time(arch, mutate, match):
    result = dispatch_attention(_packed(arch))
    tensors = _packed_tensors()
    mutate(tensors)
    with pytest.raises(ValueError, match=match):
        result.bind_torch(tensors)


def test_packed_views_refuse_several_sequences():
    request = SimpleNamespace(batch=2, seqlen_q=4096, seqlen_k=4096)
    with pytest.raises(ValueError, match="one sequence, not batch=2"):
        _dense_views_of_packed_sequence(request, _packed_tensors())
