# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Dispatcher contract for paged K/V (``layout="paged"``) on the dense candidates (host
only)."""

import dataclasses
from unittest import mock

import numpy as np
import pytest

from ..._dense_paged_stand_ins import int32_table, paged_cache, pinned
from dispatch.attention import (
    AttentionRequest,
    dispatch_attention,
    tuning_spec_with_knobs,
)
from dispatch.attention.common import Alignment, requested_alignment
from rocke.tests.bool_flags import bool_flag_refusal

_PAGED_SPEC_IDS = {
    "gfx942": ("gfx942_dense",),
    "gfx950": ("gfx950_dense_grid", "gfx950_dense_qbminor"),
}
_CASES = [(arch, sid) for arch, ids in _PAGED_SPEC_IDS.items() for sid in ids]
_AUTO_PAGED_SPEC_ID = {"gfx942": "gfx942_dense", "gfx950": "gfx950_dense_grid"}
_SQ, _HQ, _HKV, _D, _BS = 2048, 16, 4, 128, 16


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
        dtype="fp16",
        sliding_window=1024,
        layout="paged",
        kv_block_size=_BS,
    )
    fields.update(overrides)
    return AttentionRequest(**fields)


@pytest.mark.parametrize("arch,spec_id", _CASES)
@pytest.mark.parametrize(
    "overrides",
    [
        dict(),
        dict(sliding_window=0),
        dict(hdim_q=64, hdim_v=64),
        dict(seqlen_q=512),
        dict(seqlen_q=4096, sliding_window=0),
    ],
    ids=["swa", "plain_causal", "d64", "sq_lt_skv", "sq_gt_skv"],
)
def test_paged_request_builds_a_paged_spec(arch, spec_id, overrides):
    req = _request(arch, **overrides)
    spec = dispatch_attention(pinned(req, spec_id)).spec.kernel_spec
    assert spec.paged and spec.block_size == _BS
    assert spec.num_kv_blocks == _SQ // _BS  # the smallest cache, until binding
    # The lengths are maxima: only the varlen body bounds a sequence by its
    # kv_lens, and it has no persistent form.
    assert spec.varlen and not spec.persistent and not spec.ragged


@pytest.mark.parametrize(
    "overrides",
    [
        dict(kv_block_size=64),
        dict(kv_block_size=64, sliding_window=0),
        dict(kv_block_size=64, batch=3),
        dict(),  # pages smaller than the KV tile
    ],
    ids=["one_seq_swa", "one_seq_causal", "multi_seq", "small_pages"],
)
def test_wide_dma_refuses_paged_requests(overrides):
    with pytest.raises(ValueError, match="layout_paged"):
        tuning_spec_with_knobs(
            _request("gfx950", **overrides), "gfx950_dense_persist_widedma", {}
        )


_PINNED_PERSISTENT = pytest.mark.parametrize(
    "arch,spec_id,knobs",
    [
        ("gfx950", "gfx950_dense_persist", {}),
        ("gfx942", "gfx942_dense", {"persistent": True}),
    ],
    ids=["gfx950_persist", "gfx942_persistent_knob"],
)


@_PINNED_PERSISTENT
@pytest.mark.parametrize(
    "overrides",
    [dict(), dict(sliding_window=0), dict(hdim_q=64, hdim_v=64), dict(batch=3)],
    ids=["swa", "plain_causal", "d64", "multi_seq"],
)
def test_pinned_persistent_refuses_paged_requests(arch, spec_id, knobs, overrides):
    """Every paged spec is varlen, one sequence included: the single-sequence
    persistent bodies would read keys past ``kv_lens[0]``. The gfx950 persistent
    candidates do not declare paged K/V; the gfx942 knob meets the spec's refusal."""
    with pytest.raises(ValueError, match="varlen|layout_paged"):
        tuning_spec_with_knobs(_request(arch, **overrides), spec_id, knobs)


@pytest.mark.parametrize("arch,spec_id", _CASES)
@pytest.mark.parametrize(
    "overrides,error",
    [
        (dict(mask_type=0, sliding_window=0), "causal"),
        (dict(kv_block_size=8), "must be >= 16"),
    ],
    ids=["non_causal", "page_8"],
)
def test_paged_outside_the_cohort_is_refused(arch, spec_id, overrides, error):
    with pytest.raises(ValueError, match=error):
        dispatch_attention(pinned(_request(arch, **overrides), spec_id))


@pytest.mark.parametrize("arch,spec_id", _CASES)
@pytest.mark.parametrize(
    "overrides",
    [
        dict(seqlen_q=512, seqlen_k=1000),
        dict(batch=3, seqlen_q=512),
        dict(batch=3, seqlen_q=1000, seqlen_k=512),
    ],
    ids=["partial_kv_tile_sq_lt_skv", "multi_seq_sq_lt_skv", "multi_seq_sq_gt_skv"],
)
def test_paged_top_left_cross_length_keeps_its_lengths(arch, spec_id, overrides):
    """Top-left needs no q_len == kv_len: the request's maxima reach the spec
    unchanged, still top-left."""
    req = _request(arch, **overrides)
    spec = dispatch_attention(pinned(req, spec_id)).spec.kernel_spec
    assert spec.paged and not spec.causal_bottom_right
    assert (spec.seqlen_q, spec.seqlen_kv) == (req.seqlen_q, req.seqlen_k)


@pytest.mark.parametrize("seqlen_q", [1000, 2600])
def test_gfx942_paged_partial_q_tile_cross_length_takes_varlen(seqlen_q):
    """No ragged body on gfx942: the varlen body bounds the partial Q tile."""
    req = _request("gfx942", seqlen_q=seqlen_q, sliding_window=0)
    spec = dispatch_attention(pinned(req, "gfx942_dense")).spec.kernel_spec
    assert spec.paged and spec.varlen and not spec.causal_bottom_right


@pytest.mark.parametrize("arch,spec_id", _CASES)
@pytest.mark.parametrize("seqlen", [_SQ, 1000], ids=["aligned", "ragged_max"])
def test_multi_seq_paged_request_builds_a_paged_varlen_spec(arch, spec_id, seqlen):
    """Several sequences take packed varlen Q; the lengths are maxima, so a
    non-tile-multiple maximum stays on the varlen body instead of going ragged."""
    req = _request(arch, batch=3, seqlen_q=seqlen, seqlen_k=seqlen)
    spec = dispatch_attention(pinned(req, spec_id)).spec.kernel_spec
    assert spec.paged and spec.varlen and not spec.ragged
    assert not spec.causal_bottom_right  # top-left request
    assert spec.batch == 3
    assert spec.num_kv_blocks == 3 * -(-seqlen // _BS)


_GFX950_CASES = [("gfx950", sid) for sid in _PAGED_SPEC_IDS["gfx950"]]


# The band form of bottom-right causal: gfx942 dense serves only the explicit
# causal mask kinds for cross-length requests.
_BR_MASKS = [
    (arch, sid, mask)
    for arch, sid in _CASES
    for mask in (
        dict(mask_type=2),
        dict(mask_type=0, right_bound=0, diagonal_alignment=1),
    )
    if arch == "gfx950" or mask["mask_type"] == 2
]


@pytest.mark.parametrize("arch,spec_id,mask", _BR_MASKS)
@pytest.mark.parametrize(
    "batch,sq,sk",
    [(3, 512, _SQ), (3, _SQ, _SQ), (3, 1000, 1017), (1, 512, _SQ)],
    ids=["multi_seq", "multi_seq_equal_maxima", "multi_seq_ragged", "one_seq"],
)
def test_bottom_right_paged_request_takes_the_per_sequence_shift(
    arch, spec_id, mask, batch, sq, sk
):
    """Bottom-right over a paged cache runs on the varlen body, whose diagonal is
    each sequence's own kv_len - q_len. Equal maxima keep the shift: the
    sequences themselves may still differ."""
    req = _request(
        arch, batch=batch, seqlen_q=sq, seqlen_k=sk, sliding_window=0, **mask
    )
    spec = dispatch_attention(pinned(req, spec_id)).spec.kernel_spec
    assert spec.paged and spec.varlen and spec.causal_bottom_right
    assert (spec.batch, spec.seqlen_q, spec.seqlen_kv) == (batch, sq, sk)


@pytest.mark.parametrize(
    "batch,sq",
    [(3, _SQ), (1, 512), (1, _SQ)],
    ids=["multi_seq_equal_maxima", "one_seq", "one_seq_equal_maxima"],
)
def test_gfx942_declines_a_bottom_right_paged_window(batch, sq):
    """The gfx942 window is anchored on the top-left diagonal; equal maxima do not
    make each sequence's q_len == kv_len, so a top-left fold would be wrong."""
    req = _request("gfx942", batch=batch, seqlen_q=sq, mask_type=2, sliding_window=1024)
    with pytest.raises(ValueError, match="causal_bottom_right"):
        dispatch_attention(pinned(req, "gfx942_dense"))


@pytest.mark.parametrize("arch,spec_id", _GFX950_CASES)
@pytest.mark.parametrize(
    "mask",
    [
        dict(mask_type=2, sliding_window=1024),
        dict(mask_type=3, sliding_window=0, right_bound=64, diagonal_alignment=1),
    ],
    ids=["swa", "lookahead"],
)
@pytest.mark.parametrize(
    "batch,seqlen",
    [(3, _SQ), (1, _SQ), (1, 1000)],
    ids=["multi_seq", "one_seq", "one_seq_ragged"],
)
def test_gfx950_declines_equal_maxima_bottom_right_band(
    arch, spec_id, mask, batch, seqlen
):
    """The body anchors a window or lookahead top-left; equal maxima do not make
    that the bottom-right band, one sequence included (its keys are
    ``kv_lens[0]``)."""
    req = _request(arch, batch=batch, seqlen_q=seqlen, seqlen_k=seqlen, **mask)
    with pytest.raises(ValueError, match="causal_bottom_right"):
        dispatch_attention(pinned(req, spec_id))


@pytest.mark.parametrize(
    "arch,spec_id,seqlen,tile",
    [
        ("gfx950", "gfx950_dense_grid", 1088, (256, 128)),
        ("gfx950", "gfx950_dense_grid", 1056, (256, 32)),
        ("gfx942", "gfx942_dense", 1280, (512, 64)),
    ],
    ids=["gfx950_partial_kv", "gfx950_partial_q", "gfx942_partial_q"],
)
def test_swept_tile_keeps_the_varlen_body(arch, spec_id, seqlen, tile):
    """A swept tile whose tails would take the ragged path on contiguous K/V
    stays on the varlen body."""
    req = _request(
        arch, seqlen_q=seqlen, seqlen_k=seqlen, sliding_window=0, hdim_q=64, hdim_v=64
    )
    knobs = dict(zip(("block_m", "block_n"), tile))
    spec = tuning_spec_with_knobs(req, spec_id, knobs).kernel_spec
    assert spec.varlen and not spec.ragged
    assert (spec.block_m, spec.block_n) == tile


@pytest.mark.parametrize("arch,spec_id", _CASES)
@pytest.mark.parametrize("window", [0, 1024], ids=["causal", "swa"])
@pytest.mark.parametrize("seqlen", [1000, 1088])
def test_paged_ragged_tails_take_the_varlen_body(arch, spec_id, window, seqlen):
    req = _request(arch, seqlen_q=seqlen, seqlen_k=seqlen, sliding_window=window)
    spec = dispatch_attention(pinned(req, spec_id)).spec.kernel_spec
    assert spec.paged and spec.varlen and not spec.ragged
    assert spec.batch == 1


_SMALL = dict(seqlen_q=512, seqlen_k=512, nhead_q=8, nhead_k=2, num_cus=256)
_D64_BF16 = dict(hdim_q=64, hdim_v=64, dtype="bf16")


def _tiles(arch, spec_id, **overrides):
    """``(block_m, block_n, window_wave_skip)`` dispatch picks for a small paged
    request and for its contiguous twin."""
    req = _request(arch, **{**_SMALL, **overrides})
    tiles = []
    for r in (req, dataclasses.replace(req, layout="auto")):
        s = dispatch_attention(pinned(r, spec_id)).spec.kernel_spec
        tiles.append((s.block_m, s.block_n, getattr(s, "window_wave_skip", False)))
    return tiles


@pytest.mark.parametrize("arch,spec_id", _CASES)
@pytest.mark.parametrize(
    "overrides",
    [
        dict(sliding_window=0),
        dict(sliding_window=256),
        dict(sliding_window=256, kv_block_size=32, **_D64_BF16),
    ],
    ids=["causal", "swa", "swa_d64_bf16"],
)
def test_paged_takes_the_contiguous_tile_when_its_pages_fit(arch, spec_id, overrides):
    paged, contiguous = _tiles(arch, spec_id, **overrides)
    assert paged == contiguous
    if arch == "gfx942" or overrides["sliding_window"]:
        assert paged[0] < 256  # a smaller tile, not the default one


@pytest.mark.parametrize(
    "arch,spec_id,overrides",
    [
        ("gfx942", "gfx942_dense", dict(sliding_window=256, kv_block_size=64)),
        (
            "gfx942",
            "gfx942_dense",
            dict(sliding_window=256, kv_block_size=16, **_D64_BF16),
        ),
    ],
    ids=["128x32_page64", "64x64_page16"],
)
def test_paged_keeps_the_default_tile_when_its_pages_do_not_fit(
    arch, spec_id, overrides
):
    paged, contiguous = _tiles(arch, spec_id, **overrides)
    assert paged == (256, 64, False)
    assert contiguous[:2] != (256, 64)


@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_layout_is_matched_like_the_capability(arch, spec_id):
    """The request's layout spelling is normalized as in its feature set, so the
    candidate that matched ``layout_paged`` also builds the paged spec."""
    req = _request(arch, layout=" Paged ")
    assert dispatch_attention(pinned(req, spec_id)).spec.kernel_spec.paged


@pytest.mark.parametrize("arch,spec_id", _CASES)
@pytest.mark.parametrize("block_size", [0, 16.9, "16"])
def test_malformed_kv_block_size_is_refused(arch, spec_id, block_size):
    with pytest.raises(ValueError, match="kv_block_size"):
        dispatch_attention(pinned(_request(arch, kv_block_size=block_size), spec_id))


@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_binding_retargets_the_cache_and_forwards_the_block_table(arch, spec_id):
    """The runner sees the real cache extent and the paged tensors; it stops at
    compile, so no GPU is needed; with unsafe_skip_paged_value_validation the
    runner skips its synchronized value checks."""
    import importlib

    ad = importlib.import_module(f"kernels.{arch}.attention_dense")
    result = dispatch_attention(pinned(_request(arch), spec_id))
    num_kv_blocks = 4 * (_SQ // _BS)
    q = paged_cache((_SQ, _HQ, _D))
    cache = paged_cache((num_kv_blocks, _BS, _HKV, _D))
    tensors = {
        "q": q,
        "k": cache,
        "v": cache,
        "out": q,
        "block_tables": int32_table([list(range(_SQ // _BS))]),
        "kv_lens": int32_table([_SQ]),
        "cu_seqlens_q": int32_table([0, _SQ]),
    }
    seen = {}
    real_run = ad.run_attention_dense_torch

    def run(**kw):
        seen.update(kw)
        return real_run(**kw)

    sentinel = RuntimeError("reached-compile")
    for skip in (False, True):
        seen.clear()
        with mock.patch.dict(ad._DENSE_LAUNCHER_CACHE, clear=True), mock.patch.object(
            ad, "run_attention_dense_torch", run
        ), mock.patch("rocke.helpers.compile.compile_kernel", side_effect=sentinel):
            with pytest.raises(RuntimeError, match="reached-compile"):
                result.bind_torch(
                    tensors, unsafe_skip_paged_value_validation=skip
                ).launch()
        assert seen["spec"].num_kv_blocks == num_kv_blocks
        assert seen["block_tables"] is tensors["block_tables"]
        assert seen["kv_lens"] is tensors["kv_lens"]
        assert seen["validate_paged"] is not skip


@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_binding_and_spec_refuse_non_bool_paged_flags(arch, spec_id):
    result = dispatch_attention(pinned(_request(arch), spec_id))
    cache = paged_cache((_SQ // _BS, _BS, _HKV, _D))
    tensors = {"q": None, "k": cache, "v": cache, "out": None}
    with pytest.raises(ValueError) as refusal:
        result.bind_torch(tensors, unsafe_skip_paged_value_validation="False")
    assert str(refusal.value) == bool_flag_refusal(
        "unsafe_skip_paged_value_validation",
        "False",
        what="bind_dense_attention_torch",
    )
    kernel_spec = result.spec.kernel_spec
    for flag, value in (("paged", "no"), ("use_i64_kv_addr", 1)):
        with pytest.raises(ValueError) as refusal:
            dataclasses.replace(kernel_spec, **{flag: value})
        assert str(refusal.value) == bool_flag_refusal(
            flag, value, what=type(kernel_spec).__name__
        )


@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_launch_refuses_unknown_keywords(arch, spec_id):
    """A bind-only option passed to launch() is refused, not dropped."""
    result = dispatch_attention(pinned(_request(arch), spec_id))
    cache = paged_cache((_SQ // _BS, _BS, _HKV, _D))
    q = paged_cache((_SQ, _HQ, _D))
    cu = int32_table([0, _SQ])
    tensors = {"q": q, "k": cache, "v": cache, "out": q, "cu_seqlens_q": cu}
    launch = result.bind_torch(tensors).launch
    for kw in ({"unsafe_skip_paged_value_validation": True}, {"softmax_scale": 0.5}):
        with pytest.raises(TypeError, match=next(iter(kw))):
            launch(**kw)


@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_binding_refuses_a_single_sequence_paged_spec(arch, spec_id):
    result = dispatch_attention(pinned(_request(arch), spec_id))
    single = dataclasses.replace(
        result.spec,
        kernel_spec=dataclasses.replace(result.spec.kernel_spec, varlen=False),
    )
    cache = paged_cache((_SQ // _BS, _BS, _HKV, _D))
    q = paged_cache((_SQ, _HQ, _D))
    bound = dataclasses.replace(result, spec=single)
    with pytest.raises(ValueError, match="varlen body only"):
        bound.bind_torch({"q": q, "k": cache, "v": cache, "out": q})


@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_bind_refuses_unknown_keywords(arch, spec_id):
    """The unified binding's softmax_scale is refused, not run with 1/sqrt(d)."""
    result = dispatch_attention(pinned(_request(arch), spec_id))
    cache = paged_cache((_SQ // _BS, _BS, _HKV, _D))
    with pytest.raises(TypeError, match="softmax_scale"):
        result.bind_torch(
            {"q": None, "k": cache, "v": cache, "out": None}, softmax_scale=0.5
        )


def _bind_until_compile(arch, result, tensors, *, launchers=None, **bind_kw):
    """Launch through the binding up to compile; return the runner's arguments.
    ``launchers`` pre-fills the runner's compiled-kernel cache."""
    import importlib

    ad = importlib.import_module(f"kernels.{arch}.attention_dense")
    seen = {}
    real_run = ad.run_attention_dense_torch

    def run(**kw):
        seen.update(kw)
        return real_run(**kw)

    sentinel = RuntimeError("reached-compile")
    with mock.patch.dict(
        ad._DENSE_LAUNCHER_CACHE, launchers or {}, clear=True
    ), mock.patch.object(ad, "run_attention_dense_torch", run), mock.patch(
        "rocke.helpers.compile.compile_kernel", side_effect=sentinel
    ):
        with pytest.raises(RuntimeError, match="reached-compile"):
            result.bind_torch(tensors, **bind_kw).launch()
    return seen


@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_binding_forwards_packed_queries_and_cu_seqlens_q(arch, spec_id):
    lens = [_SQ, 1000, 17]
    cu = [0, lens[0], lens[0] + lens[1], sum(lens)]
    result = dispatch_attention(pinned(_request(arch, batch=3), spec_id))
    pages = [-(-n // _BS) for n in lens]
    width = _SQ // _BS
    table, base = [], 0
    for n in pages:
        table.append(list(range(base, base + n)) + [0x7FFF_FFFF] * (width - n))
        base += n
    packed = paged_cache((sum(lens), _HQ, _D))
    cache = paged_cache((base, _BS, _HKV, _D))
    tensors = {
        "q": packed,
        "k": cache,
        "v": cache,
        "out": packed,
        "block_tables": int32_table(table),
        "kv_lens": int32_table(lens),
        "cu_seqlens_q": int32_table(cu),
    }
    seen = _bind_until_compile(arch, result, tensors)
    assert seen["spec"].varlen and seen["spec"].num_kv_blocks == base
    assert seen["q"] is packed and seen["out"] is packed
    assert seen["cu_seqlens_q"] is tensors["cu_seqlens_q"]
    assert "cu_seqlens_kv" not in seen


@pytest.mark.parametrize("arch,spec_id", _CASES)
@pytest.mark.parametrize(
    "out_shape",
    [(_SQ - 64, _HQ, _D), (_SQ, _HQ // 2, _D)],
    ids=["shorter_out", "fewer_heads"],
)
def test_binding_refuses_an_out_that_differs_from_the_packed_q(
    arch, spec_id, out_shape
):
    result = dispatch_attention(pinned(_request(arch), spec_id))
    cache = paged_cache((_SQ // _BS, _BS, _HKV, _D))
    tensors = {
        "q": paged_cache((_SQ, _HQ, _D)),
        "k": cache,
        "v": cache,
        "out": paged_cache(out_shape),
        "block_tables": int32_table([list(range(_SQ // _BS))]),
        "kv_lens": int32_table([_SQ]),
        "cu_seqlens_q": int32_table([0, _SQ]),
    }
    for skip in (False, True):  # a structural check
        with pytest.raises(ValueError, match="out shape"):
            result.bind_torch(tensors, unsafe_skip_paged_value_validation=skip).launch()


@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_binding_packs_one_sequence_for_the_varlen_body(arch, spec_id):
    """One sequence on the varlen body: its [1, Sq, Hq, D] form is viewed packed,
    and cu_seqlens_q = [0, Sq] is built once at bind time when none is given."""
    from dispatch.attention import bindings

    sq = 1000
    result = dispatch_attention(
        pinned(_request(arch, seqlen_q=sq, seqlen_k=sq), spec_id)
    )
    pages = -(-sq // _BS)
    cache = paged_cache((pages, _BS, _HKV, _D))
    tensors = {
        "q": paged_cache((1, sq, _HQ, _D)),
        "k": cache,
        "v": cache,
        "out": paged_cache((1, sq, _HQ, _D)),
        "block_tables": int32_table([list(range(pages))]),
        "kv_lens": int32_table([sq]),
    }
    built = []

    def one_sequence_cu(q):
        built.append(tuple(q.shape))
        return int32_table([0, int(q.shape[0])])

    def without_batch_axis(array):
        # The host stand-in has no device view to re-describe.
        return paged_cache(array.shape[1:])

    with mock.patch.object(
        bindings, "_one_sequence_cu_seqlens_q", one_sequence_cu
    ), mock.patch.object(bindings, "_without_batch_axis", without_batch_axis):
        seen = _bind_until_compile(arch, result, tensors)
    assert built == [(sq, _HQ, _D)]
    assert seen["spec"].varlen
    assert seen["q"].shape == seen["out"].shape == (sq, _HQ, _D)
    assert seen["cu_seqlens_q"].values().tolist() == [0, sq]
    # A caller's packed Q and cu_seqlens_q go through unchanged.
    packed = paged_cache((sq, _HQ, _D))
    cu = int32_table([0, sq])
    seen = _bind_until_compile(
        arch, result, {**tensors, "q": packed, "out": packed, "cu_seqlens_q": cu}
    )
    assert seen["q"] is packed and seen["cu_seqlens_q"] is cu


@pytest.mark.parametrize("arch,spec_id", _CASES)
@pytest.mark.parametrize(
    "q_shape,out_shape",
    [((2, 64, _HQ, _D), (2, 64, _HQ, _D)), ((1, 64, _HQ, _D), (64, _HQ, _D))],
    ids=["two_rows", "mixed_rank"],
)
def test_binding_refuses_a_batch_axis_it_cannot_drop(arch, spec_id, q_shape, out_shape):
    """Only a leading axis of 1 is dropped: rows past the first would be left unwritten."""
    sq = 64
    result = dispatch_attention(
        pinned(_request(arch, seqlen_q=sq, seqlen_k=sq), spec_id)
    )
    pages = -(-sq // _BS)
    cache = paged_cache((pages, _BS, _HKV, _D))
    tensors = {
        "q": paged_cache(q_shape),
        "k": cache,
        "v": cache,
        "out": paged_cache(out_shape),
        "block_tables": int32_table([list(range(pages))]),
        "kv_lens": int32_table([sq]),
    }
    with pytest.raises(ValueError, match="one-sequence paged spec takes"):
        result.bind_torch(tensors).launch()


def test_one_sequence_cu_seqlens_q_is_int32_on_the_q_device():
    """The helper builds ``[0, total_q]`` as int32 on ``q``'s device and kind; a
    recording stand-in for ``device_values`` checks that without a device."""
    from dispatch.attention.bindings import _one_sequence_cu_seqlens_q

    calls = []

    def device_values(values, *, like):
        calls.append((values.tolist(), values.dtype, like))
        return "cu"

    q = paged_cache((1000, 2, 8))
    with mock.patch("rocke.runtime.device_array.device_values", device_values):
        assert _one_sequence_cu_seqlens_q(q) == "cu"
    assert calls == [([0, 1000], np.dtype(np.int32), q)]


# Blocks of one page that fill exactly the i32 K/V buffer range.
_I32_BLOCKS = 0x7FFF_0000 // (_BS * _HKV * _D * 2)


@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_cache_size_specializes_i64_but_keeps_the_id(arch, spec_id):
    """A cache past the i32 range is a runtime specialization: a different
    binary (identity), the same configuration (tuning_id)."""
    from rocke.dispatch.core import spec_identity

    base = dispatch_attention(pinned(_request(arch), spec_id)).spec
    at_limit = base.with_num_kv_blocks(_I32_BLOCKS)
    past = base.with_num_kv_blocks(_I32_BLOCKS + 1)
    assert not at_limit.kernel_spec.use_i64_kv_addr
    assert past.kernel_spec.use_i64_kv_addr
    assert past.kernel_spec.num_kv_blocks == past.num_kv_blocks == _I32_BLOCKS + 1
    assert at_limit.tuning_id == past.tuning_id == base.tuning_id
    assert spec_identity(past) != spec_identity(at_limit)


@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_forced_i64_survives_retargeting_to_a_small_cache(arch, spec_id):
    base = dispatch_attention(pinned(_request(arch), spec_id)).spec
    forced = dataclasses.replace(
        base, kernel_spec=dataclasses.replace(base.kernel_spec, use_i64_kv_addr=True)
    )
    small = forced.with_num_kv_blocks(_SQ // _BS)
    assert small.kernel_spec.use_i64_kv_addr
    assert small.kernel_spec.num_kv_blocks == _SQ // _BS
    assert small.tuning_id == base.tuning_id


# spec_id None: the unpinned request, as auto routing pins it.
@pytest.mark.parametrize(
    "arch,spec_id", _CASES + [(arch, None) for arch in _PAGED_SPEC_IDS]
)
@pytest.mark.parametrize("multi_seq", [False, True], ids=["one_seq", "multi_seq"])
def test_binding_a_cache_past_the_i32_range(arch, spec_id, multi_seq):
    """Binding switches the spec to i64 K/V addressing, which the arch's runner
    accepts (it gets as far as the compile), for one sequence and several."""
    lens = [1000, 17, 512] if multi_seq else [_SQ]
    if multi_seq:
        req = _request(arch, batch=3, seqlen_q=max(lens), seqlen_k=max(lens))
    else:
        req = _request(arch)
    result = dispatch_attention(pinned(req, spec_id) if spec_id else req)
    assert result.candidate.spec_id == (spec_id or _AUTO_PAGED_SPEC_ID[arch])
    assert not result.spec.kernel_spec.use_i64_kv_addr
    num_kv_blocks = _I32_BLOCKS + 1
    width = -(-max(lens) // _BS)
    table, top = [], num_kv_blocks
    for n in lens:  # pages at the top of the cache, past the i32 range
        pages = -(-n // _BS)
        table.append(list(range(top - pages, top)) + [0x7FFF_FFFF] * (width - pages))
        top -= pages
    q = paged_cache((sum(lens), _HQ, _D))
    cache = paged_cache((num_kv_blocks, _BS, _HKV, _D))
    cu = [0]
    for n in lens:
        cu.append(cu[-1] + n)
    tensors = {
        "q": q,
        "k": cache,
        "v": cache,
        "out": q,
        "block_tables": int32_table(table),
        "kv_lens": int32_table(lens),
        "cu_seqlens_q": int32_table(cu),
    }
    seen = _bind_until_compile(arch, result, tensors)
    bound = result.spec.with_num_kv_blocks(num_kv_blocks)
    assert seen["spec"] == bound.kernel_spec
    assert seen["spec"].use_i64_kv_addr
    assert seen["spec"].num_kv_blocks == num_kv_blocks
    assert bound.tuning_id == result.spec.tuning_id
    assert seen["spec"].varlen
    assert seen["q"] is q and seen["cu_seqlens_q"] is tensors["cu_seqlens_q"]


class _ReusedLauncher:
    def __getattr__(self, name):
        raise AssertionError("the i32 kernel served a cache past the i32 range")


@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_one_tuning_spec_bound_to_a_small_then_a_large_cache(arch, spec_id):
    """``tuning_id`` stays across the i64 switch, but the compiled-kernel cache is
    keyed by every codegen field: with the small cache's kernel compiled, the
    large cache still compiles its own i64 kernel."""
    from kernels.common.attention_dense_spec import attention_dense_cache_key

    result = dispatch_attention(pinned(_request(arch), spec_id))
    pages = _SQ // _BS

    def bind(num_kv_blocks, **kw):
        q = paged_cache((_SQ, _HQ, _D))
        cache = paged_cache((num_kv_blocks, _BS, _HKV, _D))
        top = list(range(num_kv_blocks - pages, num_kv_blocks))
        tensors = {
            "q": q,
            "k": cache,
            "v": cache,
            "out": q,
            "block_tables": int32_table([top]),
            "kv_lens": int32_table([_SQ]),
            "cu_seqlens_q": int32_table([0, _SQ]),
        }
        return _bind_until_compile(arch, result, tensors, **kw)["spec"]

    small = bind(pages)
    small_key = attention_dense_cache_key(small, arch=arch)
    large = bind(_I32_BLOCKS + 1, launchers={small_key: _ReusedLauncher()})
    assert not small.use_i64_kv_addr and large.use_i64_kv_addr
    assert attention_dense_cache_key(large, arch=arch) != small_key
    assert result.spec.with_num_kv_blocks(_I32_BLOCKS + 1).tuning_id == (
        result.spec.tuning_id
    )


@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_request_whose_own_pages_pass_the_i32_range_takes_i64(arch, spec_id):
    """A short chunk over a long prefix needs more cache than the i32 K/V range
    holds: selection takes i64 page bases rather than refusing the request."""

    def spec_for(num_kv_blocks):
        req = _request(
            arch,
            seqlen_q=512,
            seqlen_k=num_kv_blocks * _BS,
            mask_type=2,
            sliding_window=0,
        )
        return dispatch_attention(pinned(req, spec_id)).spec.kernel_spec

    assert not spec_for(_I32_BLOCKS).use_i64_kv_addr
    # Just past the i64 threshold, and past 2 GiB of logical K/V, which a
    # contiguous spec would refuse.
    for blocks in (_I32_BLOCKS + 1, 2 * _I32_BLOCKS):
        past = spec_for(blocks)
        assert past.paged and past.use_i64_kv_addr
        assert past.num_kv_blocks == blocks


@pytest.mark.parametrize("arch", sorted(_PAGED_SPEC_IDS))
def test_contiguous_dense_spec_ignores_the_block_count(arch):
    spec_id = _PAGED_SPEC_IDS[arch][0]
    tuning = dispatch_attention(pinned(_request(arch, layout="auto"), spec_id)).spec
    assert not tuning.kernel_spec.paged
    assert tuning.with_num_kv_blocks(512) is tuning


@pytest.mark.parametrize(
    "overrides,expected",
    [
        (dict(mask_type=1), Alignment.TOP_LEFT),
        (dict(mask_type=2), Alignment.BOTTOM_RIGHT),
        (dict(mask_type=3), Alignment.TOP_LEFT),
        (dict(mask_type=0, diagonal_alignment=1), Alignment.BOTTOM_RIGHT),
        (dict(mask_type=2, diagonal_alignment=0), Alignment.TOP_LEFT),
    ],
    ids=["causal", "bottom_right", "window", "explicit_br", "explicit_tl"],
)
def test_requested_alignment_ignores_equal_lengths(overrides, expected):
    """Equal lengths make both alignments the same band, which ``normalize_band``
    folds; the per-sequence paths need the alignment the request names."""
    assert requested_alignment(_request("gfx950", **overrides)) == expected
