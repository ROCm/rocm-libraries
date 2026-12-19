# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU numeric lane for the gfx950 dense kernel's additive bias.

Launches the kernels from numpy arrays copied to ``DeviceArray``s (no torch) and checks
an fp32 ``[B|1, Hq|1, Sq|1, Skv]`` bias against the float64 oracle in
``_dense_bias_common`` (inputs, tolerances, bias layouts and the launch
are shared with the gfx942 lane), which adds the bias after the scale as hipDNN does.
The matrix crosses every bias shape with every mask the grid body serves (none,
top-left, bottom-right with Sq != Skv, sliding window), then dtype x head size, then
the sub-modes the bias composes with: ragged lengths, packed varlen, sinks, LSE, bias
memory layouts a host tensor view can have (padded rows, a misaligned view), ``-inf``
/ ``finfo(float32).min`` / NaN / below-the-floor entries, and window q-blocks past the
keys (dead rows store zeros). That case checks the output only: a read past the bias
there is overwritten by the window mask and cannot change it, so the start-tile clamp
itself is pinned by the representative IR golden (attention_dense/gfx950/bias_*window*),
not by this file.

Most cases run at two tiles, both built by the dispatch factory: ``factory-tile``, the
``gfx950_dense_grid`` candidate's default spec (block_m 256 except under a window),
and ``catalog-tile``, the configuration the hipDNN catalog ships its bias kernels at
(the ``gfx950_dense_qbminor`` candidate at block_m 128 / block_n 64). Every case
launches through the shipped runner, ``run_attention_dense_torch``, on ``DeviceArray``
operands, so its host checks, bias strides and kernarg packing are under test: the
numeric cases through ``_dense_bias_common.launch_dense_bias``, the LSE-overlap and
host-offset refusals and the dispatcher binding by calling the runner and the binding
directly.

    HIP_VISIBLE_DEVICES=0 python -m pytest tests/test_attention_dense_bias_gfx950_gpu.py

Set ``ROCKE_REQUIRE_GFX950=1`` to fail instead of skip without a gfx950.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from dispatch.attention import (
    AttentionRequest,
    attention_tuning_spec,
    dispatch_attention,
)
from kernels.gfx950.attention_dense import run_attention_dense_torch
from rocke.numeric.compare import tolerance_excess
from rocke.numeric.sdpa_reference import sdpa_reference
from rocke.numeric.storage import round_to
from rocke.runtime.device_array import DeviceArray
from rocke.tests.gpu import current_device_arch_in
from rocke.tests.host_arrays import HostArray

from ._attention_tolerance import LSE_TOLERANCE, attention_tolerance
from ._dense_bias_common import (
    DROPOUT_FORMS,
    check_bias_with_dropout,
    extents,
    BIAS_SHAPES,
    MASKS,
    SHAPE_FOR_MASK,
    WINDOW,
    band_kwargs,
    bias_view_values,
    launch_dense_bias,
    make_inputs,
    misaligned_bias_view,
    padded_bias_view,
    reference,
    sink_logits,
)
from ._dense_numeric_gpu import assert_close, filled, upload, values

# Each distinct kernel compiles once per process (the runner's cache), so the tests
# that pass the same kernel-selecting parameters share a CI shard and the kernel
# compiles once per run (rocke.tests.ctest_shard, rocke_shard_group).
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.rocke_shard_group("d", "dtype", "mask", "lse", "tile", "block_m"),
]

_ARCH = "gfx950"
_MASK_TYPES = {"none": 0, "top_left": 1, "bottom_right": 2, "window": 3}

# The tiles a case runs at: (candidate, knobs on top of its default spec).
_TILES = {
    "factory-tile": ("gfx950_dense_grid", {}),
    "catalog-tile": ("gfx950_dense_qbminor", {"block_m": 128, "block_n": 64}),
}


@pytest.fixture(scope="module", autouse=True)
def gfx950():
    # Skips off gfx950; ROCKE_REQUIRE_GFX950=1 fails instead (a lane that lost its GPU).
    current_device_arch_in((_ARCH,), subject="the gfx950 dense bias lane")


@pytest.fixture(params=list(_TILES))
def tile(request):
    return request.param


def _request(dtype, d, hq, hkv, *, batch, sq, skv, mask, sinks=False, lse=False):
    """The bias request the factory builds a spec for."""
    extra = {"sliding_window": WINDOW, "right_bound": 0} if mask == "window" else {}
    return AttentionRequest(
        batch=batch,
        nhead_q=hq,
        nhead_k=hkv,
        seqlen_q=sq,
        seqlen_k=skv,
        hdim_q=d,
        hdim_v=d,
        arch=_ARCH,
        mask_type=_MASK_TYPES[mask],
        dtype=dtype,
        use_sinks=sinks,
        emit_lse=lse,
        use_attn_bias=True,
        **extra,
    )


def _spec(dtype, d, hq, hkv, *, tile="factory-tile", **request_fields):
    """The grid-body spec for a bias request at ``tile`` (one of :data:`_TILES`), from
    the dispatch factory."""
    spec_id, knobs = _TILES[tile]
    req = _request(dtype, d, hq, hkv, **request_fields)
    spec = attention_tuning_spec(req, spec_id, knobs=knobs).kernel_spec
    assert spec.use_additive_bias and not spec.persistent
    if tile == "catalog-tile":
        assert (spec.block_m, spec.block_n) == (128, 64)
        assert spec.nonpersist_decode == "qb_minor"
    return spec


def _launch(spec, q, k, v, bias, scale, **options):
    """``launch_dense_bias`` on gfx950: ``(O like q, LSE [B, Hq, Sq] or [T, Hq] or
    None)``."""
    return launch_dense_bias(spec, q, k, v, bias, scale, arch=_ARCH, **options)


def _varlen_offsets(lengths):
    """Packed-token offsets ``[0, l0, l0 + l1, ...]`` of the sequence ``lengths``."""
    return [0, *np.cumsum(lengths).tolist()]


# (bias shape, mask, tile, block_m): every bias shape under every mask at both tiles,
# and one shape per mask at block_m 128 in the factory's block order (the factory spec
# with only its block_m replaced, which neither tile builds).
_SHAPE_X_MASK = [
    (name, mask, tile, None)
    for tile in _TILES
    for mask in MASKS
    for name in BIAS_SHAPES
] + [
    (name, mask, "factory-tile", 128)
    for mask, name in (
        ("none", "full"),
        ("top_left", "head_bcast"),
        ("bottom_right", "batch_bcast"),
        ("window", "key_row"),
    )
]


@pytest.mark.parametrize(
    "bias_name, mask, tile, block_m",
    _SHAPE_X_MASK,
    ids=[
        f"{n}-{m}-{t}" + ("" if bm is None else f"-bm{bm}")
        for n, m, t, bm in _SHAPE_X_MASK
    ],
)
def test_bias_shape_x_mask(bias_name, mask, tile, block_m):
    """Every bias shape under every mask, bf16 D128 GQA-4, B=2. Bottom-right runs
    Sq != Skv so its diagonal moves; the window runs past one KV tile. The bias must
    also move the output far past the tolerance, or a kernel that ignored it (or read
    a constant row) would pass."""
    dtype, d, hq, hkv, batch = "bf16", 128, 8, 2, 2
    sq, skv = (256, 512) if mask == "bottom_right" else (512, 512)
    spec = _spec(dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask=mask)
    if block_m is not None:
        spec = replace(spec, block_m=block_m)
    shape = BIAS_SHAPES[bias_name](batch, hq, sq, skv)
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, shape)
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, bias, scale)
    ref, _ = reference(q, k, v, scale, bias, mask)
    assert_close(out, ref, attention_tolerance(dtype), f"{bias_name}/{mask}")
    plain, _ = reference(q, k, v, scale, None, mask)
    moved = tolerance_excess(out, plain, attention_tolerance(dtype))
    assert moved > 5, f"{bias_name}/{mask}: the bias moved it {moved:.3g} bounds"


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize(
    "d,hq,hkv", [(64, 16, 16), (128, 32, 4)], ids=["d64-mha", "d128-gqa"]
)
@pytest.mark.parametrize("mask", MASKS)
def test_dtype_x_head_size(dtype, d, hq, hkv, mask, tile):
    """Both dtypes and both head sizes (64, 128: all the dense kernel serves) under
    every mask, each with a different bias shape; B=2 so a batch broadcast is
    distinguishable from a full bias."""
    batch = 2
    sq, skv = (256, 512) if mask == "bottom_right" else (512, 512)
    spec = _spec(dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask=mask)
    shape = BIAS_SHAPES[SHAPE_FOR_MASK[mask]](batch, hq, sq, skv)
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, shape)
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, bias, scale)
    ref, _ = reference(q, k, v, scale, bias, mask)
    assert_close(out, ref, attention_tolerance(dtype), f"{dtype}/{d}/{mask}")


@pytest.mark.parametrize(
    "mask, bias_name",
    [
        ("none", "full"),
        ("top_left", "head_bcast"),
        ("bottom_right", "full"),
        ("bottom_right", "key_row"),
    ],
)
def test_ragged_lengths(mask, bias_name, tile):
    """Non-tile-multiple lengths take the ragged body, whose padded query rows and keys
    must not read past the bias (its loads are masked there), with full and
    broadcast (stride-0) biases. The factory refuses ragged + window."""
    dtype, d, hq, hkv, batch, sq, skv = "fp16", 128, 8, 8, 2, 300, 700
    spec = _spec(dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask=mask)
    assert spec.ragged
    shape = BIAS_SHAPES[bias_name](batch, hq, sq, skv)
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, shape)
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, bias, scale)
    ref, _ = reference(q, k, v, scale, bias, mask)
    assert_close(out, ref, attention_tolerance(dtype))


def test_padded_bias_row_pitch(tile):
    """A bias view with a padded Skv row pitch and a non-packed batch stride: the
    kernel reads the strides it is given, not the packed ones."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 64, 4, 4, 2, 256, 256
    spec = _spec(
        dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask="top_left"
    )
    q, k, v, _ = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (1,))
    view = padded_bias_view(batch, hq, sq, skv)
    assert view[2] != (hq * sq * skv, sq * skv, skv)  # not the packed strides
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, None, scale, bias_view=view)
    ref, _ = reference(
        q, k, v, scale, bias_view_values(view, (batch, hq, sq, skv)), "top_left"
    )
    assert_close(out, ref, attention_tolerance(dtype))


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("mask", ["none", "top_left"])
def test_misaligned_bias_view(mask, d, tile):
    """The aligned body loads four consecutive keys with one 16-byte load that is
    only element-aligned: a view one element into its storage, with an odd row
    pitch, puts most of those loads off a 16-byte boundary. ``-inf`` entries ride
    along so a lane mix-up inside a load shows."""
    dtype, hq, hkv, batch, sq, skv = "bf16", 4, 2, 2, 256, 512
    spec = _spec(dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask=mask)
    assert not spec.ragged
    q, k, v, _ = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (1,))
    view = misaligned_bias_view(batch, hq, sq, skv)
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, None, scale, bias_view=view)
    ref, _ = reference(
        q, k, v, scale, bias_view_values(view, (batch, hq, sq, skv)), mask
    )
    assert_close(out, ref, attention_tolerance(dtype))


@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
@pytest.mark.parametrize("d", [64, 128])
def test_vector_bias_loads_match_the_scalar_path_bitwise(d, lse):
    """At tile-multiple lengths the ragged body (masked scalar bias loads) reads the
    same keys as the aligned body (16-byte loads) with the same clamp, scale and add,
    so the outputs (and the LSE) are bitwise equal: on the misaligned view of the test
    above. D128 with LSE keeps scalar loads in both bodies (a cheap control)."""
    dtype, hq, hkv, batch, sq, skv = "bf16", 4, 2, 2, 256, 512
    spec = _spec(
        dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, mask="top_left", lse=lse
    )
    assert not spec.ragged
    q, k, v, _ = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (1,))
    view = misaligned_bias_view(batch, hq, sq, skv)
    scale = 1.0 / math.sqrt(d)
    vec, vec_lse = _launch(spec, q, k, v, None, scale, bias_view=view)
    scalar, scalar_lse = _launch(
        replace(spec, ragged=True), q, k, v, None, scale, bias_view=view
    )
    np.testing.assert_array_equal(vec, scalar)
    if lse:
        np.testing.assert_array_equal(vec_lse, scalar_lse)


@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
@pytest.mark.parametrize("mask", ["none", "top_left"])
@pytest.mark.parametrize("d", [64, 128])
def test_rows_are_independent_of_the_other_rows_of_their_wave(d, mask, lse):
    """The lazy rescale keeps or moves each row's running max on that row's own scores;
    the wave skips the O / l multiply only when every row keeps its max. A bias bumped
    by +400 at the last key of the last query row alone moves that row's max and no
    other row's, so every other row's output (and LSE) must be bit-identical to the run
    without the bump, and the last row must change. A wave-wide decision would move the
    max of the 31 rows that share the last row's wave and change their output bits."""
    dtype, hq, hkv, batch, sq, skv = "bf16", 4, 2, 1, 512, 512
    spec = _spec(dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, mask=mask, lse=lse)
    assert spec.lazy_rescale and not spec.ragged
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    bumped = bias.copy()
    bumped[:, :, sq - 1, skv - 1] += 400.0
    scale = 1.0 / math.sqrt(d)
    base, base_lse = _launch(spec, q, k, v, bias, scale)
    out, out_lse = _launch(spec, q, k, v, bumped, scale)
    np.testing.assert_array_equal(out[:, : sq - 1], base[:, : sq - 1])
    if lse:
        np.testing.assert_array_equal(out_lse[..., : sq - 1], base_lse[..., : sq - 1])
    assert (
        tolerance_excess(out[:, sq - 1], base[:, sq - 1], attention_tolerance(dtype))
        > 5
    )


def test_minus_inf_entries_mask_keys(tile):
    """A float mask spelled with ``-inf`` (what PyTorch SDPA makes of a boolean mask)
    hides those keys: here every odd key of every row, plus whole key blocks for one
    head."""
    dtype, d, hq, hkv, batch, sq, skv = "fp16", 128, 4, 4, 1, 256, 512
    spec = _spec(dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask="none")
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    bias[..., 1::2] = -np.inf
    bias[:, 2, :, 128:384] = -np.inf
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, bias, scale)
    ref, _ = reference(q, k, v, scale, bias, "none")
    assert_close(out, ref, attention_tolerance(dtype))


@pytest.mark.parametrize("mask", ["none", "top_left"])
def test_bias_below_the_mask_sentinel(mask, tile):
    """A finite bias far below the kernel's -2**99 mask sentinel is still an ordinary
    (very negative) score: a row whose every visible key has one gets the uniform
    softmax over them, as the reference and PyTorch give it, and not the mean of the
    masked future keys (which would win the row max if the sentinel outranked the
    bias) or NaN. Causal rows 0..3 see only such keys and, with no mask, head 1 has
    nothing else. V has mean 1, so a row of zeros fails."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 4, 4, 1, 256, 256
    spec = _spec(dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask=mask)
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    v = round_to(v + 1.0, dtype)
    bias[..., :4] = -1e30
    if mask == "none":
        bias[:, 1] = -1e30
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, bias, scale)
    ref, _ = reference(q, k, v, scale, bias, mask)
    assert np.isfinite(out).all()
    assert np.abs(ref[:, :4]).mean() > 0.5  # the rows under test are not zero
    assert_close(out, ref, attention_tolerance(dtype))


def test_a_finfo_min_mask_matches_the_reference(tile):
    """HF-style float masks use finfo(float32).min. Here every odd key and the whole
    first KV tile are masked for every row; each row keeps live keys later on, so
    the masked keys get weight 0."""
    dtype, d, hq, hkv, batch, sq, skv = "fp16", 128, 4, 4, 1, 256, 512
    spec = _spec(dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask="none")
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    lowest = np.finfo(np.float32).min
    bias[..., 1::2] = lowest
    bias[..., :128] = lowest
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, bias, scale)
    ref, _ = reference(q, k, v, scale, bias, "none")
    assert not np.isnan(out).any()
    assert_close(out, ref, attention_tolerance(dtype))


@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
@pytest.mark.parametrize("mask", ["none", "top_left", "window"])
def test_a_row_of_finfo_min_biases_is_the_uniform_softmax(mask, lse, tile):
    """Head 1 has finfo(float32).min for every key, so each of its rows has no key
    above the others: the softmax is uniform over the keys the mask leaves visible
    (the causal triangle, the window), O = mean(V) there, as in the reference and
    PyTorch. V has mean 1, so a row of zeros fails. The LSE the reference gives is
    about finfo.min; the kernel clamps the bias at -2**97 and reports about that
    (finite, below -1e28), and the other heads' LSE match the reference."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 4, 4, 1, 512, 512
    spec = _spec(
        dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask=mask, lse=lse
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    v = round_to(v + 1.0, dtype)
    bias[:, 1] = np.finfo(np.float32).min
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(spec, q, k, v, bias, scale)
    ref, ref_lse = reference(q, k, v, scale, bias, mask)
    assert np.isfinite(out).all()
    assert np.abs(ref[:, :, 1]).mean() > 0.5
    assert_close(out, ref, attention_tolerance(dtype))
    if lse:
        assert np.isfinite(got_lse).all() and (got_lse[:, 1] < -1e28).all()
        other = [0, 2, 3]
        assert_close(got_lse[:, other], ref_lse[:, other], LSE_TOLERANCE)


@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
@pytest.mark.parametrize("mask", ["none", "top_left"])
def test_finfo_min_rows_are_the_uniform_softmax(mask, lse, tile):
    """A row whose every visible key has bias finfo(float32).min (HF's padding value)
    has no key above the others: O is the mean of V over the visible keys, as in the
    reference and PyTorch (here head 1, every row; V has mean 1, so zeros fail), and
    the LSE is finite, about the kernel's -2**97 clamp. Head 2 mixes finfo.min on
    even keys with -inf on odd ones (their V shifted by 10, for that head only): uniform
    over the even keys only, -inf and finfo.min being different keys, neither standing
    in for the other."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 4, 4, 1, 256, 256
    spec = _spec(
        dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask=mask, lse=lse
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    v = round_to(v + 1.0, dtype)
    v[:, 1::2, 2] = round_to(v[:, 1::2, 2] + 10.0, dtype)
    lowest = np.finfo(np.float32).min
    bias[:, 1] = lowest
    bias[:, 2, :, 0::2] = lowest
    bias[:, 2, :, 1::2] = -np.inf
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(spec, q, k, v, bias, scale)
    ref, ref_lse = reference(q, k, v, scale, bias, mask)
    assert np.isfinite(out).all()
    assert np.abs(ref[:, :, 1:3]).mean() > 0.5  # the rows under test are not zero
    assert_close(out, ref, attention_tolerance(dtype))
    if lse:
        assert np.isfinite(got_lse[:, 1:3]).all()
        assert (got_lse[:, 1] < -1e28).all()
        assert_close(got_lse[:, [0, 3]], ref_lse[:, [0, 3]], LSE_TOLERANCE)


@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
def test_rows_with_no_live_key_store_zero(lse, tile):
    """Rows 0..63 see only keys 0..q under the causal mask, all -inf: they store
    O = 0 and LSE = -inf, the hipDNN reference's answer for a row of -inf scores."""
    dtype, d, hq, hkv, batch, sq, skv = "fp16", 128, 4, 4, 1, 256, 256
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        tile=tile,
        mask="top_left",
        lse=lse,
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    bias[:, :, :64, :64] = -np.inf
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(spec, q, k, v, bias, scale)
    ref, ref_lse = reference(q, k, v, scale, bias, "top_left")
    assert np.isfinite(out).all()
    assert np.abs(out[:, :64]).max() == 0.0
    assert_close(out, ref, attention_tolerance(dtype))
    if lse:
        assert np.isneginf(got_lse[:, :, :64]).all()
        assert_close(got_lse[:, :, 64:], ref_lse[:, :, 64:], LSE_TOLERANCE)


@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
def test_a_head_of_minus_inf_biases_outputs_zero(lse, tile):
    """With no mask, head 1 has -inf for every key: each of its rows has no finite
    score, so O = 0 and LSE = -inf (the hipDNN reference); the other heads are
    ordinary."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 4, 4, 1, 256, 256
    spec = _spec(
        dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask="none", lse=lse
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    bias[:, 1] = -np.inf
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(spec, q, k, v, bias, scale)
    ref, ref_lse = reference(q, k, v, scale, bias, "none")
    assert np.abs(out[:, :, 1]).max() == 0.0
    assert_close(out, ref, attention_tolerance(dtype))
    if lse:
        assert np.isneginf(got_lse[:, 1]).all()
        assert_close(got_lse[:, [0, 2, 3]], ref_lse[:, [0, 2, 3]], LSE_TOLERANCE)


@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
@pytest.mark.parametrize("mask", ["none", "top_left"])
def test_a_nan_bias_makes_its_row_nan(mask, lse, tile):
    """A NaN bias on a visible key makes its whole row NaN (O and LSE), as in the
    reference. Head 0 row 10 has one NaN key (key 7, visible under every mask), head 2
    row 20 has NaN on every key (the max ignores a NaN score, so only the NaN
    denominator keeps the row from reading as dead), and head 1 row 5 has a NaN at
    key 200: visible only without the mask, so under the causal mask the key is
    skipped, whatever its bias, and the row stays finite. Every other row matches the
    reference."""
    dtype, d, hq, hkv, batch, sq, skv = "fp16", 128, 4, 4, 1, 256, 256
    spec = _spec(
        dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask=mask, lse=lse
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    bias[0, 0, 10, 7] = np.nan
    bias[0, 2, 20, :] = np.nan
    bias[0, 1, 5, 200] = np.nan
    expect_nan = np.zeros((batch, sq, hq), bool)  # [B, Sq, Hq]
    expect_nan[0, 10, 0] = expect_nan[0, 20, 2] = True
    expect_nan[0, 5, 1] = mask == "none"
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(spec, q, k, v, bias, scale)
    ref, ref_lse = reference(q, k, v, scale, bias, mask)  # reads NaN as -inf
    nan_out = np.isnan(out)
    np.testing.assert_array_equal(nan_out.all(-1), expect_nan)
    assert not (nan_out.any(-1) & ~expect_nan).any()
    live = ~expect_nan
    assert_close(out[live], ref[live], attention_tolerance(dtype))
    if lse:
        got = got_lse.transpose(0, 2, 1)  # [B, Sq, Hq]
        np.testing.assert_array_equal(np.isnan(got), expect_nan)
        want = ref_lse.transpose(0, 2, 1)
        assert_close(got[live], want[live], LSE_TOLERANCE)


@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
def test_window_rows_past_the_keys(lse, tile):
    """Sq > Skv + W - 1: the last q-blocks have no visible key. Rows q >= Skv + W - 1
    store O = 0 (and LSE = -inf); the rest match the reference. no-lse runs the
    EMPTY_ROWS start-tile clamp, lse the bias-only one (EMPTY_ROWS is off with LSE).

    This pins the outputs of the clamped path, not the clamp: an unclamped start
    tile reads about 3 KB past the bias, which does not fault, and those values are
    masked and the rows zeroed, so the output would not change. The representative
    IR golden (bias_lse_window_past_keys_sq512, bias_varlen_window_sq512) is what
    fails if the clamp is removed."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 4, 4, 1, 1024, 256
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        tile=tile,
        mask="window",
        lse=lse,
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (1, 1, 1, skv))
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(spec, q, k, v, bias, scale)
    ref, ref_lse = reference(q, k, v, scale, bias, "window")
    dead = skv + WINDOW - 1
    assert np.abs(out[:, dead:]).max() == 0.0
    assert_close(out, ref, attention_tolerance(dtype))
    if lse:
        assert np.isneginf(got_lse[:, :, dead:]).all()
        assert_close(got_lse[:, :, :dead], ref_lse[:, :, :dead], LSE_TOLERANCE)


# (dtype, Hkv, mask, LSE, query lengths, key lengths, bias shape) of the varlen cases.
_VARLEN = {
    # bf16 MHA, a full [S, Hq, max_q, max_kv] bias.
    "causal": ("bf16", 4, "top_left", False, (256, 512), (128, 256), "full"),
    "causal-lse": ("bf16", 4, "top_left", True, (256, 512), (128, 256), "full"),
    "window": ("bf16", 4, "window", False, (1024, 512), (256, 128), "full"),
    # A first and a last slot with no queries and no keys: the kernel returns on the
    # query-block bound before it loads K/V, so neither is read.
    "idle-slots": (
        "bf16",
        4,
        "top_left",
        False,
        (0, 256, 512, 0),
        (0, 128, 256, 0),
        "full",
    ),
    "idle-slots-lse": (
        "bf16",
        4,
        "top_left",
        True,
        (0, 256, 512, 0),
        (0, 128, 256, 0),
        "full",
    ),
    # Under a window each sequence's q-blocks past its own keys clamp to its last KV
    # tile, not the spec maxima's, with one key row shared by every sequence.
    "window-key-row": ("bf16", 4, "window", False, (1024, 512), (256, 128), "key_row"),
    # fp16 MQA: two sequences with a full bias, and a zero-length first sequence (it
    # writes nothing) or idle first and last slots with a batch-broadcast bias.
    "mqa-two-seqs-full": (
        "fp16",
        1,
        "top_left",
        False,
        (256, 512),
        (128, 256),
        "full",
    ),
    "mqa-two-seqs-full-lse": (
        "fp16",
        1,
        "top_left",
        True,
        (256, 512),
        (128, 256),
        "full",
    ),
    "mqa-empty-first-seq-batch-bcast": (
        "fp16",
        1,
        "top_left",
        False,
        (0, 256, 512),
        (64, 128, 256),
        "batch_bcast",
    ),
    "mqa-empty-first-seq-batch-bcast-lse": (
        "fp16",
        1,
        "top_left",
        True,
        (0, 256, 512),
        (64, 128, 256),
        "batch_bcast",
    ),
    "mqa-idle-first-and-last-slots": (
        "fp16",
        1,
        "top_left",
        False,
        (0, 256, 512, 0),
        (0, 128, 256, 0),
        "batch_bcast",
    ),
    "mqa-idle-first-and-last-slots-lse": (
        "fp16",
        1,
        "top_left",
        True,
        (0, 256, 512, 0),
        (0, 128, 256, 0),
        "batch_bcast",
    ),
}


@pytest.mark.parametrize(
    "dtype, hkv, mask, lse, q_lens, kv_lens, bias_name",
    list(_VARLEN.values()),
    ids=list(_VARLEN),
)
def test_varlen(dtype, hkv, mask, lse, q_lens, kv_lens, bias_name, tile):
    """Packed varlen: sequence ``s`` reads bias rows ``[s|0, h, 0:len_q, 0:len_kv]`` by
    in-sequence position, as the oracle's ragged layout indexes it; a zero-length query
    sequence writes nothing. With the window, each sequence's rows past its own keys
    + W - 1 store exact zeros; with LSE on, the [tokens, Hq] LSE is checked too."""
    d, hq = 128, 4
    q_off, kv_off = _varlen_offsets(q_lens), _varlen_offsets(kv_lens)
    nseq, max_q, max_kv = len(q_lens), max(q_lens), max(kv_lens)
    base = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=nseq,
        sq=max_q,
        skv=max_kv,
        tile=tile,
        mask=mask,
        lse=lse,
    )
    spec = replace(base, varlen=True, ragged=False)
    rng = np.random.default_rng(5)
    q = round_to(rng.standard_normal((q_off[-1], hq, d)), dtype)
    k = round_to(rng.standard_normal((kv_off[-1], hkv, d)), dtype)
    v = round_to(rng.standard_normal((kv_off[-1], hkv, d)), dtype)
    shape = BIAS_SHAPES[bias_name](nseq, hq, max_q, max_kv)
    bias = (2 * rng.standard_normal(shape)).astype(np.float32)
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(
        spec, q, k, v, bias, scale, cu_seqlens_q=q_off, cu_seqlens_kv=kv_off
    )
    ref, ref_lse = sdpa_reference(
        q,
        k,
        v,
        scale=scale,
        bias=bias.astype(np.float64),
        q_offsets=q_off,
        kv_offsets=kv_off,
        **band_kwargs(mask),
    )
    assert_close(out, ref, attention_tolerance(dtype))
    if mask == "window":
        for s, kv_len in enumerate(kv_lens):
            dead = q_off[s] + kv_len + WINDOW - 1
            assert np.abs(out[dead : q_off[s + 1]]).max() == 0.0, s
    if lse:
        assert_close(got_lse, ref_lse, LSE_TOLERANCE)


@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
@pytest.mark.parametrize("mask", ["top_left", "window"])
def test_varlen_finfo_min_rows(mask, lse):
    """Packed varlen, every bias finfo(float32).min: each row is the uniform softmax
    over its own sequence's visible keys (the causal triangle, the window), never a
    neighbour's keys. V has mean 1, so zeros fail. Under the window, rows past a
    sequence's keys + W - 1 still store exact zeros: no key is visible there."""
    dtype, d, hq, hkv = "bf16", 128, 4, 4
    q_lens, kv_lens = (1024, 512), (256, 128)
    if mask == "top_left":
        q_lens, kv_lens = (256, 512), (128, 256)
    q_off, kv_off = _varlen_offsets(q_lens), _varlen_offsets(kv_lens)
    nseq, max_q, max_kv = len(q_lens), max(q_lens), max(kv_lens)
    base = _spec(
        dtype, d, hq, hkv, batch=nseq, sq=max_q, skv=max_kv, mask=mask, lse=lse
    )
    spec = replace(base, varlen=True, ragged=False)
    rng = np.random.default_rng(6)
    q = round_to(rng.standard_normal((q_off[-1], hq, d)), dtype)
    k = round_to(rng.standard_normal((kv_off[-1], hkv, d)), dtype)
    v = round_to(rng.standard_normal((kv_off[-1], hkv, d)) + 1.0, dtype)
    bias = np.full((nseq, hq, max_q, max_kv), np.finfo(np.float32).min, np.float32)
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(
        spec, q, k, v, bias, scale, cu_seqlens_q=q_off, cu_seqlens_kv=kv_off
    )
    ref, ref_lse = sdpa_reference(
        q,
        k,
        v,
        scale=scale,
        bias=bias.astype(np.float64),
        q_offsets=q_off,
        kv_offsets=kv_off,
        **band_kwargs(mask),
    )
    assert np.isfinite(out).all()
    assert_close(out, ref, attention_tolerance(dtype))
    if mask == "window":
        for s, kv_len in enumerate(kv_lens):
            dead = q_off[s] + kv_len + WINDOW - 1
            assert np.abs(out[dead : q_off[s + 1]]).max() == 0.0, s
            assert np.abs(ref[q_off[s] : dead]).mean() > 0.5, s
    else:
        assert np.abs(ref).mean() > 0.5
    if lse:
        live = np.isfinite(ref_lse)
        assert np.isneginf(got_lse[~live]).all()
        assert (got_lse[live] < -1e28).all() and np.isfinite(got_lse[live]).all()


@pytest.mark.parametrize("mask", ["top_left", "window"])
def test_lse_includes_the_bias(mask, tile):
    """The natural-log LSE the kernel writes is that of the biased scores."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 8, 2, 2, 512, 512
    spec = _spec(
        dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask=mask, lse=True
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, 1, sq, skv))
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(spec, q, k, v, bias, scale)
    ref, ref_lse = reference(q, k, v, scale, bias, mask)
    assert_close(out, ref, attention_tolerance(dtype), mask)
    assert_close(got_lse, ref_lse, LSE_TOLERANCE, mask)


def test_sinks_with_bias(tile):
    """Sinks join the softmax denominator next to the biased scores (the oracle's sink
    fold, ``_dense_bias_common.reference``)."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 8, 2, 1, 512, 512
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        tile=tile,
        mask="top_left",
        sinks=True,
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    sinks = sink_logits(dtype, hq)
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, bias, scale, sinks=sinks)
    ref, _ = reference(q, k, v, scale, bias, "top_left", sinks)
    assert_close(out, ref, attention_tolerance(dtype))


def test_an_lse_buffer_overlapping_the_bias_is_refused(tile):
    """The kernel writes LSE while other workgroups still read the bias, so the runner
    refuses an LSE buffer sharing device memory with it before launch. The alias is
    otherwise a valid key-row bias (fp32, contiguous along Skv), so only the overlap
    check can refuse it."""
    dtype, d, hq, hkv, sq, skv = "fp16", 128, 4, 1, 256, 256
    spec = _spec(
        dtype, d, hq, hkv, batch=1, sq=sq, skv=skv, mask="top_left", tile=tile, lse=True
    )
    q, k, v, _ = make_inputs(dtype, d, hq, hkv, 1, sq, skv, (1, 1, 1, skv))
    lse_elems = hq * sq
    storage = DeviceArray(np.zeros(lse_elems + skv, np.float32))
    lse = storage.view((1, hq, sq, 1))
    # The bias starts on the last LSE element.
    bias = storage.view((1, 1, 1, skv), offset=lse_elems - 1)
    with pytest.raises(ValueError, match="lse overlaps additive_bias"):
        run_attention_dense_torch(
            spec=spec,
            q=upload(q, dtype),
            k=upload(k, dtype),
            v=upload(v, dtype),
            out=filled(q.shape, dtype),
            scale=1.0 / math.sqrt(d),
            additive_bias=bias,
            lse=lse,
        )


@pytest.mark.parametrize("name", ["cu_seqlens_q", "cu_seqlens_kv"])
def test_host_varlen_offsets_are_refused_without_lse(name, tile):
    """With LSE off nothing else checks the offsets' device; the kernel would
    dereference a host pointer, so the runner refuses offsets in host memory."""
    dtype, d, hq, hkv = "fp16", 128, 4, 1
    q_offsets, k_offsets = [0, 256, 768], [0, 128, 384]
    base = _spec(
        dtype, d, hq, hkv, batch=2, sq=512, skv=256, mask="top_left", tile=tile
    )
    spec = replace(base, varlen=True, ragged=False)
    rng = np.random.default_rng(3)
    q = upload(rng.standard_normal((q_offsets[-1], hq, d)), dtype)
    k = upload(rng.standard_normal((k_offsets[-1], hkv, d)), dtype)
    v = upload(rng.standard_normal((k_offsets[-1], hkv, d)), dtype)
    offsets = {
        "cu_seqlens_q": DeviceArray(np.asarray(q_offsets, np.int32)),
        "cu_seqlens_kv": DeviceArray(np.asarray(k_offsets, np.int32)),
    }
    host = {"cu_seqlens_q": q_offsets, "cu_seqlens_kv": k_offsets}[name]
    offsets[name] = HostArray((len(host),), "i32", values=host, device=None)
    with pytest.raises(
        ValueError,
        match=rf"^attention_dense launch failed - {name}\.device=None, "
        rf"expected q's device {q.device}$",
    ):
        run_attention_dense_torch(
            spec=spec,
            q=q,
            k=k,
            v=v,
            out=filled(q.shape, dtype),
            scale=1.0 / math.sqrt(d),
            additive_bias=DeviceArray(np.zeros((1, 1, 1, 256), np.float32)),
            **offsets,
        )


def test_dispatcher_binding_passes_the_bias(tile):
    """``dispatch_attention(...).bind_torch`` hands ``tensors['attn_bias']`` to the
    runner; leaving it out is refused rather than launched with a null pointer."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 8, 2, 2, 512, 512
    spec_id, knobs = _TILES[tile]
    result = dispatch_attention(
        AttentionRequest(
            batch=batch,
            nhead_q=hq,
            nhead_k=hkv,
            seqlen_q=sq,
            seqlen_k=skv,
            hdim_q=d,
            hdim_v=d,
            arch=_ARCH,
            mask_type=1,
            dtype=dtype,
            algorithm="attention_dense_grid",
            spec_id=spec_id,
            tuning_knobs=knobs,
            use_attn_bias=True,
        )
    )
    assert result.spec.kernel_spec == _spec(
        dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, tile=tile, mask="top_left"
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    out = filled(q.shape, dtype)
    scale = 1.0 / math.sqrt(d)
    tensors = {
        "q": upload(q, dtype),
        "k": upload(k, dtype),
        "v": upload(v, dtype),
        "out": out,
    }
    with pytest.raises(
        ValueError, match=r"spec\.use_additive_bias=True requires additive_bias"
    ):
        result.bind_torch(tensors, scale=scale).launch()
    result.bind_torch({**tensors, "attn_bias": DeviceArray(bias)}, scale=scale).launch()
    ref, _ = reference(q, k, v, scale, bias, "top_left")
    assert_close(values(out), ref, attention_tolerance(dtype))


def test_runtime_shape_bias_kernel_serves_another_shape(tile):
    """The aligned bias kernel takes its shape and bias strides at run time, so one
    compiled binary serves a second batch and length."""
    dtype, d, hq, hkv = "fp16", 64, 8, 8
    for batch, seq in ((1, 256), (3, 768)):
        spec = _spec(
            dtype, d, hq, hkv, batch=batch, sq=seq, skv=seq, tile=tile, mask="top_left"
        )
        assert spec.runtime_shape
        q, k, v, bias = make_inputs(
            dtype, d, hq, hkv, batch, seq, seq, (batch, 1, 1, seq)
        )
        scale = 1.0 / math.sqrt(d)
        out, _ = _launch(spec, q, k, v, bias, scale)
        ref, _ = reference(q, k, v, scale, bias, "top_left")
        assert_close(out, ref, attention_tolerance(dtype), f"{batch}/{seq}")


# (mask, bias shape): each mask once, with a different bias shape each.
_DROPOUT_CASES = [
    ("none", "full"),
    ("top_left", "head_bcast"),
    ("bottom_right", "key_row"),
    ("window", "batch_bcast"),
]


@pytest.mark.parametrize("form", DROPOUT_FORMS)
@pytest.mark.parametrize(
    "mask, bias_name", _DROPOUT_CASES, ids=[f"{m}-{n}" for m, n in _DROPOUT_CASES]
)
def test_bias_with_dropout(form, mask, bias_name):
    """The bias is added before the softmax and dropout drops P after it, with LSE
    pre-dropout."""
    sq, skv = extents(mask)
    spec = _spec("bf16", 64, 4, 2, batch=2, sq=sq, skv=skv, mask=mask, lse=True)
    check_bias_with_dropout(spec, form, bias_name, mask, arch=_ARCH)
