# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU numeric lane for the gfx942 dense kernel's additive bias.

Launches the kernels from numpy arrays copied to ``DeviceArray``s (no torch) and checks
an fp32 ``[B|1, Hq|1, Sq|1, Skv]`` bias against the float64 oracle in
``_dense_bias_common``, which adds the bias after the scale as hipDNN does. The matrix
crosses every bias shape with every mask the kernel serves (none, top-left,
bottom-right with Sq != Skv, sliding window), then dtype x head size, then the
sub-modes the bias composes with: sinks, LSE, bias memory layouts a host tensor view
can have (an offset base, padded rows, stride-0 expanded axes, a misaligned view),
``-inf`` / ``finfo(float32).min`` / NaN / below-the-floor entries, and the row classes
those make under a window that leaves keyless rows. gfx942 has no ragged or varlen
body, so every length is a tile multiple. It also pins the two bias load forms
(``use_bias_x4``) against each other: 4-wide and scalar loads add the same scores, so
their outputs are bitwise equal, special values included (gfx942 has no ragged body to
act as a scalar control, so the knob is the control).

Most cases run on both grids: ``grid`` (the default grid) and ``persistent`` (the
persistent grid-stride body; ``gfx942_dense`` serves both). Specs come from the
dispatch factory, never hand-rolled. Every case launches through the shipped runner,
``run_attention_dense_torch``, on ``DeviceArray`` operands, so its host checks, bias
strides and kernarg packing are under test: the numeric cases through
``_dense_bias_common.launch_dense_bias``, the LSE-overlap refusal and the dispatcher
binding by calling the runner and the binding directly.

    HIP_VISIBLE_DEVICES=0 python -m pytest tests/test_attention_dense_bias_gfx942_gpu.py

Set ``ROCKE_REQUIRE_GFX942=1`` to fail instead of skip without a gfx942.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from dispatch.attention import (
    AttentionRequest,
    dispatch_attention,
    tuning_spec_with_knobs,
)
from kernels.common.attention_dense_spec import attention_dense_cache_key
from kernels.gfx942.attention_dense import run_attention_dense_torch
from rocke.numeric.compare import tolerance_excess
from rocke.numeric.storage import round_to
from rocke.runtime.device_array import DeviceArray
from rocke.tests.gpu import current_device_arch_in

from ._attention_tolerance import LSE_TOLERANCE, attention_tolerance
from ._dense_bias_common import (
    DROPOUT_FORMS,
    check_bias_with_dropout,
    BIAS_SHAPES,
    MASKS,
    ROW_CLASS_DEAD_FROM,
    ROW_CLASS_HQ,
    ROW_CLASS_SKV,
    ROW_CLASS_SQ,
    SHAPE_FOR_MASK,
    WINDOW,
    bias_view_values,
    check_window_row_classes,
    extents,
    launch_dense_bias,
    make_bias_view,
    make_inputs,
    misaligned_bias_view,
    padded_bias_view,
    reference,
    sink_logits,
    window_row_classes_inputs,
)
from ._dense_numeric_gpu import assert_close, filled, upload, values

# Each distinct kernel compiles once per process (the runner's cache), so the tests
# that pass the same kernel-selecting parameters share a CI shard and the kernel
# compiles once per run (rocke.tests.ctest_shard, rocke_shard_group).
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.rocke_shard_group(
        "d", "dtype", "mask", "persistent", "lse", "sinks", "x4"
    ),
]

_ARCH = "gfx942"
# The request's mask kind; the window is a causal band with a left bound.
_MASK_TYPES = {"none": 0, "top_left": 1, "bottom_right": 2, "window": 1}


@pytest.fixture(scope="module", autouse=True)
def gfx942():
    # Skips off gfx942; ROCKE_REQUIRE_GFX942=1 fails instead (a lane that lost its GPU).
    current_device_arch_in((_ARCH,), subject="the gfx942 dense bias lane")


@pytest.fixture(params=[False, True], ids=["grid", "persistent"])
def persistent(request):
    return request.param


def _spec(
    dtype,
    d,
    hq,
    hkv,
    *,
    batch,
    sq,
    skv,
    mask,
    persistent=None,
    sinks=False,
    lse=False,
    x4=None,
    tile=None,
):
    """The shipped bias spec for the request, from the dispatch factory. ``persistent``
    picks the grid and ``tile`` the ``(block_m, block_n)`` tile as knobs on that spec
    (None: the factory's own choice); ``x4`` forces the bias load form (None: the
    kernel's policy)."""
    req = AttentionRequest(
        batch=batch,
        nhead_q=hq,
        nhead_k=hkv,
        seqlen_q=sq,
        seqlen_k=skv,
        hdim_q=d,
        hdim_v=d,
        arch=_ARCH,
        mask_type=_MASK_TYPES[mask],
        sliding_window=WINDOW if mask == "window" else 0,
        dtype=dtype,
        use_sinks=sinks,
        emit_lse=lse,
        use_attn_bias=True,
    )
    knobs = {} if persistent is None else {"persistent": persistent}
    if tile is not None:
        knobs.update(block_m=tile[0], block_n=tile[1])
    spec = tuning_spec_with_knobs(req, "gfx942_dense", knobs).kernel_spec
    assert spec.use_additive_bias
    assert spec.kv_segments == 1 and not spec.ragged
    if persistent is not None:
        assert spec.persistent is persistent
    if tile is not None:
        assert (spec.block_m, spec.block_n) == tile
    return spec if x4 is None else replace(spec, use_bias_x4=x4)


def _launch(spec, q, k, v, bias, scale, **options):
    """``launch_dense_bias`` on gfx942: ``(O [B, Sq, Hq, D], LSE [B, Hq, Sq] or
    None)``."""
    return launch_dense_bias(spec, q, k, v, bias, scale, arch=_ARCH, **options)


# (bias shape, mask, head size, load form): every bias shape under every mask with a
# forced load form per head size (4-wide at D64, scalar at D128, so a policy change
# does not move the coverage), and one shape per mask at D128 with the factory's own
# load form (the spec that ships).
_SHAPE_X_MASK = [
    (name, mask, d, x4)
    for d, x4 in ((64, True), (128, False))
    for mask in MASKS
    for name in BIAS_SHAPES
] + [(SHAPE_FOR_MASK[mask], mask, 128, None) for mask in MASKS]
_LOAD_FORM_ID = {True: "x4", False: "scalar", None: "policy"}


@pytest.mark.parametrize(
    "bias_name, mask, d, x4",
    _SHAPE_X_MASK,
    ids=[f"{n}-{m}-d{d}-{_LOAD_FORM_ID[x4]}" for n, m, d, x4 in _SHAPE_X_MASK],
)
def test_bias_shape_x_mask(bias_name, mask, d, x4, persistent):
    """bf16 GQA-4, B=2: each bias shape (full, batch/head/both broadcast, a key row)
    under each mask. Bottom-right runs Sq != Skv so its diagonal moves; the window runs
    past one KV tile. The bias must also move the output far past the tolerance, or a
    kernel that ignored it (or read a constant row) would pass."""
    dtype, hq, hkv, batch = "bf16", 8, 2, 2
    sq, skv = extents(mask)
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask=mask,
        persistent=persistent,
        x4=x4,
    )
    shape = BIAS_SHAPES[bias_name](batch, hq, sq, skv)
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, shape)
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, bias, scale)
    ref, _ = reference(q, k, v, scale, bias, mask)
    assert_close(out, ref, attention_tolerance(dtype), f"{bias_name}/{mask}")
    plain, _ = reference(q, k, v, scale, None, mask)
    moved = tolerance_excess(out, plain, attention_tolerance(dtype))
    assert moved > 5, f"{bias_name}/{mask}: the bias moved it {moved:.3g} bounds"


# (dtype, head size, Hq, Hkv, bias): both dtypes at both head sizes (64, 128: all the
# dense kernel serves) with a different bias shape per mask, and three more
# configurations with a query-broadcast [B, Hq, 1, Skv] bias (a head index taken from
# the KV head would show: every query head has its own row).
_DTYPE_X_HEAD_SIZE = [
    (dtype, d, hq, hkv, "per-mask")
    for dtype in ("fp16", "bf16")
    for d, hq, hkv in ((64, 16, 16), (128, 32, 4))
] + [
    ("fp16", 64, 16, 16, "query-bcast"),
    ("bf16", 64, 16, 4, "query-bcast"),
    ("fp16", 128, 16, 4, "query-bcast"),
]


@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize(
    "dtype, d, hq, hkv, bias_kind",
    _DTYPE_X_HEAD_SIZE,
    ids=[f"{t}-d{d}-hq{hq}-hkv{hkv}-{b}" for t, d, hq, hkv, b in _DTYPE_X_HEAD_SIZE],
)
def test_dtype_x_head_size(dtype, d, hq, hkv, bias_kind, mask, persistent):
    """Both dtypes and both head sizes under every mask, on both grids; B=2 so a batch
    broadcast is distinguishable from a full bias."""
    batch = 2
    sq, skv = extents(mask)
    spec = _spec(
        dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, mask=mask, persistent=persistent
    )
    if bias_kind == "per-mask":
        shape = BIAS_SHAPES[SHAPE_FOR_MASK[mask]](batch, hq, sq, skv)
    else:
        shape = (batch, hq, 1, skv)
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, shape)
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, bias, scale)
    ref, _ = reference(q, k, v, scale, bias, mask)
    assert_close(out, ref, attention_tolerance(dtype), f"{dtype}/{d}/{mask}")


@pytest.mark.parametrize("mask", ["none", "top_left"])
@pytest.mark.parametrize(
    "dtype, d", [("bf16", 128), ("fp16", 64)], ids=["bf16-d128", "fp16-d64"]
)
def test_the_default_geometry_tile_serves_the_bias(dtype, d, mask, persistent):
    """The 256-row tile of the bias-off default geometry on both grids. The factory
    builds the 128-row tile for these requests, but a pin or a sweep can still ask for
    this one, and the persistent grid at D128 is where it used to be the default."""
    hq, hkv, batch = 8, 2, 2
    sq, skv = extents(mask)
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask=mask,
        persistent=persistent,
        tile=(256, 64),
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, bias, scale)
    ref, _ = reference(q, k, v, scale, bias, mask)
    assert_close(out, ref, attention_tolerance(dtype))


@pytest.mark.parametrize("x4", [False, True], ids=["scalar", "x4"])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("mask", ["none", "top_left"])
def test_misaligned_bias_view(mask, d, x4, persistent):
    """The 4-wide form loads four consecutive keys with one 16-byte load that is only
    element-aligned: a view one element into its storage, with an odd row pitch, puts
    most of those loads off a 16-byte boundary. ``-inf`` entries ride along so a lane
    mix-up inside a load shows."""
    dtype, hq, hkv, batch, sq, skv = "bf16", 4, 2, 2, 512, 512
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask=mask,
        persistent=persistent,
        x4=x4,
    )
    q, k, v, _ = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (1,))
    view = misaligned_bias_view(batch, hq, sq, skv)
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, None, scale, bias_view=view)
    ref, _ = reference(
        q, k, v, scale, bias_view_values(view, (batch, hq, sq, skv)), mask
    )
    assert_close(out, ref, attention_tolerance(dtype))


# The memory layouts of a host bias tensor the 16-byte loads must read right at dword
# alignment, as ``make_bias_view`` keyword arguments (rows are Skv = 512 long).
_LAYOUTS = {
    "offset-1": {"offset": 1},
    "padded-rows": {"pitch": 513},
    "expanded": {"expand": True},
    "expanded-offset-padded": {"expand": True, "offset": 1, "pitch": 513},
}


@pytest.mark.parametrize("x4", [False, True], ids=["scalar", "x4"])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_bias_memory_layouts(layout, d, x4, persistent):
    """A base one dword into the allocation, rows padded by one element (every row then
    starts at the next dword residue) and full-extent batch and head axes with stride 0
    (an ``expand``), alone and together, on both grids and with both load forms forced:
    the 16-byte loads are element-aligned only, and a stride-0 axis must not be taken
    for a size-1 broadcast or the other way round."""
    dtype, hq, hkv, batch, sq, skv = "bf16", 4, 2, 2, 512, 512
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask="top_left",
        persistent=persistent,
        x4=x4,
    )
    q, k, v, _ = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (1,))
    view = make_bias_view(batch, hq, sq, skv, **_LAYOUTS[layout])
    bias = bias_view_values(view, (batch, hq, sq, skv))
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, None, scale, bias_view=view)
    ref, _ = reference(q, k, v, scale, bias, "top_left")
    assert_close(out, ref, attention_tolerance(dtype))
    plain, _ = reference(q, k, v, scale, None, "top_left")
    assert tolerance_excess(out, plain, attention_tolerance(dtype)) > 5


@pytest.mark.parametrize("x4", [False, True], ids=["scalar", "x4"])
def test_padded_bias_row_pitch(x4, persistent):
    """A bias view with a padded Skv row pitch and a non-packed batch stride: the
    kernel reads the strides it is given, not the packed ones."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 64, 4, 4, 2, 256, 256
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask="top_left",
        persistent=persistent,
        x4=x4,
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


# (mask, LSE, sinks): the plain causal body, the LSE epilogue, and the window body
# with sinks and LSE (the largest register footprint of the bias modes).
_WIDTH_MODES = [
    ("top_left", False, False),
    ("top_left", True, False),
    ("window", True, True),
]


@pytest.mark.parametrize("mask, lse, sinks", _WIDTH_MODES, ids=["plain", "lse", "all"])
@pytest.mark.parametrize("d", [64, 128])
def test_wide_bias_loads_match_the_scalar_loads_bitwise(
    d, mask, lse, sinks, persistent
):
    """The two load forms read the same keys and add the same floored bias to the same
    score, so a kernel built with each gives the same output (and LSE) bit for bit,
    on the misaligned view of the test above. A form that shifted a lane's keys or
    floored differently would differ; the reference check cannot see a 1-ulp
    difference, this can."""
    dtype, hq, hkv, batch, sq, skv = "bf16", 4, 2, 2, 256, 512
    kw = dict(batch=batch, sq=sq, skv=skv, mask=mask, lse=lse, sinks=sinks)
    wide = _spec(dtype, d, hq, hkv, persistent=persistent, x4=True, **kw)
    scalar = _spec(dtype, d, hq, hkv, persistent=persistent, x4=False, **kw)
    assert wide.resolved_use_bias_x4() and not scalar.resolved_use_bias_x4()
    q, k, v, _ = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (1,))
    view = misaligned_bias_view(batch, hq, sq, skv)
    scale = 1.0 / math.sqrt(d)
    sink_values = sink_logits(dtype, hq) if sinks else None
    got = _launch(wide, q, k, v, None, scale, sinks=sink_values, bias_view=view)
    want = _launch(scalar, q, k, v, None, scale, sinks=sink_values, bias_view=view)
    # One side is pinned to the oracle, so the equality below cannot be two copies of
    # the same wrong answer; the bits are compared, so -0.0 vs 0.0 or two NaN
    # payloads would not pass as equal.
    ref, ref_lse = reference(
        q,
        k,
        v,
        scale,
        bias_view_values(view, (batch, hq, sq, skv)),
        mask,
        sink_values,
    )
    assert_close(want[0], ref, attention_tolerance(dtype))
    np.testing.assert_array_equal(got[0].view(np.uint32), want[0].view(np.uint32))
    if lse:
        np.testing.assert_array_equal(np.isneginf(want[1]), np.isneginf(ref_lse))
        finite = np.isfinite(ref_lse)
        assert_close(want[1][finite], ref_lse[finite], LSE_TOLERANCE)
        np.testing.assert_array_equal(got[1].view(np.uint32), want[1].view(np.uint32))


@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
def test_wide_and_scalar_loads_agree_on_special_values(lse, persistent):
    """Both load forms apply the same floor and NaN guard to every element they read, so
    a bias with ``finfo(float32).min``, ``-inf`` and NaN entries in every lane position
    of a 4-key group gives the same output (and LSE) bit for bit in both, and the rows
    the entries leave live match the reference. Head 0 has finfo.min on every 4th key
    from key 1, head 1 -inf on rows 3..5, head 2 a NaN on one visible key of row 100
    (that row is NaN in both forms, and no other), head 3 -inf on keys 2, 6, 10, ..."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 64, 4, 4, 1, 256, 512
    kw = dict(batch=batch, sq=sq, skv=skv, mask="top_left", lse=lse)
    wide = _spec(dtype, d, hq, hkv, persistent=persistent, x4=True, **kw)
    scalar = _spec(dtype, d, hq, hkv, persistent=persistent, x4=False, **kw)
    assert wide.resolved_use_bias_x4() and not scalar.resolved_use_bias_x4()
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    bias[:, 0, :, 1::4] = np.finfo(np.float32).min
    # Rows 40..43 of head 0 are finfo.min on EVERY key: only the floor keeps them live
    # (the uniform softmax over their visible keys), so both forms must floor alike.
    floored = slice(40, 44)
    bias[:, 0, floored, :] = np.finfo(np.float32).min
    bias[:, 1, 3:6, :] = -np.inf
    bias[0, 2, 100, 13] = np.nan
    bias[:, 3, :, 2::4] = -np.inf
    scale = 1.0 / math.sqrt(d)
    got = _launch(wide, q, k, v, bias, scale)
    want = _launch(scalar, q, k, v, bias, scale)
    np.testing.assert_array_equal(got[0].view(np.uint32), want[0].view(np.uint32))
    expect_nan = np.zeros((batch, sq, hq), bool)
    expect_nan[0, 100, 2] = True
    np.testing.assert_array_equal(np.isnan(want[0]).all(-1), expect_nan)
    assert not (np.isnan(want[0]).any(-1) & ~expect_nan).any()
    ref, ref_lse = reference(q, k, v, scale, bias, "top_left")
    live = ~expect_nan
    assert_close(want[0][live], ref[live], attention_tolerance(dtype))
    assert np.abs(want[0][:, 3:6, 1]).max() == 0.0
    if lse:
        np.testing.assert_array_equal(got[1].view(np.uint32), want[1].view(np.uint32))
        lse_got = want[1].transpose(0, 2, 1)
        np.testing.assert_array_equal(np.isnan(lse_got), expect_nan)
        assert np.isneginf(lse_got[:, 3:6, 1]).all()
        want_lse = ref_lse.transpose(0, 2, 1)
        finite = live & np.isfinite(want_lse)
        assert np.isfinite(lse_got[:, floored, 0]).all()
        assert (lse_got[:, floored, 0] < -1e28).all()  # about -2**97
        finite[:, floored, 0] = False  # the reference's LSE there is about finfo.min
        assert_close(lse_got[finite], want_lse[finite], LSE_TOLERANCE)


def test_minus_inf_entries_mask_keys(persistent):
    """A float mask spelled with ``-inf`` (what PyTorch SDPA makes of a boolean mask)
    hides those keys: here every odd key of every row, plus whole key blocks for one
    head."""
    dtype, d, hq, hkv, batch, sq, skv = "fp16", 128, 4, 4, 1, 512, 512
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask="none",
        persistent=persistent,
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    bias[..., 1::2] = -np.inf
    bias[:, 2, :, 128:384] = -np.inf
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, bias, scale)
    ref, _ = reference(q, k, v, scale, bias, "none")
    assert_close(out, ref, attention_tolerance(dtype))


@pytest.mark.parametrize("mask", ["none", "top_left"])
def test_bias_below_the_mask_sentinel(mask, persistent):
    """A finite bias far below the kernel's mask sentinel is still an ordinary (very
    negative) score: a row whose every visible key has one gets the uniform softmax over
    them, as the reference and PyTorch give it, and not the mean of the masked future
    keys (which would win the row max if the sentinel outranked the bias) or NaN. Causal
    rows 0..3 see only such keys and, with no mask, head 1 has nothing else. V has mean
    1, so a row of zeros fails."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 4, 4, 1, 256, 256
    spec = _spec(
        dtype, d, hq, hkv, batch=batch, sq=sq, skv=skv, mask=mask, persistent=persistent
    )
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


def test_a_finfo_min_mask_matches_the_reference(persistent):
    """HF-style float masks use finfo(float32).min. Here every odd key and the whole
    first KV tile are masked for every row; each row keeps live keys later on, so the
    masked keys get weight 0."""
    dtype, d, hq, hkv, batch, sq, skv = "fp16", 128, 4, 4, 1, 512, 512
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask="none",
        persistent=persistent,
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    lowest = np.finfo(np.float32).min
    bias[..., 1::2] = lowest
    bias[..., :128] = lowest
    scale = 1.0 / math.sqrt(d)
    out, _ = _launch(spec, q, k, v, bias, scale)
    ref, _ = reference(q, k, v, scale, bias, "none")
    assert not np.isnan(out).any()
    assert_close(out, ref, attention_tolerance(dtype))


@pytest.mark.parametrize("x4", [False, True], ids=["scalar", "x4"])
@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
def test_rows_with_no_live_key_store_zero(lse, x4, persistent):
    """Rows 0..63 see only keys 0..q under the causal mask, all -inf: they store
    O = 0 and LSE = -inf, the hipDNN reference's answer for a row of -inf scores. The
    -inf is not a NaN: both load forms keep it as -inf (a NaN would make its row NaN,
    see ``test_a_nan_bias_makes_its_row_nan``)."""
    dtype, d, hq, hkv, batch, sq, skv = "fp16", 128, 4, 4, 1, 256, 256
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask="top_left",
        persistent=persistent,
        lse=lse,
        x4=x4,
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


@pytest.mark.parametrize("x4", [False, True], ids=["scalar", "x4"])
@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
@pytest.mark.parametrize("mask", ["none", "top_left"])
def test_finfo_min_rows_are_the_uniform_softmax(mask, lse, x4, persistent):
    """A row whose every visible key has bias finfo(float32).min (HF's padding value)
    has no key above the others: O is the mean of V over the visible keys, as in the
    reference and PyTorch (here head 1, every row; V has mean 1, so zeros fail), and
    the LSE is finite, about the kernel's -2**97 floor. Head 2 mixes finfo.min on even
    keys with -inf on odd ones (their V shifted by 10, for that head only): uniform
    over the even keys only, -inf and finfo.min being different keys, neither standing
    in for the other."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 4, 4, 1, 256, 256
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask=mask,
        persistent=persistent,
        lse=lse,
        x4=x4,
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


@pytest.mark.parametrize("x4", [False, True], ids=["scalar", "x4"])
@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
@pytest.mark.parametrize("mask", ["none", "top_left", "window"])
def test_a_row_of_finfo_min_biases_is_the_uniform_softmax(mask, lse, x4, persistent):
    """Head 1 has finfo(float32).min for every key, so each of its rows has no key
    above the others: the softmax is uniform over the keys the mask leaves visible
    (the causal triangle, the window), O = mean(V) there, as in the reference and
    PyTorch. V has mean 1, so a row of zeros fails. The LSE the reference gives is
    about finfo.min; the kernel raises the bias to -2**97 and reports about that
    (finite, below -1e28), and the other heads' LSE match the reference."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 4, 4, 1, 512, 512
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask=mask,
        persistent=persistent,
        lse=lse,
        x4=x4,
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
def test_a_head_of_minus_inf_biases_outputs_zero(lse, persistent):
    """With no mask, head 1 has -inf for every key: each of its rows has no finite
    score, so O = 0 and LSE = -inf (the hipDNN reference); the other heads are
    ordinary."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 4, 4, 1, 256, 256
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask="none",
        persistent=persistent,
        lse=lse,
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


@pytest.mark.parametrize("x4", [False, True], ids=["scalar", "x4"])
@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
@pytest.mark.parametrize("mask", ["none", "top_left"])
def test_a_nan_bias_makes_its_row_nan(mask, lse, x4, persistent):
    """A NaN bias on a visible key makes its whole row NaN (O and LSE), as in the
    reference. Head 0 row 10 has one NaN key (key 7, visible under every mask), head 2
    row 20 has NaN on every key (the max ignores a NaN score, so only the NaN
    denominator keeps the row from reading as dead), and head 1 row 5 has a NaN at
    key 200: visible only without the mask, so under the causal mask the key is
    skipped, whatever its bias, and the row stays finite. Every other row matches the
    reference."""
    dtype, d, hq, hkv, batch, sq, skv = "fp16", 128, 4, 4, 1, 256, 256
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask=mask,
        persistent=persistent,
        lse=lse,
        x4=x4,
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


@pytest.mark.parametrize("value", [-np.inf, -1e30], ids=["-inf", "below-floor"])
@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
def test_a_keyless_row_with_sinks_keeps_the_sink(lse, value, persistent):
    """With sinks, a row whose keys carry no weight still has its sink in the softmax:
    O = 0 and LSE = the sink logit. Rows 0..63 of a causal mask see only keys 0..q, all
    at ``value``: -inf, or a finite bias far below the floor (raised to it: its keys
    get P = 0 next to the sink, which is the reference's answer too)."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 4, 4, 1, 256, 256
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask="top_left",
        persistent=persistent,
        sinks=True,
        lse=lse,
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    bias[:, :, :64, :64] = value
    sinks = sink_logits(dtype, hq)
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(spec, q, k, v, bias, scale, sinks=sinks)
    ref, ref_lse = reference(q, k, v, scale, bias, "top_left", sinks)
    assert np.abs(out[:, :64]).max() == 0.0
    assert_close(out, ref, attention_tolerance(dtype))
    if lse:
        assert_close(got_lse, ref_lse, LSE_TOLERANCE)
        assert np.abs(got_lse[:, :, :64] - sinks[None, :, None]).max() < 1e-6


@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
def test_window_rows_past_the_keys(lse, persistent):
    """Sq > Skv + W - 1: the last q-blocks have no visible key. Rows q >= Skv + W - 1
    store O = 0 (and LSE = -inf, with LSE on), without sinks too: the O store zeroes
    rows the window leaves without a key, and the bias's live-row test joins that
    predicate. The rest match the reference. The bias is a key row, so a read past it
    for those q-blocks would be a read past its allocation (the default grid runs
    their KV loop zero times, the persistent grid clamps it to one tile)."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 4, 4, 1, 1024, 256
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask="window",
        persistent=persistent,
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


@pytest.mark.parametrize("x4", [False, True], ids=["scalar", "x4"])
@pytest.mark.parametrize("sinks", [False, True], ids=["no-sinks", "sinks"])
@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
def test_the_row_classes_of_a_window_with_a_bias(lse, sinks, x4, persistent):
    """One launch, four bias classes (one per head; see ``window_row_classes_inputs``)
    under a window that leaves the last q-blocks without a key: keyless-by-window rows
    store zeros in every head, whatever their bias (a finfo.min row is the uniform
    softmax only where it has keys); an all -inf head is zeros; a finfo.min head is the
    uniform softmax over its window; a NaN on a visible key makes only that row NaN,
    while a NaN on a key the window removes (in a live row and in a keyless one) is
    ignored. With sinks the sink logit is the LSE of every row with no weight, and it
    outweighs a finfo.min head. Without LSE the live-row test zeroes through rcp(l);
    with it, through the O store's mask."""
    dtype, d = "bf16", 128
    hq, sq, skv = ROW_CLASS_HQ, ROW_CLASS_SQ, ROW_CLASS_SKV
    spec = _spec(
        dtype,
        d,
        hq,
        hq,
        batch=1,
        sq=sq,
        skv=skv,
        mask="window",
        persistent=persistent,
        sinks=sinks,
        lse=lse,
        x4=x4,
    )
    q, k, v, bias = window_row_classes_inputs(dtype, d=d)
    sink_values = sink_logits(dtype, hq, shift=1.0) if sinks else None
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(spec, q, k, v, bias, scale, sinks=sink_values)
    ref, ref_lse = reference(q, k, v, scale, bias, "window", sink_values)
    assert 0 < ROW_CLASS_DEAD_FROM < sq
    check_window_row_classes(out, got_lse, ref, ref_lse, sinks=sink_values, dtype=dtype)


@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
def test_window_rows_past_the_keys_with_sinks(lse, persistent):
    """Sq > Skv + W - 1: the last q-blocks have no visible key. With sinks their rows
    are softmax([sink]) over no values: O = 0, LSE = the sink logit; the rest match the
    reference. The bias is a key row, so a read past it for those q-blocks would be a
    read past its allocation."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 4, 4, 1, 1024, 256
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask="window",
        persistent=persistent,
        sinks=True,
        lse=lse,
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (1, 1, 1, skv))
    sinks = sink_logits(dtype, hq)
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(spec, q, k, v, bias, scale, sinks=sinks)
    ref, ref_lse = reference(q, k, v, scale, bias, "window", sinks)
    dead = skv + WINDOW - 1
    assert np.abs(out[:, dead:]).max() == 0.0
    assert_close(out, ref, attention_tolerance(dtype))
    if lse:
        assert_close(got_lse, ref_lse, LSE_TOLERANCE)
        assert np.abs(got_lse[:, :, dead:] - sinks[None, :, None]).max() < 1e-6


@pytest.mark.parametrize("mask", ["top_left", "bottom_right", "window"])
def test_lse_includes_the_bias(mask, persistent):
    """The natural-log LSE the kernel writes is that of the biased scores."""
    dtype, d, hq, hkv, batch = "bf16", 128, 8, 2, 2
    sq, skv = extents(mask)
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask=mask,
        persistent=persistent,
        lse=True,
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, 1, sq, skv))
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(spec, q, k, v, bias, scale)
    ref, ref_lse = reference(q, k, v, scale, bias, mask)
    assert_close(out, ref, attention_tolerance(dtype), mask)
    assert_close(got_lse, ref_lse, LSE_TOLERANCE, mask)


@pytest.mark.parametrize("lse", [False, True], ids=["no-lse", "lse"])
@pytest.mark.parametrize("mask", ["top_left", "bottom_right", "window"])
def test_sinks_with_bias(mask, lse, persistent):
    """Sinks join the softmax denominator next to the biased scores. They are shifted up
    (about 8) so that they move the output of every mask, bottom-right included, far
    past the tolerance: a kernel that dropped them would otherwise pass."""
    dtype, d, hq, hkv, batch = "bf16", 128, 8, 2, 1
    sq, skv = extents(mask)
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask=mask,
        persistent=persistent,
        sinks=True,
        lse=lse,
    )
    q, k, v, bias = make_inputs(dtype, d, hq, hkv, batch, sq, skv, (batch, hq, sq, skv))
    sinks = sink_logits(dtype, hq, shift=8.0)
    scale = 1.0 / math.sqrt(d)
    out, got_lse = _launch(spec, q, k, v, bias, scale, sinks=sinks)
    ref, ref_lse = reference(q, k, v, scale, bias, mask, sinks)
    assert_close(out, ref, attention_tolerance(dtype))
    no_sinks, _ = reference(q, k, v, scale, bias, mask)
    assert tolerance_excess(out, no_sinks, attention_tolerance(dtype)) > 5
    if lse:
        assert_close(got_lse, ref_lse, LSE_TOLERANCE)


def test_an_lse_buffer_overlapping_the_bias_is_refused(persistent):
    """The kernel writes LSE while other workgroups still read the bias, so the runner
    refuses an LSE buffer sharing device memory with it before launch. The alias is
    otherwise a valid key-row bias (fp32, contiguous along Skv), so only the overlap
    check can refuse it."""
    dtype, d, hq, hkv, sq, skv = "fp16", 128, 4, 1, 256, 256
    spec = _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=1,
        sq=sq,
        skv=skv,
        mask="top_left",
        persistent=persistent,
        lse=True,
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


def test_dispatcher_binding_passes_the_bias(persistent):
    """``dispatch_attention(...).bind_torch`` hands ``tensors['attn_bias']`` to the
    runner; leaving it out is refused rather than launched with a null pointer."""
    dtype, d, hq, hkv, batch, sq, skv = "bf16", 128, 8, 2, 2, 512, 512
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
            algorithm="attention_dense",
            spec_id="gfx942_dense",
            tuning_knobs={"persistent": persistent},
            use_attn_bias=True,
        )
    )
    assert result.spec.kernel_spec == _spec(
        dtype,
        d,
        hq,
        hkv,
        batch=batch,
        sq=sq,
        skv=skv,
        mask="top_left",
        persistent=persistent,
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


def test_runtime_shape_bias_kernel_serves_another_shape(persistent):
    """The bias kernel takes its shape and bias strides at run time, so one compiled
    binary serves a second batch, length and head configuration."""
    dtype, d = "fp16", 64
    specs = []
    for batch, seq, hq, hkv in ((1, 256, 8, 8), (3, 768, 12, 4)):
        spec = _spec(
            dtype,
            d,
            hq,
            hkv,
            batch=batch,
            sq=seq,
            skv=seq,
            mask="top_left",
            persistent=persistent,
        )
        specs.append(spec)
        q, k, v, bias = make_inputs(
            dtype, d, hq, hkv, batch, seq, seq, (batch, hq, 1, seq)
        )
        scale = 1.0 / math.sqrt(d)
        out, _ = _launch(spec, q, k, v, bias, scale)
        ref, _ = reference(q, k, v, scale, bias, "top_left")
        assert_close(out, ref, attention_tolerance(dtype), f"{batch}/{seq}/{hq}/{hkv}")
    assert len({attention_dense_cache_key(s, arch=_ARCH) for s in specs}) == 1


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
def test_bias_with_dropout(form, mask, bias_name, persistent):
    """The bias is added before the softmax and dropout drops P after it, with LSE
    pre-dropout."""
    sq, skv = extents(mask)
    spec = _spec(
        "bf16",
        64,
        4,
        2,
        batch=2,
        sq=sq,
        skv=skv,
        mask=mask,
        lse=True,
        persistent=persistent,
    )
    check_bias_with_dropout(spec, form, bias_name, mask, arch=_ARCH)
