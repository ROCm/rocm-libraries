# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Arch-neutral pieces of the dense-attention additive-bias tests.

The numeric lanes (``test_attention_dense_bias_<arch>_gpu.py``) check one kernel family
against the same float64 oracle, with the same inputs, bias shapes, band names, bias
memory layouts and launch through the shipped runner; this module holds them so an
arch's lane adds only its spec factory and its cases. numpy only: no torch, no GPU, no
kernel module at import, so the CPU lane can import it too
(``test_attention_dense_bias_gfx942.py`` checks the oracle's sink handling here, on the
host, before a GPU test relies on it). The launch imports ``rocke.runtime``, the arch's
kernel module and the sibling ``_dense_numeric_gpu`` (device arrays) when called, not
here; the kernel-constants check at the end imports ``pytest`` and the shared bias
helper when called, and reads the source of the kernel module it is given.

Layout: dense inputs are ``q [B, Sq, Hq, D]`` and ``k``/``v [B, Skv, Hkv, D]``, the
kernels' own; the oracle returns ``O [B, Sq, Hq, D]`` and ``LSE [B, Hq, Sq]``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from rocke.numeric.compare import assert_within_tolerance
from rocke.numeric.storage import round_to
from rocke.numeric.sdpa_reference import sdpa_reference

# Sliding-window width: a multiple of every block_n a dense bias kernel runs.
WINDOW = 128

# The band each mask name stands for in the oracle. The dense window is a causal
# band: it keeps keys with ``q - k < WINDOW``, i.e. a left bound of WINDOW - 1.
MASKS = ("none", "top_left", "bottom_right", "window")

# Bias extents: every axis but the key one full or broadcast (extent 1).
BIAS_SHAPES = {
    "full": lambda b, h, sq, skv: (b, h, sq, skv),
    "batch_bcast": lambda b, h, sq, skv: (1, h, sq, skv),
    "head_bcast": lambda b, h, sq, skv: (b, 1, sq, skv),
    "both_bcast": lambda b, h, sq, skv: (1, 1, sq, skv),
    "key_row": lambda b, h, sq, skv: (1, 1, 1, skv),
}

# One bias shape per mask, so a dtype x head-size x mask sweep also walks every shape.
SHAPE_FOR_MASK = {
    "none": "full",
    "top_left": "head_bcast",
    "bottom_right": "batch_bcast",
    "window": "both_bcast",
}


# The kernels raise a finite bias below -2**97 to that floor (so ``finfo(float32).min``
# is an ordinary, very negative score: a row of them is the uniform softmax, as in the
# reference and PyTorch). Only ``-inf`` masks a key. A NaN bias on a visible key makes
# its row NaN (O and LSE), as in the reference.


def extents(mask: str, base: int = 512) -> tuple[int, int]:
    """``(Sq, Skv)`` for ``mask``: bottom-right runs Sq < Skv so its diagonal moves
    (a bottom-right band with Sq == Skv is plain causal)."""
    return (base // 2, base) if mask == "bottom_right" else (base, base)


def band_kwargs(mask: str) -> dict:
    """``sdpa_reference`` band arguments for ``mask`` (one of :data:`MASKS`)."""
    if mask == "top_left":
        return {"causal": True}
    if mask == "bottom_right":
        return {"causal_bottom_right": True}
    if mask == "window":
        return {"left_bound": WINDOW - 1, "right_bound": 0, "top_left": True}
    if mask == "none":
        return {}
    raise ValueError(f"unknown mask {mask!r}")


# --------------------------------------------------------------------------- #
# Inputs and oracle
# --------------------------------------------------------------------------- #


def make_inputs(dtype, d, hq, hkv, batch, sq, skv, bias_shape, *, seed=0):
    """Seeded ``(q, k, v, bias)``: q/k/v unit-normal rounded to ``dtype`` (float32
    arrays), the fp32 bias ``2 * N(0, 1)`` of ``bias_shape`` (large enough that
    leaving it out moves the output well past the attention output bound,
    :func:`_attention_tolerance.attention_tolerance`)."""
    rng = np.random.default_rng(seed)
    q = round_to(rng.standard_normal((batch, sq, hq, d)), dtype)
    k = round_to(rng.standard_normal((batch, skv, hkv, d)), dtype)
    v = round_to(rng.standard_normal((batch, skv, hkv, d)), dtype)
    bias = (2 * rng.standard_normal(bias_shape)).astype(np.float32)
    return q, k, v, bias


def bias_for_reference(bias):
    """``bias`` as the oracle reads it: a NaN entry masks its key like ``-inf`` does.
    The oracle has no NaN rows, so a test with a NaN bias checks the kernel's NaN rows
    apart (see :func:`window_row_classes`) and compares every other row with this."""
    if bias is None:
        return None
    bias = np.asarray(bias, np.float64)
    return np.where(np.isnan(bias), -np.inf, bias)


def reference(q, k, v, scale, bias, mask, sinks=None, dropout=None):
    """``(O [B, Sq, Hq, D], LSE [B, Hq, Sq])`` in float64 for dense inputs.

    ``softmax(q k^T * scale + bias)`` under ``mask``, through ``sdpa_reference`` (the
    hipDNN reference's semantics: ``-inf`` masks, a row with no live key gives
    ``O = 0`` and ``LSE = -inf``). NaN bias entries read as ``-inf`` (the kernels'
    rows with one are NaN: callers compare those apart).

    ``sinks`` ([Hq], optional) are per-head logits that join the softmax denominator
    and have no value vector. The oracle has no such input, so they are folded in
    from its sink-free ``(O, LSE)``: with ``L = LSE`` over the keys, adding one logit
    ``g`` makes ``LSE' = logaddexp(L, g)`` and scales ``O`` by ``exp(L - LSE')``. A row
    with no live key has ``L = -inf``: ``O' = 0`` and ``LSE' = g``, the sink logit.

    ``dropout`` is ``(mask [B, Hq, Sq, Skv], scale)``: P after the softmax is
    multiplied by both; LSE stays pre-dropout.
    """

    def bhsd(x):
        return np.asarray(x).transpose(0, 2, 1, 3)

    o, lse = sdpa_reference(
        bhsd(q),
        bhsd(k),
        bhsd(v),
        scale=scale,
        bias=bias_for_reference(bias),
        **band_kwargs(mask),
        **(
            {}
            if dropout is None
            else {"dropout_mask": dropout[0], "dropout_scale": dropout[1]}
        ),
    )
    if sinks is not None:
        sink = np.asarray(sinks, np.float64).reshape(1, -1, 1)
        total = np.logaddexp(lse, sink)
        with np.errstate(invalid="ignore"):
            weight = np.where(np.isneginf(lse), 0.0, np.exp(lse - total))
        o = o * weight[..., None]
        lse = total
    return o.transpose(0, 2, 1, 3), lse


def sink_logits(dtype: str, hq: int, *, seed: int = 11, shift: float = 0.0):
    """Per-head sink logits ``shift + N(0, 1)``, rounded to ``dtype`` (what the kernel
    reads). A shift of 0 keeps them O(1), small enough for a keyless row's LSE to equal
    its sink within ``LSE_TOLERANCE``; a bottom-right row sees so many keys that such
    sinks barely move its output, so a test that must observe them shifts them up."""
    values = shift + np.random.default_rng(seed).standard_normal(hq)
    return round_to(values, dtype)


# --------------------------------------------------------------------------- #
# Bias memory layouts: (storage, offset, strides) views
# --------------------------------------------------------------------------- #

# A bias view is ``(storage, offset, strides)``: a 1-D fp32 ``storage``, the element
# ``offset`` of the view's first element in it, and the view's ``(batch, head, sq)``
# element strides (the key stride is 1). It describes the layouts a host tensor view
# can have, which a contiguous array cannot: a base past the allocation's start, padded
# rows, stride-0 (expanded) axes.


def bias_view_values(view, shape) -> np.ndarray:
    """The ``[B, Hq, Sq, Skv]`` array (read-only) the bias ``view`` describes."""
    storage, offset, strides = view
    return np.lib.stride_tricks.as_strided(
        storage[offset:],
        shape=shape,
        strides=tuple(4 * s for s in (*strides, 1)),
        writeable=False,
    )


def make_bias_view(batch, hq, sq, skv, *, offset=0, pitch=None, expand=False, seed=1):
    """A ``2 * N(0, 1)`` bias view (see above) ``offset`` elements into its storage
    (its base address is that many dwords past a 16-byte-aligned allocation), with rows
    ``pitch`` elements apart (default ``skv``) and, with ``expand``, full-extent batch
    and head axes of stride 0 (one ``[Sq, Skv]`` plane read by every batch and head, as
    torch's ``expand`` makes it, not a size-1 broadcast). Keys 3, 10, 17, ... of every
    row are ``-inf``, so a lane mix-up inside a load shows."""
    pitch = skv if pitch is None else pitch
    if expand:
        strides, planes = (0, 0, pitch), 1
    else:
        strides, planes = (hq * sq * pitch, sq * pitch, pitch), batch * hq
    rng = np.random.default_rng(seed)
    storage = (2 * rng.standard_normal(offset + planes * sq * pitch)).astype(np.float32)
    rows = np.lib.stride_tricks.as_strided(
        storage[offset:], shape=(planes * sq, skv), strides=(4 * pitch, 4)
    )
    rows[:, 3::7] = -np.inf
    return storage, offset, strides


def misaligned_bias_view(batch, hq, sq, skv, *, seed=1):
    """A :func:`make_bias_view` one element into its storage with an odd row pitch
    (``skv + 5``): the 4-wide form's 16-byte loads start at every 4-byte residue of a
    16-byte line."""
    # Group loads start at element 1 + s*pitch + 4m of a 16-byte-aligned device
    # allocation (the batch and head terms are multiples of 4): every 4-byte residue.
    assert {(1 + r * (skv + 5)) % 4 for r in range(4)} == {0, 1, 2, 3}
    return make_bias_view(batch, hq, sq, skv, offset=1, pitch=skv + 5, seed=seed)


def padded_bias_view(batch, hq, sq, skv, *, seed=2):
    """An ``N(0, 1)`` bias view cut out of a ``[B, Hq + 1, Sq, Skv + 40]`` buffer at
    head 1, key 8: rows padded by 40 elements and a batch stride that is not the
    packed ``Hq * Sq * Skv``, so a kernel that assumed packed strides reads the
    wrong elements."""
    pitch = skv + 40
    rng = np.random.default_rng(seed)
    storage = rng.standard_normal(batch * (hq + 1) * sq * pitch).astype(np.float32)
    strides = ((hq + 1) * sq * pitch, sq * pitch, pitch)
    return storage, sq * pitch + 8, strides


# --------------------------------------------------------------------------- #
# The launch (the torch-free GPU lanes)
# --------------------------------------------------------------------------- #


def _bias_view_array(view, shape):
    """The bias ``view`` (see :func:`make_bias_view`) as a device array: its storage
    copied to the device and described as ``shape`` with the view's strides and
    offset, as a host tensor view of that storage would be."""
    from rocke.runtime.device_array import DeviceArray

    storage, offset, strides = view
    return DeviceArray(np.asarray(storage, np.float32)).view(
        shape, (*strides, 1), offset=offset
    )


def launch_dense_bias(
    spec,
    q,
    k,
    v,
    bias,
    scale,
    *,
    arch,
    sinks=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    bias_view=None,
    dropout=None,
):
    """Run ``spec`` through the shipped runner,
    ``kernels.<arch>.attention_dense.run_attention_dense_torch``, on device arrays
    holding float32 arrays of ``spec.dtype`` values, and return ``(O, LSE or None)``
    as float32 arrays in the kernel's layouts (O like ``q``; LSE ``[B, Hq, Sq]``, or
    ``[T, Hq]`` for varlen).

    ``q``/``k``/``v`` are dense ``[B, S, H, D]`` or, for a varlen spec, packed
    ``[T, H, D]`` with the ``cu_seqlens_q``/``cu_seqlens_kv`` token offsets; ``bias``
    is a contiguous rank-4 fp32 array, broadcast on its size-1 axes. ``sinks`` are the
    ``[Hq]`` logits (values of ``spec.dtype``) a sink spec takes. ``bias_view`` (see
    :func:`make_bias_view`) passes a strided ``[B, Hq, Sq, Skv]`` view instead of
    ``bias``, which is then ignored. ``dropout`` holds a dropout spec's runner
    keywords.

    The runner's host checks, kernarg packing and launcher cache are the ones under
    test: each distinct kernel compiles once per process, in the runner's cache. O and
    LSE start as NaN, so an element the kernel skips fails a comparison. Imports the
    sibling ``_dense_numeric_gpu`` relatively, so this module must be imported as part
    of the tests package (``from ._dense_bias_common import ...``), as the GPU lanes
    do."""
    import importlib

    from rocke.runtime.device_array import DeviceArray

    from ._dense_numeric_gpu import filled, upload, values

    runner = importlib.import_module(
        f"kernels.{arch}.attention_dense"
    ).run_attention_dense_torch
    if bias_view is None:
        bias_array = DeviceArray(np.ascontiguousarray(bias, np.float32))
    else:
        shape = (spec.batch, spec.num_query_heads, spec.seqlen_q, spec.seqlen_kv)
        bias_array = _bias_view_array(bias_view, shape)
    out = filled(q.shape, spec.dtype)
    lse = None
    if spec.emit_lse:
        lse_shape = (
            (q.shape[0], spec.num_query_heads, 1)
            if spec.varlen
            else (spec.batch, spec.num_query_heads, spec.seqlen_q, 1)
        )
        lse = filled(lse_shape, "fp32")
    offsets = {
        name: DeviceArray(np.asarray(value, np.int32))
        for name, value in (
            ("cu_seqlens_q", cu_seqlens_q),
            ("cu_seqlens_kv", cu_seqlens_kv),
        )
        if value is not None
    }
    returned = runner(
        spec=spec,
        q=upload(q, spec.dtype),
        k=upload(k, spec.dtype),
        v=upload(v, spec.dtype),
        out=out,
        scale=scale,
        additive_bias=bias_array,
        sinks=None if sinks is None else upload(sinks, spec.dtype),
        lse=lse,
        **offsets,
        **(dropout or {}),
    )
    assert returned is out
    # The read-backs are blocking copies, ordered after the launch on stream 0.
    got = values(out).astype(np.float32)
    return got, None if lse is None else values(lse)[..., 0].astype(np.float32)


# --------------------------------------------------------------------------- #
# The row classes of a sliding window x bias launch
# --------------------------------------------------------------------------- #

# Four heads, 1024 queries over 256 keys under a window of WINDOW: query rows from
# ROW_CLASS_DEAD_FROM on see no key at all (the window starts past the keys), the others
# see up to WINDOW of them. Each head holds one bias class, so one launch tells the
# classes' answers apart:
#   head 0  ordinary scores (the control);
#   head 1  finfo(float32).min everywhere: a live row is the uniform softmax (O = mean
#           of V over its visible keys, LSE about -2**97), a keyless row is zeros;
#   head 2  -inf everywhere: every row is zeros (LSE -inf, or the sink with sinks);
#   head 3  ordinary scores, and a NaN on key 7 of three rows: row 10 sees key 7 (its
#           O and LSE are NaN), row 300 does not (the window removes it) and neither
#           does keyless row ROW_CLASS_DEAD_FROM + 20 (both stay as the others).
ROW_CLASS_SQ, ROW_CLASS_SKV, ROW_CLASS_HQ = 1024, 256, 4
ROW_CLASS_DEAD_FROM = ROW_CLASS_SKV + WINDOW - 1
_NAN_ROWS = (10, 300, ROW_CLASS_DEAD_FROM + 20)


def window_row_classes_inputs(dtype: str, *, d: int = 128, seed: int = 5):
    """``(q, k, v, bias)`` of the row-class launch (see above): batch 1, MHA, a full
    ``[1, Hq, Sq, Skv]`` bias. V has mean 1, so a row of zeros (the wrong answer for a
    finfo.min row) fails by far more than the output bound."""
    hq, sq, skv = ROW_CLASS_HQ, ROW_CLASS_SQ, ROW_CLASS_SKV
    q, k, v, bias = make_inputs(
        dtype, d, hq, hq, 1, sq, skv, (1, hq, sq, skv), seed=seed
    )
    v = round_to(v + 1.0, dtype)
    bias[:, 1] = np.finfo(np.float32).min
    bias[:, 2] = -np.inf
    for row in _NAN_ROWS:
        bias[0, 3, row, 7] = np.nan
    return q, k, v, bias


def check_window_row_classes(out, lse, ref, ref_lse, *, sinks, dtype):
    """Assert the kernel's ``out`` ([B, Sq, Hq, D]) and ``lse`` ([B, Hq, Sq] or None)
    answer every class of :func:`window_row_classes_inputs`; ``ref``/``ref_lse`` are
    :func:`reference` of the same inputs (``sinks``: the logits it was given, or None).

    * keyless rows (``>= ROW_CLASS_DEAD_FROM``): exact zeros in every head, whatever the
      bias, and LSE -inf (the sink logit with sinks);
    * the -inf head: zeros everywhere, the same LSE;
    * the finfo.min head, live rows: the reference's uniform softmax (not zeros, unless
      sinks outweigh it), LSE finite and below -1e28 without sinks;
    * the NaN head: row 10 is NaN in O and LSE, no other row is (a NaN on a key the
      window removes is ignored, in a live row and in a keyless one);
    * everything else matches the reference, within the attention numeric tests'
      bounds (``_attention_tolerance``, imported relatively when called, as
      :func:`launch_dense_bias` imports its sibling)."""
    from ._attention_tolerance import LSE_TOLERANCE, attention_tolerance

    dead = ROW_CLASS_DEAD_FROM
    batch, sq, hq, _ = out.shape
    expect_nan = np.zeros((batch, sq, hq), bool)
    expect_nan[0, _NAN_ROWS[0], 3] = True
    nan = np.isnan(out)
    np.testing.assert_array_equal(nan.all(-1), expect_nan)
    assert not (nan.any(-1) & ~expect_nan).any()
    assert np.abs(out[:, dead:]).max() == 0.0
    assert np.abs(out[:, :, 2]).max() == 0.0
    assert_within_tolerance(
        out[~expect_nan], ref[~expect_nan], attention_tolerance(dtype)
    )
    if sinks is None:
        # The finfo.min head's live rows are not the zeros a masked row would give.
        assert np.abs(ref[:, :dead, 1]).mean() > 0.5
        assert np.abs(out[:, :dead, 1]).mean() > 0.5
    if lse is None:
        return
    got, want = lse.transpose(0, 2, 1), ref_lse.transpose(0, 2, 1)  # [B, Sq, Hq]
    np.testing.assert_array_equal(np.isnan(got), expect_nan)
    skip = expect_nan.copy()
    if sinks is None:
        skip[:, :dead, 1] = True
        assert np.isfinite(got[:, :dead, 1]).all()
        assert (got[:, :dead, 1] < -1e28).all()
    np.testing.assert_array_equal(np.isneginf(got)[~skip], np.isneginf(want)[~skip])
    finite = ~skip & np.isfinite(want)
    assert_within_tolerance(got[finite], want[finite], LSE_TOLERANCE)


# --------------------------------------------------------------------------- #
# The bias constants of a dense kernel
# --------------------------------------------------------------------------- #

# The floor and the live-row threshold live once, in the shared bias helper; each
# kernel keeps its own mask sentinel, aliases the shared values and checks their order
# against that sentinel when it is imported. A kernel's test file calls
# ``assert_kernel_bias_constants`` with its module; the shared check itself is tested
# once, in ``test_attention_dense_bias_gfx950.py``.


def _bias_constants_block(module, class_name):
    """``module``'s mask-sentinel / bias-constant block as source text: from its
    ``_MASK_SENTINEL`` to the spec class ``class_name`` that follows it."""
    src = Path(module.__file__).read_text(encoding="utf-8")
    start = src.index("_MASK_SENTINEL = ")
    marker = f"@dataclass(frozen=True)\nclass {class_name}"
    end = src.find(marker, start)
    assert end != -1, f"{module.__name__}: {marker!r} must follow _MASK_SENTINEL"
    return src[start:end]


def _exec_bias_constants_block(block, log2e):
    """Run ``block`` as the module runs it at import, with ``LOG2E`` and the shared bias
    constants and check in scope; returns its namespace, and raises what the block's own
    ``check_bias_constants`` call raises."""
    import kernels.common._attention_additive_bias as shared

    ns = {
        "LOG2E": log2e,
        "BIAS_FLOOR": shared.BIAS_FLOOR,
        "BIAS_LIVE_ROW_MIN": shared.BIAS_LIVE_ROW_MIN,
        "check_bias_constants": shared.check_bias_constants,
    }
    exec(compile(block, "<constants>", "exec"), ns)
    return ns


def assert_kernel_bias_constants(module, class_name):
    """Assert that the dense kernel module ``module`` keeps the order
    ``_MASK_SENTINEL < threshold < floor * log2e``: a masked score cannot read as live,
    and a floored bias (finfo.min padding) cannot read as dead. Fails when its
    ``_BIAS_FLOOR`` / ``_BIAS_LIVE_ROW_MIN`` are not the shared values, when its
    constants block (the source from ``_MASK_SENTINEL`` to the spec class
    ``class_name``) does not reproduce the module's values or stops calling
    ``check_bias_constants`` with its own sentinel, or when that block does not raise
    once its sentinel is moved above the threshold. The module raises, not asserts:
    ``python -O`` would strip an assert."""
    import re

    import pytest

    import kernels.common._attention_additive_bias as shared

    # This module is not assert-rewritten (it is not a test file), so each assert
    # carries its values.
    got = (module._BIAS_FLOOR, module._BIAS_LIVE_ROW_MIN)
    want = (shared.BIAS_FLOOR, shared.BIAS_LIVE_ROW_MIN)
    assert got == want, f"{module.__name__} aliases {got}, the shared values are {want}"
    sentinel, floor_score = module._MASK_SENTINEL, module._BIAS_FLOOR * module.LOG2E
    assert (
        sentinel < module._BIAS_LIVE_ROW_MIN < floor_score
    ), f"{module.__name__}: {sentinel} < {module._BIAS_LIVE_ROW_MIN} < {floor_score}"
    block = _bias_constants_block(module, class_name)
    assert (
        "check_bias_constants(_MASK_SENTINEL, LOG2E)" in block
    ), "the block does not call check_bias_constants(_MASK_SENTINEL, LOG2E)"
    ns = _exec_bias_constants_block(block, module.LOG2E)
    block_values = (ns["_MASK_SENTINEL"], ns["_BIAS_FLOOR"], ns["_BIAS_LIVE_ROW_MIN"])
    module_values = (sentinel, module._BIAS_FLOOR, module._BIAS_LIVE_ROW_MIN)
    assert block_values == module_values, (
        f"{module.__name__}: the constants block gives {block_values}, "
        f"the module has {module_values}"
    )
    # The same block with the sentinel moved above the threshold: the call must raise.
    line = re.compile(r"^_MASK_SENTINEL = .*$", re.M)
    assert line.search(block), "the block has no `_MASK_SENTINEL = ...` line"
    broken = line.sub(f"_MASK_SENTINEL = {module._BIAS_LIVE_ROW_MIN / 2!r}", block)
    with pytest.raises(ValueError, match="bias constants must satisfy"):
        _exec_bias_constants_block(broken, module.LOG2E)


# --------------------------------------------------------------------------- #
# Bias with dropout
# --------------------------------------------------------------------------- #

#: The dropout forms a bias launch is checked with: Philox (seed and offset one from
#: device memory, one by value) and an explicit real-valued mask with its scale in
#: device memory.
DROPOUT_FORMS = ("philox", "mask")


def check_bias_with_dropout(spec, form: str, bias_name: str, mask: str, *, arch: str):
    """O of ``spec`` (a bias spec with ``emit_lse``) with dropout in ``form`` against
    the reference, which adds the bias before the softmax and drops P after it; LSE
    equal bit for bit to the bias launch without dropout (LSE stays pre-dropout).
    Both the bias and the dropout must move O past the tolerance, so a kernel that
    dropped either would fail."""
    from dataclasses import replace

    from rocke.numeric.compare import tolerance_excess
    from rocke.numeric.philox_dropout import dropout_scale
    from rocke.tests.ieee_compare import same_bits

    from ._attention_tolerance import attention_tolerance
    from ._dense_dropout_gpu import dropout_args, explicit_mask, keep_mask, mask_args
    from ._dense_numeric_gpu import assert_close, values

    b, hq, sq, skv, d = (
        spec.batch,
        spec.num_query_heads,
        spec.seqlen_q,
        spec.seqlen_kv,
        spec.head_size,
    )
    shape = BIAS_SHAPES[bias_name](b, hq, sq, skv)
    q, k, v, bias = make_inputs(spec.dtype, d, hq, spec.num_kv_heads, b, sq, skv, shape)
    scale = 1.0 / math.sqrt(d)
    if form == "philox":
        p = 0.3
        on = replace(spec, dropout=True)
        drop = dropout_args("mixed", p)
        ref_drop = (keep_mask(b, hq, sq, skv, p), dropout_scale(p))
        factor = 1.0 / (1.0 - p)
    else:
        on = replace(spec, dropout_mask=True)
        host = explicit_mask(np.random.default_rng(7), (b, hq, sq, skv), "real")
        drop = mask_args(host, 1.25, "device")
        # The mask as the kernel reads it, after rounding to its storage dtype.
        ref_drop = (values(drop["dropout_mask"]).astype(np.float64), 1.25)
        factor = 2.0 * 1.25
    out, lse = launch_dense_bias(on, q, k, v, bias, scale, arch=arch, dropout=drop)
    _, lse_off = launch_dense_bias(spec, q, k, v, bias, scale, arch=arch)
    label = f"{on.kernel_name()} {bias_name}/{mask}"
    ref, _ = reference(q, k, v, scale, bias, mask, dropout=ref_drop)
    tol = attention_tolerance(spec.dtype)
    assert_close(out, ref, replace(tol, atol=tol.atol * factor), label)
    assert same_bits(lse, lse_off), f"{label}: LSE differs from the bias launch"
    for what, other in (
        ("bias", reference(q, k, v, scale, None, mask, dropout=ref_drop)[0]),
        ("dropout", reference(q, k, v, scale, bias, mask)[0]),
    ):
        moved = tolerance_excess(out, other, tol)
        assert moved > 5, f"{label}: the {what} moved O only {moved:.3g} bounds"
