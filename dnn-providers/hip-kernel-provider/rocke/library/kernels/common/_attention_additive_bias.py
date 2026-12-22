# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Additive attention bias for the gfx950 tiled 2D and 3D split-KV kernels and the
gfx950 and gfx942 dense kernels. The RDNA WMMA kernels (gfx11 / gfx12) carry
their own bias path (``bias`` spec field, fp32 or Q dtype) and do not use this
module.

The fp32 bias is read at element
``seq*batch_stride + q_head*head_stride + q_row*sq_stride + col`` (Sk stride 1;
a stride of 0 broadcasts that dimension), where ``q_head`` is the query head.
It is added to the log2-domain score: after any softcap in the tiled kernels
(``softcap(QK * scale) + bias``), before the mask in the dense kernel. The
device side used by the tiled 2D and 3D builders and the gfx950 dense builder is
mirrored by instance_attention_additive_bias_internal.h in the C++ engine; the
gfx942 dense builder is Python only, and the C++ lowerer lowers the IR it emits.

Device side: :func:`declare_additive_bias_params` adds the four kernel params,
:func:`additive_bias_row` computes a query row's base index once, and
:func:`add_additive_bias_at` adds one element (:func:`add_additive_bias` does
both); :func:`additive_bias_elem_ptr` builds one 64-bit pointer per KV tile and
:func:`add_additive_bias_x4_at` adds four consecutive in-range keys with one
16-byte load at a constant element offset from it (the dense kernel's non-ragged
body). Host side: :func:`append_additive_bias_signature` adds the launcher
entries; :func:`additive_bias_strides` (strides derived from a tensor) or the
unified kernels' ``_validate_additive_bias`` (strides passed by the caller)
validates a launch, both through :func:`check_additive_bias_tensor` and
:func:`check_additive_bias_reach`; :func:`validate_dense_additive_bias` is the
dense runners' entry point (presence and strides; a varlen runner also bounds
its offsets by the spec maxima); :func:`additive_bias_launch_values` packs it.

One layout rule serves every caller: :func:`additive_bias_layout_strides` takes a
bias's shape and strides and returns the strides to launch with. The dense
runners reach it through :func:`additive_bias_strides`, the gfx1151 dispatch
binding and the unified tuning binding's ``_tuning_additive_bias`` call it
directly, and the hipDNN packs state the same rule in C++
(``SdpaAdditiveBias.hpp``). The tensor's element type is the caller's.
``src/tests/fixtures/additive_bias_layout_cases.json`` runs one case list
against every copy. The unified runner then applies its own, stricter checks
(``_validate_additive_bias``: a query-row stride inside ``(0, max_seqlen_k)`` and
a non-unit key stride are refused even for a single key), which the rule and
the other callers do not make.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rocke.core.ir import F32, I32, I64, IRBuilder, PtrType, Value

# Stride params in ABI order, after the pointer. Shared by the kernel params and
# the host launcher signature, which packs kernargs by position.
_STRIDES = ("batch", "head", "sq")

# additive_bias_row / add_additive_bias_at / additive_bias_elem_ptr index the bias
# in i32 (additive_bias_elem_ptr also zero-extends the index, so it relies on it
# being non-negative too; the x4 loads then add only a host-constant offset); every
# host validator of a bias launch bounds the largest element index by this (the
# dense and unified paths through check_additive_bias_reach, the gfx1151 binding
# through additive_bias_layout_strides with a smaller, byte-offset limit). The
# hipDNN packs state it once (SdpaAdditiveBias.hpp), as the inclusive
# MAX_BIAS_INDEX = 2**31 - 1.
ADDITIVE_BIAS_INDEX_LIMIT = 2**31


def byte_offset_bias_index_limit(element_bytes: int) -> int:
    """The exclusive element-index limit of a kernel that scales its i32 element
    offset into an i32 byte offset (the gfx1151 kernels): the bias's byte extent,
    ``(max_idx + 1) * element_bytes``, must fit an i32. Pass it as ``index_limit``
    to :func:`additive_bias_layout_strides`. The hipDNN pack's
    ``maxBiasIndexForByteOffsets`` is this limit less one (it is inclusive)."""
    return (ADDITIVE_BIAS_INDEX_LIMIT - 1) // element_bytes


@dataclass(frozen=True)
class AdditiveBiasParams:
    ptr: Value
    batch_stride: Value
    head_stride: Value
    sq_stride: Value


def declare_additive_bias_params(b: IRBuilder) -> AdditiveBiasParams:
    """The four kernel params, appended after all others; must match
    :func:`append_additive_bias_signature`."""
    ptr = b.param("additive_bias_ptr", PtrType(F32, "global"), readonly=True, align=4)
    strides = [b.param(f"additive_bias_{s}_stride", I32) for s in _STRIDES]
    return AdditiveBiasParams(ptr, *strides)


def append_additive_bias_signature(sb) -> None:
    """Host launcher entries for :func:`declare_additive_bias_params`, same order."""
    sb.ptr("additive_bias_ptr", "f32")
    for s in _STRIDES:
        sb.scalar(f"additive_bias_{s}_stride", "i32")


def additive_bias_launch_values(
    bias: Any, strides: tuple[int, int, int]
) -> dict[str, Any]:
    """Launcher values for the four entries :func:`append_additive_bias_signature`
    declares, from the bias tensor and its :func:`additive_bias_strides`."""
    vals = {"additive_bias_ptr": bias}
    for s, stride in zip(_STRIDES, strides):
        vals[f"additive_bias_{s}_stride"] = int(stride)
    return vals


def additive_bias_row(
    b: IRBuilder, p: AdditiveBiasParams, *, seq_idx: Value, q_head: Value, q_row: Value
) -> Value:
    """Element index of key 0 in the bias row of ``(seq_idx, q_head, q_row)``.
    Loop-invariant for a query row, so a kernel can hoist it out of its KV loop."""
    b_off = b.mul(p.batch_stride, seq_idx)
    h_off = b.mul(p.head_stride, q_head)
    base = b.add(b_off, h_off)
    q_off = b.mul(p.sq_stride, q_row)
    return b.add(base, q_off)


# The bias floor and the live-row threshold of the gfx950 and gfx942 dense kernels: one
# copy, so the two kernels cannot drift apart on what a floored or a dead row means.
#
# Bias-on, natural-log (bias) units: a finite bias is raised to this floor before the
# log2 conversion (which overflows fp32 for finfo.min), so a finite biased score stays
# near or above -2**97 * log2e (about -2.3e29), strictly above the kernel's mask
# sentinel: a key at the floor still gets P = 0 next to any real key, and a row of floor
# keys (HF's finfo.min padding) normalises over them like PyTorch, because masked keys at
# the sentinel get P = 0 next to it. A bias of -inf is NOT raised: its score is -inf,
# below the sentinel, and its key gets P = 0 (exp2(-inf) = 0). The running max seeds at
# the sentinel, so it is never -inf. NaN passes through too, and its row is NaN, as in
# the reference.
BIAS_FLOOR = -(2.0**97)
# Bias-on, log2 (score) units, a separate choice from BIAS_FLOOR: it only has to sit
# between a kernel's mask sentinel and the floor's score (about -2.3e29). A row whose
# running max is at or below it has no live key (every key it saw is -inf or masked at
# the sentinel), so it stores O = 0 and, with LSE, LSE = -inf: the hipDNN reference's
# answer for a row whose every score is -inf. A finite bias is never that: a row of
# finfo.min keys is live and gets the uniform softmax over its visible keys.
BIAS_LIVE_ROW_MIN = -(2.0**98)


def check_bias_constants(mask_sentinel: float, log2e: float) -> None:
    """Raise ``ValueError`` unless ``mask_sentinel < BIAS_LIVE_ROW_MIN < BIAS_FLOOR *
    log2e``: a masked score cannot read as live, and a floored bias cannot read as dead.
    Each kernel calls this with its own sentinel at import. Not an ``assert``:
    ``python -O`` strips asserts, and a violation is a silent wrong answer (the bias-on
    epilogue would misclassify rows)."""
    if not mask_sentinel < BIAS_LIVE_ROW_MIN < BIAS_FLOOR * log2e:
        raise ValueError(
            "bias constants must satisfy _MASK_SENTINEL < _BIAS_LIVE_ROW_MIN < "
            f"_BIAS_FLOOR * log2e, got {mask_sentinel}, {BIAS_LIVE_ROW_MIN}, "
            f"{BIAS_FLOOR * log2e}"
        )


@dataclass(frozen=True)
class BiasFloor:
    """Constants of the floored bias path: ``score + max(bias, floor) * log2 e``
    with -inf, +inf and NaN passed through (see :func:`make_bias_floor`).

    The floor exists because ``finfo(float32).min * log2 e`` overflows fp32 and
    would read as -inf. The bias is therefore converted in quarter units
    (``vq = bias * log2 e / 4``, which cannot overflow), floored there, and the 4
    is folded back into the fma that adds it to the score. Scaling by a power of
    two is exact, so the sum equals the one of an unfloored bias bit for bit
    (outside the denormal range). ``fma(bias, 0, floor_q)`` is ``floor_q`` for a
    finite bias and NaN for -inf, +inf and NaN, and ``max`` returns its non-NaN
    operand, so only a finite bias is raised: no per-element compare. Both max
    operands are arithmetic results, so the backend adds no canonicalising max
    for a loaded value. Per element that is a multiply, an fma, a max and an fma,
    the instruction count of the plain ``max(bias, floor)`` form it replaces
    (canonicalise, max, multiply, add); the guard does not wait for the multiply."""

    floor_q: Value  # floor * log2 e / 4
    rcp_ln2_q: Value  # log2 e / 4
    four: Value
    zero: Value


def make_bias_floor(b: IRBuilder, floor: float, rcp_ln2: float) -> BiasFloor:
    """The constants for a ``floor`` (natural-log units; finite, negative) and
    ``rcp_ln2`` = log2 e."""
    return BiasFloor(
        floor_q=b.const_f32(floor * rcp_ln2 / 4),
        rcp_ln2_q=b.const_f32(rcp_ln2 / 4),
        four=b.const_f32(4.0),
        zero=b.const_f32(0.0),
    )


def _floored_term(b: IRBuilder, score: Value, v: Value, floor: BiasFloor) -> Value:
    """``score + max(v, floor) * log2 e`` for the bias ``v``, -inf, +inf and NaN
    passed through: ``score + max(vq, floor_q) * 4`` with ``vq`` = ``v * log2 e / 4``
    and the guard ``fma(v, 0, floor_q)``."""
    vq = b.fmul(v, floor.rcp_ln2_q)
    guard = b.fma(v, floor.zero, floor.floor_q)
    return b.fma(b.fmax(vq, guard), floor.four, score)


def add_additive_bias_at(
    b: IRBuilder,
    score: Value,
    p: AdditiveBiasParams,
    *,
    row: Value,
    col: Value,
    mask: Value | None,
    rcp_ln2: Value,
    floor: BiasFloor | None = None,
) -> Value:
    """Return ``score + bias[row + col] * rcp_ln2`` for a ``row`` from
    :func:`additive_bias_row` with the same params. ``score`` is in log2 units
    (already scaled) and ``rcp_ln2`` is the constant 1/ln2 (= log2 e), which
    converts the natural-log bias to log2 units.

    Where ``mask`` is false the lane loads element 0 and adds 0. ``mask=None``
    emits a plain, unchecked load: only for callers whose every ``(row, col)``
    is in range, which the host validation of the launch has to guarantee.
    ``floor`` (a :class:`BiasFloor`, which carries its own log2 e: ``rcp_ln2`` is
    then unused) raises a finite bias to at least the floor, for kernels whose
    mask is a finite sentinel. -inf and NaN are not raised: -inf scores -inf and a
    NaN makes its row NaN. There is no upper clamp: a bias whose log2 value
    overflows fp32 (above about 2.3e38) makes the row NaN."""
    idx = b.add(row, col)
    if mask is None:
        v = b.global_load(p.ptr, idx, F32, align=4)
    else:
        v = b.masked_global_load(p.ptr, idx, mask, b.const_f32(0.0), dtype=F32, align=4)
    if floor is None:
        return b.fadd(score, b.fmul(v, rcp_ln2))
    return _floored_term(b, score, v, floor)


def additive_bias_elem_ptr(
    b: IRBuilder, p: AdditiveBiasParams, *, row: Value, col: Value
) -> Value:
    """Global pointer to ``bias[row + col]``, for loads at constant element offsets
    from it (see :func:`add_additive_bias_x4_at`): the backend folds a constant
    offset into the load's immediate, so a group of loads shares one 64-bit
    address instead of each sign-extending and scaling its own i32 index.

    ``row`` and ``col`` must address an element the launch reads (an in-range
    query row and key): only then does the host reach check
    (:func:`check_additive_bias_reach`; the hipDNN packs state the same limit) keep
    ``row + col`` below 2**31. With every stride >= 0 (all hosts refuse a
    negative one), the i32 index is then never negative and its zero-extension
    is exact. A padded row or tail key, like the ragged body's masked ones,
    may wrap the i32 add, and zero-extending that reads 4 GiB away. Use
    :func:`add_additive_bias_at` with a mask there."""
    idx = b.add(row, col)
    idx64 = b.zext(idx, I64)
    elem_bytes = b.const_i64(4)
    byte_off = b.mul(idx64, elem_bytes)
    return b.global_ptr_add(p.ptr, byte_off)


def add_additive_bias_x4_at(
    b: IRBuilder,
    scores: Sequence[Value],
    ptr: Value,
    *,
    offset: int,
    rcp_ln2: Value,
    floor: BiasFloor | None = None,
) -> list[Value]:
    """Vector form of :func:`add_additive_bias_at` for four consecutive keys:
    return ``scores[j] + ptr[offset + j] * rcp_ln2`` for ``j`` in 0..3, where
    ``ptr`` comes from :func:`additive_bias_elem_ptr` and ``offset`` is a constant
    element offset from it, read with one 16-byte load instead of four 4-byte
    ones. Each element gets the same floor, scale and add as the scalar form,
    so the results are bitwise equal to it (pinned on the GPU against the scalar
    path).

    The load is plain and unchecked, like ``mask=None`` in the scalar form: all
    four keys must be in range. It is only element-aligned (``align=4``): the
    host contract does not guarantee 16-byte alignment of the address."""
    if len(scores) != 4:
        raise ValueError(
            f"add_additive_bias_x4_at takes exactly 4 scores, got {len(scores)}"
        )
    elem_off = b.const_i32(offset)
    vec = b.global_load_vN(ptr, elem_off, F32, 4, align=4)
    if floor is None:
        return [
            b.fadd(score, b.fmul(b.vec_extract(vec, j), rcp_ln2))
            for j, score in enumerate(scores)
        ]
    return [
        _floored_term(b, score, b.vec_extract(vec, j), floor)
        for j, score in enumerate(scores)
    ]


def add_additive_bias(
    b: IRBuilder,
    score: Value,
    p: AdditiveBiasParams,
    *,
    seq_idx: Value,
    q_head: Value,
    q_row: Value,
    col: Value,
    mask: Value,
    rcp_ln2: Value,
) -> Value:
    """Return ``score + bias[idx] / ln2``. Where ``mask`` is false (padding rows,
    tail columns) the lane loads element 0 instead of an out-of-range index and
    adds 0."""
    row = additive_bias_row(b, p, seq_idx=seq_idx, q_head=q_head, q_row=q_row)
    return add_additive_bias_at(
        b, score, p, row=row, col=col, mask=mask, rcp_ln2=rcp_ln2
    )


def check_additive_bias_tensor(bias: Any, device: int | None) -> None:
    """Raise ``ValueError`` unless ``bias`` is fp32 and on ``device``, the launch's
    Q device as :func:`rocke.runtime.device_array.array_info` reports it (``None``
    skips the device check: host-only tests have no Q). ``bias`` is anything
    ``array_info`` describes."""
    from rocke.runtime.device_array import array_info

    info = array_info(bias)
    if info.dtype != "fp32":
        raise ValueError(f"additive_bias must be float32, got {info.dtype}")
    if device is not None and info.device != device:
        raise ValueError(
            f"additive_bias must be on the same device as q, got "
            f"{info.device} vs {device}"
        )


def _check_index_limit(
    max_idx: int,
    index_limit: int = ADDITIVE_BIAS_INDEX_LIMIT,
    name: str = "additive_bias",
) -> None:
    """``NotImplementedError`` when ``max_idx`` reaches ``index_limit``: a too-big
    bias, not a malformed one."""
    if max_idx >= index_limit:
        limit = (
            "2**31, i.e. 8 GiB of f32"
            if index_limit == ADDITIVE_BIAS_INDEX_LIMIT
            else f"{index_limit} elements"
        )
        raise NotImplementedError(
            f"{name} max element index {max_idx} exceeds the kernels' i32 "
            f"bias addressing (< {limit}); broadcast a dimension "
            "(stride 0) or split the launch"
        )


def _exact_ints(values: Sequence[Any], name: str, what: str) -> tuple[int, ...]:
    """``values`` as ints, exactly: ``ValueError`` for an entry that is not an
    integer (``operator.index``) or is a ``bool``, never a rounded, truncated or
    reinterpreted one. The layout comes from the caller's array description, and a
    fractional stride would launch with different addressing than the array has;
    ``True`` is an ``int`` to Python but never a dimension or a stride."""
    refused = f"{name} {what} must be integers, got {tuple(values)!r}"
    if any(isinstance(value, bool) for value in values):
        raise ValueError(refused)
    try:
        return tuple(operator.index(value) for value in values)
    except TypeError as exc:
        raise ValueError(refused) from exc


def additive_bias_max_index(
    extents: Sequence[int], strides: Sequence[int], seqlen_kv: int
) -> int:
    """The largest element index a launch reads: ``seqlen_kv - 1`` plus, for each of
    the batch, query-head and query-row axes, ``(extent - 1) * stride``. ``strides``
    are the ones the kernel is launched with (0 on a broadcast axis). The one
    formula of the reach; the host validators bound it, they do not restate it."""
    return (seqlen_kv - 1) + sum(
        (extent - 1) * stride for extent, stride in zip(extents, strides)
    )


def additive_bias_layout_strides(
    shape: Sequence[int],
    strides: Sequence[int],
    *,
    batch: int,
    num_query_heads: int,
    seqlen_q: int,
    seqlen_kv: int,
    index_limit: int = ADDITIVE_BIAS_INDEX_LIMIT,
    name: str = "additive_bias",
) -> tuple[tuple[int, int, int], int]:
    """The one additive-bias layout rule: validate a bias of ``shape`` and element
    ``strides`` against a ``(batch, num_query_heads, seqlen_q, seqlen_kv)`` problem
    and return ``((batch, head, sq) strides to launch with, max_idx)``.

    The bias must be rank-4 ``[B|1, Hq|1, Sq|1, Skv]``. The key axis is unit
    stride unless ``seqlen_kv`` is 1 (a single key is never stepped along). An
    extent-1 axis broadcasts: its stride is ignored, whatever its value, and 0 is
    launched. A full axis needs a stride of at least 0. ``max_idx``, the largest
    element index the launch reads, must be below ``index_limit``: the default is
    the kernels' i32 element addressing; a kernel that scales the offset to bytes
    passes :func:`byte_offset_bias_index_limit`. Raises ``ValueError`` for a
    malformed layout (a non-integer shape or stride entry included, which is
    refused, not rounded) and ``NotImplementedError`` past the limit (a too-big bias,
    not a malformed one; a stride the kernels' i32 cannot hold is that too,
    since a full axis's stride never exceeds ``max_idx``).

    Pure: ints only, no tensors, so a binding without torch calls it too. The
    element type and the storage behind the tensor are the caller's to check.
    ``name`` is the operand's name in messages."""
    shape = _exact_ints(shape, name, "shape")
    strides = _exact_ints(strides, name, "strides")
    if len(shape) != 4 or len(strides) != 4:
        raise ValueError(f"{name} must be rank-4 [B|1, Hq|1, Sq|1, Skv], got {shape}")
    # The key axis first, as the hipDNN packs' readAdditiveBiasLayout does, so a bias
    # wrong on two axes is refused with the same reason by every copy of the rule.
    if shape[3] != seqlen_kv:
        raise ValueError(
            f"{name} key dim must equal seqlen_kv={seqlen_kv}, got {shape[3]}"
        )
    # A single-key axis is never stepped along, so its stride is meaningless.
    if seqlen_kv > 1 and strides[3] != 1:
        raise ValueError(
            f"{name} must be contiguous along Skv (stride(3) == 1), got strides {strides}"
        )
    launched = [0, 0, 0]
    for axis, (full, label) in enumerate(
        (
            (batch, "batch"),
            (num_query_heads, "query head"),
            (seqlen_q, "query"),
        )
    ):
        extent = shape[axis]
        if extent not in (1, full):
            raise ValueError(
                f"{name} dim {axis} ({label}) must be 1 or {full}, got {extent}"
            )
        if extent == 1:
            continue  # broadcasts: never stepped along, so any stride is fine
        if strides[axis] < 0:
            raise ValueError(
                f"{name} dim {axis} ({label}) stride must be >= 0, got {strides[axis]}"
            )
        launched[axis] = strides[axis]
    max_idx = additive_bias_max_index(shape[:3], launched, seqlen_kv)
    _check_index_limit(max_idx, index_limit, name)
    return (launched[0], launched[1], launched[2]), max_idx


def check_additive_bias_reach(bias: Any, max_idx: int) -> None:
    """Check ``max_idx``, the largest element index a launch reads, against the
    kernels' i32 addressing (``NotImplementedError``: a too-big bias, not a
    malformed one) and against the elements ``bias``'s storage backs from its
    offset (``ValueError``: strides that do not fit the tensor)."""
    _check_index_limit(max_idx)
    from rocke.runtime.device_array import array_info

    avail = array_info(bias).backed_elements
    if max_idx >= avail:
        raise ValueError(
            f"additive_bias strides reach element {max_idx} but the array only "
            f"backs {avail} elements from its start"
        )


def additive_bias_strides(
    bias: Any,
    *,
    batch: int,
    num_query_heads: int,
    seqlen_q: int,
    seqlen_kv: int,
    device: Any | None,
) -> tuple[int, int, int]:
    """Validate a rank-4 ``[B|1, Hq|1, Sq|1, Skv]`` fp32 bias tensor and return
    its ``(batch, head, sq)`` element strides, 0 on each broadcast (size-1) axis.

    ``device`` is the launch's Q device (``None`` skips the check). The layout is
    :func:`additive_bias_layout_strides`' (the largest element index the kernel can
    read is below 2**31, i32 addressing) and the largest index must lie inside the
    tensor's storage. Raises ``ValueError`` for a malformed bias and
    ``NotImplementedError`` past the i32 limit (a too-big bias, not a malformed
    one). The key axis cannot broadcast: the kernels read ``col`` at unit stride.
    The unified kernels take caller-supplied strides and validate them with
    ``attention_unified._validate_additive_bias`` instead, through the same two
    checks.
    """
    from rocke.runtime.device_array import array_info

    check_additive_bias_tensor(bias, device)
    info = array_info(bias)
    launched, max_idx = additive_bias_layout_strides(
        info.shape,
        info.strides,
        batch=batch,
        num_query_heads=num_query_heads,
        seqlen_q=seqlen_q,
        seqlen_kv=seqlen_kv,
    )
    check_additive_bias_reach(bias, max_idx)
    return launched


def validate_dense_additive_bias(
    spec: Any, bias: Any, *, device: Any | None
) -> tuple[int, int, int] | None:
    """The dense runners' bias checks; returns the strides to launch with, or
    ``None`` when ``spec.use_additive_bias`` is off (a bias is then refused).

    The bias is sized by the spec (the maxima under varlen) and loaded unmasked,
    so a varlen runner must also bound its offsets by the spec maxima; that check
    is the runner's, which already owns the LSE path's identical one."""
    if not spec.use_additive_bias:
        if bias is not None:
            raise ValueError(
                "additive_bias provided but spec.use_additive_bias is False"
            )
        return None
    if bias is None:
        raise ValueError("spec.use_additive_bias=True requires additive_bias")
    return additive_bias_strides(
        bias,
        batch=int(spec.batch),
        num_query_heads=int(spec.num_query_heads),
        seqlen_q=int(spec.seqlen_q),
        seqlen_kv=int(spec.seqlen_kv),
        device=device,
    )
