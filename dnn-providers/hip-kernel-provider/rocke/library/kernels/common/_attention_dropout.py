# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Dropout on P for the attention forward kernels.

The mask is SdpaSemanticsRegister SEM-015's (``rocke.numeric.philox_dropout``
is its oracle), so a backward of another engine regenerates it from the same
seed and offset.
Dropout multiplies the post-softmax P by ``keep / (1 - p)`` before PV: the row
sum and the LSE stay pre-dropout, the dropped probabilities are zeroed before
the PV MFMA, and ``1 / (1 - p)`` is folded into the epilogue's ``1 / l``.

A body that computes S^T = K @ Q^T holds, in each accumulator slot, the score of
the key its MMA C layout maps the slot's row to. The tile helpers take that map
(``slot_key``) and need four consecutive slots ``4g .. 4g + 3`` to hold four
consecutive keys from a multiple of 4: the words of one Philox call, used in
order, so no lane exchange is needed. Slot 0 must hold a lane's lowest key of
its sub-tile (the run counters add their distance from it).

An explicit mask (hipDNN's custom dropout form) replaces the drawn bits with a
caller tensor ``M`` and scale ``s``: ``O = (P * M * s) V``, with the same row
sum, LSE and epilogue fold. Each four-key run is one vector load of ``M``.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

from rocke.core.ir import F32, I32, I64, PtrType, dtype_to_ir_type, type_bytes
from rocke.helpers.attention_dropout import (
    dropout_keep,
    dropout_row_counter,
    dropout_words,
)
from rocke.helpers.rng import philox_counter_add

from ._launch_aliasing import refuse_output_aliasing

#: Keys per Philox call: SEM-015 uses the four words of a call for four
#: consecutive keys, so counters advance once per four keys.
KEYS_PER_CALL = 4

# Kernel params, in ABI order. Seed and offset come by value or from device
# memory (a training step can advance the offset on the device, as PyTorch's
# generator does); a null pointer selects the value, so one kernel serves both
# and the forms may mix.
DROPOUT_PARAMS = (
    ("dropout_seed_ptr", "ptr"),
    ("dropout_offset_ptr", "ptr"),
    ("dropout_seed", "i64"),
    ("dropout_offset", "i64"),
    ("dropout_threshold", "i32"),
    ("dropout_scale", "f32"),
)

# The declared extents (max_sq, max_sk) of the mask, after DROPOUT_PARAMS, for
# the kernels without both in their own shape params (tiled 2D).
DROPOUT_EXTENT_PARAMS = (
    ("dropout_max_seqlen_q", "i32"),
    ("dropout_max_seqlen_k", "i32"),
)


# Philox round forms (xor3, mad64) of the dropout kernels per arch
# (rocke.helpers.rng.PhiloxCall): xor3 needs v_bitop3_b32; mad64 pays only where
# v_mad_u64_u32 is full rate. Every form draws the same words.
DROPOUT_ROUND_FORMS = {"gfx942": (False, False), "gfx950": (True, True)}


def dropout_round_forms(
    arch: str, *, who: str = "attention dropout"
) -> tuple[bool, bool]:
    """``(xor3, mad64)`` of ``arch``; ``who`` prefixes the refusal."""
    forms = DROPOUT_ROUND_FORMS.get(arch)
    if forms is None:
        raise ValueError(
            f"{who}: arch must be one of "
            f"{', '.join(sorted(DROPOUT_ROUND_FORMS))}, got {arch!r}"
        )
    return forms


@dataclass(frozen=True)
class DropoutState:
    """The dropout state a body reads once per CTA."""

    seed_lo: object
    seed_hi: object
    offset_lo: object
    offset_hi: object
    threshold: object
    scale: object
    xor3: bool
    mad64: bool
    max_seqlen_q: object = None
    max_seqlen_k: object = None


def _value_or_load(b, ptr, value, ty=I64, align=8):
    """The load sits behind the null check: a by-value launch passes no address."""
    from_memory = b.cmp_ne(b.global_ptr_to_i64(ptr), b.const_i64(0))
    branch = b.scf_if_else(from_memory, result_types=[ty])
    with branch as (then_ctx, else_ctx):
        with then_ctx:
            b.scf_yield(b.global_load(ptr, b.const_i32(0), ty, align=align))
        with else_ctx:
            b.scf_yield(value)
    (result,) = branch.results
    return result


def declare_dropout_params(b, *, arch: str, extents: bool = False) -> DropoutState:
    """Declare the params of :data:`DROPOUT_PARAMS` (then, with ``extents``,
    :data:`DROPOUT_EXTENT_PARAMS`) and resolve seed and offset; ``arch`` picks
    the Philox round forms."""
    xor3, mad64 = dropout_round_forms(arch)
    seed_ptr = b.param(
        "dropout_seed_ptr", PtrType(I64, "global"), noalias=True, readonly=True, align=8
    )
    offset_ptr = b.param(
        "dropout_offset_ptr",
        PtrType(I64, "global"),
        noalias=True,
        readonly=True,
        align=8,
    )
    seed_val = b.param("dropout_seed", I64)
    offset_val = b.param("dropout_offset", I64)
    threshold = b.param("dropout_threshold", I32)
    scale = b.param("dropout_scale", F32)
    seed = _value_or_load(b, seed_ptr, seed_val)
    offset = _value_or_load(b, offset_ptr, offset_val)
    shift = b.const_i64(32)
    fields = dict(
        seed_lo=b.to_sgpr_u32(b.trunc(seed, I32)),
        seed_hi=b.to_sgpr_u32(b.trunc(b.lshr(seed, shift), I32)),
        offset_lo=b.to_sgpr_u32(b.trunc(offset, I32)),
        offset_hi=b.to_sgpr_u32(b.trunc(b.lshr(offset, shift), I32)),
    )
    if extents:
        fields["max_seqlen_q"], fields["max_seqlen_k"] = (
            b.param(name, I32) for name, _ty in DROPOUT_EXTENT_PARAMS
        )
    return DropoutState(
        **fields, threshold=threshold, scale=scale, xor3=xor3, mad64=mad64
    )


def dropout_form(spec):
    """``"dropout"`` (drawn), ``"dropout_mask"`` (caller mask) or None: the
    name a refusal gives. A spec takes at most one."""
    if spec.dropout and spec.dropout_mask:
        raise ValueError("dropout and dropout_mask are exclusive")
    if spec.dropout:
        return "dropout"
    return "dropout_mask" if spec.dropout_mask else None


def refuse_dropout_with_inference_forms(spec):
    """Refuse a dense dropout ``spec`` in the forms only inference uses: the KV
    split serves chunked prefill, and no dropout case covers the fp8 K/V bodies."""
    name = dropout_form(spec)
    if name and spec.kv_segments > 1:
        raise ValueError(f"{name} is not supported with kv_segments > 1")
    if name and spec.kv_storage_dtype is not None:
        raise ValueError(f"{name} is not supported with fp8 KV storage")


def fold_dropout_scale(b, x, drop, dmask):
    """``x`` times the scale of the active form (``drop`` or ``dmask``, at most
    one not None): the epilogue folds it into ``1 / l``, so the LSE keeps the
    pre-dropout l."""
    state = drop if drop is not None else dmask
    return x if state is None else b.fmul(x, state.scale)


def dropout_row_coords(b, row, *, nqk, kv_head_idx, qb_start_pos):
    """``(head, query)`` of a tiled 2D row: the rows of a block pack the ``nqk``
    query heads of one KV head per query position."""
    head = b.add(b.mul(kv_head_idx, b.const_i32(nqk)), b.mod(row, b.const_i32(nqk)))
    return head, b.add(qb_start_pos, b.div(row, b.const_i32(nqk)))


def dropout_query_counter(
    b, st: DropoutState, *, batch, head, query, num_heads, seqlen_q, seqlen_kv
):
    """Counter words of key 0 of row ``(batch, head, query)``; hoist per work item.

    ``seqlen_q`` / ``seqlen_kv`` are the declared extents (``max_sq`` /
    ``max_sk`` of SEM-015), also for varlen and paged; ``batch`` is the
    sequence and ``query`` the position in it. The row index widens to i64 at
    ``* seqlen_q``: on varlen batches ``num_seqs * Hq * max_sq`` outgrows i32
    while the tokens do not (the launch bounds ``num_seqs * Hq`` by i32).
    """
    row = b.add(b.mul(batch, num_heads), head)
    row = b.mul(b.zext(row, I64), b.zext(seqlen_q, I64))
    row = b.add(row, b.zext(query, I64))
    return dropout_row_counter(
        b, offset_lo=st.offset_lo, offset_hi=st.offset_hi, row=row, max_sk=seqlen_kv
    )


def dropout_tile_counter(b, row_ctr, tile_key0, slot_key):
    """Counter of this lane's slot 0 in the KV tile starting at key ``tile_key0``:
    the base every run of the tile adds to, so it is computed once per tile.

    Runs add their key's distance from slot 0, which a layout whose lanes differ
    by a fixed key offset reduces to a constant.
    """
    k4 = b.lshr(b.add(tile_key0, slot_key(0)), b.const_i32(2))
    return philox_counter_add(b, row_ctr[0], row_ctr[1], k4)


def _run_counter(b, tile_ctr, *, nsub, g, slot_key, sub_keys):
    """Counter of the call of run ``(nsub, g)``: slots ``4g .. 4g + 3`` of the
    ``sub_keys``-key sub-tile ``nsub``."""
    if nsub == 0 and g == 0:
        return tile_ctr
    dist = b.add(
        b.const_i32(nsub * sub_keys),
        b.sub(slot_key(KEYS_PER_CALL * g), slot_key(0)),
    )
    k4 = b.lshr(dist, b.const_i32(2))
    return philox_counter_add(b, tile_ctr[0], tile_ctr[1], k4)


def dropout_keep_run(b, st: DropoutState, tile_ctr, *, nsub, g, slot_key, sub_keys):
    """Keep predicates of slots ``4g .. 4g + 3`` of sub-tile ``nsub``."""
    c_lo, c_hi = _run_counter(
        b, tile_ctr, nsub=nsub, g=g, slot_key=slot_key, sub_keys=sub_keys
    )
    words = dropout_words(
        b,
        seed_lo=st.seed_lo,
        seed_hi=st.seed_hi,
        ctr_lo=c_lo,
        ctr_hi=c_hi,
        xor3=st.xor3,
        mad64=st.mad64,
    )
    return [dropout_keep(b, w, st.threshold) for w in words]


def apply_dropout_tile(
    b, st: DropoutState, row_ctr, p, *, tile_key0, slot_key, sub_keys
):
    """Zero the dropped entries of one KV tile's P (``p[nsub][slot]``).

    ``slot_key(slot)`` is the key a slot holds within its ``sub_keys``-key
    sub-tile (the C layout's row of S^T). Masked and padded keys already hold P = 0, so they need no case. Returns a new ``p``;
    the scale stays out (folded into ``1 / l``).
    """
    zero = b.const_f32(0.0)
    tile_ctr = dropout_tile_counter(b, row_ctr, tile_key0, slot_key)
    out = []
    for nsub, sub in enumerate(p):
        sub_out = list(sub)
        for g in range(len(sub) // KEYS_PER_CALL):
            keep = dropout_keep_run(
                b, st, tile_ctr, nsub=nsub, g=g, slot_key=slot_key, sub_keys=sub_keys
            )
            for w, k in enumerate(keep):
                slot = g * KEYS_PER_CALL + w
                sub_out[slot] = b.select(k, sub[slot], zero)
        out.append(sub_out)
    return out


def dropout_signature(sig, *, extents: bool = False):
    """Append the dropout params (with ``extents``, also
    :data:`DROPOUT_EXTENT_PARAMS`) to a ``SignatureBuilder`` (ABI order)."""
    for name, ty in DROPOUT_PARAMS + (DROPOUT_EXTENT_PARAMS if extents else ()):
        sig = sig.ptr(name, "i64") if ty == "ptr" else sig.scalar(name, ty)
    return sig


def _require_q_device(name: str, info, q) -> None:
    from rocke.runtime.device_array import array_info

    if info.device is None:
        raise ValueError(f"{name} must be in device memory")
    q_device = array_info(q).device
    if info.device != q_device:
        raise ValueError(
            f"{name} must be on the same device as q, got device {info.device} "
            f"and {q_device}"
        )


def _seed_or_offset(name: str, value, q) -> tuple[object, int]:
    """``(pointer, value)`` kernargs of one of seed / offset.

    An integer (as u64 or i64) goes by value; an array (``DeviceArray`` or
    torch tensor) of one int64 element on ``q``'s device is read by the kernel.
    """
    import numpy as np

    from rocke.runtime.device_array import array_info

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an int or a device int64 array, got bool")
    if isinstance(value, numbers.Integral):
        value = int(value)
        if not -(1 << 63) <= value < (1 << 64):
            raise ValueError(f"{name}={value} does not fit 64 bits")
        return None, value - (1 << 64) if value >= (1 << 63) else value
    info = array_info(value)
    if info.dtype != "i64" or info.numel != 1:
        raise ValueError(
            f"{name} must be an int64 array of one element, got {info.dtype} "
            f"of shape {info.shape}"
        )
    _require_q_device(name, info, q)
    return value, 0


def dropout_mask_shape(problem_or_spec) -> tuple:
    """The SEM-015 mask extents ``(B, Hq, max_sq, max_sk)`` of a unified
    problem or a dense spec; the dump and the counters must use the same."""
    p = problem_or_spec
    if hasattr(p, "num_seqs"):
        return (p.num_seqs, p.num_query_heads, p.max_seqlen_q, p.max_seqlen_k)
    return (p.batch, p.num_query_heads, p.seqlen_q, p.seqlen_kv)


def dropout_launch_args(
    enabled: bool,
    *,
    dropout_seed,
    dropout_offset,
    dropout_p,
    q,
    mask_shape,
    extents: bool = False,
) -> dict:
    """Kernargs of the dropout params, or ``{}`` when the spec has dropout off.

    ``dropout_seed`` / ``dropout_offset``: an ``int`` each, or a device int64
    array of one element on ``q``'s device (see :func:`_seed_or_offset`);
    ``dropout_p`` in ``(0, 1)``. ``mask_shape`` is the mask's
    ``(B, Hq, max_sq, max_sk)``; ``extents`` adds its last two as
    :data:`DROPOUT_EXTENT_PARAMS`. Inputs that disagree with the spec raise
    rather than launch a kernel whose ABI has (or lacks) the dropout params.
    """
    from rocke.numeric.philox_dropout import dropout_scale, dropout_threshold

    named = (
        ("dropout_seed", dropout_seed),
        ("dropout_offset", dropout_offset),
        ("dropout_p", dropout_p),
    )
    given = [n for n, v in named if v is not None]
    if not enabled:
        if given:
            raise ValueError(f"{', '.join(given)} provided but dropout is off")
        return {}
    if len(given) != 3:
        raise ValueError("dropout requires dropout_seed, dropout_offset and dropout_p")
    # float() would also take a str, bytes or bool.
    if isinstance(dropout_p, bool) or not isinstance(dropout_p, numbers.Real):
        raise TypeError(
            f"dropout_p must be a real number, got {type(dropout_p).__name__}"
        )
    p = float(dropout_p)
    # p = 0 is no dropout: the dispatch picks a kernel without it.
    if not 0.0 < p < 1.0:
        raise ValueError(f"dropout_p must be in (0, 1), got {p}")
    batch, heads, max_sq, max_sk = (int(n) for n in mask_shape)
    # The kernel forms batch * Hq + head in signed i32 and each row's counter
    # base in signed i64.
    if batch * heads >= 1 << 31:
        raise ValueError(
            f"dropout mask {tuple(mask_shape)} has B * Hq past 2**31, beyond the "
            "kernel's i32 row arithmetic"
        )
    if batch * heads * max_sq * -(-max_sk // 4) >= 1 << 63:
        raise ValueError(
            f"dropout mask {tuple(mask_shape)} needs counters past 2**63, beyond "
            "the kernel's i64 row arithmetic"
        )
    seed_ptr, seed = _seed_or_offset("dropout_seed", dropout_seed, q)
    offset_ptr, offset = _seed_or_offset("dropout_offset", dropout_offset, q)
    args = {
        "dropout_seed_ptr": seed_ptr,
        "dropout_offset_ptr": offset_ptr,
        "dropout_seed": seed,
        "dropout_offset": offset,
        "dropout_threshold": dropout_threshold(p),
        "dropout_scale": dropout_scale(p),
    }
    if extents:
        args.update(zip((n for n, _ty in DROPOUT_EXTENT_PARAMS), (max_sq, max_sk)))
    return args


# ----- Explicit mask -------------------------------------------------------

#: The mask's element type (hipDNN passes FLOAT). The kernel's loads and the
#: launch checks derive from it; the scale stays f32 whatever the mask holds.
DROPOUT_MASK_DTYPE = "fp32"
_MASK_TYPE = dtype_to_ir_type(DROPOUT_MASK_DTYPE)
_MASK_BYTES = type_bytes(_MASK_TYPE)

# Kernel params, in ABI order; ``ptr:<elem>`` is a global pointer. Strides are
# elements, 0 on a broadcast batch or head dim; the key stride is 1. The scale
# comes by value or from device memory as seed and offset do.
DROPOUT_MASK_PARAMS = (
    ("dropout_mask", f"ptr:{_MASK_TYPE.name}"),
    ("dropout_mask_stride_b", "i64"),
    ("dropout_mask_stride_h", "i64"),
    ("dropout_mask_stride_q", "i64"),
    ("dropout_scale_ptr", "ptr:f32"),
    ("dropout_scale", "f32"),
)


@dataclass(frozen=True)
class DropoutMaskState:
    """The explicit-mask state a body reads once per CTA."""

    mask: object
    stride_b: object
    stride_h: object
    stride_q: object
    scale: object


def declare_dropout_mask_params(b) -> DropoutMaskState:
    """Declare the params of :data:`DROPOUT_MASK_PARAMS` and resolve the scale."""
    mask = b.param(
        "dropout_mask",
        PtrType(_MASK_TYPE, "global"),
        noalias=True,
        readonly=True,
        align=_MASK_BYTES,
    )
    strides = [
        b.param(name, I64)
        for name in (
            "dropout_mask_stride_b",
            "dropout_mask_stride_h",
            "dropout_mask_stride_q",
        )
    ]
    scale_ptr = b.param(
        "dropout_scale_ptr",
        PtrType(F32, "global"),
        noalias=True,
        readonly=True,
        align=4,
    )
    scale_val = b.param("dropout_scale", F32)
    return DropoutMaskState(
        mask,
        *strides,
        scale=_value_or_load(b, scale_ptr, scale_val, F32, align=4),
    )


def dropout_mask_row_offset(b, st: DropoutMaskState, *, batch, head, query, seqlen_q):
    """Element offset (i64) of key 0 of mask row ``(batch, head, query)``; hoist
    per work item. Positions are as :func:`dropout_query_counter`'s.

    The query clamps to ``seqlen_q - 1``: padded rows of a partial query block
    compute P they never store, and clamped they read a real row instead of
    past the tensor.
    """
    query = b.smin(query, b.sub(seqlen_q, b.const_i32(1)))
    off = b.mul(b.zext(batch, I64), st.stride_b)
    off = b.add(off, b.mul(b.zext(head, I64), st.stride_h))
    return b.add(off, b.mul(b.zext(query, I64), st.stride_q))


def dropout_mask_row(b, st: DropoutMaskState, **row):
    """Pointer to key 0 of a mask row; keys index it in i32."""
    off = dropout_mask_row_offset(b, st, **row)
    return b.global_ptr_add(st.mask, b.mul(off, b.const_i64(_MASK_BYTES)))


def load_dropout_mask_tile(
    b, row, *, nsub, slots, tile_key0, slot_key, sub_keys, seqlen_kv
):
    """One KV tile's mask values as f32, ``m[nsub][slot]`` (the layout of ``p``
    in :func:`apply_dropout_tile`; ``slot_key`` and ``sub_keys`` as there).

    A tile inside ``seqlen_kv`` takes one vector load per four-key run; the
    tile that crosses it loads key by key, those past it read as 0 (their P is
    0 already; the guard keeps the read inside the row). Rows start at any
    element, so the vector loads claim only element alignment.
    """
    run_keys = [
        [
            b.add(
                b.add(tile_key0, b.const_i32(n * sub_keys)),
                slot_key(KEYS_PER_CALL * g),
            )
            for g in range(slots // KEYS_PER_CALL)
        ]
        for n in range(nsub)
    ]
    inside = b.cmp_le(b.add(tile_key0, b.const_i32(nsub * sub_keys)), seqlen_kv)
    branch = b.scf_if_else(inside, result_types=[F32] * (nsub * slots))
    with branch as (then_ctx, else_ctx):
        with then_ctx:
            vals = []
            for keys in run_keys:
                for key in keys:
                    run = b.global_load_vN(
                        row, key, _MASK_TYPE, align=_MASK_BYTES, n=KEYS_PER_CALL
                    )
                    vals += [
                        b.cast_to_f32(b.vec_extract(run, w))
                        for w in range(KEYS_PER_CALL)
                    ]
            b.scf_yield(*vals)
        with else_ctx:
            zero, key_zero = b.const_f32(0.0), b.const_i32(0)
            vals = []
            for keys in run_keys:
                for key0 in keys:
                    for w in range(KEYS_PER_CALL):
                        key = b.add(key0, b.const_i32(w))
                        inside_key = b.cmp_lt(key, seqlen_kv)
                        safe = b.select(inside_key, key, key_zero)
                        m = b.global_load(row, safe, _MASK_TYPE, align=_MASK_BYTES)
                        vals.append(b.select(inside_key, b.cast_to_f32(m), zero))
            b.scf_yield(*vals)
    flat = list(branch.results)
    return [flat[n * slots : (n + 1) * slots] for n in range(nsub)]


def load_dropout_mask_slots(b, rows, *, nsub, tile_key0, lane_key, sub_keys, seqlen_kv):
    """One KV tile's mask values as f32, ``m[nsub][slot]``, for a layout whose
    slots hold one key of different rows: slot ``s`` of sub-tile ``n`` is key
    ``tile_key0 + n * sub_keys + lane_key`` of the row at ``rows[s]``
    (:func:`dropout_mask_row` pointers).

    Each slot is one load; lanes that hold consecutive keys make it coalesce.
    The tile guard is :func:`load_dropout_mask_tile`'s.
    """
    keys = [
        b.add(b.add(tile_key0, b.const_i32(n * sub_keys)), lane_key)
        for n in range(nsub)
    ]
    inside = b.cmp_le(b.add(tile_key0, b.const_i32(nsub * sub_keys)), seqlen_kv)
    branch = b.scf_if_else(inside, result_types=[F32] * (nsub * len(rows)))
    with branch as (then_ctx, else_ctx):
        with then_ctx:
            vals = [
                b.cast_to_f32(b.global_load(row, key, _MASK_TYPE, align=_MASK_BYTES))
                for key in keys
                for row in rows
            ]
            b.scf_yield(*vals)
        with else_ctx:
            zero, key_zero = b.const_f32(0.0), b.const_i32(0)
            vals = []
            for key in keys:
                inside_key = b.cmp_lt(key, seqlen_kv)
                safe = b.select(inside_key, key, key_zero)
                for row in rows:
                    m = b.global_load(row, safe, _MASK_TYPE, align=_MASK_BYTES)
                    vals.append(b.select(inside_key, b.cast_to_f32(m), zero))
            b.scf_yield(*vals)
    flat = list(branch.results)
    return [flat[n * len(rows) : (n + 1) * len(rows)] for n in range(nsub)]


def dropout_mask_mul(b, p, m):
    """Every kernel's one product of P and its mask value, so a change to
    how a mask value meets P is made here once."""
    return b.fmul(p, m)


def apply_dropout_mask_tile(b, row, p, *, tile_key0, slot_key, sub_keys, seqlen_kv):
    """Multiply one KV tile's P (``p[nsub][slot]``) by the mask; the scale stays
    out (folded into ``1 / l``)."""
    m = load_dropout_mask_tile(
        b,
        row,
        nsub=len(p),
        slots=len(p[0]),
        tile_key0=tile_key0,
        slot_key=slot_key,
        sub_keys=sub_keys,
        seqlen_kv=seqlen_kv,
    )
    return [
        [dropout_mask_mul(b, pv, mv) for pv, mv in zip(sub, msub)]
        for sub, msub in zip(p, m)
    ]


def dropout_mask_signature(sig):
    """Append the explicit-mask params to a ``SignatureBuilder`` (ABI order)."""
    for name, ty in DROPOUT_MASK_PARAMS:
        if ty.startswith("ptr:"):
            sig = sig.ptr(name, ty[len("ptr:") :])
        else:
            sig = sig.scalar(name, ty)
    return sig


def _dropout_scale_arg(value, q) -> tuple[object, float]:
    """``(pointer, value)`` kernargs of the scale: a real number by value, or a
    device float32 array of one element on ``q``'s device."""
    import numpy as np

    from rocke.runtime.device_array import array_info

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(
            "dropout_scale must be a float or a device float32 array, got bool"
        )
    if isinstance(value, numbers.Real):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"dropout_scale must be finite, got {value}")
        return None, value
    info = array_info(value)
    if info.dtype != "fp32" or info.numel != 1:
        raise ValueError(
            f"dropout_scale must be a float32 array of one element, got {info.dtype} "
            f"of shape {info.shape}"
        )
    _require_q_device("dropout_scale", info, q)
    return value, 0.0


def dropout_mask_launch_args(
    enabled: bool, *, dropout_mask, dropout_scale, q, mask_shape
) -> dict:
    """Kernargs of the explicit-mask params, or ``{}`` when the spec has it off.

    ``dropout_mask``: a :data:`DROPOUT_MASK_DTYPE` device array on ``q``'s
    device of shape ``[B|1, Hq|1, max_sq, max_sk]`` with key stride 1, where
    ``mask_shape`` is ``(B, Hq, max_sq, max_sk)``; a batch or head extent of 1
    broadcasts. Every element must be finite, also where causal or a window
    removes the key: the kernels multiply a visited tile's P (0 there) by the
    mask, so a non-finite value turns its row of O into NaN, whereas hipDNN's
    reference never reads those elements. ``dropout_scale``: see
    :func:`_dropout_scale_arg`. Inputs that disagree with the spec raise rather
    than launch a kernel whose ABI has (or lacks) the mask params.
    """
    from rocke.runtime.device_array import array_info, strided_extent

    named = (("dropout_mask", dropout_mask), ("dropout_scale", dropout_scale))
    given = [n for n, v in named if v is not None]
    if not enabled:
        if given:
            raise ValueError(f"{', '.join(given)} provided but the dropout mask is off")
        return {}
    if len(given) != 2:
        raise ValueError("the dropout mask requires dropout_mask and dropout_scale")
    info = array_info(dropout_mask)
    if info.dtype != DROPOUT_MASK_DTYPE:
        raise ValueError(
            f"dropout_mask must have dtype {DROPOUT_MASK_DTYPE}, got {info.dtype}"
        )
    batch, heads, max_sq, max_sk = (int(n) for n in mask_shape)
    shape = info.shape
    if (
        len(shape) != 4
        or shape[0] not in (1, batch)
        or shape[1] not in (1, heads)
        or shape[2:] != (max_sq, max_sk)
    ):
        raise ValueError(
            f"dropout_mask shape {shape} is not [B|1, Hq|1, max_sq, max_sk] of "
            f"{tuple(mask_shape)}"
        )
    if max_sk > 1 and info.strides[3] != 1:
        raise ValueError(f"dropout_mask must have key stride 1, got {info.strides[3]}")
    _require_q_device("dropout_mask", info, q)
    # The kernel forms each row's byte offset in signed i64.
    if strided_extent(shape, info.strides) * info.element_size >= 1 << 63:
        raise ValueError(
            f"dropout_mask {shape} with strides {info.strides} reaches past 2**63 "
            "bytes, beyond the kernel's i64 row arithmetic"
        )
    stride_b, stride_h, stride_q = (
        0 if n == 1 else int(s) for n, s in zip(shape[:3], info.strides[:3])
    )
    scale_ptr, scale = _dropout_scale_arg(dropout_scale, q)
    return {
        "dropout_mask": dropout_mask,
        "dropout_mask_stride_b": stride_b,
        "dropout_mask_stride_h": stride_h,
        "dropout_mask_stride_q": stride_q,
        "dropout_scale_ptr": scale_ptr,
        "dropout_scale": scale,
    }


# Kernargs that may hold a device array the kernel reads, by the name the
# caller passed it under.
_DROPOUT_INPUT_ARRAYS = {
    "dropout_seed_ptr": "dropout_seed",
    "dropout_offset_ptr": "dropout_offset",
    "dropout_mask": "dropout_mask",
    "dropout_scale_ptr": "dropout_scale",
}


def refuse_dropout_input_aliasing(drop_vals: dict, **outputs) -> None:
    """Refuse a launch whose outputs (name -> array, ``None`` skipped) share
    bytes with a dropout input array of ``drop_vals``
    (:func:`dropout_launch_args` / :func:`dropout_mask_launch_args`): the
    kernel writes them while other workgroups still read the seed, offset,
    mask or scale."""
    inputs = {
        name: drop_vals.get(kernarg) for kernarg, name in _DROPOUT_INPUT_ARRAYS.items()
    }
    for name, out in outputs.items():
        if out is not None:
            refuse_output_aliasing(name, out, inputs)


# ----- Body blocks shared by several kernels --------------------------------


def tiled_dropout_counters(
    b, st: DropoutState, in_warp_rows, *, wave_row_base, batch, num_heads, **coords
):
    """Row counters of a tiled 2D body, once per CTA: one per in-warp row of
    ``in_warp_rows`` (the arch's lane map), against the declared extents.
    ``coords``: :func:`dropout_row_coords`'s."""
    rows = []
    for in_warp in in_warp_rows:
        head, query = dropout_row_coords(b, b.add(wave_row_base, in_warp), **coords)
        rows.append(
            dropout_query_counter(
                b,
                st,
                batch=batch,
                head=head,
                query=query,
                num_heads=num_heads,
                seqlen_q=st.max_seqlen_q,
                seqlen_kv=st.max_seqlen_k,
            )
        )
    return rows


def tiled_dropout_mask_rows(
    b, st: DropoutMaskState, in_warp_rows, *, wave_row_base, batch, seqlen_q, **coords
):
    """Mask row pointers of a tiled 2D body, as :func:`tiled_dropout_counters`.
    Positions are the sequence's, so its query length bounds the query."""
    rows = []
    for in_warp in in_warp_rows:
        head, query = dropout_row_coords(b, b.add(wave_row_base, in_warp), **coords)
        rows.append(
            dropout_mask_row(
                b, st, batch=batch, head=head, query=query, seqlen_q=seqlen_q
            )
        )
    return rows


def apply_tiled_dropout(
    b, drop, dmask, drop_rows, dmask_rows, tiles, tile_keys, *, seqlen_kv, **tile
):
    """The active form on the P tiles of a body with one row per lane (row 0 of
    ``drop_rows`` / ``dmask_rows``); tile ``i`` starts at key ``tile_keys[i]``.
    ``tile``: ``slot_key`` and ``sub_keys`` of the tile helpers."""
    if drop is not None:
        tiles = [
            apply_dropout_tile(b, drop, drop_rows[0], p, tile_key0=key0, **tile)
            for p, key0 in zip(tiles, tile_keys)
        ]
    if dmask is not None:
        tiles = [
            apply_dropout_mask_tile(
                b, dmask_rows[0], p, tile_key0=key0, seqlen_kv=seqlen_kv, **tile
            )
            for p, key0 in zip(tiles, tile_keys)
        ]
    return tiles


def pv_a_operand_row(b, lane_col, atom: int):
    """In-warp P row of a lane's 16x16 PV A operand in atom ``atom`` (tiled 2D).
    The PV loads and the keep flags share it, so each flag lands on its element."""
    return b.add(b.const_i32(atom * 16), lane_col)


def pv_a_operand_key(b, lane_rg, pv_k_step: int, slot: int):
    """Key, within its PV K step, of slot ``slot`` of a lane's 16x16 A operand."""
    key0 = b.mul(lane_rg, b.const_i32(pv_k_step // 4))
    return key0 if slot == 0 else b.add(key0, b.const_i32(slot))


def pv_a_keep_flags(
    b, st: DropoutState, rows, *, tile_key0, slot_key, k_iters, pv_k_step
):
    """Keep flags of each ``(k, atom)`` PV A operand of a tiled 2D body, drawn
    once per KV tile and shared by the N tiles; ``rows``: one counter per atom."""
    keep = {}
    run = dict(slot_key=slot_key, sub_keys=pv_k_step)
    for atom, row_ctr in enumerate(rows):
        tile_ctr = dropout_tile_counter(b, row_ctr, tile_key0, slot_key)
        for k in range(k_iters):
            keep[k, atom] = [
                flag
                for g in range(pv_k_step // 16)
                for flag in dropout_keep_run(b, st, tile_ctr, nsub=k, g=g, **run)
            ]
    return keep


def dropout_select_vec(b, vec, keep, dtype):
    """``vec`` with the elements whose flag in ``keep`` is false zeroed."""
    zero = b.cast_f32_to(b.const_f32(0.0), dtype)
    return b.vec_pack(
        [b.select(f, b.vec_extract(vec, e), zero) for e, f in enumerate(keep)], dtype
    )


def dense_dropout_hook(
    b,
    drop,
    dmask,
    *,
    batch,
    head,
    query,
    num_heads,
    seqlen_q,
    seqlen_kv,
    tile_keys,
    **tile,
):
    """``with_dropout(p, tile_idx)`` of a dense body with one row per lane: the
    active form on P tile ``tile_idx`` (``tile_keys`` keys each). ``tile``:
    ``slot_key`` and ``sub_keys`` of the tile helpers.

    ``query``, ``num_heads``, ``seqlen_q`` and ``seqlen_kv`` are getters, called
    only by the form that reads them: some emit IR (constants, the query add).
    """
    if drop is not None:
        drop_row = dropout_query_counter(
            b,
            drop,
            batch=batch,
            head=head,
            query=query(),
            num_heads=num_heads(),
            seqlen_q=seqlen_q(),
            seqlen_kv=seqlen_kv(),
        )
    if dmask is not None:
        dmask_row = dropout_mask_row(
            b, dmask, batch=batch, head=head, query=query(), seqlen_q=seqlen_q()
        )

    def with_dropout(p, tile_idx):
        if drop is None and dmask is None:
            return p
        key0 = b.mul(tile_idx, b.const_i32(tile_keys))
        if dmask is not None:
            return apply_dropout_mask_tile(
                b, dmask_row, p, tile_key0=key0, seqlen_kv=seqlen_kv(), **tile
            )
        return apply_dropout_tile(b, drop, drop_row, p, tile_key0=key0, **tile)

    return with_dropout
