# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Per-output-channel bias for the convolution forward kernels.

A conv + bias forward computes, for every output element,

    y[n, (d,) h, w, g*kpg + k] = round(clamp(acc_fp32 + float(bias[g*kpg + k]),
                                             Act_lo, Act_hi))

with one rounding: the bias is added to the fp32 accumulator, the sum clamped
to ``[Act_lo, Act_hi]`` (``min(max(x, Act_lo), Act_hi)``), both before any
scalar accumulator epilogue and before the conversion to the output dtype.
``(-inf, +inf)`` is no activation, ``(0, +inf)`` ReLU, ``(0, 6)`` ReLU6. A
NaN sum stays NaN under every range, as in the hipDNN reference pointwise
RELU_FWD and torch (the clamp is ``maxnum`` / ``minnum`` plus a select on
``s != s``), emitted as one ``v_med3_f32`` per slot (the bounds normalised once
to ``lo <= hi``) with the NaN select off the hot path (:func:`conv_bias_act_many`).

The bias vector has K (= groups * kpg) entries in the output dtype. A kernel
built with a bias takes the trailing ``Bias`` / ``Bias_bytes`` / ``Act_lo`` /
``Act_hi`` kernargs (:func:`kernels.common.conv_abi.conv_bias_arg_names`) and
reads the bias through a buffer resource sized by ``Bias_bytes``, so a
channel past the end reads 0 -- and ``Bias_bytes`` = 0 is a conv + clamp
without bias on the same kernel. Nothing here is emitted for a kernel without
bias.

The pieces are generic, so every conv family uses the same ones:

* :func:`declare_conv_bias_params` -- the four kernargs, after every other one;
* :func:`conv_bias_signature` -- the same four in a launch signature;
* :func:`conv_bias_rsrc` -- the buffer resource over them;
* :func:`load_conv_bias_f32` -- ``bias[k]`` as an fp32 value;
* :func:`load_conv_bias_vec_f32` -- ``bias[k .. k+n)`` as an ``<n x f32>``
  vector (the direct kernels, which store runs of channels);
* :func:`load_conv_bias_run_f32` -- the same run read one element at a time,
  for a run whose start is not aligned to the vector load;
* :func:`add_conv_bias` -- the bias add and the clamp, at every site that
  adds the bias (scalar or vector);
* :func:`conv_bias_act_many` -- the clamp of several fp32 vectors with one
  NaN probe (a branch) per group of slots, where the vectors are many;
* :func:`add_conv_bias_to_accs` -- the same, one value per fragment column of
  MMA accumulator fragments;
* :func:`load_implicit_gemm_conv_bias` -- the implicit-GEMM forward's bias of
  each of a lane's fragment columns (a kernel may issue it before its K loop);
* :func:`apply_implicit_gemm_conv_bias` -- that load, then the add to the
  accumulator fragments.

The C++ engine mirrors them one for one (``instance_conv_bias.h``,
``rocke_conv_bias_*``), so the two emit the same IR.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from rocke.core.ir import (
    BF16,
    F16,
    F32,
    I32,
    IRBuilder,
    PtrType,
    Type,
    Value,
    VectorType,
)

__all__ = [
    "add_conv_bias",
    "add_conv_bias_to_accs",
    "apply_implicit_gemm_conv_bias",
    "conv_bias_act",
    "conv_bias_act_many",
    "conv_bias_rsrc",
    "conv_bias_signature",
    "declare_conv_bias_params",
    "load_conv_bias_f32",
    "load_conv_bias_run_f32",
    "load_conv_bias_vec_f32",
    "load_implicit_gemm_conv_bias",
]


def declare_conv_bias_params(b: IRBuilder, elem: Type) -> Tuple[Value, Value]:
    """Declare the ``Bias`` pointer (``elem`` = the output dtype), its
    ``Bias_bytes`` size and the ``Act_lo`` / ``Act_hi`` fp32 clamp bounds.
    Call after every other kernarg is declared. Returns the first two;
    :func:`conv_bias_act` finds the bounds by name."""
    bias = b.param(
        "Bias", PtrType(elem, "global"), noalias=True, readonly=True, align=16
    )
    bias_bytes = b.param("Bias_bytes", I32)
    b.param("Act_lo", F32)
    b.param("Act_hi", F32)
    return bias, bias_bytes


def conv_bias_signature(sig, dtype: str):
    """Append the bias kernargs (:func:`declare_conv_bias_params`) to the
    ``SignatureBuilder`` ``sig``; ``dtype`` is the output dtype."""
    return (
        sig.ptr("Bias", dtype)
        .scalar("Bias_bytes", "i32")
        .scalar("Act_lo", "f32")
        .scalar("Act_hi", "f32")
    )


def _conv_bias_act_bounds(b: IRBuilder) -> Tuple[Value, Value]:
    """The clamp bounds as the operands of ``v_med3_f32`` (``lo <= hi``, never NaN),
    equal to ``min(max(s, Act_lo), Act_hi)`` for every non-NaN ``s``: a NaN
    bound is no bound (maxnum / minnum), and ``Act_hi < Act_lo`` is the constant
    ``Act_hi``."""
    lo, hi = b.get_param("Act_lo"), b.get_param("Act_hi")
    lo = b.select(b.fcmp("uno", lo, lo), b.const_f32(float("-inf")), lo)
    hi = b.select(b.fcmp("uno", hi, hi), b.const_f32(float("inf")), hi)
    return b.select(b.fcmp("olt", hi, lo), hi, lo), hi


def _med3_f32(b: IRBuilder, s: Value, lo: Value, hi: Value) -> Value:
    """``min(max(s, lo), hi)`` of an fp32 scalar for ``lo <= hi`` (from
    :func:`_conv_bias_act_bounds`) in one ``v_med3_f32``; a NaN ``s`` is
    dropped by the median (it gives ``lo``)."""
    return b.inline_asm(
        "v_med3_f32 $0, $1, $2, $3",
        "=v,v,v,v",
        [s, lo, hi],
        F32,
        sideeffect=False,
    )


def _conv_bias_act_f32(b: IRBuilder, s: Value, lo: Value, hi: Value) -> Value:
    """:func:`_med3_f32` with a NaN ``s`` put back by a select on ``s != s``."""
    return b.select(b.fcmp("uno", s, s), s, _med3_f32(b, s, lo, hi))


def conv_bias_act(b: IRBuilder, v: Value) -> Value:
    """``min(max(v, Act_lo), Act_hi)`` for an fp32 scalar or each slot of an
    fp32 vector, a NaN slot left NaN; the bounds are the kernel's ``Act_lo`` /
    ``Act_hi``."""
    lo, hi = _conv_bias_act_bounds(b)
    if isinstance(v.type, VectorType):
        return b.vec_pack(
            [
                _conv_bias_act_f32(b, b.vec_extract(v, i), lo, hi)
                for i in range(v.type.count)
            ],
            F32,
        )
    return _conv_bias_act_f32(b, v, lo, hi)


# Slots per NaN-probe group of conv_bias_act_many: the branch yields a group's
# slots as new values, so a larger group holds more registers at its join.
_NAN_GROUP_SLOTS = 32
# Fewest slots a group needs for its branch to pay: the probe and the branch are
# a fixed latency, the saved selects scale with the slots.
_NAN_BRANCH_MIN_SLOTS = 16


def conv_bias_act_many(b: IRBuilder, vals: Sequence[Value]) -> List[Value]:
    """:func:`conv_bias_act` of each fp32 vector of ``vals``, with the NaN fixup
    off the hot path: every slot is clamped by one ``v_med3_f32``, and the
    per-slot NaN select runs only in a branch taken when the sum of the slots
    of its group (consecutive vectors, about ``_NAN_GROUP_SLOTS`` slots) is
    NaN. A NaN slot makes that sum NaN, so a clear sum proves there is none (a
    NaN sum with no NaN slot, inf + -inf, takes the branch and the select keeps
    every slot as it is)."""
    out: List[Value] = []
    group: List[Value] = []
    for v in vals:
        if group and sum(g.type.count for g in group) + v.type.count > _NAN_GROUP_SLOTS:
            out += _conv_bias_act_group(b, group)
            group = []
        group.append(v)
    return out + _conv_bias_act_group(b, group)


def _conv_bias_act_group(b: IRBuilder, vals: Sequence[Value]) -> List[Value]:
    if sum(v.type.count for v in vals) < _NAN_BRANCH_MIN_SLOTS:
        return [conv_bias_act(b, v) for v in vals]
    lo, hi = _conv_bias_act_bounds(b)
    slots = [[b.vec_extract(v, i) for i in range(v.type.count)] for v in vals]
    flat = [s for row in slots for s in row]
    # A balanced tree of pair sums: the probe is a short dependency chain.
    level = [
        b.vec_pack([flat[j], flat[j + 1]], F32) for j in range(0, len(flat) - 1, 2)
    ]
    while len(level) > 1:
        nxt = [b.fadd(level[j], level[j + 1]) for j in range(0, len(level) - 1, 2)]
        level = nxt + level[len(level) - len(level) % 2 :]
    total = b.fadd(b.vec_extract(level[0], 0), b.vec_extract(level[0], 1))
    if len(flat) % 2:
        total = b.fadd(total, flat[-1])
    branch = b.scf_if_else(
        b.fcmp("uno", total, total), result_types=[v.type for v in vals]
    )
    with branch as (then_ctx, else_ctx):
        with then_ctx:
            # side effect: keeps the branch from being flattened into selects
            b.inline_asm("", "", [], None)
            b.scf_yield(
                *[
                    b.vec_pack([_conv_bias_act_f32(b, s, lo, hi) for s in row], F32)
                    for row in slots
                ]
            )
        with else_ctx:
            b.scf_yield(
                *[
                    b.vec_pack([_med3_f32(b, s, lo, hi) for s in row], F32)
                    for row in slots
                ]
            )
    return list(branch.results)


def add_conv_bias(b: IRBuilder, acc: Value, bias: Value) -> Value:
    """``acc + bias`` (fp32, scalar or vector of one type), then
    :func:`conv_bias_act`: every bias site goes through here, so the clamp is
    applied exactly where the bias is (never on a split partial)."""
    return conv_bias_act(b, b.fadd(acc, bias))


def conv_bias_rsrc(b: IRBuilder, bias: Value, bias_bytes: Value) -> Value:
    """The buffer resource the bias is read through (out of range reads 0)."""
    return b.buffer_rsrc(bias, bias_bytes)


def _bias_elem_bytes(elem: Type) -> int:
    """Bytes of one bias element: the output dtypes a conv forward stores."""
    if elem == F32:
        return 4
    if elem in (F16, BF16):
        return 2
    raise ValueError(f"conv bias: no {elem} bias (f16, bf16 or f32 only)")


def load_conv_bias_f32(
    b: IRBuilder, rsrc: Value, k: Value, elem: Type, c0: Value
) -> Value:
    """``bias[k]`` (element index ``k``) widened to fp32. ``c0`` is the
    soffset (an i32 zero)."""
    off = b.mul(k, b.const_i32(_bias_elem_bytes(elem)))
    return b.cast_to_f32(b.buffer_load(rsrc, off, c0, elem))


def add_conv_bias_to_accs(
    b: IRBuilder,
    accs: Sequence[Value],
    bias_per_ni: Sequence[Value],
    *,
    mfmas_m: int,
    mfmas_n: int,
) -> List[Value]:
    """Add ``bias_per_ni[ni]`` (an fp32 scalar) to every slot of the
    accumulator fragments ``accs[mi * mfmas_n + ni]`` (:func:`add_conv_bias`).

    Valid when a lane's fragment slots all lie in one output column, which
    holds for every MFMA / WMMA fp32 accumulator layout the conv kernels use
    (the column of a slot is a function of the lane only).
    """
    if len(accs) != mfmas_m * mfmas_n or len(bias_per_ni) != mfmas_n:
        raise ValueError(
            f"add_conv_bias_to_accs: {len(accs)} accs / {len(bias_per_ni)} bias "
            f"values for a {mfmas_m}x{mfmas_n} fragment grid"
        )
    splat = [
        b.vec_pack([v] * accs[ni].type.count, F32) for ni, v in enumerate(bias_per_ni)
    ]
    return conv_bias_act_many(
        b, [b.fadd(acc, splat[i % mfmas_n]) for i, acc in enumerate(accs)]
    )


def load_implicit_gemm_conv_bias(
    b: IRBuilder,
    *,
    op,
    elem: Type,
    bias: Value,
    bias_bytes: Value,
    lane: Value,
    warp_n_idx: Value,
    block_n_off: Value,
    k_out_group_base: Optional[Value],
    mfmas_n: int,
    warp_tile_n: int,
) -> List[Value]:
    """The fp32 bias of each fragment column ``ni`` of a lane in the
    implicit-GEMM forward (``mfmas_n`` values, for :func:`add_conv_bias_to_accs`).

    The output channel of fragment column ``ni`` of a lane is
    ``k_out_group_base + block_n_off + warp_n_idx * mfmas_n * warp_tile_n +
    ni * warp_tile_n + col(lane)``, where ``col`` is the column the MMA op's
    destination layout gives slot 0 of the lane (the same map the direct and
    cshuffle stores scatter by). ``k_out_group_base`` is ``g * kpg`` (or
    ``g * Gm`` under group merging, whose merged run is contiguous in K), None
    when ungrouped. Columns past the group's kpg read a bias the store then
    drops; columns past K read 0.

    Depends on the tile's coordinates only, so a kernel may issue it before its
    K loop: the loads then overlap the loop, and the bias kernargs are not live
    across it.
    """
    rsrc = conv_bias_rsrc(b, bias, bias_bytes)
    c0 = b.const_i32(0)
    _, col = op.dst_layout().coord(b, lane, 0)
    warp_n_off = b.mul(warp_n_idx, b.const_i32(mfmas_n * warp_tile_n))
    k = b.add(b.add(block_n_off, warp_n_off), col)
    if k_out_group_base is not None:
        k = b.add(k_out_group_base, k)
    vals = []
    for ni in range(mfmas_n):
        k_ni = k if ni == 0 else b.add(k, b.const_i32(ni * warp_tile_n))
        vals.append(load_conv_bias_f32(b, rsrc, k_ni, elem, c0))
    return vals


def apply_implicit_gemm_conv_bias(
    b: IRBuilder,
    accs: Sequence[Value],
    *,
    op,
    elem: Type,
    bias: Value,
    bias_bytes: Value,
    lane: Value,
    warp_n_idx: Value,
    block_n_off: Value,
    k_out_group_base: Optional[Value],
    mfmas_m: int,
    mfmas_n: int,
    warp_tile_n: int,
) -> List[Value]:
    """Add the bias to the implicit-GEMM forward's accumulator fragments:
    :func:`load_implicit_gemm_conv_bias` then :func:`add_conv_bias_to_accs`."""
    vals = load_implicit_gemm_conv_bias(
        b,
        op=op,
        elem=elem,
        bias=bias,
        bias_bytes=bias_bytes,
        lane=lane,
        warp_n_idx=warp_n_idx,
        block_n_off=block_n_off,
        k_out_group_base=k_out_group_base,
        mfmas_n=mfmas_n,
        warp_tile_n=warp_tile_n,
    )
    return add_conv_bias_to_accs(b, accs, vals, mfmas_m=mfmas_m, mfmas_n=mfmas_n)


def load_conv_bias_vec_f32(
    b: IRBuilder, rsrc: Value, k: Value, n: int, elem: Type, c0: Value
) -> Value:
    """``bias[k .. k+n)`` widened to an ``<n x f32>`` vector.

    The run is read in loads of at most 16 bytes (one for 16-bit ``elem`` up
    to ``n = 8``), each element widened, then packed. ``k`` is the element
    index of the first channel; ``c0`` is the soffset (an i32 zero). A run
    that ends past ``Bias_bytes`` reads 0 there.
    """
    eb = _bias_elem_bytes(elem)
    per = min(n, 16 // eb)
    if n % per != 0:
        raise ValueError(f"load_conv_bias_vec_f32: {n} elements in loads of {per}")
    off = b.mul(k, b.const_i32(eb))
    comps: List[Value] = []
    for j in range(0, n, per):
        voff = off if j == 0 else b.add(off, b.const_i32(j * eb))
        v = b.buffer_load_vN(rsrc, voff, c0, elem, per)
        comps += [b.cast_to_f32(b.vec_extract(v, i)) for i in range(per)]
    return b.vec_pack(comps, F32)


def load_conv_bias_run_f32(
    b: IRBuilder, rsrc: Value, k: Value, n: int, elem: Type, c0: Value
) -> Value:
    """``bias[k .. k+n)`` as an ``<n x f32>`` vector, one scalar load per
    element (:func:`load_conv_bias_f32`): for a run that may start off the
    alignment of a vector load (a per-group channel count that is not a
    multiple of the run)."""
    comps = [
        load_conv_bias_f32(b, rsrc, k if j == 0 else b.add(k, b.const_i32(j)), elem, c0)
        for j in range(n)
    ]
    return b.vec_pack(comps, F32)
