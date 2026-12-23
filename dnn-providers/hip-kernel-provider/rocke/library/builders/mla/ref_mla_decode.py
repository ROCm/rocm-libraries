# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Numerical reference for the weight-absorbed MLA decode kernels.

numpy only (torch is optional in this repo). Three levels, one per kernel
boundary, so a failing device test can say which stage is wrong:

* :func:`ref_mla_decode` -- the whole op: ``(out, lse)`` of every batch row.
* :func:`ref_mla_decode_partials` -- what the main kernel of route split writes:
  the per-(batch, split) partial slots, ``O`` normalised by its own ``l``.
  An empty split has ``part_lse = -inf`` and a NaN ``part_o`` (the merge must
  never read it).
* :func:`ref_mla_decode_merge` -- what the merge kernel does with those slots.

Conventions (see :mod:`kernels.mla._mla_decode_common`): ``q`` ``[B, H, 576]``,
the latent KV pool ``kv`` ``[rows, 576]`` (512 nope + 64 rope; ``V`` is its first
512 columns), ``kv_indptr`` ``[B + 1]`` and ``kv_indices`` map batch row ``b`` to
the pool rows ``kv_indices[kv_indptr[b]:kv_indptr[b + 1]]``. ``lse`` is the
natural log of ``sum_t exp(sm_scale * s_t)``; an empty row gives ``out = 0``,
``lse = -inf``. All values are fp32 holding bf16-representable numbers where the
device holds bf16 (:func:`bf16_round`); :func:`bf16_encode` / :func:`bf16_decode`
are the host <-> device storage helpers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from rocke.numeric import storage

from kernels.mla._mla_decode_common import (
    QK_DIM,
    V_DIM,
    split_ranges,
    stream_merge_slots,
    stream_segments,
)

__all__ = [
    "sm_scale_default",
    "bf16_round",
    "bf16_encode",
    "bf16_decode",
    "make_decode_problem",
    "ref_mla_decode",
    "ref_mla_decode_partials",
    "ref_mla_decode_merge",
    "ref_mla_decode_stream",
    "ref_mla_decode_merge_stream",
]


def sm_scale_default() -> float:
    """``1 / sqrt(576)``: the benchmark shapes' softmax scale (an argument everywhere else)."""
    return 1.0 / math.sqrt(QK_DIM)


def bf16_round(x: np.ndarray) -> np.ndarray:
    """``x`` rounded to the nearest bf16 value, as fp32."""
    return storage.round_to(x, "bf16")


def bf16_encode(x: np.ndarray) -> np.ndarray:
    """fp32 -> bf16 bit patterns (uint16), round to nearest even."""
    return storage.encode(x, "bf16")


def bf16_decode(bits: np.ndarray) -> np.ndarray:
    """bf16 bit patterns (uint16) -> fp32."""
    return storage.decode(bits, "bf16")


def make_decode_problem(
    lens: Sequence[int],
    num_heads: int,
    *,
    seed: int = 0,
    pool_rows: int | None = None,
    row_stride: int = QK_DIM,
    shuffle: bool = True,
) -> dict:
    """A random decode problem with bf16-representable inputs.

    ``lens[b]`` is batch row ``b``'s token count. The pool holds
    ``max(sum(lens), pool_rows)`` rows in a random token order (``shuffle``), so
    the ``kv_indices`` gather is exercised; ``row_stride`` (elements, ``>= 576``)
    pads each pool row. Returns the arrays a launch needs: ``q`` ``[B, H, 576]`` and
    ``kv`` ``[rows, row_stride]`` (fp32 holding bf16 values; columns past 576 are
    filled with 1e4 so a kernel that reads them fails loudly), ``kv_indptr``,
    ``kv_indices`` (int32), ``lens``, ``sm_scale``.
    """
    if row_stride < QK_DIM:
        raise ValueError(f"row_stride={row_stride} < {QK_DIM}")
    rng = np.random.default_rng(seed)
    lens = [int(n) for n in lens]
    total = sum(lens)
    rows = max(total, pool_rows or 0)
    q = bf16_round(
        rng.standard_normal((len(lens), num_heads, QK_DIM), dtype=np.float32)
    )
    kv = np.full((rows, row_stride), 1.0e4, dtype=np.float32)
    kv[:, :QK_DIM] = bf16_round(rng.standard_normal((rows, QK_DIM), dtype=np.float32))
    order = (
        rng.permutation(rows).astype(np.int32)
        if shuffle
        else np.arange(rows, dtype=np.int32)
    )
    indptr = np.zeros(len(lens) + 1, dtype=np.int32)
    indptr[1:] = np.cumsum(lens, dtype=np.int64)
    return {
        "q": q,
        "kv": kv,
        "kv_indptr": indptr,
        "kv_indices": order[:total].copy(),
        "lens": lens,
        "sm_scale": np.float32(sm_scale_default()),
    }


def _batch_rows(kv_indptr, kv_indices, b: int) -> np.ndarray:
    return np.asarray(
        kv_indices[int(kv_indptr[b]) : int(kv_indptr[b + 1])], dtype=np.int64
    )


def _attend(
    q_b: np.ndarray, kv: np.ndarray, rows: np.ndarray, sm_scale: float, dtype
) -> tuple[np.ndarray, np.ndarray]:
    """Normalised ``(O [H, 512], lse [H])`` of ``q_b`` over pool ``rows``."""
    num_heads = q_b.shape[0]
    if rows.size == 0:
        return (
            np.zeros((num_heads, V_DIM), dtype=np.float32),
            np.full(num_heads, -np.inf, dtype=np.float32),
        )
    k = kv[rows, :QK_DIM].astype(dtype)
    s = (q_b.astype(dtype) @ k.T) * dtype(sm_scale)  # [H, n]
    m = s.max(axis=1, keepdims=True)
    p = np.exp(s - m)
    ell = p.sum(axis=1, keepdims=True)
    o = (p @ k[:, :V_DIM]) / ell
    lse = (m + np.log(ell))[:, 0]
    return o.astype(np.float32), lse.astype(np.float32)


def ref_mla_decode(
    q: np.ndarray,
    kv: np.ndarray,
    kv_indptr: np.ndarray,
    kv_indices: np.ndarray,
    sm_scale: float,
    *,
    dtype=np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Whole-op reference: ``(out [B, H, 512], lse [B, H])``, fp32."""
    B, H = q.shape[0], q.shape[1]
    out = np.zeros((B, H, V_DIM), dtype=np.float32)
    lse = np.full((B, H), -np.inf, dtype=np.float32)
    for b in range(B):
        out[b], lse[b] = _attend(
            q[b], kv, _batch_rows(kv_indptr, kv_indices, b), float(sm_scale), dtype
        )
    return out, lse


def ref_mla_decode_partials(
    q: np.ndarray,
    kv: np.ndarray,
    kv_indptr: np.ndarray,
    kv_indices: np.ndarray,
    sm_scale: float,
    num_splits: int,
    bn: int,
    *,
    dtype=np.float32,
    partial_dtype: str = "f32",
) -> tuple[np.ndarray, np.ndarray]:
    """Route-split partials: ``part_o [B * S, H, 512]``, ``part_lse [B * S, H]``.

    Slot ``b * S + s`` covers the token range :func:`split_ranges` gives; an empty
    range has ``part_lse = -inf`` and ``part_o = NaN``. ``partial_dtype="bf16"``
    rounds ``part_o`` to bf16 (the kernel's storage), as fp32 values.
    """
    B, H = q.shape[0], q.shape[1]
    lens = [int(kv_indptr[b + 1] - kv_indptr[b]) for b in range(B)]
    ranges = split_ranges(lens, num_splits, bn)
    part_o = np.full((B * num_splits, H, V_DIM), np.nan, dtype=np.float32)
    part_lse = np.full((B * num_splits, H), -np.inf, dtype=np.float32)
    for b in range(B):
        rows = _batch_rows(kv_indptr, kv_indices, b)
        for s, (t0, t1) in enumerate(ranges[b]):
            if t0 == t1:
                continue
            slot = b * num_splits + s
            part_o[slot], part_lse[slot] = _attend(
                q[b], kv, rows[t0:t1], float(sm_scale), dtype
            )
    if partial_dtype == "bf16":
        part_o = bf16_round(part_o)
    return part_o, part_lse


def ref_mla_decode_stream(
    q: np.ndarray,
    kv: np.ndarray,
    kv_indptr: np.ndarray,
    kv_indices: np.ndarray,
    sm_scale: float,
    P: int,
    bn: int,
    *,
    dtype=np.float32,
    partial_dtype: str = "f32",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """What the route-streamk main kernel writes: ``(part_o, part_lse, out, lse)``.

    ``part_o [2P, H, 512]`` / ``part_lse [2P, H]`` hold the partial segments in slot
    ``2 * wg + which`` (unwritten slots: NaN / ``-inf``); ``out [B, H, 512]`` /
    ``lse [B, H]`` hold the rows a workgroup covered whole (including length-0
    rows), NaN elsewhere. ``partial_dtype="bf16"`` rounds ``part_o`` (not ``out``) to bf16.
    """
    B, H = q.shape[0], q.shape[1]
    lens = [int(kv_indptr[b + 1] - kv_indptr[b]) for b in range(B)]
    part_o = np.full((2 * P, H, V_DIM), np.nan, dtype=np.float32)
    part_lse = np.full((2 * P, H), -np.inf, dtype=np.float32)
    out = np.full((B, H, V_DIM), np.nan, dtype=np.float32)
    lse = np.full((B, H), np.nan, dtype=np.float32)
    for segs in stream_segments(lens, P, bn):
        for s in segs:
            rows = _batch_rows(kv_indptr, kv_indices, s.batch)[s.t0 : s.t1]
            o, l = _attend(q[s.batch], kv, rows, float(sm_scale), dtype)
            if s.direct:
                out[s.batch], lse[s.batch] = o, l
            else:
                part_o[s.slot], part_lse[s.slot] = o, l
    if partial_dtype == "bf16":
        part_o = bf16_round(part_o)
    return part_o, part_lse, out, lse


def ref_mla_decode_merge_stream(
    part_o: np.ndarray,
    part_lse: np.ndarray,
    lens: Sequence[int],
    P: int,
    bn: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Route-streamk merge: ``(out, lse)`` of the rows that have partials, NaN elsewhere.

    Row ``b`` merges the slots :func:`stream_merge_slots` gives (the closed-form
    map the merge kernel evaluates), exactly as :func:`ref_mla_decode_merge`
    merges a split row.
    """
    H = part_o.shape[1]
    B = len(lens)
    out = np.full((B, H, V_DIM), np.nan, dtype=np.float32)
    lse = np.full((B, H), np.nan, dtype=np.float32)
    for b, slots in stream_merge_slots(lens, P, bn).items():
        o, l = ref_mla_decode_merge(part_o[slots], part_lse[slots], 1, len(slots))
        out[b], lse[b] = o[0], l[0]
    return out, lse


def ref_mla_decode_merge(
    part_o: np.ndarray, part_lse: np.ndarray, num_batches: int, num_splits: int
) -> tuple[np.ndarray, np.ndarray]:
    """Merge route-split partials: ``(out [B, H, 512], lse [B, H])``, fp32.

    ``out = sum_i w_i O_i / sum_i w_i`` with ``w_i = exp(lse_i - max lse)``; slots
    with ``lse = -inf`` are skipped (their ``part_o`` is never read); a row with
    no live slot gives ``out = 0``, ``lse = -inf``.
    """
    H = part_o.shape[1]
    out = np.zeros((num_batches, H, V_DIM), dtype=np.float64)
    lse = np.full((num_batches, H), -np.inf, dtype=np.float64)
    for b in range(num_batches):
        sl = slice(b * num_splits, (b + 1) * num_splits)
        li = part_lse[sl].astype(np.float64)  # [S, H]
        m = li.max(axis=0)  # [H]
        live = np.isfinite(li)
        has = np.isfinite(m)
        w = np.where(live, np.exp(li - np.where(has, m, 0.0)), 0.0)  # [S, H]
        ell = w.sum(axis=0)
        for s in range(num_splits):
            if live[s].any():
                o = np.where(
                    live[s][:, None], part_o[b * num_splits + s].astype(np.float64), 0.0
                )
                out[b] += w[s][:, None] * o
        safe = np.where(has, ell, 1.0)
        out[b] = np.where(has[:, None], out[b] / safe[:, None], 0.0)
        lse[b] = np.where(has, m + np.log(safe), -np.inf)
    return out.astype(np.float32), lse.astype(np.float32)
