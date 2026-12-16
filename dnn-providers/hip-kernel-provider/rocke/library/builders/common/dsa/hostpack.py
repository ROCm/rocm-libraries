# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Torch-free numpy inputs, bf16 packing, and the DSA stage-one/stage-two oracles.

This module is the correctness reference for the DSA lightning indexer. It has no
torch dependency (numpy only) so it runs in any environment, and it computes the
scores exactly as the kernel does: bf16-rounded operands, an f32 dot product per
head, a ReLU, a per-query signed weighting, a sum across heads, and a causal mask
that drives future keys to the sentinel.

Layout matches the kernel signature (see
``kernels.common.lightning_indexer.build_lightning_indexer``):

* ``index_q``  [seqlen_q, H_I, D_I]  bf16   -- per-head index-query
* ``index_k``  [seqlen_k, D_I]       bf16   -- shared index-key (no head axis)
* ``w``        [seqlen_q, H_I]       f32    -- per-query signed indexer weights
* scores       [seqlen_q, seqlen_k]  f32    -- stage-one output, stage-two input

Stage two (``ref_topk_select``) consumes that score matrix and produces the
selected-index contract the subset attention gathers against:

* ``topk_idx``   [seqlen_q, k]       i32    -- selected key positions, ascending
* ``topk_count`` [seqlen_q]          i32    -- how many entries are real
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

# Must match kernels.common.lightning_indexer.NEG_INF_SCORE. Kept as a local
# literal so the oracle has no dependency back up into the kernels layer.
NEG_INF_SCORE = -3.0e38


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round an f32 array to bf16 precision, returned as f32 values.

    Round-to-nearest-even on the top 16 bits, matching the truncation the
    hardware bf16 load + f32 promote produces. The kernel loads bf16 and casts
    to f32, so the oracle must score the bf16-rounded operands, not the full-
    precision ones, or the two would disagree by more than the tolerance.
    """
    u = x.astype(np.float32).view(np.uint32)
    # add rounding bias (0x7FFF + LSB of the retained mantissa), then truncate.
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return rounded.view(np.float32)


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Pack an f32 array into the uint16 bf16 bit pattern a launcher uploads."""
    u = x.astype(np.float32).view(np.uint32)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return (rounded >> 16).astype(np.uint16)


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    """Unpack a uint16 bf16 bit pattern back to f32."""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def make_inputs(
    seqlen_q: int,
    n_index_heads: int,
    index_head_dim: int,
    seqlen_k: int,
    *,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Generate a reproducible set of bf16-rounded indexer inputs (as f32)."""
    rng = np.random.default_rng(seed)
    index_q = to_bf16(
        rng.standard_normal((seqlen_q, n_index_heads, index_head_dim), dtype=np.float32)
    )
    index_k = to_bf16(rng.standard_normal((seqlen_k, index_head_dim), dtype=np.float32))
    # Per-query weights w[seqlen_q, H_I], signed (in the model they come out of a
    # linear projection weights_proj(x)). f32 at negligible cost per the dtype plan.
    w = rng.standard_normal((seqlen_q, n_index_heads), dtype=np.float32)
    return {"index_q": index_q, "index_k": index_k, "w": w}


def ref_indexer_scores(
    index_q: np.ndarray,
    index_k: np.ndarray,
    w: np.ndarray,
    q_pos_base: int = 0,
    *,
    neg_inf: float = NEG_INF_SCORE,
) -> np.ndarray:
    """Compute the reference score matrix [seqlen_q, seqlen_k].

    I(t, s) = sum over heads h of  w[t, h] * ReLU( index_q[t, h] . index_k[s] )

    The weight is per query token and head (w shape [seqlen_q, H_I]) and is
    signed. Causal bound: for a query at absolute position ``q_pos_base + t``,
    keys ``s > q_pos_base + t`` are future keys and get the sentinel so top-k
    never selects them.
    """
    qf = to_bf16(index_q).astype(np.float32)
    kf = to_bf16(index_k).astype(np.float32)
    wf = w.astype(np.float32)
    # per-head dot products: [Q, H, D] . [Sk, D] -> [Q, H, Sk]
    dots = np.einsum("qhd,sd->qhs", qf, kf, optimize=True)
    relu = np.maximum(dots, 0.0)
    # per-query weight per head, summed over heads -> [Q, Sk]
    scores = np.einsum("qh,qhs->qs", wf, relu, optimize=True)
    # causal mask
    seqlen_q, seqlen_k = scores.shape
    q_pos = q_pos_base + np.arange(seqlen_q)[:, None]
    s_idx = np.arange(seqlen_k)[None, :]
    scores = np.where(s_idx <= q_pos, scores, neg_inf)
    return scores.astype(np.float32)


@dataclass(frozen=True)
class PackedIndexer:
    """bf16-as-uint16 device buffers plus the f32 reference scores."""

    index_q_bits: np.ndarray  # uint16 [seqlen_q, H_I, D_I]
    index_k_bits: np.ndarray  # uint16 [seqlen_k, D_I]
    w: np.ndarray  # f32 [seqlen_q, H_I]
    q_pos_base: int
    ref_scores: np.ndarray  # f32 [seqlen_q, seqlen_k]


def pack(inputs: Dict[str, np.ndarray], q_pos_base: int = 0) -> PackedIndexer:
    """Round + pack inputs to device layout and precompute the reference scores."""
    return PackedIndexer(
        index_q_bits=f32_to_bf16_bits(inputs["index_q"]),
        index_k_bits=f32_to_bf16_bits(inputs["index_k"]),
        w=inputs["w"].astype(np.float32),
        q_pos_base=q_pos_base,
        ref_scores=ref_indexer_scores(
            inputs["index_q"], inputs["index_k"], inputs["w"], q_pos_base
        ),
    )


# --------------------------------------------------------------------------
# Stage two: top-k selection
# --------------------------------------------------------------------------

# Must match kernels.common.dsa_topk.TOPK_SENTINEL. Kept as a local literal so
# the oracle has no dependency back up into the kernels layer.
# Imported, not re-declared. It is the kernel's ABI constant, and two
# independent -1s with no equality test is how a host mirror drifts from
# the device it mirrors.
from kernels.common.dsa_topk import TOPK_SENTINEL  # noqa: E402,F401


def f32_to_sortable_u32(x: np.ndarray) -> np.ndarray:
    """Map f32 to a uint32 whose unsigned order matches the float order.

    IEEE-754 f32 already orders correctly as a signed magnitude, so one pass
    fixes both halves: a negative (sign bit set) has every bit flipped, which
    reverses its magnitude ordering and sinks it below every positive, and a
    non-negative has only its sign bit set, lifting it above every negative.
    This is what lets the radix passes bucket on raw integer digits.

    Negative zero is normalised away first. ``-0.0`` and ``+0.0`` compare equal
    as floats but have different bit patterns, so mapping them directly would
    rank ``+0.0`` above ``-0.0`` and break the tie differently from the oracle,
    which compares numerically. Adding ``+0.0`` turns ``-0.0`` into ``+0.0`` and
    leaves every other value alone, so equal scores get equal keys and the tie
    falls through to the position-order rule the compaction pass applies.

    NaN is out of contract: indexer scores are finite, and a NaN would already
    have broken the ranking upstream. This mapping mirrors the kernel's key
    exactly, including for NaN, so the test gate reflects what the device does
    rather than a tidied-up version of it.

    That means the gate catches only a positive NaN. The sign bit decides which
    branch below a NaN takes: a positive one keeps its bits and ranks above
    every real score, where :func:`ref_topk_select` sorts on the floats and
    numpy puts any NaN last, so the two disagree and the exact-match gate
    fails. A negative NaN has every bit inverted, ranks below every real score,
    and the oracle also ranks it last, so the two agree and the gate passes
    while the row silently drops a key. Do not describe this stage as a NaN
    detector.
    """
    normalised = x.astype(np.float32) + np.float32(0.0)
    u = normalised.view(np.uint32)
    flip = np.where(
        (u >> np.uint32(31)) != 0, np.uint32(0xFFFFFFFF), np.uint32(0x80000000)
    )
    return (u ^ flip).astype(np.uint32)


def ref_topk_select(
    scores: np.ndarray,
    k: int,
    q_pos_base: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reference top-k selection over a score matrix.

    Returns ``(topk_idx, topk_count)``:

    * ``topk_idx`` is [seqlen_q, k] int32, the selected key positions in
      ascending order, with slots past the count filled with
      :data:`TOPK_SENTINEL`.
    * ``topk_count`` is [seqlen_q] int32, ``min(k, number of causally valid
      keys)``. A query early in the sequence sees fewer than k keys, so it
      selects all of them and reports the shorter count.

    Causality is derived from ``q_pos_base``, matching the kernel: query row
    ``t`` sits at absolute position ``q_pos_base + t`` and may select only key
    positions at or before it. The masked-score sentinel the indexer writes is
    deliberately not consulted, because the indexer's per-head weights are
    signed so a real score can be negative.

    Ties are broken by lowest key position, which is the order the kernel's
    ascending compaction pass produces, so the gate on this stage can be an
    exact index-set match rather than a tolerance.
    """
    scores = np.asarray(scores, dtype=np.float32)
    seqlen_q, seqlen_k = scores.shape
    topk_idx = np.full((seqlen_q, k), TOPK_SENTINEL, dtype=np.int32)
    topk_count = np.zeros(seqlen_q, dtype=np.int32)

    positions = np.arange(seqlen_k, dtype=np.int64)
    for q in range(seqlen_q):
        n_valid = min(seqlen_k, q_pos_base + q + 1)
        if n_valid <= 0:
            continue
        take = min(k, n_valid)
        row = scores[q, :n_valid]
        # Primary key is the last argument: sort by descending score, then by
        # ascending position so an exact tie admits the earlier key.
        order = np.lexsort((positions[:n_valid], -row))
        topk_idx[q, :take] = np.sort(order[:take]).astype(np.int32)
        topk_count[q] = take
    return topk_idx, topk_count
