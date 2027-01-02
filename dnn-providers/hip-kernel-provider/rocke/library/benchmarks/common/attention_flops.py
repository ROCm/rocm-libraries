# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Architecture-independent theoretical attention FLOP accounting."""

from __future__ import annotations


def attended_pairs(
    seqlen_q: int,
    seqlen_k: int,
    *,
    causal: bool,
    sliding_window: int = 0,
    right_bound: int = -1,
    align: str = "bottom_right",
) -> int:
    """Return logical query/key pairs under ``align`` (``bottom_right`` or
    ``top_left``) diagonal-band mask semantics.

    ``sliding_window`` (``left``, counting the diagonal; ``0`` = unbounded) and
    ``right_bound`` (``-1`` = unbounded; overridden to ``0`` when ``causal`` is
    true and ``right_bound < 0``) match hipDNN / cuDNN band semantics.
    """
    sq = int(seqlen_q)
    sk = int(seqlen_k)
    window = int(sliding_window)
    right = 0 if (causal and right_bound < 0) else int(right_bound)
    if sq <= 0 or sk <= 0:
        return 0
    if right < 0 and window <= 0:
        return sq * sk
    if align not in ("bottom_right", "top_left"):
        raise ValueError(f"align must be 'bottom_right' or 'top_left', got {align!r}")

    offset = sk - sq if align == "bottom_right" else 0
    total = 0
    for qi in range(sq):
        diag = qi + offset
        last = diag + right if right >= 0 else sk - 1
        last = min(sk - 1, max(-1, last))
        first = max(0, diag - window + 1) if window > 0 else 0
        if last >= first:
            total += last - first + 1
    return total


def attention_flops(
    batch: int,
    nhead_q: int,
    head_size: int,
    seqlen_q: int,
    seqlen_k: int,
    *,
    causal: bool,
    sliding_window: int = 0,
) -> float:
    """Count QK^T and PV as ``4 * B * Hq * D * attended_pairs``."""
    pairs = attended_pairs(
        seqlen_q,
        seqlen_k,
        causal=causal,
        sliding_window=sliding_window,
    )
    return 4.0 * int(batch) * int(nhead_q) * int(head_size) * float(pairs)
