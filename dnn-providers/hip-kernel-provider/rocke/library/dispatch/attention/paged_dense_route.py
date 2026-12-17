# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Cross-lane default: send an unpinned paged sliding-window prefill to paged dense.

On the measured cohort the dense grid body reading the page cache is faster than
the unified 2D default. The cohort is a box around the measured configurations;
a problem outside it keeps the unified route. The routed result binds the unified
paged operands (see :func:`.bindings.bind_dense_attention_torch`), so callers do
not change their tensors.
"""

from __future__ import annotations

from typing import Optional

from . import gfx942_dense, gfx950_dense
from .common import AttentionMaskType, AttentionRequest

# Candidate per arch: the paged-capable dense grid body.
PAGED_DENSE_ROUTE_CANDIDATE = {
    "gfx942": gfx942_dense.CANDIDATE_NAME,
    "gfx950": gfx950_dense.GFX950_DENSE_VARIANT_BY_SPEC_ID[
        "gfx950_dense_grid"
    ].candidate_name,
}

_MIN_SEQLEN, _MAX_SEQLEN = 512, 16384
_MIN_WINDOW, _MAX_WINDOW = 128, 4096
_MIN_GQA, _MAX_GQA = 4, 16
# gfx942 pages of at most this many rows lose to unified from this length on.
_GFX942_SMALL_PAGE, _GFX942_SMALL_PAGE_SEQLEN = 32, 8192

_UNSERVED_FLAGS = (
    "use_sinks",
    "use_fp8",
    "use_softcap",
    "use_alibi",
    "use_qq_bias",
    "use_attn_bias",
    "emit_lse",
    "runtime_head_dims",
    "dense_q",
    "seqused_q",
    "window_bottom_right",
)


def _unpinned(req: AttentionRequest) -> bool:
    return all(
        str(getattr(req, field, "auto")).strip().lower() in ("auto", "")
        for field in ("algorithm", "spec_id", "tuning_id")
    )


def routes_paged_dense(req: AttentionRequest) -> bool:
    """Whether an unpinned request is in the paged dense cohort.

    The cohort: gfx942 or gfx950; a paged (or unspecified) layout over a paged
    KV cache; one sequence with equal query and key lengths of 512 to 16384;
    top-left causal with a sliding window of 128 to 4096; bf16 or fp16; head
    size 64 or 128; 4 to 16 query heads per KV head; page size 16, 32 or 64; no
    sinks, fp8, softcap, ALiBi, QQ bias, additive bias, LSE output, runtime head
    sizes or query-side options. On gfx942, pages of 16 or 32 rows at 8192 rows
    and beyond stay on unified.
    """
    if req.arch not in PAGED_DENSE_ROUTE_CANDIDATE or not _unpinned(req):
        return False
    layout = req.layout.strip().lower() if isinstance(req.layout, str) else ""
    if layout not in ("auto", "paged") or req.kv_layout != "paged":
        return False
    if any(bool(getattr(req, flag, False)) for flag in _UNSERVED_FLAGS):
        return False
    if (req.window_left, req.window_right, req.diagonal_alignment) != (
        None,
        None,
        None,
    ) or int(req.right_bound) != -1:
        return False
    sq, sk, heads_q, heads_k = (
        int(req.seqlen_q),
        int(req.seqlen_k),
        int(req.nhead_q),
        int(req.nhead_k),
    )
    window, page = int(req.sliding_window), int(req.kv_block_size)
    if not (
        int(req.batch) == 1
        and sq == sk
        and _MIN_SEQLEN <= sq <= _MAX_SEQLEN
        and int(req.mask_type) == AttentionMaskType.TOP_LEFT_CAUSAL
        and _MIN_WINDOW <= window <= _MAX_WINDOW
        and req.dtype in ("bf16", "fp16")
        and int(req.hdim_q) == int(req.hdim_v)
        and int(req.hdim_q) in (64, 128)
        and heads_k > 0
        and heads_q % heads_k == 0
        and _MIN_GQA <= heads_q // heads_k <= _MAX_GQA
        and page in (16, 32, 64)
    ):
        return False
    return not (
        req.arch == "gfx942"
        and page <= _GFX942_SMALL_PAGE
        and sq >= _GFX942_SMALL_PAGE_SEQLEN
    )


def paged_dense_route_candidate(req: AttentionRequest) -> Optional[str]:
    """The dense candidate a cohort request is routed to, else ``None``."""
    return PAGED_DENSE_ROUTE_CANDIDATE[req.arch] if routes_paged_dense(req) else None
