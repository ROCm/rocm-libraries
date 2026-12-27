# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The i32 element-index span guard of the chunkwise KDA / GDN kernels.

Every global element offset those kernels compute is a signed 32-bit integer, so
a tensor with more than ``2**31 - 1`` elements wraps. One function decides it:
:func:`check_i32_index_span` for the host launches (it raises) and
:func:`i32_span_verdict` for a dispatcher's ``support`` (an ``(ok, why)`` pair),
so the two cannot drift.

Pure Python, no numpy and no ``rocke`` imports, so dispatch (request admission)
can use it without pulling in the runtime, and ``builders.common.kda_host``
re-exports it for the host launches.

The gate has no C++ mirror yet: the C++ engine's validators check the kernel
spec, never a launch shape. The hipDNN dispatcher wiring must carry the same
gate, or a request that wraps would be admitted there.
"""

from __future__ import annotations

import operator

__all__ = ["I32_MAX", "check_i32_index_span", "i32_span_verdict"]

#: Signed 32-bit integer maximum; every element offset in the chunkwise KDA /
#: GDN kernels is computed in i32, so any tensor with element count above this
#: bound wraps negative or modulo 2^32.
I32_MAX = (1 << 31) - 1


def _extent(name: str, value, *, minimum: int | None = 0) -> int:
    """``value`` as an exact integer extent of at least ``minimum`` (``None``:
    no bound).

    ``int(...)`` would truncate a float, parse a numeric string and let a
    negative extent form a negative span that passes the ``<= I32_MAX`` test,
    so the guard would report OK for malformed input. ``bool`` is an ``int``
    subclass but never an extent. Raises :class:`ValueError` for all of them,
    so a dispatcher's :func:`i32_span_verdict` refuses rather than crashes.
    """
    if isinstance(value, bool):
        raise ValueError(f"check_i32_index_span: {name} must be an int, got {value!r}")
    try:
        v = operator.index(value)
    except TypeError:
        raise ValueError(
            f"check_i32_index_span: {name} must be an int, got "
            f"{type(value).__name__} {value!r}"
        ) from None
    if minimum is not None and v < minimum:
        raise ValueError(f"check_i32_index_span: {name} must be >= {minimum}, got {v}")
    return v


def check_i32_index_span(
    *,
    head_k: int,
    head_v: int,
    chunk: int,
    batch: int | None = None,
    heads: int | None = None,
    tseq: int | None = None,
    bh: int | None = None,
    nc: int | None = None,
    num_tiles: int | None = None,
    kv_group: int = 1,
) -> int:
    """Reject shapes whose i32 element indices would overflow in the kernel.

    Checks every global tensor span indexed with 32-bit signed arithmetic:

    - Raw token-major ``[B, T, Hk, DK]`` (``q``/``k``/``g``):
      ``batch * tseq * (heads // kv_group) * head_k``
    - Raw token-major ``[B, T, H, DV]`` (``v``/``o``):
      ``batch * tseq * heads * head_v``
    - Flat chunk-packed ``[NT, C * D]`` (inputs, outputs, workspace tiles):
      ``num_tiles * chunk * max(head_k, head_v, chunk)``
    - State ``[BH, DV, DK]`` (``h0``/``ht``):
      ``bh * head_v * head_k``

    ``head_v`` and ``chunk`` are required: pass ``head_v=0`` when the launch
    reads no DV-sized buffer and ``chunk=0`` when it has no packed tiles. Each
    input family must be supplied whole, or a :class:`ValueError` names what
    is missing:

    - raw token-major: ``batch``, ``heads`` and ``tseq`` (``batch``/``heads``
      always travel together);
    - packed tiles (``chunk > 0``): ``num_tiles``, otherwise ``bh`` (or
      ``batch`` + ``heads``) plus ``nc`` or ``tseq``;
    - state (``head_v > 0``): ``bh`` (or ``batch`` + ``heads``).

    Every extent must be an exact non-negative ``int`` (``kv_group`` positive);
    ``bool``, floats, strings and negative values raise :class:`ValueError`.
    With ``chunk > 0``, ``tseq`` must be a whole number of chunks and, when
    ``nc`` is given too, ``nc * chunk == tseq``: a ragged tail would silently
    drop its last chunk.

    Raises :class:`ValueError` if any span exceeds :data:`I32_MAX`
    (``2**31 - 1``), or if the call formed no span at all. Returns the maximum
    element count checked.
    """
    kv_group_i = _extent("kv_group", kv_group, minimum=None)
    if kv_group_i <= 0:
        raise ValueError(f"kv_group must be positive, got {kv_group}")
    dk = _extent("head_k", head_k)
    dv = _extent("head_v", head_v)
    c = _extent("chunk", chunk)
    batch, heads, tseq, bh, nc, num_tiles = (
        None if x is None else _extent(n, x)
        for n, x in (
            ("batch", batch),
            ("heads", heads),
            ("tseq", tseq),
            ("bh", bh),
            ("nc", nc),
            ("num_tiles", num_tiles),
        )
    )

    if (batch is None) != (heads is None):
        missing = "heads" if heads is None else "batch"
        raise ValueError(
            f"check_i32_index_span: batch and heads go together; {missing} is missing"
        )
    if tseq is not None and batch is None and bh is None:
        raise ValueError(
            "check_i32_index_span: tseq given without batch+heads (raw token-major) "
            "or bh (packed tiles); the other half of the family is missing"
        )
    if c > 0 and tseq is not None:
        if tseq % c:
            raise ValueError(
                f"check_i32_index_span: tseq={tseq} is not a multiple of "
                f"chunk={chunk}; the launch would drop the ragged tail chunk"
            )
        if nc is not None and nc * c != tseq:
            raise ValueError(
                f"check_i32_index_span: nc={nc} chunks of {chunk} do not cover "
                f"tseq={tseq}"
            )

    spans: dict[str, int] = {}

    raw_complete = batch is not None and heads is not None and tseq is not None
    if raw_complete:
        b_i, h_i, t_i = batch, heads, tseq
        if h_i % kv_group_i:
            raise ValueError(
                f"check_i32_index_span: heads={h_i} is not a multiple of "
                f"kv_group={kv_group_i}; the GQA gather would read past q/k"
            )
        hk_i = h_i // kv_group_i
        spans["raw q/k"] = b_i * t_i * hk_i * dk
        spans["raw beta/a"] = b_i * t_i * h_i
        if dv > 0:
            spans["raw v/o"] = b_i * t_i * h_i * dv

    bh_eff = bh if bh is not None else (batch * heads if batch is not None else None)

    nt_eff = None
    if num_tiles is not None:
        if c <= 0:
            raise ValueError(
                f"check_i32_index_span: num_tiles={num_tiles} given but chunk={chunk}; "
                "packed tiles need chunk > 0"
            )
        nt_eff = num_tiles
    elif nc is not None:
        if bh_eff is None:
            raise ValueError(
                "check_i32_index_span: nc given without bh (or batch+heads); "
                "packed tiles need the head count"
            )
        if c <= 0:
            raise ValueError(
                f"check_i32_index_span: nc={nc} given but chunk={chunk}; "
                "packed tiles need chunk > 0"
            )
        nt_eff = bh_eff * nc
    elif c > 0 and bh_eff is not None and tseq is not None:
        nt_eff = bh_eff * (tseq // c)

    state_formed = bh_eff is not None and dv > 0
    if c > 0 and nt_eff is None:
        raise ValueError(
            f"check_i32_index_span: chunk={chunk} given but no packed form is "
            "complete (need num_tiles, or bh/batch+heads with nc or tseq); "
            "pass chunk=0 for a launch with no packed tiles"
        )
    if tseq is not None and not raw_complete and nt_eff is None:
        raise ValueError(
            f"check_i32_index_span: tseq={tseq} given but it feeds no span; the raw "
            "token-major family needs batch and heads as well, and the packed form "
            f"needs chunk > 0 (got chunk={chunk}) with bh or batch+heads"
        )

    if nt_eff is not None:
        spans["packed tiles (C*DK)"] = nt_eff * c * dk
        spans["packed tiles (C*C)"] = nt_eff * c * c
        if dv > 0:
            spans["packed v/o (C*DV)"] = nt_eff * c * dv

    if state_formed:
        spans["state (DV*DK)"] = bh_eff * dv * dk

    if not spans:
        raise ValueError(
            "check_i32_index_span: no span formed; supply raw (batch, heads, tseq), "
            "packed (num_tiles, or bh with nc/tseq, and chunk > 0) or state "
            "(bh with head_v > 0) arguments"
        )
    worst_name, worst_elems = max(spans.items(), key=lambda kv: kv[1])
    if worst_elems > I32_MAX:
        raise ValueError(
            f"{worst_name} element span {worst_elems} exceeds signed i32 "
            f"index limit {I32_MAX} (2**31 - 1); kernel addressing would wrap"
        )
    return worst_elems


def i32_span_verdict(
    *,
    batch: int,
    heads: int,
    tseq: int,
    head_k: int,
    head_v: int,
    chunk: int,
    kv_group: int = 1,
) -> tuple[bool, str]:
    """:func:`check_i32_index_span` as a dispatcher's ``(ok, why)`` pair.

    The shape of a request: every raw and packed span the launch forms, and the
    state, so a request admitted here is not refused at launch.
    """
    try:
        check_i32_index_span(
            batch=batch,
            heads=heads,
            tseq=tseq,
            head_k=head_k,
            head_v=head_v,
            chunk=chunk,
            kv_group=kv_group,
        )
    except ValueError as exc:
        return False, str(exc)
    return True, "ok"
