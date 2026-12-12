# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tailor a spec's backward problem into an :class:`AttentionBwdRequest`.

- Dense and varlen specs without paging become the general request
  (:class:`~kernels.common.attention_bwd_plan.AttnBwdRequest`), the one hipDNN's
  backward node also reaches. Varlen is the packed ``thd`` layout.
- Paged specs become the rocKE-native unified request
  (:class:`~kernels.common.attention_bwd_unified_plan.AttnBwdUnifiedRequest`).

Two conventions differ between the spec and these requests, so this module is
the one place that converts them:

- **Window.** The spec's ``mask.left = L`` keeps ``L`` keys ending at the
  diagonal (hipDNN's meaning). Both backward requests take FlashAttention's
  window, where ``left_bound = W`` keeps ``W + 1`` keys, so they get ``L - 1``
  from :func:`rocke.numeric.sdpa_reference.hipdnn_left_to_window`, the one
  conversion point.
- **Strides.** A request without strides assumes dense BHSD, while the spec's
  default layout is ``bshd``. Every tensor's strides are therefore written
  explicitly. The gradients take their primal's layout: ``dq`` is laid out as
  ``q``, ``dk`` as ``k``, ``dv`` as ``v`` and ``do`` as ``o``.

Nothing is dropped silently. A feature a request type has no field for goes
into ``other_features`` (general request: ``sinks``, ``softcap``), which the
backward predicate declines with ``UNSUPPORTED_FEATURE``; one the spec cannot
place at all raises :class:`SpecError` naming the field.
"""

from __future__ import annotations

import math
from typing import Any

from rocke.numeric.sdpa_reference import hipdnn_left_to_window

from .spec import AttentionSpec, Mask, SpecError, Target

__all__ = [
    "bwd_band_fields",
    "bwd_strides",
    "general_request",
    "tailor_bwd",
    "unified_request",
]

_Q_SIDE = ("q", "o", "do", "dq")
_GRADIENT_OF = {"dq": "q", "dk": "k", "dv": "v", "do": "o"}


def _head_dim(spec: AttentionSpec, name: str) -> int:
    """The head dim of tensor ``name``: ``qk`` for Q/K and their gradients, ``v``
    for V/O and theirs."""
    base = _GRADIENT_OF.get(name, name)
    return spec.head_dim.qk if base in ("q", "k") else spec.head_dim.v  # type: ignore[return-value]


def _heads(spec: AttentionSpec, name: str) -> int:
    base = _GRADIENT_OF.get(name, name)
    return spec.heads.q if base in ("q", "o") else spec.heads.kv  # type: ignore[return-value]


def _seq(spec: AttentionSpec, name: str) -> int:
    return spec.max_seq_q if name in _Q_SIDE else spec.max_seq_kv


def bwd_band_fields(mask: Mask) -> dict[str, Any]:
    """The backward requests' band fields for ``mask``.

    ``left_bound`` is FlashAttention's window (``L - 1``; ``-1`` unbounded),
    ``right_bound`` the keys after the diagonal (``-1`` unbounded). The
    deprecated causal booleans are never set.
    """
    if mask.type == "none":
        return {"left_bound": -1, "right_bound": -1, "bottom_right": False}
    bottom_right = mask.align == "bottom_right"
    if mask.type == "causal":
        return {"left_bound": -1, "right_bound": 0, "bottom_right": bottom_right}
    return {
        "left_bound": hipdnn_left_to_window(-1 if mask.left is None else mask.left),
        "right_bound": -1 if mask.right is None else mask.right,
        "bottom_right": bottom_right,
    }


def _check_stridable(spec: AttentionSpec) -> None:
    """Raise :class:`SpecError` (``layout``) for a layout :func:`bwd_strides`
    cannot express: it would hand the kernel strides that do not match the
    caller's buffers, giving wrong gradients rather than a fault."""
    layout = spec.layout
    if spec.varlen is not None and layout != "bshd":
        if not isinstance(layout, str):
            raise SpecError("layout", "explicit strides cannot be combined with varlen")
        raise SpecError(
            "layout",
            f"varlen tokens are packed token-major ([total, heads, dim]); "
            f"{layout!r} cannot be laid out, only 'bshd' applies",
        )
    if layout == "packed_qkv":
        for what, q_side, kv_side in (
            ("heads.kv == heads.q", spec.heads.q, spec.heads.kv),
            ("head_dim.v == head_dim.qk", spec.head_dim.qk, spec.head_dim.v),
            ("seq_len.kv == seq_len.q", spec.max_seq_q, spec.max_seq_kv),
        ):
            if q_side != kv_side:
                raise SpecError(
                    "layout",
                    f"packed_qkv needs {what} (Q, K and V share one buffer); "
                    f"got {q_side} and {kv_side}",
                )


def bwd_strides(spec: AttentionSpec) -> dict[str, tuple[int, int, int, int]]:
    """``(B, H, S, D)`` element strides of every general-request tensor.

    Varlen tokens are packed ``[T, H, D]`` (``(0, D, H * D, 1)``). ``packed_qkv``
    is one ``[B, S, 3, H, D]`` buffer for Q, K and V, and one for their gradients
    (FlashAttention's ``dqkv``); O and dO are ``bshd``.

    The branches are only correct for two layouts, so a spec outside them
    raises :class:`SpecError` here, the last gate before the strides reach a
    kernel (:func:`_check_stridable`):

    - a varlen spec has layout ``bshd`` (not ``bhsd``, ``packed_qkv`` or explicit
      strides), so the token-major strides below are its real layout;
    - a ``packed_qkv`` spec has ``heads.kv == heads.q``,
      ``head_dim.v == head_dim.qk`` and equal Q and KV sequence lengths, so Q, K
      and V get the same strides into their one shared buffer.

    :class:`AttentionSpec` already refuses both when it is built
    (``_check_layout``); this gate keeps the strides correct even for a spec
    that bypassed it.
    """
    _check_stridable(spec)
    out: dict[str, tuple[int, int, int, int]] = {}
    layout = spec.layout
    for name in ("q", "k", "v", "o", "do", "dq", "dk", "dv"):
        h, s, d = _heads(spec, name), _seq(spec, name), _head_dim(spec, name)
        base = _GRADIENT_OF.get(name, name)
        if spec.varlen is not None:
            out[name] = (0, d, h * d, 1)
        elif not isinstance(layout, str):
            out[name] = tuple(getattr(layout, base))  # type: ignore[assignment]
        elif layout == "bhsd":
            out[name] = (h * s * d, s * d, d, 1)
        elif layout == "packed_qkv" and base != "o":
            out[name] = (s * 3 * h * d, d, 3 * h * d, 1)
        else:  # bshd, and O / dO of packed_qkv
            out[name] = (s * h * d, d, h * d, 1)
    return out


def _resolve_target(
    spec: AttentionSpec, arch: str | None, num_cus: int | None
) -> tuple[str, int | None]:
    """The arch (canonical) and CU count: an argument wins over ``spec.target``.

    Without either, the arch is an error rather than a guess; ``num_cus`` may stay
    ``None`` (the backward plans then apply no grid-fill heuristics).
    """
    target = spec.target or Target()
    if arch is not None or num_cus is not None:
        with_args = Target(
            arch=arch if arch is not None else target.arch,
            num_cus=num_cus if num_cus is not None else target.num_cus,
        )
        target = with_args
    if target.arch is None:
        raise SpecError(
            "target.arch",
            "required to tailor without a device (give target.arch or pass arch=)",
        )
    return target.arch, target.num_cus


def _features(spec: AttentionSpec) -> dict[str, Any]:
    """The fields both backward requests share, from the spec's features."""
    bwd = spec.bwd
    return {
        "dtype": spec.dtype,
        "scale": spec.softmax_scale,
        "has_bias": spec.bias is not None,
        "want_dbias": bool(bwd is not None and bwd.dbias),
        "dropout": 0.0 if spec.dropout is None else spec.dropout.p,
        "deterministic": bool(bwd is not None and bwd.deterministic),
        "alibi": spec.alibi,
        "fp8": spec.fp8 is not None,
    }


def general_request(spec: AttentionSpec, *, num_cus: int | None = None):
    """The general :class:`AttnBwdRequest` of a spec without paging."""
    from kernels.common.attention_bwd_plan import AttnBwdRequest

    if spec.kv_cache is not None:
        raise SpecError("kv_cache", "a paged spec tailors to the unified request")
    other = tuple(
        name
        for name, on in (("sinks", spec.sinks), ("softcap", spec.softcap is not None))
        if on
    )
    kwargs: dict[str, Any] = {}
    if spec.varlen is not None:
        kwargs.update(
            layout="thd",
            max_total_q=spec.varlen.total_q,
            max_total_kv=spec.varlen.total_kv,
        )
    return AttnBwdRequest(
        b=spec.batch_size,
        h_q=spec.heads.q,
        h_k=spec.heads.kv,  # type: ignore[arg-type]
        h_v=spec.heads.kv,  # type: ignore[arg-type]
        s_q=spec.max_seq_q,
        s_kv=spec.max_seq_kv,
        d_qk=spec.head_dim.qk,
        d_v=spec.head_dim.v,  # type: ignore[arg-type]
        strides=bwd_strides(spec),
        other_features=other,
        num_cus=num_cus,
        **bwd_band_fields(spec.mask),
        **_features(spec),
        **kwargs,
    )


def unified_request(spec: AttentionSpec, *, num_cus: int | None = None):
    """The unified (paged KV) :class:`AttnBwdUnifiedRequest` of a paged spec.

    Q-side tensors are token-major ``[total_q, H_q, D]``, so the spec's layout
    must be ``bshd``. The cache is ``[num_blocks, page, H_kv, D]`` with every
    sequence's pages packed: ``num_blocks`` is the sum and ``max_blocks_per_seq``
    the maximum of ``ceil(kv_len / page)``. The block table is run-time data the
    spec does not describe, so the request does not assert it is injective
    (``block_table_injective = False``: dK / dV are accumulated atomically,
    which is correct for any table).
    """
    from kernels.common.attention_bwd_unified_plan import AttnBwdUnifiedRequest

    if spec.kv_cache is None:
        raise SpecError("kv_cache", "only a paged spec tailors to the unified request")
    if spec.layout != "bshd":
        raise SpecError(
            "layout", "a paged backward takes token-major Q ('bshd') tensors"
        )
    page = spec.kv_cache.page_size
    if spec.varlen is not None:
        q_lens, kv_lens = spec.varlen.seq_lens_q, spec.varlen.seq_lens_kv
    else:
        q_lens = (spec.seq_len.q,) * spec.batch  # type: ignore[union-attr,operator]
        kv_lens = (spec.seq_len.kv,) * spec.batch  # type: ignore[union-attr,operator]
    blocks = [math.ceil(n / page) for n in kv_lens]  # type: ignore[union-attr,operator]
    h_q, h_kv = spec.heads.q, spec.heads.kv
    strides = {}
    for name in ("q", "o", "do", "dq"):
        d = _head_dim(spec, name)
        strides[name] = (h_q * d, d, 1)
    for name in ("k", "v", "dk", "dv"):
        d = _head_dim(spec, name)
        strides[name] = (page * h_kv * d, h_kv * d, d, 1)  # type: ignore[operator]
    return AttnBwdUnifiedRequest(
        num_seqs=spec.batch_size,
        h_q=h_q,
        h_kv=h_kv,  # type: ignore[arg-type]
        d_qk=spec.head_dim.qk,
        d_v=spec.head_dim.v,  # type: ignore[arg-type]
        total_q=sum(q_lens),  # type: ignore[arg-type]
        max_seqlen_q=spec.max_seq_q,
        max_seqlen_kv=spec.max_seq_kv,
        page=page,  # type: ignore[arg-type]
        num_blocks=sum(blocks),
        max_blocks_per_seq=max(blocks),
        strides=strides,
        block_table_injective=False,
        sinks=spec.sinks,
        softcap=0.0 if spec.softcap is None else spec.softcap,
        num_cus=num_cus,
        **bwd_band_fields(spec.mask),
        **_features(spec),
    )


def tailor_bwd(
    spec: AttentionSpec, *, arch: str | None = None, num_cus: int | None = None
):
    """The :class:`AttentionBwdRequest` of ``spec``'s backward problem.

    ``arch`` / ``num_cus`` override ``spec.target``; the arch must come from one
    of them. ``expert.algorithm`` / ``expert.spec_id`` pin the candidate
    (``"auto"`` otherwise). Raises :class:`SpecError` for a spec without a
    ``bwd`` block and for expert pins the backward request cannot carry.
    """
    from dispatch.attention_bwd.registry import ALGORITHMS, AttentionBwdRequest

    if spec.bwd is None:
        raise SpecError("bwd", "the spec has no backward block")
    arch, num_cus = _resolve_target(spec, arch, num_cus)
    pins = {"algorithm": "auto", "spec_id": "auto"}
    if spec.expert is not None:
        for name in ("tuning_id", "knobs"):
            if getattr(spec.expert, name) is not None:
                raise SpecError(
                    f"expert.{name}",
                    "the backward request takes no tuning pins; pin algorithm "
                    "or spec_id",
                )
        if spec.expert.algorithm is not None:
            if spec.expert.algorithm not in ("auto", *ALGORITHMS):
                raise SpecError(
                    "expert.algorithm",
                    f"backward algorithms are {list(ALGORITHMS)}, got "
                    f"{spec.expert.algorithm!r}",
                )
            pins["algorithm"] = spec.expert.algorithm
        if spec.expert.spec_id is not None:
            pins["spec_id"] = spec.expert.spec_id
    if spec.kv_cache is not None:
        problem = unified_request(spec, num_cus=num_cus)
    else:
        problem = general_request(spec, num_cus=num_cus)
    return AttentionBwdRequest(problem=problem, arch=arch, **pins)
