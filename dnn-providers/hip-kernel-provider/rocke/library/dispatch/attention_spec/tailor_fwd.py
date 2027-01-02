# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tailor a spec's forward problem into an :class:`AttentionRequest`.

The request is the one today's callers build by hand, so dispatch picks the
same kernel:

- **Layout, band arches** (gfx942 / gfx950 / gfx1250): always
  ``layout="auto"``, plus ``kv_block_size`` = the page size when paged. That is
  the production unified candidates' own ABI (packed Q, paged K/V), which dense
  and varlen tensors reach through the unified binding; rocKE's Python hipDNN
  SDPA route (``dispatch.sdpa``) and the paged sweeps pass it too. An explicit layout, or
  ``tensor_layout="bhsd"``, would decline those candidates. The opt-in dense
  kernels stay behind ``expert`` pins.
- **Layout, RDNA**: the explicit ``dense`` / ``ragged`` / ``paged`` (and
  ``tensor_layout`` for dense), as the gfx1151 benchmark passes it.
- **Mask, band arches**: ``mask_type`` plus ``sliding_window`` /
  ``right_bound`` / ``diagonal_alignment`` from
  ``dispatch.sdpa.bind_shared.band_request_fields``, the lowering hipDNN's
  band takes. The spec's ``left = L`` and ``sliding_window = L`` both keep L
  keys. A bottom-right causal mask on a square problem with fixed lengths is
  top-left causal, as hipDNN classifies it (both keep the same keys; gfx950
  has a separate top-left kernel).
- **Mask, RDNA**: a window as the explicit ``window_left`` / ``window_right``
  / ``window_bottom_right`` fields. ``window_left`` is FlashAttention's window
  (``W`` keeps ``W + 1`` keys), so it is ``L - 1``
  (``hipdnn_left_to_window``).
- **CU count**: the caller's (argument, else ``spec.target.num_cus``), else 0,
  which dispatch resolves itself. Each candidate family reads 0 its own way
  (the dense candidates as their persistent-grid size, the unified ones as the
  live or placeholder count), so no single number would route the same.

A spec feature with no forward kernel (``dropout``, ``packed_qkv``) is not
dropped: it is returned as a ``field: NOT_YET_IMPLEMENTED: reason`` decline.
"""

from __future__ import annotations

from typing import Any

from rocke.numeric.sdpa_reference import hipdnn_left_to_window

from .spec import AttentionSpec, Mask, SpecError
from .target import is_rdna, resolve_target

__all__ = ["fwd_declines", "fwd_mask_fields", "tailor_fwd"]


def fwd_mask_fields(
    mask: Mask, arch: str, *, square_fixed_lengths: bool = False
) -> dict[str, Any]:
    """The ``AttentionRequest`` mask fields of ``mask`` on ``arch``.

    ``square_fixed_lengths``: the problem is square (``max_seq_q ==
    max_seq_kv``) with every sequence at that length (no varlen, no paged KV),
    so a bottom-right causal mask on a band arch is tailored top-left.
    """
    from dispatch.attention import AttentionMaskType
    from dispatch.sdpa.bind_shared import band_request_fields

    bottom_right = mask.align == "bottom_right"
    if mask.type == "none":
        mask_type = AttentionMaskType.NO_MASK
    elif mask.type == "causal":
        if bottom_right and square_fixed_lengths and not is_rdna(arch):
            bottom_right = False
        mask_type = (
            AttentionMaskType.BOTTOM_RIGHT_CAUSAL
            if bottom_right
            else AttentionMaskType.TOP_LEFT_CAUSAL
        )
    else:
        mask_type = AttentionMaskType.SLIDING_WINDOW
    if not is_rdna(arch):
        return band_request_fields(
            mask_type,
            -1 if mask.left is None else mask.left,
            -1 if mask.right is None else mask.right,
            bottom_right,
        )
    if mask_type != AttentionMaskType.SLIDING_WINDOW:
        return {"mask_type": mask_type}
    return {
        "mask_type": mask_type,
        "window_left": hipdnn_left_to_window(-1 if mask.left is None else mask.left),
        "window_right": -1 if mask.right is None else mask.right,
        "window_bottom_right": bottom_right,
    }


def fwd_declines(spec: AttentionSpec) -> tuple[str, ...]:
    """``field: reason`` for each spec feature no forward kernel implements yet
    (tagged ``NOT_YET_IMPLEMENTED``, as ``dispatch.sdpa.bind_shared`` tags its
    declines)."""
    out = []
    if spec.dropout is not None:
        out.append("dropout: NOT_YET_IMPLEMENTED: no forward kernel implements dropout")
    if spec.layout == "packed_qkv":
        out.append(
            "layout: NOT_YET_IMPLEMENTED: no forward kernel reads a packed QKV tensor"
        )
    return tuple(out)


def _fp8_fnuz(arch: str) -> bool:
    from kernels.common.fmha_fwd_fp8 import arch_fp8_is_fnuz

    try:
        return arch_fp8_is_fnuz(arch)
    except (KeyError, ValueError) as ex:
        raise SpecError(
            "target.arch", f"{arch}: unknown arch, so its FP8 encoding is unknown"
        ) from ex


def _layout_fields(spec: AttentionSpec, arch: str) -> dict[str, Any]:
    """The layout fields today's callers pass on ``arch``.

    The band arches' production candidates (unified 2D / 3D) take only
    ``layout="auto"``, their own ABI (packed Q, paged K/V); an explicit layout or
    ``tensor_layout="bhsd"`` declines them. Dense and varlen tensors reach that
    ABI through the unified binding, as hipDNN's do. The RDNA candidates take
    the explicit layout (``auto`` would read a paged spec as dense).
    """
    paged = spec.kv_cache is not None
    fields: dict[str, Any] = {}
    if paged:
        fields["kv_block_size"] = spec.kv_cache.page_size
    if not is_rdna(arch):
        fields["layout"] = "auto"
        return fields
    if paged:
        fields["layout"] = "paged"
    elif spec.varlen is not None:
        fields["layout"] = "ragged"
    else:
        fields["layout"] = "dense"
        if spec.layout in ("bshd", "bhsd"):
            fields["tensor_layout"] = spec.layout
        elif not isinstance(spec.layout, str):
            # explicit strides index (b, h, s, d): the tensors are [B, H, S, D]
            # views, which "auto" would read as bshd when S == H
            fields["tensor_layout"] = "bhsd"
    return fields


def _expert_fields(spec: AttentionSpec) -> dict[str, Any]:
    expert = spec.expert
    if expert is None:
        return {}
    out: dict[str, Any] = {}
    for name in ("algorithm", "spec_id", "tuning_id"):
        if getattr(expert, name) is not None:
            out[name] = getattr(expert, name)
    if expert.knobs is not None:
        out["tuning_knobs"] = tuple(sorted(expert.knobs.items()))
    return out


def tailor_fwd(
    spec: AttentionSpec, *, arch: str | None = None, num_cus: int | None = None
):
    """The :class:`AttentionRequest` of ``spec``'s forward problem.

    ``arch`` / ``num_cus`` override ``spec.target`` (see
    :func:`.target.resolve_target`). The request carries every field the spec
    determines; features it cannot carry are :func:`fwd_declines`, which the
    caller reports (``explain`` declines on them). Raises :class:`SpecError`
    for a spec without a ``fwd`` block.
    """
    from dispatch.attention import AttentionRequest

    if spec.fwd is None:
        raise SpecError("fwd", "the spec has no forward block")
    arch, num_cus = resolve_target(spec, arch, num_cus)
    fields: dict[str, Any] = {
        "batch": spec.batch_size,
        "nhead_q": spec.heads.q,
        "nhead_k": spec.heads.kv,
        "seqlen_q": spec.max_seq_q,
        "seqlen_k": spec.max_seq_kv,
        "hdim_q": spec.head_dim.qk,
        "hdim_v": spec.head_dim.v,
        "arch": arch,
        "dtype": spec.dtype,
        "use_sinks": spec.sinks,
        "use_alibi": spec.alibi,
        "use_softcap": spec.softcap is not None,
        "use_fp8": spec.fp8 is not None,
        "fp8_fnuz": spec.fp8 is not None and _fp8_fnuz(arch),
        # A spec that also runs backward writes the LSE backward reads.
        "emit_lse": spec.fwd.lse or spec.bwd is not None,
        **fwd_mask_fields(
            spec.mask,
            arch,
            square_fixed_lengths=(
                spec.max_seq_q == spec.max_seq_kv and spec.fixed_lengths
            ),
        ),
        **_layout_fields(spec, arch),
        **_expert_fields(spec),
    }
    if spec.bias is not None:
        fields.update(
            use_attn_bias=True,
            attn_bias_dtype="f32" if spec.bias.dtype == "fp32" else "q",
        )
    return AttentionRequest(**fields, num_cus=0 if num_cus is None else num_cus)
