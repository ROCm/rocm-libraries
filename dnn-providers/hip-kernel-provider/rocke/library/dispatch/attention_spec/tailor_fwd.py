# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tailor a spec's forward problem into an :class:`AttentionRequest`.

The request is the one today's callers build by hand, so dispatch picks the same
kernel:

- **Layout, band arches** (gfx942 / gfx950 / gfx1250): always
  ``layout="auto"``, plus ``kv_block_size`` = the page size when paged. That is
  the production unified candidates' own ABI (packed Q, paged K/V), which dense
  and varlen tensors reach through the unified binding; hipDNN's SDPA
  translation and the paged sweeps pass it too. An explicit layout, or
  ``tensor_layout="bhsd"``, would decline those candidates. The opt-in dense
  kernels stay behind ``expert`` pins.
- **Layout, RDNA**: the explicit ``dense`` / ``ragged`` / ``paged`` (and
  ``tensor_layout`` for dense), as the gfx1151 benchmark passes it.
- **Mask, band arches** (gfx942 / gfx950 / gfx1250): ``mask_type`` plus
  ``sliding_window`` / ``right_bound`` / ``diagonal_alignment``, exactly as
  ``dispatch.sdpa.bind_shared.to_attention_request`` lowers hipDNN's band. The
  spec's ``left = L`` and ``sliding_window = L`` both keep L keys.
- **Mask, RDNA**: the RDNA candidates read only ``mask_type``,
  ``sliding_window`` and the explicit ``window_left`` / ``window_right`` /
  ``window_bottom_right``, so a window uses those. ``window_left`` is
  FlashAttention's window (``W`` keeps ``W + 1`` keys), so it is ``L - 1``.
- **CU count**: never 0; see :func:`.target.forward_num_cus`.

A spec feature with no forward request field (``dropout``, ``packed_qkv``) is
not dropped: it is returned as a ``field: reason`` decline.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from .spec import AttentionSpec, Mask, SpecError
from .target import forward_num_cus, is_rdna, resolve_target

__all__ = ["fp8_fnuz", "fwd_declines", "fwd_mask_fields", "tailor_fwd"]


def fp8_fnuz(arch: str) -> bool:
    """Whether ``arch``'s FP8 bytes are FNUZ (gfx942) rather than OCP."""
    from kernels.common.fmha_fwd_fp8 import _FNUZ_FP8_TARGET_FAMILIES
    from rocke.core.arch import ArchTarget

    try:
        return ArchTarget.from_gfx(arch).target_family in _FNUZ_FP8_TARGET_FAMILIES
    except KeyError:
        return False


def fwd_mask_fields(mask: Mask, arch: str) -> dict[str, Any]:
    """The ``AttentionRequest`` mask fields of ``mask`` on ``arch``."""
    from dispatch.attention import AttentionMaskType

    if mask.type == "none":
        return {"mask_type": AttentionMaskType.NO_MASK}
    bottom_right = mask.align == "bottom_right"
    if mask.type == "causal":
        return {
            "mask_type": (
                AttentionMaskType.BOTTOM_RIGHT_CAUSAL
                if bottom_right
                else AttentionMaskType.TOP_LEFT_CAUSAL
            )
        }
    if is_rdna(arch):
        return {
            "mask_type": AttentionMaskType.SLIDING_WINDOW,
            "window_left": -1 if mask.left is None else mask.left - 1,
            "window_right": -1 if mask.right is None else mask.right,
            "window_bottom_right": bottom_right,
        }
    return {
        "mask_type": AttentionMaskType.SLIDING_WINDOW,
        "sliding_window": 0 if mask.left is None else mask.left,
        "right_bound": -1 if mask.right is None else mask.right,
        "diagonal_alignment": 1 if bottom_right else 0,
    }


def fwd_declines(spec: AttentionSpec) -> tuple[str, ...]:
    """``field: reason`` for each spec feature no forward request can carry."""
    out = []
    if spec.dropout is not None:
        out.append("dropout: no forward kernel implements dropout")
    if spec.layout == "packed_qkv":
        out.append("layout: packed_qkv has no forward request equivalent")
    return tuple(out)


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
        "fp8_fnuz": spec.fp8 is not None and fp8_fnuz(arch),
        # A spec that also runs backward writes the LSE backward reads.
        "emit_lse": spec.fwd.lse or spec.bwd is not None,
        **fwd_mask_fields(spec.mask, arch),
        **_layout_fields(spec, arch),
        **_expert_fields(spec),
    }
    if spec.bias is not None:
        fields.update(
            use_attn_bias=True,
            attn_bias_dtype="f32" if spec.bias.dtype == "fp32" else "q",
        )
    request = AttentionRequest(**fields)
    if num_cus is None:
        num_cus = forward_num_cus(request)
    return dataclasses.replace(request, num_cus=num_cus)
