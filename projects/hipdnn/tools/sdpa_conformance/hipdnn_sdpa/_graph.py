# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Builds the hipDNN SDPA graph for a :class:`~._problem.Problem`.

Needs the ``hipdnn_frontend`` bindings but no handle and no device. Runtime
tensors use ``Graph.tensor_like``; metadata-only applicability uses
``Graph.tensor`` with the same slot dimensions, strides and dtype.

Bindings used (``projects/hipdnn/python/frontend_bindings/src``):

* ``Graph.tensor_like`` ``graph_bindings.cpp:797``; ``Graph.sdpa`` ``:719``;
  ``Graph.sdpa_backward`` ``:729``; ``Graph.set_{compute,intermediate,io}_data_type``
  ``:621-627``
* ``Tensor`` ``set_{uid,name,data_type,stride,dim,output,is_pass_by_value}`` and
  ``get_{name,data_type,stride,dim}`` ``tensor_bindings.cpp:131-154``;
  ``Tensor.set_ragged_offset`` is Stream A's binding (``set_ragged_offset(tensor | None)``)
* ``SdpaAttributes`` ``attributes_bindings.cpp:1039-1186`` (``set_bias`` ``:1056``,
  ``set_seq_len_{q,kv}`` ``:1064,1067``, ``set_generate_stats`` ``:1146``,
  ``set_padding_mask`` ``:1152``, ``set_dropout`` ``:1161``, ``set_attn_scale(float)``
  ``:1169``, ``set_diagonal_band_{left,right}_bound`` ``:1173,1176``,
  ``set_diagonal_alignment`` ``:1182``)
* ``SdpaBackwardAttributes`` ``attributes_bindings.cpp:1238-1353`` (same setter names:
  ``set_bias`` ``:1275``, ``set_seq_len_{q,kv}`` ``:1279,1283``, ``set_dbias`` ``:1319``,
  ``set_padding_mask`` ``:1326``, ``set_dropout`` ``:1335`` -- the backward attribute
  has its own ``set_dropout(p, seed, offset)``, ``set_attn_scale(float)`` ``:1340``,
  bounds ``:1344,1347``, ``set_diagonal_alignment`` ``:1350``)
* ``DiagonalAlignment`` ``types_bindings.cpp:123``
"""

from __future__ import annotations

import torch

from ._problem import Problem


def frontend():
    """The hipdnn_frontend module (imported lazily so the package imports without it)."""
    import hipdnn_frontend

    return hipdnn_frontend


def _declare(hipdnn, prob: Problem, role: str, uid: int, declared: dict):
    """The graph tensor for ``role``: torch metadata, slot dims/strides, uid, ragged offset."""
    slot = prob.slots[role]
    source = prob.tensors[role]
    if source.device.type == "meta":
        t = hipdnn.Graph.tensor(
            dim=list(slot.dims),
            stride=list(slot.strides),
            data_type=slot.dtype,
            name=role,
            uid=uid,
        )
    else:
        t = hipdnn.Graph.tensor_like(source.detach(), role)
        # A CPU producer would otherwise become a runtime pass-by-value tensor.
        t.set_is_pass_by_value(False)
        t.set_dim(list(slot.dims)).set_stride(list(slot.strides)).set_uid(uid)
    if slot.ragged is not None:
        t.set_ragged_offset(declared[slot.ragged])
        t.set_ragged_offset_multiplier(slot.strides[2])
    declared[role] = t
    return t


def _configure_output(out, meta, ragged) -> None:
    """Give a frontend-created output tensor its slot's metadata and ragged offset."""
    out.set_name(meta.get_name())
    out.set_dim(meta.get_dim()).set_stride(meta.get_stride())
    out.set_data_type(meta.get_data_type())
    out.set_uid(meta.get_uid())
    out.set_output(True)
    if ragged is not None:
        out.set_ragged_offset(ragged)
        out.set_ragged_offset_multiplier(meta.get_ragged_offset_multiplier())


def _apply_common(hipdnn, attrs, prob: Problem, t) -> None:
    """Attributes shared by the forward and backward node (same binding names on both)."""
    attrs.set_attn_scale(prob.scale)
    mask = prob.mask
    if mask is not None:
        attrs.set_diagonal_alignment(
            hipdnn.DiagonalAlignment.TOP_LEFT
            if mask.alignment == "tl"
            else hipdnn.DiagonalAlignment.BOTTOM_RIGHT
        )
        if mask.left is not None:
            attrs.set_diagonal_band_left_bound(int(mask.left))
        if mask.right is not None:
            attrs.set_diagonal_band_right_bound(int(mask.right))
    if "bias" in t:
        attrs.set_bias(t["bias"])
    if prob.padding:
        attrs.set_padding_mask(True)
        attrs.set_seq_len_q(t["seq_len_q"])
        attrs.set_seq_len_kv(t["seq_len_kv"])
    if prob.dropout_p is not None:
        attrs.set_dropout(prob.dropout_p, t["seed"], t["offset"])


def build(prob: Problem):
    """Graph for ``prob``, not yet built against a handle. Returns ``(graph, uids)``.

    ``uids`` maps every slot role to its tensor UID, for the variant pack.
    """
    hipdnn = frontend()
    uids = prob.uids()
    t: dict = {}
    for role in prob.slots:
        if role in prob.outputs:
            continue
        _declare(hipdnn, prob, role, uids[role], t)

    g = hipdnn.Graph()
    g.set_io_data_type(t["q"].get_data_type())
    g.set_compute_data_type(hipdnn.DataType.FLOAT)
    g.set_intermediate_data_type(hipdnn.DataType.FLOAT)

    if prob.direction == "fwd":
        attrs = hipdnn.SdpaAttributes()
        _apply_common(hipdnn, attrs, prob, t)
        has_stats = "stats" in prob.slots
        attrs.set_generate_stats(has_stats)
        o, stats = g.sdpa(t["q"], t["k"], t["v"], attrs)
        meta = {r: _declare(hipdnn, prob, r, uids[r], t) for r in prob.outputs}
        _configure_output(o, meta["o"], t.get(prob.slots["o"].ragged))
        if has_stats:
            _configure_output(stats, meta["stats"], t.get(prob.slots["stats"].ragged))
    else:
        attrs = hipdnn.SdpaBackwardAttributes()
        _apply_common(hipdnn, attrs, prob, t)
        meta = {r: _declare(hipdnn, prob, r, uids[r], t) for r in prob.outputs}
        if "dbias" in meta:
            meta["dbias"].set_output(True)
            attrs.set_dbias(meta["dbias"])
        dq, dk, dv = g.sdpa_backward(
            t["q"], t["k"], t["v"], t["o"], t["do"], t["stats"], attrs
        )
        for out, role in ((dq, "dq"), (dk, "dk"), (dv, "dv")):
            _configure_output(out, meta[role], t.get(prob.slots[role].ragged))
    return g, uids


# What this package calls on ``hipdnn_frontend``, by class (module-level enums included).
_REQUIRED = {
    "Handle": (),
    "KnobSetting": (),
    "DataType": ("FLOAT",),
    "DiagonalAlignment": ("TOP_LEFT", "BOTTOM_RIGHT"),
    "HeuristicMode": ("FALLBACK",),
    "Graph": (
        "tensor",
        "tensor_like",
        "sdpa",
        "sdpa_backward",
        "set_io_data_type",
        "set_compute_data_type",
        "set_intermediate_data_type",
        "to_json",
        "build_operation_graph",
        "create_execution_plans",
        "create_execution_plan_ext",
        "get_engine_configs",
        "get_ranked_engine_ids",
        "check_support",
        "build_plans",
        "get_execution_plan_engine_id",
        "get_plan_name",
        "get_workspace_size",
        "execute",
    ),
    "Tensor": (
        "set_is_pass_by_value",
        "set_dim",
        "set_stride",
        "set_uid",
        "set_ragged_offset",
        "set_ragged_offset_multiplier",
        "get_ragged_offset_multiplier",
        "set_name",
        "set_data_type",
        "set_output",
        "get_name",
        "get_dim",
        "get_stride",
        "get_data_type",
        "get_uid",
    ),
}
_ATTRIBUTES = (
    "set_attn_scale",
    "set_diagonal_alignment",
    "set_diagonal_band_left_bound",
    "set_diagonal_band_right_bound",
    "set_bias",
    "set_padding_mask",
    "set_seq_len_q",
    "set_seq_len_kv",
    "set_dropout",
)
_REQUIRED["SdpaAttributes"] = _ATTRIBUTES + ("set_generate_stats",)
_REQUIRED["SdpaBackwardAttributes"] = _ATTRIBUTES + ("set_dbias",)


def missing_bindings() -> list:
    """Sorted ``"Class.attr"`` names this package calls that the imported ``hipdnn_frontend``
    lacks; a missing class lists every one of its names (``Handle``, used only as a constructor,
    is listed as ``"Handle"``)."""
    hipdnn = frontend()
    missing = []
    for cls, attrs in _REQUIRED.items():
        owner = getattr(hipdnn, cls, None)
        if not attrs:
            if owner is None:
                missing.append(cls)
            continue
        missing += [f"{cls}.{a}" for a in attrs if not hasattr(owner, a)]
    return sorted(missing)


__all__ = ["build", "frontend", "missing_bindings"]
