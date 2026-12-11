# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Translate hipDNN SDPA nodes, in their flatbuffer JSON form, into specs.

Forward: ``spec_from_hipdnn`` reads an ``SdpaAttributes`` node through
:func:`dispatch.sdpa.from_hipdnn` and maps the resulting ``SdpaRequest``
(:func:`spec_from_sdpa_request`) into ``(spec, unsupported)``; the spec has only
a ``fwd`` block.

Backward: ``spec_from_hipdnn_bwd`` reads one ``SdpaBackwardAttributes`` node (the format
``utilities/json/SdpaBackwardAttributes.hpp`` writes: ``inputs`` / ``outputs`` /
``parameters`` maps) plus the graph's ``tensors`` and returns
``(spec, unsupported)``:

- ``spec`` has only a ``bwd`` block and ``target.arch``;
- ``unsupported`` lists, as ``key: reason``, every node field the spec cannot
  hold (run-time sequence lengths, a run-time scale tensor, user dropout masks,
  a bias that is not packed, a dBias in another layout, ...). Nothing is
  dropped silently: a caller that needs the exact node declines when the list
  is not empty.

The mask, dtype and tensor parsing reuse :mod:`dispatch.sdpa.hipdnn`, so a key
hipDNN does not write, both deprecated causal flags, or ``left_bound = 0`` raise
exactly as the forward translation does. hipDNN's scale default is 1.0, so the
spec always carries ``scale`` explicitly.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from dispatch.sdpa.hipdnn import (
    BWD_INPUT_KEYS,
    BWD_NODE_KEYS,
    BWD_OUTPUT_KEYS,
    BWD_PARAMETER_KEYS,
    hipdnn_dtype,
    json_flag,
    reject_unknown_keys,
    resolve_band,
    sdpa_tensor,
    tensor_table,
)

from .spec import (
    AttentionSpec,
    Bias,
    BwdBlock,
    Dropout,
    FwdBlock,
    Expert,
    HeadDim,
    Heads,
    Mask,
    SeqLen,
    Strides,
    Target,
)

__all__ = [
    "spec_from_hipdnn",
    "spec_from_hipdnn_bwd",
    "spec_from_hipdnn_bwd_graph",
    "spec_from_hipdnn_graph",
    "spec_from_sdpa_request",
]

BWD_NODE_TYPE = "SdpaBackwardAttributes"

_REQUIRED_INPUTS = ("q", "k", "v", "o", "do", "stats")
_REQUIRED_OUTPUTS = ("dq", "dk", "dv")
_GRADIENTS = {"dq": "q", "dk": "k", "dv": "v", "do": "o"}
_SPEC_DTYPES = ("fp16", "bf16")


def _packed(dims: tuple[int, ...], layout: str) -> tuple[int, int, int, int]:
    b, h, s, d = dims
    if layout == "bshd":
        return (s * h * d, d, h * d, 1)
    return (h * s * d, s * d, d, 1)


def _layout(tensors: Mapping[str, Any]) -> str | Strides:
    """``bshd`` or ``bhsd`` when Q, K, V and O are all packed that way, else
    their explicit strides. ``bshd`` wins where the two coincide (``H`` or ``S``
    of 1)."""
    for layout in ("bshd", "bhsd"):
        if all(
            tensors[n].strides == _packed(tensors[n].dims, layout)
            for n in ("q", "k", "v", "o")
        ):
            return layout
    return Strides(**{n: tensors[n].strides for n in ("q", "k", "v", "o")})


def _is_packed(dims: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    """Row-major and dense. A size-1 dim's stride is never used to address an
    element, so it may be anything; a zero stride on a longer dim (a broadcast
    view) is not packed."""
    expect = 1
    for dim, stride in zip(reversed(dims), reversed(strides)):
        if dim != 1 and stride != expect:
            return False
        expect *= dim
    return True


def _bias(
    entry,
    b: int,
    h: int,
    s_q: int,
    s_kv: int,
    dtype: str,
    unsupported: list[str],
    key: str = "attn_mask_tensor_uid",
) -> Bias | None:
    if len(entry.dims) != 4:
        unsupported.append(
            f"{key}: bias of rank {len(entry.dims)}; the spec takes [B|1, H|1, Sq, Skv]"
        )
        return None
    bb, bh, bq, bk = entry.dims
    if (bq, bk) != (s_q, s_kv) or bb not in (1, b) or bh not in (1, h):
        unsupported.append(
            f"{key}: bias dims {list(entry.dims)}; the spec takes "
            f"[{b}|1, {h}|1, {s_q}, {s_kv}]"
        )
        return None
    if entry.dtype not in ("fp32", dtype):
        unsupported.append(
            f"{key}: bias dtype {entry.dtype}; the spec takes fp32 or {dtype}"
        )
        return None
    if not _is_packed(entry.dims, entry.strides):
        unsupported.append(
            f"{key}: bias strides {list(entry.strides)}; the spec takes a packed "
            f"bias of dims {list(entry.dims)}"
        )
        return None
    per_batch = bb == b or b == 1
    per_head = bh == h or h == 1
    broadcast = {
        (True, True): "full",
        (True, False): "per_batch",
        (False, True): "per_head",
        (False, False): "shared",
    }[(per_batch, per_head)]
    return Bias(broadcast=broadcast, dtype=entry.dtype)


def spec_from_hipdnn_bwd(
    node_json: Mapping[str, Any],
    tensors_json: Iterable[Mapping] | Mapping,
    arch: str,
) -> tuple[AttentionSpec, tuple[str, ...]]:
    """``(spec, unsupported)`` for one ``SdpaBackwardAttributes`` node.

    ``tensors_json`` is the graph's ``tensors`` list or a uid → entry mapping.
    Raises ``ValueError`` for a malformed node: a wrong type, a key hipDNN does
    not write, a missing required tensor, inconsistent dims, or a mask hipDNN's
    resolver rejects. Raises ``NotImplementedError`` when Q's dtype is not one a
    spec can hold (fp16 / bf16).
    """
    node_type = node_json.get("type")
    if node_type != BWD_NODE_TYPE:
        raise ValueError(f"expected an {BWD_NODE_TYPE} node, got {node_type!r}")
    inputs = node_json.get("inputs") or {}
    outputs = node_json.get("outputs") or {}
    params = node_json.get("parameters") or {}
    where = "SDPA backward node"
    reject_unknown_keys(where, node_json, BWD_NODE_KEYS)
    reject_unknown_keys(f"{where} inputs", inputs, BWD_INPUT_KEYS)
    reject_unknown_keys(f"{where} outputs", outputs, BWD_OUTPUT_KEYS)
    reject_unknown_keys(f"{where} parameters", params, BWD_PARAMETER_KEYS)
    table = tensor_table(tensors_json)
    unsupported: list[str] = []

    def entry(group: Mapping, key: str):
        uid = group.get(key)
        if uid is None:
            return None, None
        if int(uid) not in table:
            raise ValueError(
                f"node references tensor uid {uid}, which is not in the graph"
            )
        raw = table[int(uid)]
        return raw, sdpa_tensor(raw, table)

    t: dict[str, Any] = {}
    for name in _REQUIRED_INPUTS + _REQUIRED_OUTPUTS:
        group = inputs if name in _REQUIRED_INPUTS else outputs
        key = f"{name}_tensor_uid"
        if group.get(key) is None:
            raise ValueError(f"{where} is missing required {key}")
        t[name] = entry(group, key)[1]
        if len(t[name].dims) != 4:
            raise ValueError(
                f"{key}: expected 4 dims (B, H, S, D), got {list(t[name].dims)}"
            )

    b, h_q, s_q, d_qk = t["q"].dims
    _, h_k, s_kv, d_k = t["k"].dims
    _, h_v, s_v, d_v = t["v"].dims
    expect = {
        "k": (b, h_k, s_kv, d_qk),
        "v": (b, h_v, s_kv, d_v),
        "o": (b, h_q, s_q, d_v),
        "do": (b, h_q, s_q, d_v),
        "dq": t["q"].dims,
        "dk": t["k"].dims,
        "dv": t["v"].dims,
        "stats": (b, h_q, s_q, 1),
    }
    for name, dims in expect.items():
        if tuple(t[name].dims) != tuple(dims):
            raise ValueError(
                f"{name}_tensor_uid: dims {list(t[name].dims)}, expected {list(dims)}"
            )
    if h_v != h_k:
        unsupported.append(
            f"v_tensor_uid: {h_v} V heads != {h_k} K heads; the spec has one heads.kv"
        )

    dtype = t["q"].dtype
    if dtype not in _SPEC_DTYPES:
        raise NotImplementedError(
            f"q_tensor_uid: dtype {dtype}; a spec takes fp16 or bf16"
        )
    for name in ("k", "v", "o", "do", "dq", "dk", "dv"):
        if t[name].dtype != dtype:
            unsupported.append(
                f"{name}_tensor_uid: dtype {t[name].dtype} != Q's {dtype}"
            )
    compute = hipdnn_dtype(node_json.get("compute_data_type", "float")) or "fp32"
    if compute != "fp32":
        unsupported.append(
            f"compute_data_type: {compute}; the kernels accumulate in fp32"
        )
    stats = t["stats"]
    if stats.dtype != "fp32":
        unsupported.append(f"stats_tensor_uid: dtype {stats.dtype}; the LSE is fp32")
    if stats.strides != (h_q * s_q, s_q, 1, 1):
        unsupported.append(
            f"stats_tensor_uid: strides {list(stats.strides)}; the spec takes a packed "
            "[B, H, S, 1] LSE"
        )

    ragged = [n for n in ("q", "k") if t[n].ragged_offset is not None]
    for name in ragged:
        unsupported.append(
            f"{name}_tensor_uid: packed variable-length tokens; the lengths are "
            "run-time data (give them as varlen)"
        )
    layout: str | Strides = "bshd" if ragged else _layout(t)
    if not ragged:
        for grad, primal in _GRADIENTS.items():
            if t[grad].strides != t[primal].strides:
                unsupported.append(
                    f"{grad}_tensor_uid: strides {list(t[grad].strides)} differ from "
                    f"{primal}'s {list(t[primal].strides)}; the spec lays out a gradient as its input"
                )

    # Scale: as in the forward translation, a stored non-pass-by-value scale
    # tensor is a constant; anything else is run-time data.
    scale_value = params.get("attn_scale_value")
    scale_raw, scale_tensor = entry(inputs, "scale_tensor_uid")
    if scale_value is not None and scale_tensor is not None:
        raise ValueError("attn_scale tensor and attn_scale_value cannot both be set")
    scale = 1.0  # hipDNN's default
    if scale_tensor is not None:
        folded = scale_raw.get("value")
        if (
            folded is not None
            and not scale_tensor.by_value
            and scale_tensor.volume == 1
        ):
            scale = float(folded)
        else:
            unsupported.append(
                "scale_tensor_uid: a run-time scale tensor; the spec takes scale as a number"
            )
    elif scale_value is not None:
        scale = float(scale_value)

    mask = _spec_mask(*resolve_band(params))

    bias = None
    _, bias_tensor = entry(inputs, "attn_mask_tensor_uid")
    if bias_tensor is not None:
        bias = _bias(bias_tensor, b, h_q, s_q, s_kv, dtype, unsupported)
    _, dbias_tensor = entry(outputs, "dbias_tensor_uid")
    dbias = dbias_tensor is not None
    if dbias and bias is None:
        if bias_tensor is None:
            unsupported.append("dbias_tensor_uid: dBias without a bias input")
        dbias = False
    elif dbias:
        # The kernels write dBias in the bias's own layout and dtype.
        mismatch = [
            f"{what} {got} != the bias's {want}"
            for what, got, want in (
                ("dims", list(dbias_tensor.dims), list(bias_tensor.dims)),
                ("dtype", dbias_tensor.dtype, bias_tensor.dtype),
                ("strides", list(dbias_tensor.strides), list(bias_tensor.strides)),
            )
            if got != want
        ]
        if mismatch:
            unsupported.append(f"dbias_tensor_uid: {'; '.join(mismatch)}")
            dbias = False

    dropout = None
    probability = params.get("dropout_probability")
    p = 0.0 if probability is None else float(probability)
    if p != 0.0:
        dropout = Dropout(p)
    for key in (
        "dropout_mask_tensor_uid",
        "dropout_scale_tensor_uid",
        "dropout_scale_inv_tensor_uid",
    ):
        if inputs.get(key) is not None:
            unsupported.append(
                f"{key}: a caller-provided dropout tensor; the spec takes dropout.p"
            )
    for key in ("seed_tensor_uid", "offset_tensor_uid"):
        if inputs.get(key) is not None and dropout is None:
            unsupported.append(f"{key}: a dropout tensor without a dropout probability")
    if outputs.get("rng_dump_tensor_uid") is not None:
        unsupported.append("rng_dump_tensor_uid: the keep-mask dump has no spec field")

    sinks = inputs.get("sink_token_tensor_uid") is not None
    if outputs.get("dsink_token_tensor_uid") is not None and not sinks:
        unsupported.append(
            "dsink_token_tensor_uid: a sink gradient without a sink input"
        )

    if json_flag(params, "padding_mask", where):
        unsupported.append(
            "padding_mask: per-batch lengths are run-time data (give them as varlen)"
        )
    for key in ("seq_len_q_tensor_uid", "seq_len_kv_tensor_uid"):
        if inputs.get(key) is not None:
            entry(inputs, key)  # validated, then declined
            unsupported.append(
                f"{key}: per-batch lengths are run-time data (give them as varlen)"
            )

    spec = AttentionSpec(
        dtype=dtype,
        heads=Heads(q=h_q, kv=h_k),
        head_dim=HeadDim(qk=d_qk, v=d_v),
        batch=b,
        seq_len=SeqLen(q=s_q, kv=s_kv),
        layout=layout,
        scale=scale,
        mask=mask,
        bias=bias,
        alibi=json_flag(params, "alibi_mask", where),
        sinks=sinks,
        dropout=dropout,
        bwd=BwdBlock(
            deterministic=json_flag(params, "is_deterministic_algorithm", where),
            dbias=dbias,
        ),
        target=Target(arch=arch),
    )
    return spec, tuple(unsupported)


def spec_from_hipdnn_bwd_graph(
    graph_json: Mapping[str, Any], arch: str
) -> tuple[AttentionSpec, tuple[str, ...]]:
    """:func:`spec_from_hipdnn_bwd` of a graph's one ``SdpaBackwardAttributes`` node
    (a forward/backward pair graph also carries its forward node)."""
    nodes = [n for n in graph_json.get("nodes", ()) if n.get("type") == BWD_NODE_TYPE]
    if len(nodes) != 1:
        raise ValueError(f"expected one {BWD_NODE_TYPE} node, found {len(nodes)}")
    return spec_from_hipdnn_bwd(nodes[0], graph_json.get("tensors", ()), arch)


# --- forward ----------------------------------------------------------------------


def _spec_mask(diagonal: str, left: int, right: int) -> Mask:
    """hipDNN's resolved band (``-1`` unbounded) as a spec mask."""
    if left == -1 and right == -1:
        return Mask()
    return Mask(
        "sliding_window",
        left=None if left == -1 else left,
        right=None if right == -1 else right,
        align=diagonal,
    )


def spec_from_sdpa_request(req) -> tuple[AttentionSpec, tuple[str, ...]]:
    """``(spec, unsupported)`` for an :class:`~dispatch.sdpa.SdpaRequest`.

    Every request field maps into the spec or is named in ``unsupported`` as
    ``field: reason``: the paged hipDNN form (its page tables are run-time data
    in hipDNN's own layout), block masks, run-time lengths and scale tensors,
    FP8 scaling tensors, dropout tensors, the max / sum-exp outputs and the
    implementation hints. The scale is always written (hipDNN's default is 1.0).
    Raises ``NotImplementedError`` when Q's dtype is not fp16 / bf16.
    """
    unsupported: list[str] = []
    dtype = req.q.dtype
    if dtype not in _SPEC_DTYPES:
        raise NotImplementedError(f"q: dtype {dtype}; a spec takes fp16 or bf16")
    t = {"q": req.q, "k": req.k, "v": req.v, "o": req.o}
    for name in ("k", "v", "o"):
        if t[name].dtype != dtype:
            unsupported.append(f"{name}: dtype {t[name].dtype} != Q's {dtype}")
    if req.compute_dtype != "fp32":
        unsupported.append(
            f"compute_dtype: {req.compute_dtype}; the kernels accumulate in fp32"
        )
    if req.h_v != req.h_k:
        unsupported.append(
            f"v: {req.h_v} V heads != {req.h_k} K heads; the spec has one heads.kv"
        )

    ragged = [n for n, x in t.items() if x.ragged]
    for name in ragged:
        unsupported.append(
            f"{name}: packed variable-length tokens; the lengths are run-time data (give them as varlen)"
        )
    if req.paged is not None:
        unsupported.append(
            "paged: hipDNN page tables are run-time data in hipDNN's container layout"
        )
    layout: str | Strides = "bshd" if (ragged or req.paged is not None) else _layout(t)

    scale = 1.0
    if req.scale_source == "value":
        scale = float(req.scale)
    elif req.scale_source == "tensor":
        unsupported.append(
            "scale_tensor: a run-time scale tensor; the spec takes scale as a number"
        )

    bias = None
    if req.bias is not None:
        bias = _bias(
            req.bias.tensor,
            req.batch,
            req.h_q,
            req.s_q,
            req.s_kv,
            dtype,
            unsupported,
            key="bias",
        )
    if req.block_mask is not None:
        unsupported.append("block_mask: a block mask has no spec field")
    if req.padding_mask or req.seq_len_q is not None or req.seq_len_kv is not None:
        unsupported.append(
            "seq_len: per-batch lengths are run-time data (give them as varlen)"
        )

    dropout = None
    if req.dropout is not None:
        p = float(req.dropout.probability)
        if p > 0.0:
            dropout = Dropout(p)
        else:
            unsupported.append("dropout: dropout tensors without a dropout probability")
        for name in ("mask", "scale", "rng_dump"):
            if getattr(req.dropout, name) is not None:
                unsupported.append(
                    f"dropout.{name}: a caller-provided dropout tensor; the spec takes dropout.p"
                )
    if req.fp8 is not None:
        unsupported.append(
            "fp8: hipDNN's FP8 scale / descale tensors have no spec field"
        )
    if req.max is not None or req.sum_exp is not None:
        unsupported.append(
            "max / sum_exp: only the LSE output has a spec field (fwd.lse)"
        )
    if req.stats is not None:
        # As the backward translator checks its stats input: fwd.lse is a
        # packed fp32 [B, H, S, 1] LSE.
        stats = req.stats
        if stats.dtype != "fp32":
            unsupported.append(f"stats: dtype {stats.dtype}; the LSE is fp32")
        if stats.strides != (req.h_q * req.s_q, req.s_q, 1, 1):
            unsupported.append(
                f"stats: strides {list(stats.strides)}; the spec takes a packed "
                "[B, H, S, 1] LSE"
            )
    if req.mma_core_mode is not None:
        unsupported.append(
            f"mma_core_mode: {req.mma_core_mode}; the spec has no MMA precision hint"
        )
    if req.implementation != "auto":
        unsupported.append(
            f"implementation: {req.implementation!r}; the spec has no implementation hint"
        )

    pins = {
        name: getattr(req, name)
        for name in ("algorithm", "spec_id", "tuning_id")
        if getattr(req, name) != "auto"
    }
    if req.tuning_knobs:
        pins["knobs"] = dict(req.tuning_knobs)

    spec = AttentionSpec(
        dtype=dtype,
        heads=Heads(q=req.h_q, kv=req.h_k),
        head_dim=HeadDim(qk=req.d_qk, v=req.d_v),
        batch=req.batch,
        seq_len=SeqLen(q=req.s_q, kv=req.s_kv),
        layout=layout,
        scale=scale,
        mask=_spec_mask(req.diagonal, req.left_bound, req.right_bound),
        bias=bias,
        alibi=req.alibi,
        sinks=req.sink_token is not None,
        dropout=dropout,
        fwd=FwdBlock(lse=req.stats is not None),
        target=Target(arch=req.arch),
        expert=Expert(**pins) if pins else None,
    )
    return spec, tuple(unsupported)


def spec_from_hipdnn(
    node_json: Mapping[str, Any],
    tensors_json: Iterable[Mapping] | Mapping,
    arch: str,
) -> tuple[AttentionSpec, tuple[str, ...]]:
    """``(spec, unsupported)`` for one ``SdpaAttributes`` node:
    :func:`dispatch.sdpa.from_hipdnn` then :func:`spec_from_sdpa_request`."""
    from dispatch.sdpa import from_hipdnn

    return spec_from_sdpa_request(from_hipdnn(node_json, tensors_json, arch))


def spec_from_hipdnn_graph(
    graph_json: Mapping[str, Any], arch: str
) -> tuple[AttentionSpec, tuple[str, ...]]:
    """:func:`spec_from_hipdnn` of a graph's one ``SdpaAttributes`` node."""
    nodes = [
        n for n in graph_json.get("nodes", ()) if n.get("type") == "SdpaAttributes"
    ]
    if len(nodes) != 1:
        raise ValueError(f"expected one SdpaAttributes node, found {len(nodes)}")
    return spec_from_hipdnn(nodes[0], graph_json.get("tensors", ()), arch)
