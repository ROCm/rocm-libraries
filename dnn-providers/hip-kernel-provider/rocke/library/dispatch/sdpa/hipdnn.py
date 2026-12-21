# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Translate a hipDNN SDPA forward node, in its flatbuffer JSON form, into an ``SdpaRequest``.

The input is what the hipDNN flatbuffer SDK's JSON helpers write
(``utilities/json/SdpaAttributes.hpp`` and ``TensorAttributes.hpp``): a node
with ``inputs`` / ``outputs`` / ``attributes`` maps of uids and values, plus
the graph's ``tensors`` list. Golden bundles and the hipDNN engine share that
format, so the case table and the C++ engine read one input.

Mask resolution follows hipDNN's resolvers: both deprecated causal flags set
is an error; a flag sets ``right_bound = 0`` (and bottom-right alignment for
``causal_mask_bottom_right``) and the stored ``left_bound``, ``right_bound``
and ``diagonal_alignment`` are applied on top; an unset bound reads as
unbounded. ``left_bound`` keeps its hipDNN (cuDNN) meaning, ``L`` keys ending at
the diagonal; ``0`` is rejected as ``SdpaFwdNode`` does.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from rocke.helpers.spec import require_bool
from rocke.numeric.sdpa_reference import resolve_hipdnn_band

from .common import SdpaBias, SdpaDropout, SdpaFp8, SdpaPaged, SdpaRequest, SdpaTensor

__all__ = [
    "BWD_INPUT_KEYS",
    "BWD_NODE_KEYS",
    "BWD_OUTPUT_KEYS",
    "BWD_PARAMETER_KEYS",
    "HIPDNN_DTYPES",
    "from_hipdnn",
    "from_hipdnn_graph",
    "hipdnn_dtype",
    "json_flag",
    "reject_unknown_keys",
    "resolve_band",
    "sdpa_tensor",
    "tensor_table",
]

# hipDNN ``DataType`` JSON names (``utilities/json/Common.hpp``) -> rocKE dtype.
# flatc writes the enum names in upper case; both spellings are accepted.
HIPDNN_DTYPES: dict[str, str | None] = {
    "unset": None,
    "float": "fp32",
    "half": "fp16",
    "bfloat16": "bf16",
    "double": "fp64",
    "uint8": "uint8",
    "int32": "int32",
    "int8": "int8",
    "fp8_e4m3": "fp8_e4m3",
    "fp8_e5m2": "fp8_e5m2",
    "fp8_e8m0": "fp8_e8m0",
    "fp4_e2m1": "fp4_e2m1",
    "fp6_e2m3": "fp6_e2m3",
    "fp6_e3m2": "fp6_e3m2",
    "int4": "int4",
    "int64": "int64",
    "boolean": "bool",
    "fp8_e4m3_fnuz": "fp8_e4m3_fnuz",
    "fp8_e5m2_fnuz": "fp8_e5m2_fnuz",
}


# Every key hipDNN's JSON helpers write. A key outside these sets raises rather
# than being dropped, so a new or misspelt hipDNN field cannot leave the
# request unchanged.
_NODE_KEYS = frozenset(
    {"name", "type", "compute_data_type", "inputs", "outputs", "attributes"}
)
_INPUT_KEYS = frozenset(
    {
        "q_tensor_uid",
        "k_tensor_uid",
        "v_tensor_uid",
        "attn_mask_tensor_uid",
        "scale_tensor_uid",
        "seq_len_q_tensor_uid",
        "seq_len_kv_tensor_uid",
        "seed_tensor_uid",
        "offset_tensor_uid",
        "dropout_mask_tensor_uid",
        "dropout_scale_tensor_uid",
        "page_table_k_tensor_uid",
        "page_table_v_tensor_uid",
        "block_mask_tensor_uid",
        "sink_token_tensor_uid",
        "cu_seq_len_q_tensor_uid",
        "cu_seq_len_kv_tensor_uid",
        "descale_q_tensor_uid",
        "descale_k_tensor_uid",
        "descale_v_tensor_uid",
        "descale_s_tensor_uid",
        "scale_s_tensor_uid",
        "scale_o_tensor_uid",
    }
)
_OUTPUT_KEYS = frozenset(
    {
        "o_tensor_uid",
        "stats_tensor_uid",
        "max_tensor_uid",
        "sum_exp_tensor_uid",
        "rng_dump_tensor_uid",
        "amax_s_tensor_uid",
        "amax_o_tensor_uid",
    }
)
_ATTRIBUTE_KEYS = frozenset(
    {
        "generate_stats",
        "alibi_mask",
        "padding_mask",
        "causal_mask",
        "causal_mask_bottom_right",
        "dropout_probability",
        "attn_scale_value",
        "left_bound",
        "right_bound",
        "max_seq_len_kv",
        "diagonal_alignment",
        "mma_core_mode",
        "implementation",
    }
)
_TENSOR_KEYS = frozenset(
    {
        "uid",
        "name",
        "data_type",
        "dims",
        "strides",
        "virtual",
        "is_runtime_pass_by_value",
        "value",
        "value_type",
        "ragged_offset_tensor_uid",
        "ragged_offset_multiplier",
        "alignment",
    }
)

# The backward node's keys (SdpaBackwardAttributes.hpp), read by
# :mod:`dispatch.attention_spec.from_hipdnn`.
BWD_NODE_KEYS = frozenset(
    {"name", "type", "compute_data_type", "inputs", "outputs", "parameters"}
)
BWD_INPUT_KEYS = frozenset(
    {
        "q_tensor_uid",
        "k_tensor_uid",
        "v_tensor_uid",
        "o_tensor_uid",
        "do_tensor_uid",
        "stats_tensor_uid",
        "scale_tensor_uid",
        "attn_mask_tensor_uid",
        "seq_len_q_tensor_uid",
        "seq_len_kv_tensor_uid",
        "seed_tensor_uid",
        "offset_tensor_uid",
        "dropout_mask_tensor_uid",
        "dropout_scale_tensor_uid",
        "dropout_scale_inv_tensor_uid",
        "sink_token_tensor_uid",
    }
)
BWD_OUTPUT_KEYS = frozenset(
    {
        "dq_tensor_uid",
        "dk_tensor_uid",
        "dv_tensor_uid",
        "dbias_tensor_uid",
        "dsink_token_tensor_uid",
        "rng_dump_tensor_uid",
    }
)
BWD_PARAMETER_KEYS = frozenset(
    {
        "alibi_mask",
        "padding_mask",
        "causal_mask",
        "causal_mask_bottom_right",
        "is_deterministic_algorithm",
        "dropout_probability",
        "attn_scale_value",
        "left_bound",
        "right_bound",
        "max_total_seq_len_q",
        "max_total_seq_len_kv",
        "diagonal_alignment",
    }
)


def reject_unknown_keys(where: str, group: Mapping, allowed: frozenset[str]) -> None:
    unknown = sorted(set(group) - allowed)
    if unknown:
        raise ValueError(f"{where} has keys hipDNN does not write: {unknown}")


def json_flag(group: Mapping, key: str, where: str) -> bool:
    """A JSON boolean; null or absent is hipDNN's unset (false).

    ``bool()`` would read ``"false"`` or ``1`` as a different, valid flag, so
    anything else is refused (``require_bool``, naming ``where``).
    """
    value = group.get(key)
    require_bool(key, value, what=f"hipDNN {where}", allow_none=True)
    return bool(value)


def hipdnn_dtype(name: object) -> str | None:
    key = str(name).lower()
    if key not in HIPDNN_DTYPES:
        raise ValueError(f"unknown hipDNN data_type {name!r}")
    return HIPDNN_DTYPES[key]


def tensor_table(tensors_json: Iterable[Mapping] | Mapping) -> dict[int, Mapping]:
    if isinstance(tensors_json, Mapping):
        return {int(uid): entry for uid, entry in tensors_json.items()}
    return {int(entry["uid"]): entry for entry in tensors_json}


def sdpa_tensor(entry: Mapping, table: Mapping[int, Mapping]) -> SdpaTensor:
    """``entry`` as an :class:`SdpaTensor`, its ragged offset resolved from ``table``."""
    uid = entry.get("uid")
    reject_unknown_keys(f"tensor uid {uid}", entry, _TENSOR_KEYS)
    dtype = hipdnn_dtype(entry["data_type"])
    if dtype is None:
        raise ValueError(f"tensor uid {uid} has data_type unset")
    ragged_offset = None
    offset_uid = entry.get("ragged_offset_tensor_uid")
    if offset_uid is not None:
        offset_entry = table.get(int(offset_uid))
        if offset_entry is None:
            raise ValueError(
                f"tensor uid {uid} references ragged offset uid {offset_uid}, "
                "which is not in the graph"
            )
        if offset_entry.get("ragged_offset_tensor_uid") is not None:
            raise ValueError(
                f"tensor uid {uid}: ragged offset uid {offset_uid} is itself ragged"
            )
        ragged_offset = sdpa_tensor(offset_entry, table)
    return SdpaTensor(
        dtype=dtype,
        dims=tuple(entry["dims"]),
        strides=tuple(entry["strides"]),
        ragged_offset=ragged_offset,
        ragged_offset_multiplier=entry.get("ragged_offset_multiplier", 1),
        by_value=json_flag(entry, "is_runtime_pass_by_value", f"tensor uid {uid}"),
        alignment=entry.get("alignment", 16),
    )


def resolve_band(attrs: Mapping) -> tuple[str, int, int]:
    """``(diagonal, left_bound, right_bound)`` from the node's mask attributes."""
    return resolve_hipdnn_band(
        left_bound=attrs.get("left_bound"),
        right_bound=attrs.get("right_bound"),
        diagonal_alignment=attrs.get("diagonal_alignment"),
        causal_mask=json_flag(attrs, "causal_mask", "SDPA node"),
        causal_mask_bottom_right=json_flag(
            attrs, "causal_mask_bottom_right", "SDPA node"
        ),
    )


def from_hipdnn(
    node_json: Mapping[str, Any],
    tensors_json: Iterable[Mapping] | Mapping,
    arch: str,
) -> SdpaRequest:
    """Build an :class:`SdpaRequest` from one SDPA node and the graph's tensors.

    ``tensors_json`` is the graph's ``tensors`` list, or a mapping from uid to
    tensor entry. Raises ``ValueError`` for anything the hipDNN frontend or
    mask resolver would also reject, and for any key hipDNN does not write.
    Raises ``NotImplementedError`` for a field hipDNN writes that
    :class:`SdpaRequest` cannot represent yet (``cu_seq_len_q_tensor_uid`` /
    ``cu_seq_len_kv_tensor_uid``). An absent key reads as hipDNN's null.
    """
    if "type" not in node_json:
        raise ValueError("SDPA node is missing its 'type' key")
    node_type = node_json["type"]
    if node_type != "SdpaAttributes":
        raise ValueError(f"expected an SdpaAttributes node, got {node_type!r}")
    inputs = node_json.get("inputs", {})
    outputs = node_json.get("outputs", {})
    attrs = node_json.get("attributes", {})
    reject_unknown_keys("SDPA node", node_json, _NODE_KEYS)
    reject_unknown_keys("SDPA node inputs", inputs, _INPUT_KEYS)
    reject_unknown_keys("SDPA node outputs", outputs, _OUTPUT_KEYS)
    reject_unknown_keys("SDPA node attributes", attrs, _ATTRIBUTE_KEYS)
    table = tensor_table(tensors_json)

    def entry(uid: object) -> Mapping | None:
        if uid is None:
            return None
        if int(uid) not in table:
            raise ValueError(
                f"node references tensor uid {uid}, which is not in the graph"
            )
        return table[int(uid)]

    def tensor(group: Mapping, key: str) -> SdpaTensor | None:
        found = entry(group.get(key))
        return None if found is None else sdpa_tensor(found, table)

    def required(group: Mapping, key: str) -> SdpaTensor:
        if group.get(key) is None:
            raise ValueError(f"SDPA node is missing required {key}")
        return tensor(group, key)

    kwargs: dict[str, Any] = {
        "arch": arch,
        "q": required(inputs, "q_tensor_uid"),
        "k": required(inputs, "k_tensor_uid"),
        "v": required(inputs, "v_tensor_uid"),
        "o": required(outputs, "o_tensor_uid"),
        "compute_dtype": hipdnn_dtype(node_json.get("compute_data_type", "float"))
        or "fp32",
    }

    scale_value = attrs.get("attn_scale_value")
    scale_entry = entry(inputs.get("scale_tensor_uid"))
    if scale_value is not None and scale_entry is not None:
        raise ValueError("attn_scale tensor and attn_scale_value cannot both be set")
    if scale_entry is not None:
        # A stored value that is not runtime pass-by-value is a compile-time
        # constant, so it is a baked scale. A runtime pass-by-value scalar arrives
        # as a host pointer at execution, so any stored value is only the
        # build-time one: baking it would freeze a number the caller may change
        # per call and split the cache key per value. That one stays a tensor.
        # Either way the descriptor is validated first, so folding cannot hide
        # an invalid dtype, an unknown key, or a non-scalar shape.
        scale_tensor = sdpa_tensor(scale_entry, table)
        folded = scale_entry.get("value")
        if folded is not None and not scale_tensor.by_value:
            if scale_tensor.volume != 1:
                raise ValueError(
                    f"scale tensor must have volume 1, got dims {scale_tensor.dims}"
                )
            kwargs.update(scale_source="value", scale=float(folded))
        else:
            kwargs.update(scale_source="tensor", scale_tensor=scale_tensor)
    elif scale_value is not None:
        kwargs.update(scale_source="value", scale=float(scale_value))

    diagonal, left, right = resolve_band(attrs)
    kwargs.update(diagonal=diagonal, left_bound=left, right_bound=right)
    kwargs["alibi"] = json_flag(attrs, "alibi_mask", "SDPA node")
    bias = tensor(inputs, "attn_mask_tensor_uid")
    if bias is not None:
        kwargs["bias"] = SdpaBias(bias)
    kwargs["block_mask"] = tensor(inputs, "block_mask_tensor_uid")
    kwargs["sink_token"] = tensor(inputs, "sink_token_tensor_uid")

    kwargs["padding_mask"] = json_flag(attrs, "padding_mask", "SDPA node")
    kwargs["seq_len_q"] = tensor(inputs, "seq_len_q_tensor_uid")
    kwargs["seq_len_kv"] = tensor(inputs, "seq_len_kv_tensor_uid")
    # SdpaRequest has no cumulative-length field; dropping the tensor would run
    # full-length attention, so a graph that carries one is declined.
    for key in ("cu_seq_len_q_tensor_uid", "cu_seq_len_kv_tensor_uid"):
        if inputs.get(key) is not None:
            raise NotImplementedError(
                f"{key} (cumulative sequence lengths) is not supported"
            )

    dropout = {
        "seed": tensor(inputs, "seed_tensor_uid"),
        "offset": tensor(inputs, "offset_tensor_uid"),
        "mask": tensor(inputs, "dropout_mask_tensor_uid"),
        "scale": tensor(inputs, "dropout_scale_tensor_uid"),
        "rng_dump": tensor(outputs, "rng_dump_tensor_uid"),
    }
    # An unset or zero probability with no dropout tensors is no dropout: the asm
    # SDPA engine gates on "dropout_probability must be unset or zero". Treating
    # 0.0 as a dropout request would decline a graph that null would dispatch.
    probability = attrs.get("dropout_probability")
    has_probability = probability is not None and float(probability) != 0.0
    if has_probability or any(t is not None for t in dropout.values()):
        kwargs["dropout"] = SdpaDropout(
            probability=0.0 if probability is None else probability, **dropout
        )

    # An empty paged or fp8 group is normalized to None by SdpaRequest.
    kwargs["paged"] = SdpaPaged(
        page_table_k=tensor(inputs, "page_table_k_tensor_uid"),
        page_table_v=tensor(inputs, "page_table_v_tensor_uid"),
        max_seq_len_kv=attrs.get("max_seq_len_kv"),
    )
    kwargs["fp8"] = SdpaFp8(
        descale_q=tensor(inputs, "descale_q_tensor_uid"),
        descale_k=tensor(inputs, "descale_k_tensor_uid"),
        descale_v=tensor(inputs, "descale_v_tensor_uid"),
        descale_s=tensor(inputs, "descale_s_tensor_uid"),
        scale_s=tensor(inputs, "scale_s_tensor_uid"),
        scale_o=tensor(inputs, "scale_o_tensor_uid"),
        amax_s=tensor(outputs, "amax_s_tensor_uid"),
        amax_o=tensor(outputs, "amax_o_tensor_uid"),
    )

    # The hipDNN frontend creates the stats output exactly when generate_stats is
    # true, so either one without the other is contradictory input. Dropping it
    # would let a kernel that writes no LSE be admitted for a node that asked for it.
    stats = tensor(outputs, "stats_tensor_uid")
    if json_flag(attrs, "generate_stats", "SDPA node"):
        if stats is None:
            raise ValueError("generate_stats is true but stats_tensor_uid is not set")
        kwargs["stats"] = stats
    elif stats is not None:
        raise ValueError("stats_tensor_uid is set but generate_stats is not true")
    kwargs["max"] = tensor(outputs, "max_tensor_uid")
    kwargs["sum_exp"] = tensor(outputs, "sum_exp_tensor_uid")

    kwargs["mma_core_mode"] = hipdnn_dtype(attrs.get("mma_core_mode") or "unset")
    kwargs["implementation"] = str(attrs.get("implementation") or "AUTO").lower()
    return SdpaRequest(**kwargs)


def from_hipdnn_graph(
    graph_json: Mapping[str, Any], arch: str, *, node_index: int = 0
) -> SdpaRequest:
    """:func:`from_hipdnn` for one node of a whole graph (a golden bundle's ``.json``)."""
    return from_hipdnn(graph_json["nodes"][node_index], graph_json["tensors"], arch)
