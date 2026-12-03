# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Layernorm (forward-inference) type resolution and hipDNN JSON graph construction."""

import dataclasses
from typing import Any, Dict, List

from .parsing import LAYERNORM_FLAG_ALIASES, get_int_arg, normalize_args
from .tensors import _join_prefix, _make_scalar_tensor, _make_tensor

_LAYERNORM_IO_TYPE: Dict[str, str] = {
    "layernorm": "float",
    "layernormfp16": "half",
    "layernormbfp16": "bfloat16",
}

# layernorm_driver.hpp's -L accepts {NCHW, NHWC, NCDHW, NDHWC, NW}, but hipDNN layernorm
# graphs only ever use packed row-major strides (rockeLayernormPackedStrides in the C++
# engine tests) -- there is no permuted-stride variant like bnorm's NHWC. Only the 2-D NW
# layout is supported for now; anything else fails loudly rather than silently emitting
# wrong strides.
_SUPPORTED_LAYOUTS = {"NW"}


def _layernorm_packed_strides(dims: List[int]) -> List[int]:
    """Row-major packed strides, mirroring rockeLayernormPackedStrides (C++ engine tests)."""
    strides = [1] * len(dims)
    for i in range(len(dims) - 1, 0, -1):
        strides[i - 1] = strides[i] * dims[i]
    return strides


@dataclasses.dataclass
class LayernormParams:
    """Parsed layernorm-inference parameters extracted from MIOpen driver args."""

    N: int
    W: int
    layout: str
    normalized_dim: int
    epsilon: float

    @classmethod
    def from_args(cls, args: Dict[str, str]) -> "LayernormParams":
        args = normalize_args(args, LAYERNORM_FLAG_ALIASES)
        layout = args.get("-L")
        if layout not in _SUPPORTED_LAYOUTS:
            raise ValueError(
                f"Unsupported layernorm layout {layout!r}, "
                f"expected one of {sorted(_SUPPORTED_LAYOUTS)}"
            )
        return cls(
            N=get_int_arg(args, "-N", 100),
            W=get_int_arg(args, "-W", 32),
            layout=layout,
            normalized_dim=get_int_arg(args, "-o", 1),
            epsilon=float(args.get("-e", "1e-5")),
        )

    @property
    def dims(self) -> List[int]:
        return [self.N, self.W]

    @property
    def normalized_dim_count(self) -> int:
        """Number of trailing dims normalized over.

        -o is "given in NCDHW/NCHW/NW regardless of specified layout" (layernorm_driver.hpp),
        i.e. an axis index into this layout's own dim order; the tail from there on is
        normalized.
        """
        return len(self.dims) - self.normalized_dim


# ---------------------------------------------------------------------------
# Layernorm conversion
# ---------------------------------------------------------------------------


def build_layernorm_json(operation: str, args: Dict[str, str]) -> Dict[str, Any]:
    """Build a hipDNN forward-inference LayerNorm JSON graph from parsed layernorm* args.

    Always emits an inference graph (forward_phase=INFERENCE, no mean/inv_variance
    outputs) since this converter targets RockeLayernormFwdInference and that engine
    declines any graph carrying saved statistics, independent of forward_phase.
    """
    p = LayernormParams.from_args(args)
    io_type = _LAYERNORM_IO_TYPE[operation]

    x_dims = p.dims
    x_strides = _layernorm_packed_strides(x_dims)
    scale_dims = x_dims[len(x_dims) - p.normalized_dim_count :]
    scale_strides = _layernorm_packed_strides(scale_dims)

    tensors = [
        _make_tensor(1, "x", x_dims, x_strides, data_type=io_type),
        _make_tensor(2, "scale", scale_dims, scale_strides, data_type=io_type),
        _make_tensor(3, "bias", scale_dims, scale_strides, data_type=io_type),
        _make_scalar_tensor(4, "epsilon", p.epsilon, data_type="float"),
        _make_tensor(5, "y", x_dims, x_strides, data_type=io_type),
    ]
    # declaresVectorAlignment() (RockeLayernormCommon.hpp) requires a 16-byte-aligned
    # device operand; the JSON schema's own default (tensor_attributes.fbs) only applies
    # when a tensor is built directly through the flatbuffers API, not through this JSON
    # import path, so it must be set explicitly here.
    for tensor in tensors:
        tensor["alignment"] = 16
    nodes = [
        {
            "name": "layernorm_fwd_inference_node",
            "type": "LayernormAttributes",
            "compute_data_type": "float",
            "normalized_dim_count": p.normalized_dim_count,
            "forward_phase": 1,  # NormFwdPhase.INFERENCE (norm_common.fbs)
            "inputs": {
                "x_tensor_uid": 1,
                "scale_tensor_uid": 2,
                "bias_tensor_uid": 3,
                "epsilon_tensor_uid": 4,
            },
            "outputs": {
                "y_tensor_uid": 5,
                "mean_tensor_uid": None,
                "inv_variance_tensor_uid": None,
            },
        }
    ]

    return {
        "compute_data_type": "float",
        "io_data_type": io_type,
        "intermediate_data_type": "float",
        "tensors": tensors,
        "nodes": nodes,
    }


def _layernorm_filename(prefix: str, operation: str, args: Dict[str, str]) -> str:
    p = LayernormParams.from_args(args)
    return _join_prefix(prefix, f"layernorm_inference_n{p.N}w{p.W}")
