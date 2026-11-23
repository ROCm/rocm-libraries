# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Metadata-only graphs for the vendored dense forward suite."""

import math

import aotriton_flash as shim
import attn_torch_function as attn
import torch
from _common_test import (
    StorageLayout,
    alloc_with_layout,
    cdiv,
    fa_window_to_aotriton,
    pd_causal,
)
from hipdnn_sdpa import EngineDeclined, _graph, _problem
from hipdnn_aotriton_plugin import output_layouts

__all__ = ["build_cases"]


def build_cases(item, mode):
    """Return (direction, graph, classification, reason) records for a forward item.

    Both layout modes produce Stats, but O uses the mode's actual stride.
    """
    name = item.originalname
    p = item.callspec.params
    causal = False
    bias_type = None
    if name in ("test_op_fwd", "test_gqa", "test_irregulars"):
        causal = p["causal"]
        bias_type = p["bias_type"] if name == "test_irregulars" else None
    elif name == "test_op_fwd_with_matrix_bias":
        bias_type = "matrix"
    elif name == "test_principal_diagonal":
        causal = pd_causal(p["window"], p["principal_diagonal"])
    elif name == "test_principal_diagonal_fa_windows":
        causal = pd_causal(fa_window_to_aotriton(*p["fa_window"], p["seqlen_q"]), 1)
    else:
        return [("fwd", None, "audit-error", f"Unmodeled forward case: {name}")]

    batch, heads, width = p["BATCH"], p["N_HEADS"], p["D_HEAD"]
    hq, hkv = (heads, heads) if isinstance(heads, int) else heads
    sq, sk = p["seqlen_q"], p["seqlen_k"]
    dtype = p.get("dtype", torch.float16)
    layout = (
        StorageLayout.from_storage_flip((1, 2))
        if p.get("storage_flip")
        else StorageLayout({})
    )

    def alloc(role, dims):
        return alloc_with_layout(dims, layout[role], dtype=dtype, device="meta")

    q = alloc("q", (batch, hq, sq, width))
    k = alloc("k", (batch, hkv, sk, width))
    v = alloc("v", (batch, hkv, sk, width))
    # SdpaContext allocates matrix bias at an 8-wide row pitch and slices it.
    bias = alloc("b", (batch, hq, sq, 8 * cdiv(sk, 8)))[..., :sk] if bias_type else None
    try:
        mask, bias = shim._dense_mask_and_bias(causal, "fwd", q, k, bias)
    except EngineDeclined as exc:
        return [("fwd", None, "adapter-declined", exc.reason)]
    layouts = None if mode == "aotriton" else output_layouts(mode, q, k, v, bias)
    o = attn._alloc_output(
        "o",
        (batch, hq, sq, width),
        dtype=dtype,
        device=q.device,
        attn_extra_args=attn.AttentionExtraArgs(output_layouts=layouts),
        narrow_to=None,
        like=None,
    )
    m = torch.empty((batch * hq, sq), dtype=torch.float32, device=q.device)
    stats = shim._dense_stats(m, q)

    scale = p.get("sm_scale", "l1")
    if scale == "l1":
        scale = 1.0 / width
    elif scale == "l2":
        scale = 1.0 / math.sqrt(width)
    dropout_p = p.get("dropout_p", 0.0)
    philox = (
        torch.empty((1,), dtype=torch.uint64, device=q.device)
        if dropout_p > 0
        else None
    )
    dropout = shim._dropout(dropout_p, philox, philox, 0)
    problem = _problem.forward_problem(
        q, k, v, o, stats, float(scale), bias, mask, dropout, None
    )
    graph, _ = _graph.build(problem)
    return [("fwd", graph, "", "")]
