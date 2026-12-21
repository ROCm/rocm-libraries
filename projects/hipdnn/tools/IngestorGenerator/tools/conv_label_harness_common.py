#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Shared pieces of the label-carried conv geometry harnesses (``nchw_flex_harness.py``,
``direct_label_harness.py``): the hipDNN graph readers (the problem as the engines'
matchers read it), the synthetic problems around a graph or a label's baked caps, and
the cases file both C++ halves read (its first line names the direction).
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_ROCKE_ROOT = (
    Path(__file__).resolve().parents[5]
    / "dnn-providers"
    / "hip-kernel-provider"
    / "rocke"
)
NODE_TYPE = {"fwd": "ConvolutionFwdAttributes", "dgrad": "ConvolutionBwdAttributes"}


def _packed_nchw(t) -> bool:
    d, s = t["dims"], t["strides"]
    return len(d) == 4 and s == [d[1] * d[2] * d[3], d[2] * d[3], d[3], 1]


def graph_problem(graph: dict, direction: str):
    """(N, C, K, H, W, KH, KW, sH, sW, pH, pW, dH, dW, G, dtype) of an NCHW 16-bit graph,
    as the engine's matcher reads it, or None."""
    nodes = graph.get("nodes", [])
    if len(nodes) != 1 or nodes[0].get("type") != NODE_TYPE[direction]:
        return None
    node = nodes[0]
    tensors = {t["uid"]: t for t in graph["tensors"]}
    x = tensors[node["inputs"]["x_tensor_uid"]]
    w = tensors[node["inputs"]["w_tensor_uid"]]
    y = tensors[node["outputs"]["y_tensor_uid"]]
    if any(t["data_type"] not in ("half", "bfloat16") for t in (x, w, y)):
        return None
    if not (_packed_nchw(x) and _packed_nchw(w) and _packed_nchw(y)):
        return None
    par = node["parameters"]
    if par["pre_padding"] != par["post_padding"] or len(par["stride"]) != 2:
        return None
    n, c, h, wi = x["dims"]
    k, cpg, kh, kw = w["dims"]
    if c % cpg:
        return None
    groups = c // cpg
    dtype = "fp16" if x["data_type"] == "half" else "bf16"
    return (
        n,
        c,
        k,
        h,
        wi,
        kh,
        kw,
        *par["stride"],
        *par["pre_padding"],
        *par["dilation"],
        groups,
        dtype,
    )


def perturbations(problem):
    """Problems near ``problem``: other widths (W % 8, odd), channel counts and batches."""
    n, c, k, h, w, kh, kw, sh, sw, ph, pw, dh, dw, g, dt = problem
    out = []
    for dn, dc, dk, dhh, dww in (
        (0, 0, 0, 0, 1),
        (0, 0, 0, 0, 3),
        (0, 0, 0, 1, 7),
        (0, g * 4, 0, 0, 0),
        (0, g * 8, g * 16, 0, 0),
        (0, 0, g * 1, 0, 0),
        (n * 7, 0, 0, 0, 0),
        (n * 63, 0, 0, 0, 0),
    ):
        out.append(
            (
                n + dn,
                c + dc,
                k + dk,
                h + dhh,
                w + dww,
                kh,
                kw,
                sh,
                sw,
                ph,
                pw,
                dh,
                dw,
                g,
                dt,
            )
        )
    return out


def synthetic_problems(identity):
    """Small problems with ``identity``'s baked caps: batches, channels, groups, extents
    on and off the kernels' divisibility rules (W % 8, C % 8, C % ck, K % 8, ...)."""
    kh, kw = identity.filter_h, identity.filter_w
    sh, sw = identity.stride_h, identity.stride_w
    ph, pw = identity.pad_h, identity.pad_w
    dh, dw = identity.dilation_h, identity.dilation_w
    dt = identity.dtype_a
    out = []
    for n in (1, 3, 32):
        for h in (1, 7, 16, 57):
            for w in (4, 8, 15, 16, 56, 100, 1604):
                if identity.cpg == 1 and identity.kpg == 1:
                    shapes = [(c, c, c) for c in (1, 3, 8, 32, 96)]
                else:
                    shapes = []
                    for g in (1, 2, 4):
                        for cpg in (
                            (identity.cpg,)
                            if identity.cpg
                            else (1, 3, 8, 24, 64, 80, 256)
                        ):
                            # 24 and 68: K % 8 but not % 16, and K % 4 but not % 8
                            # (the small-C patch kernels' K % 8 / quad K % 16 rules).
                            for kpg in (
                                (identity.kpg,)
                                if identity.kpg
                                else (3, 16, 24, 64, 68, 96)
                            ):
                                shapes.append((g * cpg, g * kpg, g))
                for c, k, g in shapes:
                    out.append((n, c, k, h, w, kh, kw, sh, sw, ph, pw, dh, dw, g, dt))
    # Outputs at the runtime-divisor bound (the flex kernels' Ho * Wo < 2^24 and
    # Wo < 2^24): Ho x Wo of 4096 x 4095 / 4096 and 1 x (2^24 - 1) / 2^24.
    c = identity.cpg or 8
    k = identity.kpg or 8
    for ho, wo in ((4096, 4095), (4096, 4096), (1, (1 << 24) - 1), (1, 1 << 24)):
        h = max(1, (ho - 1) * sh + dh * (kh - 1) + 1 - 2 * ph)
        w = max(1, (wo - 1) * sw + dw * (kw - 1) + 1 - 2 * pw)
        out.append((1, c, k, h, w, kh, kw, sh, sw, ph, pw, dh, dw, 1, dt))
    return out


def dgrad_graph_problem(graph: dict):
    """The forward problem (N, C, K, H, W, ...) of an NCHW 16-bit dgrad graph: dX's dims,
    W's, and dY's dims equal to the forward output, as the engine's matcher reads it."""
    nodes = graph.get("nodes", [])
    if len(nodes) != 1 or nodes[0].get("type") != NODE_TYPE["dgrad"]:
        return None
    node = nodes[0]
    tensors = {t["uid"]: t for t in graph["tensors"]}
    dy = tensors[node["inputs"]["dy_tensor_uid"]]
    w = tensors[node["inputs"]["w_tensor_uid"]]
    dx = tensors[node["outputs"]["dx_tensor_uid"]]
    if any(t["data_type"] not in ("half", "bfloat16") for t in (dy, w, dx)):
        return None
    if not (_packed_nchw(dy) and _packed_nchw(w) and _packed_nchw(dx)):
        return None
    par = node["parameters"]
    if par["pre_padding"] != par["post_padding"] or len(par["stride"]) != 2:
        return None
    n, c, h, wi = dx["dims"]
    k, cpg, kh, kw = w["dims"]
    if c % cpg:
        return None
    (sh, sw), (ph, pw), (dh, dw) = par["stride"], par["pre_padding"], par["dilation"]
    ho = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    wo = (wi + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if dy["dims"] != [n, k, ho, wo]:
        return None
    dtype = "fp16" if dx["data_type"] == "half" else "bf16"
    return (n, c, k, h, wi, kh, kw, sh, sw, ph, pw, dh, dw, c // cpg, dtype)


def _packed(t) -> bool:
    """Packed NCHW or packed NHWC strides."""
    d, s = t["dims"], t["strides"]
    if len(d) != 4:
        return False
    nchw = [d[1] * d[2] * d[3], d[2] * d[3], d[3], 1]
    nhwc = [d[1] * d[2] * d[3], 1, d[3] * d[1], d[1]]
    return s in (nchw, nhwc)


def any_layout_graph_problem(graph: dict, direction: str):
    """(N, C, K, H, W, KH, KW, sH, sW, pH, pW, dH, dW, G, dtype) of a 16-bit 2-D graph of
    either layout (packed NCHW or NHWC strides): the forward problem; dgrad: dX's
    extents. None for any other graph."""
    nodes = graph.get("nodes", [])
    if len(nodes) != 1 or nodes[0].get("type") != NODE_TYPE[direction]:
        return None
    node = nodes[0]
    tensors = {t["uid"]: t for t in graph["tensors"]}
    if direction == "fwd":
        x = tensors[node["inputs"]["x_tensor_uid"]]
        y = tensors[node["outputs"]["y_tensor_uid"]]
    else:
        y = tensors[node["inputs"]["dy_tensor_uid"]]
        x = tensors[node["outputs"]["dx_tensor_uid"]]
    w = tensors[node["inputs"]["w_tensor_uid"]]
    if any(t["data_type"] not in ("half", "bfloat16") for t in (x, w, y)):
        return None
    if not (_packed(x) and _packed(w) and _packed(y)):
        return None
    par = node["parameters"]
    if par["pre_padding"] != par["post_padding"] or len(par["stride"]) != 2:
        return None
    n, c, h, wi = x["dims"]
    k, cpg, kh, kw = w["dims"]
    if c % cpg:
        return None
    dtype = "fp16" if x["data_type"] == "half" else "bf16"
    return (
        n,
        c,
        k,
        h,
        wi,
        kh,
        kw,
        *par["stride"],
        *par["pre_padding"],
        *par["dilation"],
        c // cpg,
        dtype,
    )


#: The cases file's first line: the direction both halves compute (the C++ halves read
#: it, so a run cannot pair the Python records of one direction with C++ ones of the
#: other).
CASES_HEADER = "#direction\t{direction}\n"


def graph_files(graphs) -> list:
    """The graph files of ``--graphs`` (files, or directories of ``*.json``)."""
    import glob
    import os

    files = []
    for g in graphs or ():
        files += (
            sorted(glob.glob(os.path.join(g, "*.json"))) if os.path.isdir(g) else [g]
        )
    return files
