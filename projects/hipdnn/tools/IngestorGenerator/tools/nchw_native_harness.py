#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Python half of the native-NCHW geometry harness.

Proves the C++ restatement in ``packs/ConvNchwNativeFwdGeometry.hpp`` (and
``ConvNchwNativeDgradGeometry.hpp`` with ``--direction dgrad``) equal to rocKE's
own launch plan for every (graph, native catalog entry) pair: accept or decline,
grid, block, kernargs, byte counts, the split-C reduce, the workspace and the
filter staging.

1. ``python nchw_native_harness.py emit --graphs ... --kdp ... --cases cases.tsv
   --records py.tsv`` reads hipDNN graph JSONs (or a directory of them), keeps the
   NCHW fp16/bf16 graphs of ``--direction``, pairs each with every catalog label of
   the KDPs, and writes the cases for the C++ half and rocKE's records.
2. Build and run the C++ half: ``nchw_native_harness.cpp < cases.tsv > cpp.tsv``.
3. ``python nchw_native_harness.py compare py.tsv cpp.tsv`` prints the mismatches
   and exits 1 if there is one.

rocKE's records come from ``plan_for`` (``benchmarks/common/direct_kernel_sweep.py``)
after ``identity_supports_problem``, as rocKE's cache runs a binary. The filter
staging (bytes, whether the repack moves or pads anything) is what rocKE's own
``repack_weights_krsc`` / ``repack_weights_cyxk`` produce on a filter of the problem's
shape (``rocke_repack``); only its layout in the workspace (alignment, offsets) is the
engines' rule, restated here.
Synthetic problems around each graph (``--perturb``) add declines the corpus
alone would not reach (widths, channel counts, batch sizes off the corpus).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import functools
import glob
import json
import os
import sys
from pathlib import Path

DEFAULT_ROCKE_ROOT = (
    Path(__file__).resolve().parents[5]
    / "dnn-providers"
    / "hip-kernel-provider"
    / "rocke"
)
STAGING_ALIGNMENT = 256
OOB_BASE = 0x7F000000
DIRECT_ARGS = (
    "p_N",
    "p_Hi",
    "p_Wi",
    "p_Ho",
    "p_Wo",
    "p_groups",
    "p_total_c",
    "p_total_k",
    "p_A_stride_n",
    "p_A_stride_hi",
    "p_A_stride_wi",
    "p_D_stride_n",
    "p_D_stride_ho",
    "p_D_stride_wo",
)
NODE_TYPE = {"fwd": "ConvolutionFwdAttributes"}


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
    (sh, sw), (ph, pw), (dh, dw) = par["stride"], par["pre_padding"], par["dilation"]
    ho = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    wo = (wi + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if y["dims"] != [n, k, ho, wo]:
        return None
    dtype = "fp16" if x["data_type"] == "half" else "bf16"
    return (n, c, k, h, wi, kh, kw, sh, sw, ph, pw, dh, dw, c // cpg, dtype)


@functools.lru_cache(maxsize=None)
def rocke_repack(kind, k, cpg, kh, kw, align, groups=1):
    """What rocKE's own plan-time repack does to a ``[k][cpg][kh][kw]`` filter: ``(bytes,
    transposes, pads)``. ``kind`` "krsc" runs ``repack_weights_krsc`` (``align`` pads C),
    "cyxk" ``repack_weights_cyxk`` (``align`` pads each group's K). ``bytes`` and ``pads``
    (the minor dim grows) are the repack's own result on the problem's filter;
    ``transposes`` is whether it moves elements of an arange filter. A forward filter
    with cpg == 1 moves none (its KRSC order is its KCYX order) but the engines stage it
    through the transpose anyway, so the forward is probed with at least two channels.
    """
    import numpy as np

    def repack(k, cpg):
        w = np.arange(k * cpg * kh * kw, dtype=np.int32).reshape(k, cpg, kh, kw)
        if kind == "krsc":
            from kernels.common.conv_direct_nchw_fwd import repack_weights_krsc

            return w, repack_weights_krsc(w, align), cpg
        from kernels.common.conv_direct_nchw_dgrad import repack_weights_cyxk

        return w, repack_weights_cyxk(w, align, groups), k // groups

    _, out, minor = repack(k, cpg)
    w, probe, probe_minor = repack(k, max(cpg, 2)) if kind == "krsc" else repack(k, cpg)
    moved = not np.array_equal(probe[..., :probe_minor].ravel(), w.ravel())
    return 2 * out.size, moved, out.shape[-1] != minor  # 16-bit elements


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
    on and off the kernels' divisibility rules (W % 8, C % 8, C % ck, Wo % 2, ...)."""
    kh, kw = identity.filter_h, identity.filter_w
    s, ph, pw = identity.stride_h, identity.pad_h, identity.pad_w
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
                            for kpg in (
                                (identity.kpg,) if identity.kpg else (3, 16, 64, 96)
                            ):
                                shapes.append((g * cpg, g * kpg, g))
                for c, k, g in shapes:
                    out.append((n, c, k, h, w, kh, kw, s, s, ph, pw, dh, dw, g, dt))
                    if h == 1 and kh == 1 and ph == 0:
                        # A 1-D row also arrives with a row stride other than the column
                        # stride (the hipDNN graph of an audio layer): the dgrad folds it
                        # (foldRowStride), the forward declines it.
                        for sh in {1, s + 1} - {s}:
                            out.append(
                                (n, c, k, h, w, kh, kw, sh, s, ph, pw, dh, dw, g, dt)
                            )
    return out


def _fmt(values) -> str:
    return ",".join(str(int(v)) for v in values)


def python_record(identity, label, problem, rocke, base=None) -> str:
    """rocKE's plan of ``identity`` on ``problem`` as one record ("D" for a decline).
    ``base``: bytes of a recipe's own workspace region before the filter staging."""
    DirectConvProblem, identity_supports_problem, plan_for, direct_spec_for_problem = (
        rocke
    )
    n, c, k, h, w, kh, kw, sh, sw, ph, pw, dh, dw, g, dt = problem
    if sh != sw or dt != identity.dtype_a or c % g or k % g:
        return "D"
    p = DirectConvProblem(
        N=n,
        H=h,
        W=w,
        groups=g,
        cpg=c // g,
        kpg=k // g,
        KH=kh,
        KW=kw,
        PAD=ph,
        stride=sh,
        dtype=dt,
        dil_h=dh,
        dil_w=dw,
        pad_w=pw if pw != ph else -1,
    )
    if p.Ho < 1 or p.Wo < 1:
        return "D"
    ok, _ = identity_supports_problem(identity, p, llvm_flavor=identity.llvm_flavor)
    if not ok:
        return "D"
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    spec, _ = direct_spec_for_problem(
        identity.algorithm, p, knobs, identity.arch, identity.wave_size
    )
    if spec is None:
        # plan_for would try a batch split (nchw_batch_chunks); the engine declines.
        return "D"

    class _Cache:
        @staticmethod
        def entry_meta(_identity):
            return {"kernel_name": "k"}

        @staticmethod
        def hsaco_path(_identity):
            return Path("k")

    plan, _ = plan_for(
        _Cache(), identity, Path("k"), {"kernel_name": "k"}, p, identity.arch
    )
    steps = (
        [(s.grid, s.block[0], s.conv_args, s.buffers) for s in plan.steps]
        if plan
        else None
    )
    ws = plan.workspaces if plan else {}
    if steps is None:
        return "D"
    align = getattr(spec, "weight_c_align", 1)
    krsc = type(spec).__name__ == "DirectNchwFwdSpec" and not getattr(
        spec, "w_kcyx", False
    )
    # The KRSC kernel reads rocKE's repack of the filter; the others read the KCYX one.
    w_bytes, transpose, pad = (
        rocke_repack("krsc", p.total_k, p.cpg, kh, kw, align)
        if krsc
        else (2 * p.total_k * kh * kw * p.cpg, False, False)
    )
    x_bytes = 2 * n * c * h * w
    y_bytes = 2 * n * k * p.Ho * p.Wo
    if max(x_bytes, w_bytes, y_bytes) > OOB_BASE:
        # The engine's own rule: every byte count is an i32 kernarg below the masked
        # offset. rocKE's small-K forward (smallk_reason) does not check it.
        return "D"
    ws_bytes = ws.get("ws_split", 0)
    sizes = {"x": x_bytes, "w": w_bytes, "y": y_bytes, "ws_split": ws_bytes}
    if len(steps) not in (1, 2) or (len(steps) == 2) != bool(ws_bytes):
        return "X(unexpected plan: %d steps)" % len(steps)

    def step_fields(step):
        grid, block, args, buffers = step
        vals = args.to_launch_values(1, 2, 3, *(sizes[b] for b in buffers))
        return [
            _fmt(grid),
            str(block),
            _fmt(vals[a] for a in DIRECT_ARGS),
            _fmt(sizes[b] for b in buffers),
        ]

    fields = ["A"] + step_fields(steps[0])
    fields += step_fields(steps[1]) if len(steps) == 2 else ["-", "-", "-", "-"]
    fields += [str(ws_bytes), "KRSC" if krsc else "KCYX", str(align), str(w_bytes)]
    # The engines' filter staging (ConvNchwNativeFwdGeometry.hpp weightStaging): the
    # repack rocKE ran above, laid out in the workspace.
    taps = kh * kw
    staged = transpose or pad
    if staged:
        align_up = (
            lambda v: -(-v // STAGING_ALIGNMENT) * STAGING_ALIGNMENT
        )  # noqa: E731
        koff = align_up(ws_bytes if base is None else base)
        end = koff + w_bytes
        tbytes = 2 * k * p.cpg * taps
        if pad and transpose:
            toff = align_up(end)
            end = toff + tbytes
        else:
            toff = koff
        stage = [1, int(transpose), int(pad), k, p.cpg, taps, koff, toff, tbytes, end]
    else:
        stage = [0, 0, 0, 0, 0, 0, 0, 0, 0, ws_bytes if base is None else base]
    fields.append(_fmt(stage))
    if base is None:
        fields.append("-")
    return "|".join(fields)


# ---------------------------------------------------------------------------
# dgrad (hipkernel:Gfx950ConvDgradAot; ConvNchwNativeDgradGeometry.hpp)
# ---------------------------------------------------------------------------

NODE_TYPE["dgrad"] = "ConvolutionBwdAttributes"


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


def dgrad_synth_shape(label, identity):
    """The identity whose caps the synthetic problems of a dgrad catalog entry take (its
    own)."""
    return identity


def dgrad_record(identity, label, problem, rocke) -> str:
    """rocKE's plan of a native dgrad catalog entry on the forward problem ``problem`` as
    one record ("D" for a decline): plan_for of the dgrad families (the stride-1 dgrad
    through the forward over the transposed problem included). The filter staging is rocKE's own repack (``rocke_repack``: the dgrad's CYXK layout,
    K padded to the spec's alignment) laid out as the engine's workspace does."""
    DirectConvProblem, identity_supports_problem, plan_for, direct_spec_for_problem = (
        rocke
    )

    n, c, k, h, w, kh, kw, sh, sw, ph, pw, dh, dw, g, dt = problem
    if h == 1 and kh == 1 and ph == 0:
        # A 1-D row: one output row at any row stride (rocKE's front end takes the
        # column stride, patch_row_step).
        sh = sw
    if sh != sw or dt != identity.dtype_a or c % g or k % g:
        return "D"
    p = DirectConvProblem(
        N=n,
        H=h,
        W=w,
        groups=g,
        cpg=c // g,
        kpg=k // g,
        KH=kh,
        KW=kw,
        PAD=ph,
        stride=sh,
        dtype=dt,
        dil_h=dh,
        dil_w=dw,
        pad_w=pw if pw != ph else -1,
    )
    if p.Ho < 1 or p.Wo < 1:
        return "D"
    dy_bytes = 2 * n * k * p.Ho * p.Wo
    dx_bytes = 2 * n * c * h * w
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    taps = kh * kw

    class _Cache:
        @staticmethod
        def entry_meta(_identity):
            return {"kernel_name": "k"}

        @staticmethod
        def hsaco_path(_identity):
            return Path("k")

    def plan_steps(problem_):
        plan, _ = plan_for(
            _Cache(), identity, Path("k"), {"kernel_name": "k"}, problem_, identity.arch
        )
        if plan is None:
            return None, {}
        return [
            (s.grid, s.block[0], s.conv_args, s.buffers) for s in plan.steps
        ], plan.workspaces

    ok, _ = identity_supports_problem(identity, p, llvm_flavor=identity.llvm_flavor)
    if not ok:
        return "D"
    spec, _ = direct_spec_for_problem(
        identity.algorithm, p, knobs, identity.arch, identity.wave_size
    )
    if spec is None:
        # plan_for would try a batch split (nchw_batch_chunks); the engine declines.
        return "D"
    steps, ws = plan_steps(p)
    if steps is None:
        return "D"
    fprop = identity.algorithm == "direct_nchw_dgrad_fprop"
    align = spec.weight_c_align if fprop else spec.weight_k_align
    layout = (
        "KCYX"
        if identity.algorithm == "direct_nchw_dw_dgrad"
        or getattr(spec, "w_kcyx", False)
        else "CYXK"
    )
    kpg, cpg = k // g, c // g
    # The CYXK kernels read rocKE's repack of the filter; the others the KCYX one.
    w_bytes, transpose, pad = (
        rocke_repack("cyxk", k, cpg, kh, kw, align, g)
        if layout == "CYXK"
        else (2 * k * cpg * taps, False, False)
    )
    ws_bytes = ws.get("ws_split", 0)
    sizes = {
        "dy": dy_bytes,
        "w": w_bytes,
        "dx": dx_bytes,
        "ws_split": ws_bytes,
    }
    if max(dy_bytes, w_bytes, dx_bytes) > OOB_BASE:
        # The engine's own rule: every byte count is an i32 kernarg below the masked offset.
        return "D"
    if len(steps) not in (1, 2) or (len(steps) == 2) != bool(ws_bytes):
        return "X(unexpected plan: %d steps)" % len(steps)

    def step_fields(step):
        grid, block, args, buffers = step
        vals = args.to_launch_values(1, 2, 3, *(sizes[b] for b in buffers))
        return [
            _fmt(grid),
            str(block),
            _fmt(vals[a] for a in DIRECT_ARGS),
            _fmt(sizes[b] for b in buffers),
        ]

    fields = ["A"] + step_fields(steps[0])
    fields += step_fields(steps[1]) if len(steps) == 2 else ["-", "-", "-", "-"]
    fields += [str(ws_bytes), layout, str(align), str(w_bytes)]
    base = ws_bytes
    cols = cpg * taps
    if transpose or pad:
        align_up = (
            lambda v: -(-v // STAGING_ALIGNMENT) * STAGING_ALIGNMENT
        )  # noqa: E731
        koff = align_up(base)
        end = koff + w_bytes
        tbytes = 2 * k * cols
        if pad and transpose:
            toff = align_up(end)
            end = toff + tbytes
        else:
            toff = koff
        stage = [1, int(transpose), int(pad), g, kpg, cols, koff, toff, tbytes, end]
    else:
        stage = [0, 0, 0, 0, 0, 0, 0, 0, 0, base]
    fields.append(_fmt(stage))
    fields.append("-")
    return "|".join(fields)


# ---------------------------------------------------------------------------
# wgrad (ConvNchwNativeWgradGeometry.hpp)
# ---------------------------------------------------------------------------

NODE_TYPE["wgrad"] = "ConvolutionWrwAttributes"
MAX_GRID_ITEMS = (1 << 32) - 1


def wgrad_parts(label):
    """(recipe, bare label, split) of a wgrad harness label "[recipe:]label[@split=S]"."""
    from builders.common.convolution_nchw_native import split_recipe

    recipe, rest = split_recipe(label)
    rest, _, split = rest.partition("@split=")
    return recipe, rest, int(split) if split else 0


def is_wgrad_label(label) -> bool:
    return wgrad_parts(label)[1].startswith("wgrad-")


def wgrad_entry_label(metadata) -> str:
    """A catalog entry's harness label: the instance_id, with the split of a
    direct_nchw_wgrad entry (the catalog holds one entry per (instance_id, split))."""
    instance_id = metadata["instance_id"]
    if is_wgrad_label(instance_id) and "-direct_nchw_wgrad-" in instance_id:
        return f"{instance_id}@split={metadata['split_k']}"
    return instance_id


def wgrad_synth_shape(label, identity):
    """The caps of the graphs a wgrad entry serves: a pw / pwf entry the 1x1 stride-2
    graph, a stem entry its R x R / P stride-2 stem (R = 2T - 1, P = T - 1)."""
    recipe = wgrad_parts(label)[0]
    if recipe in ("pw", "pwf"):
        return dataclasses.replace(identity, stride_h=2, stride_w=2)
    if recipe == "stem":
        from builders.common.convolution_nchw_native import stem_geometry

        r, pad = stem_geometry(identity)
        return dataclasses.replace(
            identity,
            filter_h=r,
            filter_w=r,
            pad_h=pad,
            pad_w=pad,
            stride_h=2,
            stride_w=2,
        )
    return identity


def wgrad_graph_problem(graph):
    """The forward problem of a ConvolutionWrwAttributes graph with dY, X and dW all
    packed NCHW (dW KCYX) in one 16-bit dtype, or None."""
    node = graph["nodes"][0]
    tensors = {t["uid"]: t for t in graph["tensors"]}
    dy = tensors[node["inputs"]["dy_tensor_uid"]]
    x = tensors[node["inputs"]["x_tensor_uid"]]
    dw = tensors[node["outputs"]["dw_tensor_uid"]]
    if any(t["data_type"] not in ("half", "bfloat16") for t in (dy, x, dw)):
        return None
    if len({t["data_type"] for t in (dy, x, dw)}) != 1:
        return None
    if not (_packed_nchw(dy) and _packed_nchw(x) and _packed_nchw(dw)):
        return None
    par = node["parameters"]
    if par["pre_padding"] != par["post_padding"] or len(par["stride"]) != 2:
        return None
    n, c, h, wi = x["dims"]
    k, cpg, kh, kw = dw["dims"]
    if cpg <= 0 or c % cpg:
        return None
    (sh, sw), (ph, pw), (dh, dl) = par["stride"], par["pre_padding"], par["dilation"]
    ho = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    wo = (wi + 2 * pw - dl * (kw - 1) - 1) // sw + 1
    if dy["dims"] != [n, k, ho, wo]:  # dY must be the convolution's output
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


def _launch_fits(grid, block) -> bool:
    return (
        1 <= block <= 1024
        and min(grid) >= 1
        and grid[0] * block <= MAX_GRID_ITEMS
        and grid[1] <= 65535
        and grid[2] <= 65535
    )


def _wgrad_step(kind, launch, grid, block, pointers, args) -> str:
    return "/".join(
        [kind, launch or "-", _fmt(grid), str(block), ",".join(pointers), _fmt(args)]
    )


def _dense_wgrad_step(
    identity, problem, split, dy_bytes, x_bytes, pointers, launch, rocke
):
    """rocKE's direct_nchw_wgrad launch of ``identity`` on ``problem``, or None."""
    from kernels.common.conv_direct_nchw_wgrad import direct_nchw_wgrad_launch_values

    direct_spec_for_problem = rocke[3]
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    spec, _ = direct_spec_for_problem(
        identity.algorithm, problem, knobs, identity.arch, identity.wave_size
    )
    if spec is None:
        return None
    # dnat_splits / stem_splits: at most one spatial tile per split.
    if split < 1 or split > spec.n_tiles or (not spec.atomic and split != 1):
        return None
    try:
        # check_direct_nchw_wgrad_launch: the byte kernargs, split and grid limits.
        vals = direct_nchw_wgrad_launch_values(spec, 1, 2, 3, dy_bytes, x_bytes, split)
    except ValueError:
        return None
    grid, block = spec.launch_grid(split), spec.threads
    if not _launch_fits(grid, block):
        return None
    return (
        _wgrad_step(
            "nchw_wgrad", launch, grid, block, pointers, list(vals.values())[3:]
        ),
        spec,
    )


def _cast_step(ws_off, dst, wg_m, wg_n, ws_bytes, dst_bytes) -> str:
    """The cast of a two-stage plan: rocKE's direct_wgrad_reduce at one replica
    (wgrad_reduce_grid / wgrad_reduce_signature of WgradReduceSpec's default tiles)."""
    from kernels.common.conv_wgrad_workspace_reduce import (
        _DEFAULT_TILE_M,
        _DEFAULT_TILE_N,
    )

    grid = (-(-wg_n // _DEFAULT_TILE_N), -(-wg_m // _DEFAULT_TILE_M), 1)
    block = _DEFAULT_TILE_M * _DEFAULT_TILE_N
    if not _launch_fits(grid, block) or max(ws_bytes, dst_bytes) > OOB_BASE:
        return None
    return _wgrad_step(
        "cast",
        "cast",
        grid,
        block,
        (f"ws@{ws_off}", dst),
        [wg_m, wg_n, ws_bytes, dst_bytes, 1],
    )


def wgrad_record(identity, label, problem, rocke) -> str:
    """rocKE's plan of a native wgrad catalog entry on ``problem`` ("D" for a decline):
    "A|zero=<dW memset>|ws=<workspace bytes>[|zws=<offset>:<bytes>]|<step>|..." (zws: the
    fp32 workspace region a two-stage plan zeroes)."""
    DirectConvProblem, identity_supports_problem, plan_for, _ = rocke
    recipe, bare, split = wgrad_parts(label)
    ts = bool((json.loads(identity.knobs) if identity.knobs else {}).get("two_stage"))
    n, c, k, h, w, kh, kw, sh, sw, ph, pw, dh, dw, g, dt = problem
    if h == 1 and kh == 1 and ph == 0 and sh == 1:
        # parse_miopen_cmd_direct: a 1-D conv's single output row makes its column
        # stride the problem's one stride.
        sh = sw
    if sh != sw or dt != identity.dtype_a or c % g or k % g:
        return "D"
    p = DirectConvProblem(
        N=n,
        H=h,
        W=w,
        groups=g,
        cpg=c // g,
        kpg=k // g,
        KH=kh,
        KW=kw,
        PAD=ph,
        stride=sh,
        dtype=dt,
        dil_h=dh,
        dil_w=dw,
        pad_w=pw if pw != ph else -1,
    )
    if p.Ho < 1 or p.Wo < 1:
        return "D"
    dy_bytes = 2 * n * k * p.Ho * p.Wo
    x_bytes = 2 * n * c * h * w
    dw_bytes = 2 * k * (c // g) * kh * kw
    if max(dy_bytes, x_bytes, dw_bytes) > OOB_BASE:
        # The engine's rule: every byte count is an i32 kernarg below the masked offset.
        return "D"
    if not recipe:
        ok, _ = identity_supports_problem(identity, p, llvm_flavor=identity.llvm_flavor)
        if not ok:
            return "D"
        from builders.common.convolution_nchw_native import WGRAD_FOLDED

        if identity.algorithm in WGRAD_FOLDED:
            return _wgrad_folded_record(identity, p, dy_bytes, x_bytes, dw_bytes, rocke)
        if ts:
            acc = 4 * k * (c // g) * kh * kw
            got = _dense_wgrad_step(
                identity,
                p,
                split,
                dy_bytes,
                x_bytes,
                ("dy", "x", "ws@0"),
                "conv",
                rocke,
            )
            cast = _cast_step(0, "dw", k, (c // g) * kh * kw, acc, dw_bytes)
            if got is None or cast is None:
                return "D"
            return "|".join(["A", "zero=0", f"ws={acc}", f"zws=0:{acc}", got[0], cast])
        got = _dense_wgrad_step(
            identity, p, split, dy_bytes, x_bytes, ("dy", "x", "dw"), "", rocke
        )
        if got is None:
            return "D"
        step, spec = got
        return "|".join(["A", f"zero={int(spec.atomic)}", "ws=0", step])
    if recipe in ("pw", "pwf"):
        from kernels.common.conv_direct_nchw_phase import (
            SubsampleSpec,
            pw_s2_problem,
            pw_s2_reason,
            subsample_values,
        )

        if pw_s2_reason(p) is not None:
            return "D"
        q = pw_s2_problem(p, flat=recipe == "pwf")
        elements = q.N * q.total_c * q.H * q.W
        xs_bytes = 2 * elements
        zel = k * c  # dW.numel(): the subsample zeroes dW
        if zel % 8 or zel // 8 > elements:
            return "D"
        ok, _ = identity_supports_problem(identity, q, llvm_flavor=identity.llvm_flavor)
        if not ok:
            return "D"
        acc_off = -(-xs_bytes // STAGING_ALIGNMENT) * STAGING_ALIGNMENT
        acc = 4 * zel
        out = f"ws@{acc_off}" if ts else "dw"
        got = _dense_wgrad_step(
            identity, q, split, dy_bytes, xs_bytes, ("dy", "ws@0", out), "conv", rocke
        )
        if got is None:
            return "D"
        ss = SubsampleSpec(dtype=dt)
        vals = subsample_values(1, 2, 3, p, zel)
        if not _launch_fits(ss.grid(p), ss.block()[0]):
            return "D"
        names = ("n", "H", "W", "Ho", "Wo", "z8", "mWo", "sWo", "mHo", "sHo")
        sub = _wgrad_step(
            "subsample",
            "subsample",
            ss.grid(p),
            ss.block()[0],
            ("x", "ws@0", "dw"),
            [vals[x] for x in names],
        )
        if ts:
            cast = _cast_step(acc_off, "dw", k, c, acc, dw_bytes)
            if cast is None:
                return "D"
            return "|".join(
                [
                    "A",
                    "zero=0",
                    f"ws={acc_off + acc}",
                    f"zws={acc_off}:{acc}",
                    sub,
                    got[0],
                    cast,
                ]
            )
        return "|".join(["A", "zero=0", f"ws={xs_bytes}", sub, got[0]])
    # stem
    from builders.common.convolution_nchw_native import stem_geometry
    from kernels.common import conv_direct_nchw_stem_wgrad as sw_

    t = identity.filter_h
    if sw_.stem_reason(p) is not None or (kh, ph) != stem_geometry(identity):
        return "D"
    if split > sw_.STEM_MAX_SPLIT[dt]:
        return "D"
    q = sw_.stem_phase_problem(p)
    ok, _ = identity_supports_problem(identity, q, llvm_flavor=identity.llvm_flavor)
    if not ok:
        return "D"
    zel = q.total_k * q.total_c * q.KH * q.KW
    ps = sw_.StemPhaseSplitSpec(dtype=dt)
    pgrid = ps.grid(p)
    wp_off = -(-x_bytes // STAGING_ALIGNMENT) * STAGING_ALIGNMENT
    if zel % 8 or zel // 8 > pgrid[0] * ps.block()[0] or 2 * zel > OOB_BASE:
        return "D"
    acc_off = -(-(wp_off + 2 * zel) // STAGING_ALIGNMENT) * STAGING_ALIGNMENT
    out = f"ws@{acc_off}" if ts else f"ws@{wp_off}"
    got = _dense_wgrad_step(
        identity, q, split, dy_bytes, x_bytes, ("dy", "ws@0", out), "conv", rocke
    )
    if got is None:
        return "D"
    gs = sw_.StemGatherSpec(R=kh, P=ph, dtype=dt)
    if not _launch_fits(pgrid, ps.block()[0]) or not _launch_fits(
        gs.grid(p), gs.block()[0]
    ):
        return "D"
    sv = sw_.stem_phase_split_values(1, 2, 3, p, zel)
    gv = sw_.stem_gather_values(1, 2, gs, p)
    split_step = _wgrad_step(
        "phase_split",
        "split",
        pgrid,
        ps.block()[0],
        ("x", "ws@0", f"ws@{wp_off}"),
        [sv[x] for x in ("n16", "H", "W", "z8")],
    )
    gather = _wgrad_step(
        "gather",
        "gather",
        gs.grid(p),
        gs.block()[0],
        (f"ws@{wp_off}", "dw"),
        [gv["n"], gv["C"]],
    )
    if ts:
        cast = _cast_step(
            acc_off, f"ws@{wp_off}", q.total_k, q.total_c * t * t, 4 * zel, 2 * zel
        )
        if cast is None:
            return "D"
        return "|".join(
            [
                "A",
                "zero=0",
                f"ws={acc_off + 4 * zel}",
                f"zws={acc_off}:{4 * zel}",
                split_step,
                got[0],
                cast,
                gather,
            ]
        )
    return "|".join(
        ["A", "zero=0", f"ws={wp_off + 2 * zel}", split_step, got[0], gather]
    )


def _wgrad_folded_record(identity, p, dy_bytes, x_bytes, dw_bytes, rocke) -> str:
    """plan_for's pass + fold plan, with the fold writing the 16-bit dW
    (PlanOptions.wgrad_fold16)."""
    from kernels.common.conv_abi import conv_direct_arg_names

    plan_for = rocke[2]

    class _Cache:
        @staticmethod
        def entry_meta(_identity):
            return {"kernel_name": "k"}

        @staticmethod
        def hsaco_path(_identity):
            return Path("k")

    from benchmarks.common.direct_kernel_sweep import PlanOptions

    plan, _ = plan_for(
        _Cache(),
        identity,
        Path("k"),
        {"kernel_name": "k"},
        p,
        identity.arch,
        PlanOptions(wgrad_fold16=True),
    )
    if plan is None:
        return "D"
    main, fold = plan.steps
    ws = plan.workspaces["ws"]
    if fold.buffers[2] != "dw16" or ws > OOB_BASE:
        return "D"
    if not _launch_fits(main.grid, main.block[0]) or not _launch_fits(
        fold.grid, fold.block[0]
    ):
        return "D"
    names = [name for name, _ in conv_direct_arg_names(direction="wgrad")][6:]
    vals = main.conv_args.to_launch_values(1, 2, 3, dy_bytes, x_bytes, ws)
    first = _wgrad_step(
        "direct_wgrad",
        "conv",
        main.grid,
        main.block[0],
        ("dy", "x", "ws@0"),
        [dy_bytes, x_bytes, ws] + [vals[x] for x in names],
    )
    second = _wgrad_step(
        "fold",
        "fold",
        fold.grid,
        fold.block[0],
        ("ws@0", "dw"),
        [ws, dw_bytes] + [v for _, v in fold.scalars],
    )
    return "|".join(["A", "zero=0", f"ws={ws}", first, second])


GRAPH_PROBLEM = {"dgrad": lambda graph, _direction: dgrad_graph_problem(graph)}
RECORD = {"dgrad": dgrad_record}
SYNTH_SHAPE = {"dgrad": dgrad_synth_shape}


def _wgrad_graph_problem_checked(graph: dict, _direction: str):
    nodes = graph.get("nodes", [])
    if len(nodes) != 1 or nodes[0].get("type") != NODE_TYPE["wgrad"]:
        return None
    return wgrad_graph_problem(graph)


GRAPH_PROBLEM["wgrad"] = _wgrad_graph_problem_checked
RECORD["wgrad"] = wgrad_record
SYNTH_SHAPE["wgrad"] = wgrad_synth_shape


def labels_of(kdp_paths):
    labels = []
    for path in kdp_paths:
        kdp = json.loads(Path(path).read_text())
        for kernel in kdp["kernelDescriptors"]:
            labels.append(wgrad_entry_label(kernel["metadata"]))
    return labels


def emit(args) -> int:
    sys.path[:0] = [
        str(args.rocke_root / "platform/python"),
        str(args.rocke_root / "library"),
    ]
    from benchmarks.common.direct_kernel_sweep import plan_for
    from kernels.common.conv_direct_grouped import DirectConvProblem
    from kernels.conv.direct_variants import direct_spec_for_problem
    from kernels.conv.kernel_identity import KernelIdentity, identity_supports_problem

    rocke = (
        DirectConvProblem,
        identity_supports_problem,
        plan_for,
        direct_spec_for_problem,
    )
    files = []
    for g in args.graphs:
        files += (
            sorted(glob.glob(os.path.join(g, "*.json"))) if os.path.isdir(g) else [g]
        )
    keep = None
    if args.graph_map:
        keep = set()
        for line in Path(args.graph_map).read_text().splitlines()[1:]:
            cols = line.split("\t")
            if (
                cols[1] == args.direction
                and cols[2] == "nchw"
                and cols[3] in ("fp16", "bf16")
            ):
                keep.add(cols[0])
    problems = []
    # A record is keyed by its graph's file name; a name two --graphs directories share
    # keys by its whole path instead, so neither record overwrites the other.
    names = collections.Counter(os.path.basename(f) for f in files)
    for f in files:
        if keep is not None and os.path.basename(f) not in keep:
            continue
        prob = GRAPH_PROBLEM.get(args.direction, graph_problem)(
            json.loads(Path(f).read_text()), args.direction
        )
        if prob is None:
            continue
        name = os.path.basename(f) if names[os.path.basename(f)] == 1 else str(f)
        problems.append((name, prob))
        if args.perturb:
            for i, q in enumerate(perturbations(prob)):
                problems.append((f"{name}~{i}", q))
    labels = labels_of(args.kdp)
    identities = [
        KernelIdentity.from_label(
            wgrad_parts(label)[1] if is_wgrad_label(label) else label
        )
        for label in labels
    ]
    pairs = [
        (name, prob, label, identity)
        for name, prob in problems
        for label, identity in zip(labels, identities)
    ]
    if args.synth:
        # Each label against problems of its own caps (every other label declines them).
        for label, identity in zip(labels, identities):
            shape = identity
            if args.direction in SYNTH_SHAPE:
                shape = SYNTH_SHAPE[args.direction](label, identity)
            for i, prob in enumerate(synthetic_problems(shape)):
                pairs.append((f"synth~{i}", prob, label, identity))
    accepted = 0
    with open(args.cases, "w") as cases, open(args.records, "w") as records:
        for name, prob, label, identity in pairs:
            cases.write(f"{name}\t{' '.join(str(v) for v in prob)}\t{label}\n")
            rec = RECORD.get(args.direction, python_record)(
                identity, label, prob, rocke
            )
            accepted += rec.startswith("A")
            records.write(f"{name}\t{label}\t{rec}\n")
    print(
        f"problems {len(problems)} labels {len(labels)} pairs {len(pairs)} accepted {accepted}"
    )
    return 0


def compare(args) -> int:
    def read(path):
        out = {}
        for line in Path(path).read_text().splitlines():
            name, label, rec = line.split("\t")
            out[(name, label)] = rec
        return out

    py, cpp = read(args.python), read(args.cpp)
    keys = sorted(set(py) | set(cpp))
    bad = [(k, py.get(k), cpp.get(k)) for k in keys if py.get(k) != cpp.get(k)]
    accepted = sum(1 for k in keys if py.get(k, "").startswith("A"))
    graphs = {k[0] for k in keys if "~" not in k[0]}
    print(
        f"pairs {len(keys)} graphs {len(graphs)} python-accepted {accepted} mismatches {len(bad)}"
    )
    for key, a, b in bad[: args.show]:
        print(f"{key[0]} {key[1]}\n  py : {a}\n  cpp: {b}")
    return 1 if bad else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("emit")
    e.add_argument("--rocke-root", type=Path, default=DEFAULT_ROCKE_ROOT)
    e.add_argument("--direction", choices=sorted(NODE_TYPE), default="fwd")
    e.add_argument("--graphs", action="append", required=True)
    e.add_argument("--graph-map", default=None)
    e.add_argument("--kdp", action="append", required=True)
    e.add_argument("--cases", required=True)
    e.add_argument("--records", required=True)
    e.add_argument("--perturb", action="store_true")
    e.add_argument("--synth", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("python")
    c.add_argument("cpp")
    c.add_argument("--show", type=int, default=20)
    args = parser.parse_args(argv)
    return emit(args) if args.cmd == "emit" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
