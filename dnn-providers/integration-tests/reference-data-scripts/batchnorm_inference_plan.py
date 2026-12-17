#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Declarations of the batchnorm inference test plan.

Axes, legality, the shape catalog (S, L, M, H, X), ceilings, epilogues,
value recipes and case purposes of ``docs/test-plans/batchnorm-inference.md``.
The bundle generator (``generate_batchnorm_inference_bundles.py``) reads this
module, as a future exhaustive tool will (section 7); nothing here writes files.

A case is a plain dict. Spatial rank ``rank`` counts the spatial dims only, so
rank 2 in the plan (``[N, C]``) is ``rank == 0`` here and rank 6 is ``rank == 4``.
"""

from __future__ import annotations

from collections import namedtuple

import bundle_generator_common as common

LEVELS = ("quick", "standard", "comprehensive", "full")  # bundle directory names

RANKS = (1, 2, 3)  # core spatial ranks; 0 and 4 are probes (F1)
LAYOUTS = ("cf", "cl")  # channels-first, channels-last
CORE_DTYPES = ("float", "half", "bfloat16")
HALF_DTYPES = ("half", "bfloat16")
# The level rules rotate over these by index, so their order is part of the case set.
PAIRS = tuple((lay, dt) for lay in LAYOUTS for dt in CORE_DTYPES)
UPAIRS = tuple((lay, dt) for lay in LAYOUTS for dt in HALF_DTYPES)

SHORT = {"float": "fp32", "half": "fp16", "bfloat16": "bf16"}
BYTES = {"float": 4, "half": 2, "bfloat16": 2}
DTYPE_MAX = {
    "float": 3.4028234663852886e38,
    "half": 65504.0,
    "bfloat16": 3.3895313892515355e38,
}

# (x, scale and bias, mean and inv_variance, y, compute) signatures the references register
# (GpuBatchnormFwdInfSignatureKey.hpp, BatchnormFwdInferenceSignatureKey.hpp).
SIGNATURES = (
    ("float", "float", "float", "float", "float"),
    ("half", "float", "float", "half", "float"),
    ("bfloat16", "float", "float", "bfloat16", "float"),
    ("half", "float", "float", "float", "float"),
    ("bfloat16", "float", "float", "float", "float"),
    ("half", "half", "half", "half", "float"),
    ("bfloat16", "bfloat16", "bfloat16", "bfloat16", "float"),
    ("half", "half", "half", "half", "half"),
    ("bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"),
)

# plain: batchnorm. fused: batchnorm -> one pointwise node. residual: batchnorm -> add
# -> relu_fwd. aligned: the plain graph with tensors placed past an aligned address.
TOPOLOGIES = ("plain", "fused", "residual", "aligned")
BUNDLE_DIR = {
    "plain": ("BatchnormInference", "Default"),
    "fused": ("BatchnormInferencePointwise", "Default"),
    "residual": ("BatchnormInferencePointwise", "Residual"),
    "aligned": ("BatchnormInference", "Alignment"),
}

# Epilogues of the fused graph: pointwise mode, relu_fwd fields (lower clip, lower clip
# slope, upper clip) and role. 0.1 and 0.01 are written as their float32 values, as the
# captured bundles stored them. Roles: "rotate", the claimed ReLU variants the level rules
# rotate through; "pinned", a claim at fixed placements; "edge", a ReLU variant at the
# probe placements; "declined", an epilogue no engine runs (a probe).
Act = namedtuple("Act", "op lo slope hi role")
F32_0P1 = 0.10000000149011612
F32_0P01 = 0.009999999776482582
ACTS = {
    "relu": Act("relu_fwd", None, None, None, "rotate"),
    "relu_lo0": Act("relu_fwd", 0.0, None, None, "rotate"),
    "relu6": Act("relu_fwd", None, None, 6.0, "rotate"),
    "clamp": Act("relu_fwd", F32_0P1, None, 0.5, "rotate"),
    "relu_slope0": Act("relu_fwd", None, 0.0, None, "pinned"),
    "relu_lo0p1": Act("relu_fwd", F32_0P1, None, None, "edge"),
    "leaky": Act("relu_fwd", None, F32_0P01, None, "declined"),
    "identity": Act("identity", None, None, None, "pinned"),
    "sigmoid": Act("sigmoid_fwd", None, None, None, "declined"),
    "tanh": Act("tanh_fwd", None, None, None, "declined"),
    "swish": Act("swish_fwd", None, None, None, "declined"),
    "gelu_tanh": Act("gelu_approx_tanh_fwd", None, None, None, "declined"),
}
CLAIM_ACTS = tuple(a for a, v in ACTS.items() if v.role == "rotate")
CLIPS = tuple(a for a in CLAIM_ACTS if (ACTS[a].lo, ACTS[a].hi) != (None, None))
RELU_ACTS = tuple(a for a, v in ACTS.items() if v.op == "relu_fwd")
PROBE_ACTS = tuple(a for a in RELU_ACTS if ACTS[a].role in ("edge", "declined"))
DECLINED_ACTS = tuple(a for a, v in ACTS.items() if v.role == "declined")
EPILOGUES = tuple(a for a, v in ACTS.items() if v.op != "relu_fwd")

# Elements of x per case, by level (section 3). None: no ceiling.
CEILINGS = {
    "quick": 1 << 16,
    "standard": 1 << 20,
    "comprehensive": 1 << 23,
    "full": None,
}

# F9 non-packed strides: padding added to one dim's extent before the next-slower
# stride is computed. np_row pads the fastest dim (rows of channels-first, the
# channel vector of channels-last); np_chan pads the outermost spatial dim, which
# pads the channel stride of channels-first and the batch stride of channels-last;
# np_batch pads C, so a channels-first x is a channel slice of a wider tensor.
# np_overlap gives x the strides 2 and 3 on its two fastest dims, so elements
# overlap; it applies to x only, as an overlapping output has no defined result.
NONPACKED = ("np_row", "np_chan")
NP_PAD = {"np_row": 3, "np_chan": 1, "np_batch": 16}
X_ONLY_NP = ("np_overlap",)

# Statistic and affine shapes other than [1, C, 1...] (F12, F24): rank 2 for all four,
# for scale and bias only, or for mean and inv_variance only; per activation is
# [1, C, spatial...] for all four, which the frontend rejects (R6).
STATS_RANKS = ("full", "2", "2a", "2s", "act")
STATS_TOKEN = {"2": "stat2d", "2a": "aff2d", "2s": "mv2d", "act": "statact"}
AFFINE_ROLES = ("scale", "bias")
STAT_ONLY_ROLES = ("mean", "inv_variance")

VALUE_REGIMES = (
    "default",
    "constant",
    "zero_scale",
    "tinyvar",
    "large",
    "cancel",
    "midvar",
)
VALUE_TOKEN = {
    "default": "",
    "constant": "const",
    "zero_scale": "zscale",
    "tinyvar": "tinyvar",
    "large": "large",
    "cancel": "cancel",
    "midvar": "midvar",
}

DEFAULTS = dict(
    topo="plain",
    xl="cf",  # x layout
    yl=None,  # y layout; None: same as x (F8 otherwise)
    xt="float",  # x and io type
    yt=None,  # y type (F14); None: same as x
    pt="float",  # statistic and affine type (F15)
    pt_roles="all",  # tensors that take pt: "all", "affine" (scale, bias) or "stats"
    comp="float",  # batchnorm node compute type (F16)
    inter_t="float",  # fused virtual y type (F21)
    yv=True,  # fused y virtual; False makes it a graph output too (F23)
    np=None,  # F9 non-packed kind, on x and y (x only for X_ONLY_NP)
    np_stats=False,  # F9: mean and inv_variance at stride 2
    stats_rank="full",  # F12 and F24, one of STATS_RANKS
    align=None,  # F10: declared alignment and start offset of x and y, in bytes
    act=None,  # epilogue of the fused and residual graphs
    vals="default",  # F17 value regime
)


def new(size, ids, rank, n, c, sp, **kw):
    case = dict(DEFAULTS)
    case.update(size=size, ids=tuple(ids), rank=rank, n=n, c=c, sp=tuple(sp))
    case.update(kw)
    return finalize(case)


def finalize(c):
    c = dict(c)
    if c["yl"] is None:
        c["yl"] = c["xl"]
    if c["yt"] is None:
        c["yt"] = c["xt"]
    if c["align"] is not None and c["topo"] == "plain":
        c["topo"] = "aligned"
    if c["topo"] in ("fused", "residual") and c["act"] is None:
        c["act"] = "relu"
    if c["topo"] in ("plain", "aligned"):
        c["act"] = None
        c["inter_t"] = "float"
        c["yv"] = True
    if c["pt"] == "float":
        c["pt_roles"] = "all"
    if c["rank"] == 0:
        c["xl"] = c["yl"] = "cf"  # [N, C] has one layout
    return c


def is_fused(c):
    return c["topo"] in ("fused", "residual")


# --------------------------------------------------------------------------
# Tensors
# --------------------------------------------------------------------------


def x_dims(c):
    return [c["n"], c["c"], *c["sp"]]


def stat_dims(c, role):
    sr = c["stats_rank"]
    if sr == "act":
        return [1, c["c"], *c["sp"]]
    if (
        sr == "2"
        or (sr == "2a" and role in AFFINE_ROLES)
        or (sr == "2s" and role in STAT_ONLY_ROLES)
    ):
        return [1, c["c"]]
    return [1, c["c"]] + [1] * c["rank"]


def strides(dims, layout, np=None):
    """Strides of ``dims`` (N, C, spatial...) channels-first ('cf') or channels-last
    ('cl'), packed unless ``np`` names a stride kind of section 2.2 (F9)."""
    r = len(dims) - 2
    if np == "np_overlap":
        st = common.strides(dims, layout)
        spatial = list(range(r + 1, 1, -1))
        order = spatial + [1, 0] if layout == "cf" else [1] + spatial + [0]
        st[order[0]], st[order[1]] = 2, 3
        span = 1 + (dims[order[0]] - 1) * 2 + (dims[order[1]] - 1) * 3
        for dim in order[2:]:
            st[dim] = span
            span *= dims[dim]
        return st
    pad = [0] * len(dims)
    if np == "np_row":
        pad[r + 1 if layout == "cf" else 1] = NP_PAD[np]
    elif np == "np_chan" and r:
        pad[2] = NP_PAD[np]
    elif np == "np_batch":
        pad[1] = NP_PAD[np]
    return common.strides(dims, layout, pad)


def stat_strides(c, role):
    st = strides(stat_dims(c, role), "cf")
    if c["np_stats"] and role in STAT_ONLY_ROLES:
        st = [s * 2 for s in st]
    return st


def role_type(c, role):
    """Data type of a statistic or affine tensor."""
    if c["pt_roles"] == "affine" and role not in AFFINE_ROLES:
        return "float"
    if c["pt_roles"] == "stats" and role not in STAT_ONLY_ROLES:
        return "float"
    return c["pt"]


numel = common.numel


def elements(c):
    return numel(x_dims(c))


def tensor_bytes(c):
    """Bytes of x and y as allocated (padded strides included)."""
    xd = x_dims(c)
    ynp = None if c["np"] in X_ONLY_NP else c["np"]
    span = 1 + sum((d - 1) * s for d, s in zip(xd, strides(xd, c["xl"], c["np"])))
    yspan = 1 + sum((d - 1) * s for d, s in zip(xd, strides(xd, c["yl"], ynp)))
    return span * BYTES[c["xt"]] + yspan * BYTES[c["yt"]]


# The GPU reference puts the spatial positions on grid Y, 256 per block channels-first
# and 256 // min(C, 256) channels-last (GpuFpReferenceBatchnorm.cpp, calculateGrid). It
# caps grid Y at the device limit, 65,535 on gfx1030 (some devices report more), and loops
# over the rest, so a case above it covers that loop on such devices (section 6).
GPU_REF_GRID_Y_MAX = 65535


def gpu_ref_grid_y(c):
    local = 256 if c["xl"] == "cf" else 256 // min(c["c"], 256)
    return -(-numel(c["sp"]) // local)


def fits(c, level):
    ceiling = CEILINGS[level]
    return ceiling is None or elements(c) <= ceiling


# --------------------------------------------------------------------------
# Legality (BatchnormInferenceNode::pre_validate_node)
# --------------------------------------------------------------------------

# Rules the frontend's validate() enforces but a serialized bundle never meets: the
# harness deserializes the graph without validating it (section 2.6), so a probe that
# breaks one of these reaches the engines, which must decline it.
BUNDLE_REACHABLE_RULES = ("R6 per-activation statistic shape",)


def legal(c):
    """None if the frontend accepts the graph, else the rule it breaks (section 2.7)."""
    xd = x_dims(c)
    if len(xd) < 2:
        return "R2 x has fewer than 2 dims"
    for role in AFFINE_ROLES + STAT_ONLY_ROLES:
        sd = stat_dims(c, role)
        if len(sd) < 2:
            return "R3 statistic with fewer than 2 dims"
        if sd[0] != 1 or sd[1] != c["c"]:
            return "R4-R5 statistic shape"
        if any(d != 1 for d in sd[2:]):
            return "R6 per-activation statistic shape"
    if min(xd) < 1:
        return "empty dim"
    if is_fused(c) and c["act"] not in ACTS:
        return f"unknown epilogue {c['act']}"
    if c["topo"] == "residual" and ACTS[c["act"]].op != "relu_fwd":
        return "the residual graph ends in relu_fwd"
    if not is_fused(c) and c["act"] is not None:
        return "activation on the plain graph"
    for t in (c["xt"], c["yt"], c["pt"], c["comp"], c["inter_t"]):
        if t not in CORE_DTYPES:
            return f"unknown data type {t}"
    return None


def signature(c):
    return (
        c["xt"],
        role_type(c, "scale"),
        role_type(c, "mean"),
        c["yt"],
        c["comp"],
    )


# --------------------------------------------------------------------------
# Plan axes (section 2). One row per feature a case can carry beyond its shape:
# (feature, applies to the case, probe reason or None). The generator derives the
# case's plan items from the rows that apply and its probe reasons from their
# reasons; a case with any reason is a probe.
# --------------------------------------------------------------------------


def _act_feature(c):
    return "F20" if ACTS[c["act"]].op == "relu_fwd" else "F22"


AXES = (
    (
        "F1",
        lambda c: c["rank"] not in RANKS,
        lambda c: "F1 rank 2" if c["rank"] == 0 else "F1 rank 6",
    ),
    ("F7", lambda c: "cl" in (c["xl"], c["yl"]), None),
    ("F8", lambda c: c["xl"] != c["yl"], lambda c: "F8 mixed layouts"),
    (
        "F9",
        lambda c: bool(c["np"]) or c["np_stats"],
        lambda c: "F9 non-packed strides ("
        + ", ".join(
            ([c["np"]] if c["np"] else []) + (["np_stats"] if c["np_stats"] else [])
        )
        + ")",
    ),
    (
        "F10",
        lambda c: c["align"] is not None,
        lambda c: f"F10 declared alignment {c['align']} below 16",
    ),
    (
        "F12",
        lambda c: c["stats_rank"] in ("2", "2a", "2s"),
        lambda c: "F12 statistic rank below x rank",
    ),
    ("F13", lambda c: c["xt"] != "float", None),
    (
        "F14",
        lambda c: c["yt"] != c["xt"],
        lambda c: None if c["yt"] == "float" else "F14 downcast or cross-type output",
    ),
    ("F15", lambda c: c["pt"] != "float", lambda c: "F15 statistics in the io type"),
    ("F16", lambda c: c["comp"] != "float", lambda c: "F16 node compute type"),
    ("F17", lambda c: c["vals"] != "default", None),
    (
        "F20",
        lambda c: is_fused(c) and _act_feature(c) == "F20",
        lambda c: f"F20 {c['act']}" if ACTS[c["act"]].role == "declined" else None,
    ),
    (
        "F21",
        lambda c: is_fused(c) and c["inter_t"] != "float",
        lambda c: "F21 io-type intermediate",
    ),
    (
        "F22",
        lambda c: c["topo"] == "residual" or (is_fused(c) and _act_feature(c) == "F22"),
        lambda c: (
            "F22 residual add"
            if c["topo"] == "residual"
            else (f"F22 {c['act']}" if ACTS[c["act"]].role == "declined" else None)
        ),
    ),
    (
        "F23",
        lambda c: is_fused(c) and not c["yv"],
        lambda c: "F23 batchnorm output also a graph output",
    ),
    (
        "F24",
        lambda c: c["stats_rank"] == "act",
        lambda c: "F24 per-activation statistics",
    ),
)


def axis_items(c):
    return {f for f, applies, _ in AXES if applies(c)}


def probe_reasons(c):
    why = []
    for _, applies, reason in AXES:
        if applies(c) and reason is not None:
            text = reason(c)
            if text:
                why.append(text)
    return why


def purpose(c):
    return common.purpose(probe_reasons(c), c.get("regression"))


# --------------------------------------------------------------------------
# Value recipes (section 2.4). role -> ("free", lo, hi) or ("fixed", value).
# --------------------------------------------------------------------------

HARNESS_DEFAULT = dict(
    x=("free", -1.0, 1.0),
    scale=("free", -1.0, 1.0),
    bias=("free", -1.0, 1.0),
    mean=("free", -0.1, 0.1),
    inv_variance=("free", 0.5, 1.5),
)
INPUT_ROLES = tuple(HARNESS_DEFAULT)
STAT_ROLES = tuple(sorted(r for r in INPUT_ROLES if r != "x"))
RESIDUAL = ("free", -1.0, 1.0)

# An fp16 output keeps |y| below 2: one fp16 step is then inside the static fp16
# tolerance (atol = rtol = 5e-4) wherever it rounds, so an engine that evaluates the
# formula in another order cannot fail on a rounding tie (section 6).
FP16_BOUND = 2.0
FP16_DEFAULT = dict(
    HARNESS_DEFAULT,
    bias=("free", -0.5, 0.5),
    inv_variance=("free", 0.5, 1.25),
)
# An upper clip must be reached. The fused graph is graded at its loosest node, the
# pointwise fp16 tolerance (atol = rtol = 1e-3), which covers one fp16 step at any
# magnitude, so an fp16 output keeps random per-channel parameters.
# Without a lower clip (ReLU6) x spans [-16, 16], so |y| reaches 25.
CLIP_REACH = dict(HARNESS_DEFAULT, x=("free", -16.0, 16.0))


def clip_band(act):
    """With a lower clip too (clamp) x keeps the default span and the bias is drawn
    inside the band, so about half the outputs fall between the clips and the rest on
    either side."""
    return dict(HARNESS_DEFAULT, bias=("free", act.lo, act.hi))


# A fused case with C 1 or 3 draws one or three channels of parameters, which can clip
# every output; scale 1 and a bias at the middle of the clip band (0 without one) keep
# outputs live.
FEW_CHANNELS = (1, 3)


def large_bound(t):
    """|x| bound so that |y| reaches about a quarter of the type's maximum:
    |y| <= |scale| * (|x| + |mean|) * inv_variance + |bias| <= 1.5 * (a + 0.1) + 1."""
    a = DTYPE_MAX[t] / 4 / 1.5
    return float(f"{a:.2e}")


def upper_clip(c):
    return ACTS[c["act"]].hi if is_fused(c) else None


def clip_band_act(c):
    """The activation when it clips on both sides, else None."""
    if upper_clip(c) is None:
        return None
    act = ACTS[c["act"]]
    return act if act.lo is not None else None


def value_recipes(c):
    v = c["vals"]
    if v == "default":
        band = clip_band_act(c)
        if band is not None:
            rec = clip_band(band)
        elif upper_clip(c) is not None:
            rec = dict(CLIP_REACH)
        elif c["yt"] == "half":
            rec = dict(FP16_DEFAULT)
        else:
            rec = dict(HARNESS_DEFAULT)
        if is_fused(c) and c["c"] in FEW_CHANNELS:
            mid = 0.0 if band is None else (band.lo + band.hi) / 2
            rec.update(scale=("fixed", 1.0), bias=("fixed", mid))
    elif v == "constant":
        rec = dict(
            x=("fixed", 1.5),
            scale=("fixed", 0.5),
            bias=("fixed", 0.25),
            mean=("fixed", 0.5),
            inv_variance=("fixed", 2.0),
        )  # y = 0.5 * (1.5 - 0.5) * 2 + 0.25 = 1.25, exact in every type
    else:
        rec = dict(HARNESS_DEFAULT)
        if v == "zero_scale":
            rec["scale"] = ("fixed", 0.0)
        elif v == "tinyvar":
            rec["inv_variance"] = ("free", 100.0, 1000.0)
        elif v == "large":
            a = min(large_bound(c["xt"]), large_bound(c["yt"]))
            rec["x"] = ("free", -a, a)
        elif v == "cancel":
            rec["x"] = ("free", 0.99, 1.01)
            rec["mean"] = ("fixed", 1.0)
        elif v == "midvar":
            rec["x"] = ("free", -4.0, 4.0)
            rec["inv_variance"] = ("free", 2.0, 30.0)
    if c["topo"] == "residual":
        rec["res"] = RESIDUAL
    return rec


def _hi(spec):
    return abs(spec[1]) if spec[0] == "fixed" else max(abs(spec[1]), abs(spec[2]))


def output_bound(c):
    """Largest |y| the recipes allow, before the epilogue."""
    rec = value_recipes(c)
    bound = _hi(rec["scale"]) * (_hi(rec["x"]) + _hi(rec["mean"])) * _hi(
        rec["inv_variance"]
    ) + _hi(rec["bias"])
    return bound + (_hi(rec["res"]) if "res" in rec else 0.0)


def fill_problem(c):
    """None, or why the case's fill cannot test what it claims (section 2.4)."""
    hi = upper_clip(c)
    if hi is not None and output_bound(c) <= hi:
        return f"the fill never reaches the upper clip {hi}"
    if (
        c["vals"] == "default"
        and c["yt"] == "half"
        and upper_clip(c) is None
        and output_bound(c) >= FP16_BOUND
    ):
        return f"an fp16 output reaches {output_bound(c):.3g} (bound {FP16_BOUND})"
    return None


# --------------------------------------------------------------------------
# Graph identity
# --------------------------------------------------------------------------

LABELS = ("ids", "size", "regression", "src")


def canon(c):
    """Stable key of the graph and its data: everything except the labels."""
    return common.canon(c, LABELS)


def short_hash(c):
    return common.short_hash(canon(c))


# --------------------------------------------------------------------------
# Shape catalog (section 3)
# --------------------------------------------------------------------------

S_DEFAULT_SP = {0: (), 1: (64,), 2: (16, 16), 3: (8, 8, 8), 4: (4, 4, 4, 4)}
S_BASE = dict(n=2, c=16)

# id -> (features, change from the defaults, ranks)
S_SHAPES = {
    "S1": ("core", {}, (1, 2, 3)),
    "S2": ("F2", dict(n=1), (1, 2, 3)),
    "S3": ("F3", dict(c=1), (1, 2, 3)),
    "S4": ("F3", dict(c=3), (1, 2, 3)),
    "S5": ("F3", dict(c=13), (1, 2, 3)),
    "S6": ("F4", dict(sp=7), (1, 2, 3)),
    "S7a": ("F4", dict(sp={2: (16, 1), 3: (8, 1, 8)}), (2, 3)),
    "S7b": ("F4", dict(sp={2: (1, 16)}), (2,)),
    "S8": ("F4", dict(sp=1), (1, 2, 3)),
    "S9": ("F5", dict(n=1, c=256, sp=1), (1, 2, 3)),
}
S_FEATURES = {sid: f for sid, (f, _, _) in S_SHAPES.items()}


def _spatial(change, rank, default):
    if change is None:
        return default
    if isinstance(change, dict):
        return change[rank]
    return (change,) * rank


def _change(change, rank):
    """N, C and spatial of a one-change shape at the S defaults."""
    n = change.get("n", S_BASE["n"])
    c = change.get("c", S_BASE["c"])
    return n, c, _spatial(change.get("sp"), rank, S_DEFAULT_SP[rank])


def shape_S(sid, rank, add=(), **kw):
    _, change, ranks = S_SHAPES[sid]
    if rank in RANKS and rank not in ranks:
        raise ValueError(f"{sid} has no rank {rank}")
    n, c, sp = _change(change, rank)
    ids = [sid] + ([] if S_FEATURES[sid] == "core" else [S_FEATURES[sid]])
    return new("S", ids + list(add), rank, n, c, sp, **kw)


def s_ranks(sid):
    return S_SHAPES[sid][2]


L_BASE = {1: (8, 64, (2048,)), 2: (8, 64, (56, 56)), 3: (4, 32, (8, 28, 28))}
L_ODD_SP = {1: (2047,), 2: (55, 55), 3: (7, 27, 27)}
L_SHAPES = {
    "L1": ("core", {}),
    "L4": ("F3", dict(c=3)),
    "L5": ("F3", dict(c=13)),
    "L6": ("F4", dict(sp=L_ODD_SP)),
}


def shape_L(lid, rank, **kw):
    feat, change = L_SHAPES[lid]
    n, c, sp = L_BASE[rank]
    c = change.get("c", c)
    if "sp" in change:
        sp = change["sp"][rank]
    ids = [lid] + ([] if feat == "core" else [feat])
    return new("L", ids, rank, n, c, sp, **kw)


# id -> (N, C, spatial, source)
M_SHAPES = {
    "M1": (8, 64, (112, 112), "ResNet-50 stem batchnorm"),
    "M2": (8, 256, (56, 56), "ResNet-50 stage-1 batchnorm"),
    "M3": (32, 2048, (7, 7), "ResNet-50 stage-4 batchnorm"),
    "M4": (8, 96, (56, 56), "MobileNetV2 depthwise-block batchnorm"),
    "M5": (2, 32, (32, 32, 32), "3D U-Net batchnorm"),
    "M6": (2, 64, (8, 56, 56), "I3D batchnorm"),
    "M7": (8, 256, (128,), "Conformer convolution-module batchnorm (1D)"),
    "M8": (1, 16, (112, 112), "batch-1 image plane (detection and segmentation)"),
    "M9": (1, 64, (56, 56), "ResNet-50 stage-1 batchnorm at batch 1"),
    "M10": (1, 64, (112, 112), "ResNet-50 stem batchnorm at batch 1"),
    "M11": (2, 96, (56, 56), "MobileNetV2 depthwise-block batchnorm at batch 2"),
    "M12": (1, 16, (512, 512), "segmentation-size plane"),
    "M13": (1, 16, (8, 112, 112), "C3D and I3D stem batchnorm at batch 1"),
    "M14": (4, 64, (1024,), "long 1D sequence"),
}
# The layer sizes the level rules cross with every pair; M8 to M14 sit at fixed places.
M_LAYERS = ("M1", "M2", "M3", "M4", "M5", "M6", "M7")


def shape_M(mid, **kw):
    n, c, sp, src = M_SHAPES[mid]
    return new("M", [mid], len(sp), n, c, sp, src=src, **kw)


# id -> (feature, change from the S defaults, applies at every core rank)
H_SHAPES = {
    "H1": ("F3", dict(c=15)),
    "H2": ("F3", dict(c=17)),
    "H3": ("F3", dict(c=31)),
    "H4": ("F3", dict(c=33)),
    "H5": ("F3", dict(c=63)),
    "H6": ("F3", dict(c=65)),
    "H7": ("F4", dict(sp=15)),
    "H8": ("F4", dict(sp=17)),
    "H9": ("F2", dict(n=3)),
    "H10": ("F2", dict(n=64)),
    "H11": ("F3", dict(c=2048, sp=1)),
    "H12": ("F4", dict(sp={1: (14,), 2: (7, 2), 3: (3, 2, 1)})),
    "H13": ("F3", dict(c=18)),
}


def shape_H(hid, rank, **kw):
    feat, change = H_SHAPES[hid]
    n, c, sp = _change(change, rank)
    return new("H", [hid, feat], rank, n, c, sp, **kw)


X_SHAPES = {
    "X1": (32, 64, (112, 112), "F2", {}),
    "X2": (32, 256, (56, 56), "F2", dict(xl="cl")),
    "X3": (1, 1, (46341, 46341), "F11", {}),
    "X4": (1, 16, (1048576,), "F4", {}),
    "X5": (3, 45, (4000, 4000), "F11", {}),
    "X6": (1, 2, (4501, 4501), "F4", {}),
}


def shape_X(xid, **kw):
    n, c, sp, feat, fixed = X_SHAPES[xid]
    args = dict(fixed)
    args.update(kw)
    ids = [xid, feat] + (["F7"] if xid == "X2" else [])
    return new("X", ids, len(sp), n, c, sp, **args)


def rank_probe(rank, **kw):
    """F1: [N, C] (rank 2) or 4D spatial (rank 6) at the S defaults."""
    return new(
        "S", ["S1", "F1"], rank, S_BASE["n"], S_BASE["c"], S_DEFAULT_SP[rank], **kw
    )


# --------------------------------------------------------------------------
# Escaped bugs (section 4.2): a case that reproduces one is a regression case.
# --------------------------------------------------------------------------

REGRESSIONS = {
    "slope0": "#14363: an explicit relu_lower_clip_slope of 0 must run as plain ReLU",
    "clip_cache": "#16803: MIOpen's fused batchnorm invoker cache ignores the clip "
    "values, so a lower-clip-only ReLU run after a clamp of the same graph reuses the "
    "clamp's clips",
}


# --------------------------------------------------------------------------
# Golden baseline (section 5): id -> (level, case builder). Each is also a
# claim case of its level; the generator merges the G id into that case.
# --------------------------------------------------------------------------


def golden_cases():
    s = shape_S
    return {
        "G1": ("quick", s("S1", 1, xl="cf", xt="float")),
        "G2": ("quick", s("S1", 1, xl="cl", xt="half")),
        "G3": ("quick", s("S1", 2, xl="cf", xt="bfloat16")),
        "G4": ("quick", s("S1", 2, xl="cl", xt="float")),
        "G5": ("standard", s("S1", 3, xl="cf", xt="half")),
        "G6": ("standard", s("S1", 3, xl="cl", xt="bfloat16")),
        "G7": ("quick", s("S1", 2, topo="fused", xl="cf", xt="float")),
        "G8": ("quick", s("S1", 2, topo="fused", act="relu6", xl="cl", xt="half")),
        "G9": ("quick", s("S1", 1, topo="fused", act="clamp", xl="cf", xt="bfloat16")),
        "G10": (
            "standard",
            s("S1", 2, topo="fused", act="relu_slope0", xl="cf", xt="float"),
        ),
        "G11": ("quick", s("S1", 2, xl="cf", xt="half", yt="float")),
        "G12": ("standard", s("S9", 2, xl="cl", xt="bfloat16")),
        "G13": ("standard", s("S1", 2, xl="cf", xt="half", vals="tinyvar")),
        "G14": ("comprehensive", s("S1", 2, xl="cl", xt="bfloat16", vals="large")),
        "G15": ("standard", shape_M("M7", xl="cf", xt="half")),
    }


# --------------------------------------------------------------------------
# Trade-off register (section 4.3). The level rules do not build these products,
# so nothing is trimmed after ids are assigned; the register is printed by --report.
# Each text is the plan's "Product not run" cell, which a unit test compares.
# --------------------------------------------------------------------------

TRADEOFFS = {
    "T1": "Every claimed ReLU variant × every S and M shape × every pair",
    "T2": "Upcast × every S shape before nightly",
    "T3": "F15 and F16 × every S shape",
    "T4": "F8 and F9 × every S shape",
    "T5": "Leaky × every S, L and M shape",
    "T6": "H × every pair in 1D and 3D",
    "T7": "Any 3-way product beyond variant × layout × data type",
    "T8": "A separate `BatchnormFwdInference` sweep",
    "T9": "Every F22 epilogue × every S shape × every pair",
    "T10": "The captured full-tier clip products of `full/BatchnormInferencePointwise` (135 cases)",
    "T11": "F17 value regimes at L and M",
}

# Every plan item a case may name; the generator fails on a declared item with no case
# and on a case naming an undeclared item.
FEATURES = tuple(
    f"F{i}"
    for i in (
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        20,
        21,
        22,
        23,
        24,
    )
)
PLAN_ITEMS = (
    tuple(S_SHAPES)
    + tuple(L_SHAPES)
    + tuple(M_SHAPES)
    + tuple(H_SHAPES)
    + tuple(X_SHAPES)
    + FEATURES
    + tuple(f"G{i}" for i in range(1, 16))
)
