#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Generate the batchnorm inference bundles from the test plan.

Reads the declarations in ``batchnorm_inference_plan.py`` and the level rules
below, and writes, for each level (quick, standard, comprehensive, full):

    BatchnormInference/Default              batchnorm inference
    BatchnormInference/Alignment            batchnorm inference, tensors past an aligned address
    BatchnormInferencePointwise/Default     batchnorm inference -> one pointwise epilogue
    BatchnormInferencePointwise/Residual    batchnorm inference -> add -> relu_fwd

Each directory gets ``graph.template.json``, ``sweep.json`` and a ``support.json``
(existing claims are kept for claim case ids that still exist; claims are harvested
with ``--write-support-claims``, never written here). The generator is deterministic:
the same plan gives the same bytes. Every case carries a ``purpose`` (claim |
probe | regression), the plan items it implements (``plan_items``) and its size
class in its metadata. A graph is written once, in the lowest level and the
earliest rule that builds it; the plan items of its duplicates are merged into
it. An owned file the generator no longer writes, for example when a topology
leaves a level, is removed (listed with ``--dry-run``). See
``docs/test-plans/batchnorm-inference.md``.

Usage:
    generate_batchnorm_inference_bundles.py [--bundle-dir <integration-test-bundles>] [--report] [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import batchnorm_inference_plan as P
import bundle_generator_common as common
from bundle_generator_common import ph, tensor_template

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import support_sidecar  # noqa: E402,F401
from bundle_discovery import (  # noqa: E402
    SWEEP_MANIFEST_NAME,
    SWEEP_SUPPORT_NAME,
    SWEEP_TEMPLATE_NAME,
)

GENERATOR = "generate_batchnorm_inference_bundles.py"
GENERATOR_VERSION = "2"
REFERENCE_SOURCE = (
    "hipDNN reference executors, auto verification (GPU reference, then CPU)"
)
DEFAULT_BUNDLE_DIR = Path(__file__).resolve().parents[1] / "integration-test-bundles"

# role -> uid, per topology
UIDS = {
    "plain": dict(y=0, x=1, bias=2, inv_variance=3, mean=4, scale=5),
    "aligned": dict(y=0, x=1, bias=2, inv_variance=3, mean=4, scale=5),
    "fused": dict(y=0, out=1, bias=2, inv_variance=3, mean=4, scale=5, x=6),
    "residual": dict(
        y=0, t1=1, out=2, bias=3, inv_variance=4, mean=5, scale=6, x=7, res=8
    ),
}
DEFAULT_ALIGNMENT = 16

# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------


def _bn_node(u):
    return {
        "compute_data_type": ph("attributes.bn_compute"),
        "inputs": {
            "bias_tensor_uid": u["bias"],
            "inv_variance_tensor_uid": u["inv_variance"],
            "mean_tensor_uid": u["mean"],
            "scale_tensor_uid": u["scale"],
            "x_tensor_uid": u["x"],
        },
        "name": "BatchnormInference_0",
        "outputs": {"y_tensor_uid": u["y"]},
        "type": "BatchnormInferenceAttributes",
    }


def _pointwise_node(name, operation, in_0, in_1, out, clips):
    return {
        "compute_data_type": "float",
        "inputs": {
            "axis_tensor_uid": None,
            "elu_alpha": None,
            "in_0_tensor_uid": in_0,
            "in_1_tensor_uid": in_1,
            "in_2_tensor_uid": None,
            "operation": operation,
            "relu_lower_clip": clips[0],
            "relu_lower_clip_slope": clips[1],
            "relu_upper_clip": clips[2],
            "softplus_beta": None,
            "swish_beta": None,
        },
        "name": name,
        "outputs": {"out_0_tensor_uid": out},
        "type": "PointwiseAttributes",
    }


def template(topo):
    u = UIDS[topo]
    nodes = [_bn_node(u)]
    names = {"y": "BatchnormInference_0::Y", "x": "X"}
    virtual = {}
    name = "BatchnormInferenceTest"
    if topo == "fused":
        nodes.append(
            _pointwise_node(
                "Pointwise_1",
                ph("attributes.pointwise_op"),
                u["y"],
                None,
                u["out"],
                (
                    ph("attributes.relu_lower_clip"),
                    ph("attributes.relu_lower_clip_slope"),
                    ph("attributes.relu_upper_clip"),
                ),
            )
        )
        names.update(x="x", out="Pointwise_1::OUT_0")
        virtual["y"] = ph("attributes.y_virtual")
        name = "BatchnormFwd+ActivTest"
    elif topo == "residual":
        nodes.append(
            _pointwise_node(
                "Pointwise_1", "add", u["y"], u["res"], u["t1"], (None, None, None)
            )
        )
        nodes.append(
            _pointwise_node(
                "Pointwise_2", "relu_fwd", u["t1"], None, u["out"], (None, None, None)
            )
        )
        names.update(
            x="x", t1="Pointwise_1::OUT_0", out="Pointwise_2::OUT_0", res="residual"
        )
        virtual.update(y=True, t1=True)
        name = "BatchnormFwd+Add+ActivTest"
    elif topo == "aligned":
        name = "BatchnormInferenceAlignmentTest"
    tensors = []
    for role, uid in sorted(u.items(), key=lambda kv: kv[1]):
        extra = {"alignment": ph(f"alignment.{uid}")} if topo == "aligned" else {}
        tensors.append(
            tensor_template(
                uid, names.get(role, role), virtual.get(role, False), **extra
            )
        )
    return {
        "compute_data_type": "float",
        "intermediate_data_type": "float",
        "io_data_type": ph("io_data_type"),
        "is_override_shape_enabled": False,
        "name": name,
        "nodes": nodes,
        "tensors": tensors,
    }


# --------------------------------------------------------------------------
# Case -> sweep entry
# --------------------------------------------------------------------------


def tensor_specs(c):
    """uid -> (dims, strides, dtype) for every tensor of the case."""
    u = UIDS[c["topo"]]
    xd = P.x_dims(c)
    ynp = None if c["np"] in P.X_ONLY_NP else c["np"]
    out = (xd, P.strides(xd, c["yl"], ynp), c["yt"])
    spec = {u["x"]: (xd, P.strides(xd, c["xl"], c["np"]), c["xt"])}
    if P.is_fused(c):
        spec[u["y"]] = (xd, P.strides(xd, c["yl"]), c["inter_t"])
        spec[u["out"]] = out
    else:
        spec[u["y"]] = out
    if c["topo"] == "residual":
        spec[u["t1"]] = (xd, P.strides(xd, c["yl"]), c["inter_t"])
        spec[u["res"]] = (xd, P.strides(xd, c["yl"]), c["yt"])
    for role in P.STAT_ROLES:
        spec[u[role]] = (
            P.stat_dims(c, role),
            P.stat_strides(c, role),
            P.role_type(c, role),
        )
    return spec


def input_recipes(c, case_id):
    u = UIDS[c["topo"]]
    rec = P.value_recipes(c)
    inputs = {
        u[role]: common.recipe(spec, common.seed(case_id, u[role]))
        for role, spec in rec.items()
    }
    return {str(k): v for k, v in sorted(inputs.items())}


def case_values(c):
    attrs = {"bn_compute": c["comp"]}
    if c["topo"] == "fused":
        act = P.ACTS[c["act"]]
        attrs.update(
            pointwise_op=act.op,
            relu_lower_clip=act.lo,
            relu_lower_clip_slope=act.slope,
            relu_upper_clip=act.hi,
            y_virtual=c["yv"],
        )
    values = {
        "io_data_type": c["xt"],
        "attributes": attrs,
        "tensors": [
            {"uid": uid, "dims": d, "strides": s, "data_type": t}
            for uid, (d, s, t) in sorted(tensor_specs(c).items())
        ],
    }
    if c["topo"] == "aligned":
        u = UIDS["aligned"]
        placed = {u["x"], u["y"]}
        values["alignment"] = {
            str(uid): c["align"] if uid in placed else DEFAULT_ALIGNMENT
            for uid in sorted(u.values())
        }
    return values


ROLES_TOKEN = {"all": "", "affine": "a", "stats": "s"}


def case_id(c):
    """``<shape>_<rank>d[_i<spatial>]_n<N>c<C>_<dtype>[_p..][_y..][_c..]_<layout>[...]``
    (section 4.1)."""
    parts = [c["ids"][0].lower(), f"{c['rank']}d"]
    if c["sp"]:
        parts.append("i" + common.tok(c["sp"]))
    parts.append(f"n{c['n']}c{c['c']}")
    dt = P.SHORT[c["xt"]]
    if c["pt"] != "float":
        dt += f"_p{ROLES_TOKEN[c['pt_roles']]}{P.SHORT[c['pt']]}"
    if c["yt"] != c["xt"]:
        dt += f"_y{P.SHORT[c['yt']]}"
    if c["comp"] != "float":
        dt += f"_c{P.SHORT[c['comp']]}"
    parts.append(dt)
    parts.append(c["xl"] if c["xl"] == c["yl"] else f"x{c['xl']}y{c['yl']}")
    if c["np"]:
        parts.append(c["np"].replace("_", ""))
    if c["np_stats"]:
        parts.append("npstat")
    if c["stats_rank"] != "full":
        parts.append(P.STATS_TOKEN[c["stats_rank"]])
    if c["align"] is not None:
        parts.append(f"al{c['align']}")
    if c["topo"] == "fused":
        parts.append(c["act"])
        if not c["yv"]:
            parts.append("tap")
    if c["topo"] == "residual":
        parts.append("add" + c["act"])
    if P.is_fused(c) and c["inter_t"] != "float":
        parts.append(f"v{P.SHORT[c['inter_t']]}")
    if P.VALUE_TOKEN[c["vals"]]:
        parts.append(P.VALUE_TOKEN[c["vals"]])
    return "_".join(parts)


@dataclass
class Item:
    """A case, its written id and the plan items of the duplicates merged into it."""

    case: dict
    id: str
    merged: set = field(default_factory=set)

    def plan_items(self):
        return sorted(
            set(self.case["ids"]) | P.axis_items(self.case) | self.merged,
            key=_item_key,
        )


def _item_key(item):
    return (
        P.PLAN_ITEMS.index(item) if item in P.PLAN_ITEMS else len(P.PLAN_ITEMS),
        item,
    )


def operation(c):
    if c["topo"] == "fused":
        return "BatchnormInference+" + P.ACTS[c["act"]].op
    if c["topo"] == "residual":
        return "BatchnormInference+add+" + P.ACTS[c["act"]].op
    return "BatchnormInference"


def sweep_case(item):
    c, cid = item.case, item.id
    meta = {
        "format_version": 2 if c["align"] is not None else 1,
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "reference_source": REFERENCE_SOURCE,
        "operation": operation(c),
        "plan_items": item.plan_items(),
        "purpose": P.purpose(c),
        "size_class": c["size"],
        "seed": common.seed(cid, "case"),
        "inputs": input_recipes(c, cid),
    }
    if c["align"] is not None:
        u = UIDS[c["topo"]]
        meta["start_offsets"] = [
            {"uid": u[role], "start_offset": c["align"]} for role in ("x", "y")
        ]
    notes = []
    probe = P.probe_reasons(c)
    if probe:
        notes.append("probe: " + "; ".join(probe))
    if c.get("regression"):
        notes.append("regression: " + c["regression"])
    if c.get("src"):
        notes.append(c["src"])
    grid_y = P.gpu_ref_grid_y(c)
    if grid_y > P.GPU_REF_GRID_Y_MAX:
        meta["no_gpu_reference"] = True
        notes.append(
            f"no_gpu_reference: the GPU reference needs {grid_y:,} blocks on grid Y, above "
            f"{P.GPU_REF_GRID_Y_MAX:,}; remove once it has a grid-stride loop on the "
            "spatial axis (plan section 6)"
        )
    if notes:
        meta["notes"] = "; ".join(notes)
    total = P.tensor_bytes(c)
    if total > (1 << 30):
        meta["minimum_vram_mb"] = int(total * 2 / (1 << 20)) + 1
    return {"id": cid, "values": case_values(c), "metadata": meta}


# --------------------------------------------------------------------------
# Level rules (section 4.1)
# --------------------------------------------------------------------------

CORE_TAGS = ("F1", "F6", "F7", "F13")


def pair(i):
    return P.PAIRS[i % len(P.PAIRS)]


def upair(i):
    return P.UPAIRS[i % len(P.UPAIRS)]


def rotated(k):
    return P.CLAIM_ACTS[k % len(P.CLAIM_ACTS)]


def s_cells():
    """(shape id, rank) of every S shape, in catalog order."""
    return [(sid, r) for sid in P.S_SHAPES for r in P.s_ranks(sid)]


def _quick():
    """The smoke set: S1 fp32 at every rank and layout; the golden cases of quick
    add one fp16, one bf16 and one upcast case and three fused cases."""
    for r in P.RANKS:
        for lay in P.LAYOUTS:
            yield P.shape_S("S1", r, xl=lay, xt="float", add=CORE_TAGS)


def _core_cells():
    """Every core cell, plain and fused, and the S1 features of the PR gate."""
    S = P.shape_S
    for r in P.RANKS:
        for lay, dt in P.PAIRS:
            yield S("S1", r, xl=lay, xt=dt, add=CORE_TAGS)
    for r in P.RANKS:
        yield S("S1", r, xl="cf", xt="half", yt="float")
        yield S("S1", r, xl="cl", xt="bfloat16", yt="float")
    yield S("S1", 2, xt="half", pt="half")
    yield S("S1", 2, np="np_row")
    for r in P.RANKS:
        for lay, dt in P.PAIRS:
            yield S("S1", r, topo="fused", xl=lay, xt=dt, add=CORE_TAGS)
    for ri, r in enumerate(P.RANKS):
        for k, act in enumerate(P.CLIPS):
            lay, dt = pair(ri * len(P.CLIPS) + k)
            yield S("S1", r, topo="fused", act=act, xl=lay, xt=dt)
    for act in P.PROBE_ACTS:
        yield S("S1", 2, topo="fused", act=act)


def _standard():
    S = P.shape_S
    yield from _core_cells()
    for i, (sid, r) in enumerate((sid, r) for sid, r in s_cells() if sid != "S1"):
        lay, dt = pair(i)
        yield S(sid, r, xl=lay, xt=dt)
    for j, (sid, r) in enumerate(
        (sid, r) for sid in ("S4", "S6", "S9") for r in P.s_ranks(sid)
    ):
        lay, dt = upair(j)
        yield S(sid, r, xl=lay, xt=dt, yt="float")
    for k, hid in enumerate(P.H_SHAPES):
        lay, dt = pair(k)
        yield P.shape_H(hid, 2, xl=lay, xt=dt)
    for r in P.RANKS:
        dt = P.CORE_DTYPES[r - 1]
        yield P.shape_H("H12", r, xl="cf", xt=dt)  # channels-first vector width 2
        yield P.shape_H("H13", r, xl="cl", xt=dt)  # channels-last vector width 2
    for lay, dt in (pair(1), pair(3)):
        yield P.shape_M("M7", xl=lay, xt=dt)
    for topo in ("plain", "fused"):
        for lay in P.LAYOUTS:
            for dt in ("float", "half"):
                yield P.shape_M("M8", topo=topo, xl=lay, xt=dt)
    for lay in P.LAYOUTS:
        yield P.shape_M("M9", xl=lay, xt="half")
    yield P.shape_M("M14", xl="cf", xt="float")
    yield P.shape_M("M14", xl="cl", xt="bfloat16")
    for r in P.RANKS:
        lay, dt = pair(r)
        yield S("S1", r, xl=lay, xt=dt, vals="constant")
    yield S("S1", 2, xl="cl", xt="half", vals="zero_scale")
    for dt in P.CORE_DTYPES:
        yield S("S1", 2, xl="cf", xt=dt, vals="tinyvar")
    for dt in ("float", "bfloat16"):
        yield S("S1", 2, xl="cl", xt=dt, vals="midvar")
        yield S("S1", 2, topo="fused", xt=dt, vals="tinyvar")
    # rejection probes
    for r in P.RANKS:
        for dt in P.HALF_DTYPES:
            yield S("S1", r, xt=dt, pt=dt)
    for dt in P.HALF_DTYPES:
        for roles in ("affine", "stats"):
            yield S("S1", 2, xt=dt, pt=dt, pt_roles=roles)
    for dt in P.HALF_DTYPES:
        yield S("S1", 2, xt=dt, pt=dt, comp=dt)
    yield S("S1", 2, xt="float", yt="half")
    yield S("S1", 2, xt="half", yt="bfloat16")
    for r in P.RANKS:
        for np in P.NONPACKED:
            yield S("S1", r, np=np)
    for dt in ("float", "half"):
        yield S("S1", 2, xl="cf", xt=dt, np="np_batch")
    yield S("S1", 2, np="np_overlap")
    for r in P.RANKS:
        yield S("S1", r, xl="cf", yl="cl")
    for dt in P.CORE_DTYPES:
        yield P.rank_probe(0, xt=dt)
    yield P.rank_probe(4)
    for sr in ("2", "2a", "2s", "act"):
        yield S("S1", 2, stats_rank=sr)
    for dt in P.CORE_DTYPES:
        yield S("S1", 2, xt=dt, align=P.BYTES[dt])
    yield S("S1", 2, xt="half", align=1)
    # fused
    for act in P.CLIPS:
        for r in P.RANKS:
            for lay, dt in P.PAIRS:
                yield S("S1", r, topo="fused", act=act, xl=lay, xt=dt)
    for dt in ("float", "half"):
        yield S(
            "S1",
            2,
            topo="fused",
            act="relu_slope0",
            xt=dt,
            regression=P.REGRESSIONS["slope0"],
        )
    for r in P.RANKS:
        lay, dt = upair(r)
        yield S("S1", r, topo="fused", xl=lay, xt=dt, yt="float")
    for k, act in enumerate(P.CLIPS):
        for j, (lay, dt) in enumerate(P.UPAIRS):
            r = P.RANKS[(k + j) % len(P.RANKS)]
            yield S("S1", r, topo="fused", act=act, xl=lay, xt=dt, yt="float")
    for j, (sid, r) in enumerate(
        (sid, r) for sid in ("S4", "S6", "S9") for r in P.s_ranks(sid)
    ):
        lay, dt = pair(j)
        yield S(sid, r, topo="fused", act=rotated(j), xl=lay, xt=dt)
    for dt in P.CORE_DTYPES:
        yield S("S1", 2, topo="fused", act="identity", xt=dt)
    for act in P.PROBE_ACTS:
        for r in P.RANKS:
            yield S("S1", r, topo="fused", act=act)
    for act in P.EPILOGUES:
        if P.ACTS[act].role == "declined":
            yield S("S1", 2, topo="fused", act=act)
    yield S("S1", 2, topo="residual")
    for dt in P.HALF_DTYPES:
        yield S("S1", 2, topo="fused", xt=dt, inter_t=dt)
    yield S("S1", 2, topo="fused", xt="half", pt="half")
    yield S("S1", 2, topo="fused", yv=False)
    # #16803 runs in sweep order: the clamp case, then the lower-clip-only case.
    for act in ("clamp", "relu_lo0p1"):
        yield S("S5", 2, topo="fused", act=act, regression=P.REGRESSIONS["clip_cache"])


def _comprehensive():
    S = P.shape_S
    for sid, r in s_cells():
        for lay, dt in P.PAIRS:
            yield S(sid, r, xl=lay, xt=dt)
    for sid, r in s_cells():
        for lay, dt in P.UPAIRS:
            yield S(sid, r, xl=lay, xt=dt, yt="float")
    for lid in P.L_SHAPES:
        for r in P.RANKS:
            for lay, dt in P.PAIRS:
                yield P.shape_L(lid, r, xl=lay, xt=dt)
    for k, hid in enumerate(P.H_SHAPES):
        for lay, dt in P.PAIRS:
            yield P.shape_H(hid, 2, xl=lay, xt=dt)
        for r in (1, 3):
            for lay, dt in (pair(k), pair(k + 3)):
                yield P.shape_H(hid, r, xl=lay, xt=dt)
    for k, mid in enumerate(m for m in P.M_LAYERS if m != "M7"):
        for lay, dt in (pair(k), pair(k + 3)):
            yield P.shape_M(mid, xl=lay, xt=dt)
    for lay, dt in P.PAIRS:
        yield P.shape_M("M7", xl=lay, xt=dt)
    for topo in ("plain", "fused"):
        for lay, dt in P.PAIRS:
            yield P.shape_M("M10", topo=topo, xl=lay, xt=dt)
    yield P.shape_M("M12", xl="cf", xt="float")
    yield P.shape_M("M12", xl="cl", xt="bfloat16")
    for r in P.RANKS:
        for dt in P.CORE_DTYPES:
            yield S("S1", r, xl="cf", xt=dt, vals="tinyvar")
            yield S("S1", r, xl="cl", xt=dt, vals="large")
    for dt in P.CORE_DTYPES:
        yield S("S1", 2, xt=dt, vals="cancel")
    for r in P.RANKS:
        for dt in ("float", "bfloat16"):
            yield S("S1", r, xl="cf", xt=dt, vals="midvar")
    # rejection probes
    for r in P.RANKS:
        for lay in P.LAYOUTS:
            for dt in P.HALF_DTYPES:
                yield S("S1", r, xl=lay, xt=dt, pt=dt)
                yield S("S1", r, xl=lay, xt=dt, pt=dt, comp=dt)
    for ri, r in enumerate(P.RANKS):
        for di, dt in enumerate(P.CORE_DTYPES):
            yield S("S1", r, xt=dt, np=P.NONPACKED[(ri + di) % 2])
            yield S("S1", r, xl="cf", yl="cl", xt=dt)
    for dt in ("float", "half"):
        yield S("S1", 2, xt=dt, np_stats=True)
    for r in P.RANKS:
        for dt in P.CORE_DTYPES:
            yield S("S1", r, xl="cl", xt=dt, align=P.BYTES[dt])
    # fused
    k = 0
    for sid, r in s_cells():
        for lay, dt in P.PAIRS:
            yield S(sid, r, topo="fused", act=rotated(k), xl=lay, xt=dt)
            k += 1
    for r in P.RANKS:
        for lay, dt in P.PAIRS:
            yield P.shape_L("L1", r, topo="fused", act=rotated(k), xl=lay, xt=dt)
            k += 1
    for j, lid in enumerate(("L4", "L5", "L6")):
        lay, dt = pair(j)
        yield P.shape_L(lid, 2, topo="fused", act=rotated(j), xl=lay, xt=dt)
    for j, mid in enumerate(("M1", "M2", "M5")):
        for lay, dt in (pair(j), pair(j + 3)):
            yield P.shape_M(mid, topo="fused", xl=lay, xt=dt)
    for r in P.RANKS:
        for j, (lay, dt) in enumerate(P.UPAIRS):
            yield P.shape_L(
                "L1", r, topo="fused", act=rotated(r + j), xl=lay, xt=dt, yt="float"
            )
    for mid, act in (("M3", "relu"), ("M4", "relu6")):
        for lay, dt in (upair(0), upair(3)):
            yield P.shape_M(mid, topo="fused", act=act, xl=lay, xt=dt, yt="float")
    yield P.shape_M("M11", topo="fused", xl="cl", xt="half")
    for r in P.RANKS:
        for lay, dt in (pair(r), pair(r + 3)):
            yield S("S1", r, topo="fused", act="identity", xl=lay, xt=dt)
    for r in P.RANKS:
        for lay, dt in P.PAIRS:
            yield S("S1", r, topo="fused", act="leaky", xl=lay, xt=dt)
    for r in P.RANKS:
        for dt in P.CORE_DTYPES:
            yield S("S1", r, topo="fused", act="relu_lo0p1", xt=dt)


def _full():
    for lid in P.L_SHAPES:
        for r in P.RANKS:
            for lay, dt in P.UPAIRS:
                yield P.shape_L(lid, r, xl=lay, xt=dt, yt="float")
    for mid in P.M_LAYERS:
        for lay, dt in P.PAIRS:
            yield P.shape_M(mid, xl=lay, xt=dt)
    for lay, dt in (pair(0), pair(4), pair(2)):
        yield P.shape_M("M13", xl=lay, xt=dt)
    for xid in ("X1", "X2", "X4"):
        for dt in P.CORE_DTYPES:
            yield P.shape_X(xid, xt=dt)
    for dt in P.HALF_DTYPES:
        yield P.shape_X("X3", xt=dt)
        yield P.shape_X("X5", xt=dt)
    yield P.shape_X("X6", xt="float")
    for lid in P.L_SHAPES:
        for r in P.RANKS:
            for lay, dt in P.PAIRS:
                for act in P.CLAIM_ACTS:
                    yield P.shape_L(lid, r, topo="fused", act=act, xl=lay, xt=dt)
    for mid in ("M1", "M2"):
        for lay, dt in (upair(0), upair(3)):
            yield P.shape_M(mid, topo="fused", xl=lay, xt=dt, yt="float")
    for act in P.CLAIM_ACTS:
        yield P.shape_X("X1", topo="fused", act=act, xt="half")


RULES = {
    "quick": _quick,
    "standard": _standard,
    "comprehensive": _comprehensive,
    "full": _full,
}


def rules(level):
    yield from RULES[level]()
    for gid, (glevel, c) in P.golden_cases().items():
        if glevel == level:
            yield dict(c, ids=tuple(c["ids"]) + (gid,))


def check(c, level):
    """None, or why the generator must not write the case."""
    reason = P.legal(c)
    probe = P.purpose(c) == "probe"
    if reason and not (probe and reason in P.BUNDLE_REACHABLE_RULES):
        return f"illegal case {c['ids']}: {reason}"
    if P.signature(c) not in P.SIGNATURES and not probe:
        return f"{case_id(c)} has no reference signature {P.signature(c)}"
    if c["vals"] not in P.VALUE_REGIMES:
        return f"{case_id(c)}: unknown value regime {c['vals']}"
    if not P.fits(c, level) and c["size"] != "X":
        return f"{case_id(c)} is over the level ceiling"
    problem = P.fill_problem(c)
    if problem:
        return f"{case_id(c)}: {problem}"
    return None


def build():
    """All levels, cumulative-deduplicated: a graph appears in the lowest level and
    earliest rule that holds it, and the plan items of its duplicates merge into it.
    Returns {level: [Item]} and the dropped counts."""
    seen = {}
    result = {}
    dropped = Counter()
    for level in P.LEVELS:
        out = []
        for c in rules(level):
            problem = check(c, level)
            if problem:
                raise SystemExit(f"{level}: {problem}")
            key = P.canon(c)
            survivor = seen.get(key)
            if survivor is not None:
                survivor.merged.update(c["ids"])
                if c.get("regression") and not survivor.case.get("regression"):
                    survivor.case = dict(survivor.case, regression=c["regression"])
                dropped[f"{level}: duplicate graph (plan items merged)"] += 1
                continue
            item = Item(c, case_id(c))
            seen[key] = item
            out.append(item)
        counts = Counter((i.case["topo"], i.id) for i in out)
        for i in out:
            if counts[(i.case["topo"], i.id)] > 1:
                i.id = f"{i.id}_{P.short_hash(i.case)}"
        result[level] = out
    return result, dropped


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

dump = common.dump


def support_json(bundle_dir, level, sub, claim_ids):
    """The sidecar of the sweep ``sub`` in ``level``: the harvested claims of the
    sweep's cases in ``claim_ids`` (its cases that are not probes), from the sidecars
    of the same sweep in every level (section 4.2)."""
    return common.sidecar_text(bundle_dir, P.LEVELS, level, sub, claim_ids)


def value_keys(values):
    keys = {"io_data_type"} | {f"attributes.{k}" for k in values["attributes"]}
    return keys | {f"alignment.{k}" for k in values.get("alignment", {})}


def render(result, bundle_dir):
    """{relative path: text} of every file the generator owns."""
    files = {}
    for level, items in result.items():
        by_topo = defaultdict(list)
        for item in items:
            by_topo[item.case["topo"]].append(item)
        for topo in P.TOPOLOGIES:
            if not by_topo[topo]:
                continue
            op, name = P.BUNDLE_DIR[topo]
            rel = Path(level) / op / name
            tpl = template(topo)
            need = common.placeholders(tpl)
            entries = []
            for item in by_topo[topo]:
                e = sweep_case(item)
                have = value_keys(e["values"])
                if have != need:
                    raise SystemExit(
                        f"{rel}/{item.id}: value keys {sorted(have ^ need)} do not match the template"
                    )
                entries.append(e)
            files[rel / SWEEP_TEMPLATE_NAME] = dump(tpl)
            files[rel / SWEEP_MANIFEST_NAME] = dump({"version": 1, "cases": entries})
            files[rel / SWEEP_SUPPORT_NAME] = support_json(
                bundle_dir,
                level,
                Path(op) / name,
                {i.id for i in by_topo[topo] if P.purpose(i.case) != "probe"},
            )
    return files


def traceability(result):
    """Plan items with no case, and items that cases name but the plan does not
    declare. Both lists must be empty."""
    used = set()
    for items in result.values():
        for i in items:
            used.update(i.plan_items())
    orphans = [p for p in P.PLAN_ITEMS if p not in used]
    undeclared = sorted(used - set(P.PLAN_ITEMS))
    return orphans, undeclared


def report(result, dropped):
    print("Cases by level and topology (own level; cumulative in the last column)")
    total = 0
    print("  ".join(f"{h:>14}" for h in ("level", *P.TOPOLOGIES, "own", "cumulative")))
    for level, items in result.items():
        cnt = Counter(i.case["topo"] for i in items)
        total += len(items)
        row = [level] + [cnt[t] for t in P.TOPOLOGIES] + [len(items), total]
        print("  ".join(f"{v:>14}" for v in row))
    print("\nBy purpose and size class")
    for level, items in result.items():
        pur = Counter(P.purpose(i.case) for i in items)
        sz = Counter(i.case["size"] for i in items)
        print(f"  {level:<14} {dict(sorted(pur.items()))}  {dict(sorted(sz.items()))}")
    print("\nLargest x per level (elements)")
    for level, items in result.items():
        own = [
            i for i in items if i.case["size"] != "X" or P.purpose(i.case) == "claim"
        ]
        if own:
            big = max(own, key=lambda i: P.elements(i.case))
            print(f"  {level:<14} {P.elements(big.case):>13,}  {big.id}")
    behaviours = {
        (c["rank"], c["xl"], c["yl"], P.signature(c), c["act"], c["size"])
        for items in result.values()
        for c in (i.case for i in items)
    }
    print(
        f"\nDistinct (rank, layout, signature, activation, size class): {len(behaviours)}"
    )
    golden = {
        g: i.id
        for items in result.values()
        for i in items
        for g in i.plan_items()
        if g.startswith("G")
    }
    print("\nGolden cases")
    for g in sorted(golden, key=lambda g: int(g[1:])):
        print(f"  {g:<4} {golden[g]}")
    print("\nTrade-off register (not built)")
    for tid, text in P.TRADEOFFS.items():
        print(f"  {tid}: {text}")
    if dropped:
        print("\nDropped:")
        for k, v in sorted(dropped.items()):
            print(f"  {k}: {v}")


def stale_files(files, bundle_dir):
    """Owned files on disk that the generator no longer writes, for example when a
    topology leaves a level."""
    owned = {SWEEP_TEMPLATE_NAME, SWEEP_MANIFEST_NAME, SWEEP_SUPPORT_NAME}
    on_disk = {
        p.relative_to(bundle_dir)
        for level in P.LEVELS
        for op, name in set(P.BUNDLE_DIR.values())
        for p in (bundle_dir / level / op / name).glob("*")
        if p.name in owned
    }
    return sorted(on_disk - set(files))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    ap.add_argument(
        "--report",
        action="store_true",
        help="print counts, golden cases and the register",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="write nothing; list the files that would change",
    )
    args = ap.parse_args(argv)

    result, dropped = build()
    orphans, undeclared = traceability(result)
    if orphans or undeclared:
        if orphans:
            print(f"plan items with no case: {', '.join(orphans)}", file=sys.stderr)
        if undeclared:
            print(f"undeclared plan items: {', '.join(undeclared)}", file=sys.stderr)
        return 2
    files = render(result, args.bundle_dir)
    changed = []
    for rel, text in files.items():
        path = args.bundle_dir / rel
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            changed.append(rel)
            if not args.dry_run:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(text)
    stale = stale_files(files, args.bundle_dir)
    if not args.dry_run:
        for rel in stale:
            (args.bundle_dir / rel).unlink()
    if args.report:
        report(result, dropped)
    verb = "would change" if args.dry_run else "written"
    print(f"\n{len(changed)} file(s) {verb}")
    for rel in changed:
        print(f"  {rel}")
    if stale:
        verb = "would be removed" if args.dry_run else "removed"
        print(f"\n{len(stale)} stale file(s) {verb}")
        for rel in stale:
            print(f"  {rel}")
    return 1 if (changed or stale) and args.dry_run else 0


if __name__ == "__main__":
    sys.exit(main())
