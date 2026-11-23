#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
r"""Generate the golden vectors for the bf16 TN tilewright model test in test_nn.cpp.

Writes tests/include/golden_tw_bf16_tn.hpp. The header is checked in. Run this script only to
change the golden cases or after the weights change, then re-run the tests:

    python3 gen_golden_tw_bf16_tn.py [--ml-recommender <gemmaiperf>/ml_recommender]

It needs numpy, PyYAML and torch (CPU is enough), and the fetched weights for the model below.

The numbers come from the training side of the pipeline, not from Origami:

  * features   lib/features.py  compute_generic_features(), split into query / item / interaction
  * routing    lib/grid.py + lib/subcells.py  (base cell, then the manifest's split tree)
  * scoring    lib/model.py  apply_whiten() and GenericTwoTower.score_pairs()

Everything the C++ side computes at inference (Origami's gemm_tilewright feature builders, the
whitening, the towers, the interaction MLP, the temperature and the routing in twrec/rank.cpp) is
therefore checked against an independent implementation.

The model is gfx950 bf16 TN:  gfx950_Cijk_Alik_Bljk_BBS_BH_BiasSB_HAS_SAV_UserArgs
(A transposed, B not, bf16 inputs and output).

Two things make the Python side comparable to the C++ side:

  * Hardware. features.py asks origami for the hardware constants. Here they are pinned to the
    values of make_hardware(950) in tests/include/common.hpp, which is the hardware the C++ test
    ranks with. A change to make_hardware(950) means regenerating this header.
  * Weights. The deployed weights are int4 with one scale per tensor. They are dequantized here
    exactly as twrec/b64_decode.cpp does it (scale * (nibble - 8), in float32) and loaded into
    GenericTwoTower, so the golden scores include the quantization.

The configs are taken from the routed cell's smart-K whitelist, so the runtime scores every one
of them. Their vector widths are varied so the item features that are not part of the whitelist
signature are exercised too. Occupancy is not: see KNOBS.
"""

import argparse
import base64
import hashlib
import os
import sys

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ML = os.path.normpath(
    os.path.join(HERE, *([".."] * 5), "gemmaiperf", "ml_recommender"))
DEFAULT_WEIGHTS = os.path.normpath(
    os.path.join(HERE, "..", "..", "data", "nn", "tilewright", "gfx950"))
DEFAULT_OUT = os.path.normpath(
    os.path.join(HERE, "..", "include", "golden_tw_bf16_tn.hpp"))

MANIFEST = "gfx950_Cijk_Alik_Bljk_BBS_BH_BiasSB_HAS_SAV_UserArgs.tilewright.yaml"
ARCH = "gfx950"
QD, ID, XD = 55, 12, 37

# make_hardware(950) in tests/include/common.hpp.
HARDWARE_950 = {
    "N_CU": 256,
    "lds_capacity_bytes": 163840,
    "L2_capacity_bytes": 4000000,
    "mem_bw_per_wg_coefficients": [0.0, 0.008, 0.0],
    "parallel_mi_cu": 1,
    "CU_per_L2": 256 // 8,
    "compute_clock_ghz": 1.2,
    "NUM_XCD": 8,
}

# (m, n, k, batch). TN bf16. Not powers of two, so the modular-alignment features are non-trivial.
PROBLEMS = [
    (3000, 4608, 2048, 1),
]
N_CONFIGS = 4

# (occupancy, grvw_a, grvw_b, gwvw_d) per config, in order.
#
# Keep these inside the distribution the model was trained on. Occupancy was always 1 in the
# training data (occupancy_norm has mean 1/9 and std ~1e-5 in the manifest's whitening), so any
# other value whitens to a z-score near 10^4 and the score is meaningless. The vector widths do
# vary in training (std 0.2 to 0.3 after the /8 scaling), so those are varied here.
KNOBS = [(1, 8, 8, 4), (1, 4, 8, 2), (1, 8, 4, 8), (1, 2, 2, 1)]

# Keeps the picked tiles comfortably inside the LDS limit; the C++ test asserts they are scored.
MAX_LDS_BYTES = 65536

MIN_SCORE_GAP = 1e-2  # scores closer than this could swap order from float rounding alone


def load_yaml(path):
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    with open(path) as f:
        return yaml.load(f, Loader=loader)


def decode_int4(b64, count):
    """TWREC int4: float32 scale, then nibbles (low first); value = scale * (nibble - 8)."""
    raw = base64.b64decode(b64)
    scale = np.frombuffer(raw[:4], dtype="<f4")[0]
    packed = np.frombuffer(raw[4:], dtype=np.uint8)
    assert packed.size == (count + 1) // 2, "int4 payload size"
    nib = np.empty(packed.size * 2, dtype=np.uint8)
    nib[0::2] = packed & 0x0F
    nib[1::2] = packed >> 4
    return (scale * (nib[:count].astype(np.float32) - np.float32(8.0))).astype(np.float32)


def decode_fp32(b64, count):
    raw = base64.b64decode(b64)
    out = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    assert out.size == count, "fp32 payload size"
    return out


def decode_tensors(tensors, e, h, ih):
    counts = {
        "q_w0": (h * QD, "int4"), "q_b0": (h, "fp32"),
        "q_w2": (h * h, "int4"), "q_b2": (h, "fp32"),
        "q_w4": (e * h, "int4"), "q_b4": (e, "fp32"),
        "i_w0": (h * ID, "int4"), "i_b0": (h, "fp32"),
        "i_w2": (e * h, "int4"), "i_b2": (e, "fp32"),
        "x_w0": (ih * XD, "int4"), "x_b0": (ih, "fp32"),
        "x_w2": (ih, "int4"), "x_b2": (1, "fp32"),
    }
    out = {}
    for name, (count, dtype) in counts.items():
        t = tensors[name]
        assert t["dtype"] == dtype, "%s dtype %s" % (name, t["dtype"])
        fn = decode_int4 if dtype == "int4" else decode_fp32
        out[name] = fn(t["data_b64"], count)
    return out


def build_student(mdl, cell, tensors):
    e, h, ih = cell["embed_dim"], cell["hidden_dim"], cell["inter_hidden"]
    t = decode_tensors(tensors, e, h, ih)
    net = mdl.GenericTwoTower(QD, ID, XD, embed_dim=e, hidden_dim=h, inter_hidden=ih)
    sd = {
        "q_proj.0.weight": t["q_w0"].reshape(h, QD), "q_proj.0.bias": t["q_b0"],
        "q_proj.2.weight": t["q_w2"].reshape(h, h), "q_proj.2.bias": t["q_b2"],
        "q_proj.4.weight": t["q_w4"].reshape(e, h), "q_proj.4.bias": t["q_b4"],
        "i_proj.0.weight": t["i_w0"].reshape(h, ID), "i_proj.0.bias": t["i_b0"],
        "i_proj.2.weight": t["i_w2"].reshape(e, h), "i_proj.2.bias": t["i_b2"],
        "inter_mlp.0.weight": t["x_w0"].reshape(ih, XD), "inter_mlp.0.bias": t["x_b0"],
        "inter_mlp.2.weight": t["x_w2"].reshape(1, ih), "inter_mlp.2.bias": t["x_b2"],
        "temperature": np.float32(cell["temperature"]),
    }
    net.load_state_dict({k: torch.as_tensor(v) for k, v in sd.items()}, strict=True)
    net.eval()
    return net


def norms_of(cell):
    w = cell["whitening"]
    return {
        "q_mean": w["query"]["mean"], "q_std": w["query"]["std"],
        "i_mean": w["item"]["mean"], "i_std": w["item"]["std"],
        "x_mean": w["interaction"]["mean"], "x_std": w["interaction"]["std"],
    }


def route(grid, subcells, manifest, m, n, k, batch, have_cells):
    """Leaf cell of the shape, as rank.cpp resolves it: walk the splits, then drop '#' segments
    until a cell with a model is found."""
    tree = {
        s["parent"]: subcells.SplitRule(
            cell=s["parent"], axis=s["axis"], threshold=int(s["threshold"]),
            lo_label=s["lo"], hi_label=s["hi"])
        for s in manifest["routing"]["splits"]
    }
    label = subcells.assign_subcell(grid.cell_key(m, n, k, batch), m, n, k, batch, tree)
    cur = label
    while cur not in have_cells:
        i = cur.rfind("#")
        assert i > 0, "no model cell for %s" % label
        cur = cur[:i]
    return label, cur


def c_float(v):
    v = float(np.float32(v))
    assert np.isfinite(v), "non-finite golden value"
    s = "%.9g" % v
    if not any(ch in s for ch in ".en"):
        s += ".0"
    return s + "f"


def c_array(values):
    return "{" + ", ".join(c_float(v) for v in values) + "}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ml-recommender", default=DEFAULT_ML,
                    help="path of gemmaiperf/ml_recommender (default: %(default)s)")
    ap.add_argument("--weights-dir", default=DEFAULT_WEIGHTS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    sys.path.insert(0, args.ml_recommender)
    from lib import features as fs
    from lib import grid, subcells
    from lib import model as mdl

    # Pin the hardware so features.py never needs a HIP device or the origami binding.
    fs._HW_CACHE[(0, ARCH)] = dict(HARDWARE_950)

    manifest_path = os.path.join(args.weights_dir, MANIFEST)
    sidecar_path = manifest_path.replace(".tilewright.yaml", ".tilewright.wts.yaml")
    manifest = load_yaml(manifest_path)
    sidecar = load_yaml(sidecar_path)

    assert manifest["metadata"]["feature_names_hash"] == fs.feature_names_hash(), \
        "manifest was trained with a different feature catalog than features.py"
    assert (len(fs.query_feature_names()), len(fs.item_feature_names()),
            len(fs.interaction_feature_names())) == (QD, ID, XD)

    cells = {c["label"]: c for c in manifest["cells"]}
    weights = {c["label"]: c["tensors"] for c in sidecar["cells"]}

    cases = []
    for (m, n, k, batch) in PROBLEMS:
        label, cell_label = route(grid, subcells, manifest, m, n, k, batch, cells)
        cell = cells[cell_label]
        net = build_student(mdl, cell, weights[cell_label])
        norms = norms_of(cell)

        sigs, seen = [], set()
        for sig in cell["smart_k"]:
            sig = tuple(int(x) for x in sig)
            mt_m, mt_n, mt_k = sig[0:3]
            if (mt_m + mt_n) * mt_k * 2 > MAX_LDS_BYTES or sig in seen:
                continue
            seen.add(sig)
            sigs.append(sig)
            if len(sigs) == N_CONFIGS:
                break
        assert len(sigs) == N_CONFIGS, "cell %s has too few usable smart-K entries" % cell_label

        query, rows = None, []
        for sig, (occ, grvw_a, grvw_b, gwvw_d) in zip(sigs, KNOBS):
            feats = fs.compute_generic_features(
                m=m, n=n, k=k, batch=batch,
                a_transpose="T", b_transpose="N",
                a_dtype="bf16", b_dtype="bf16", c_dtype="bf16", d_dtype="bf16", mi_dtype="bf16",
                mt_m=sig[0], mt_n=sig[1], mt_k=sig[2],
                mi_m=sig[3], mi_n=sig[4], mi_k=sig[5],
                occupancy=occ, cache_hints_a=sig[6], cache_hints_b=sig[7],
                grvw_a=grvw_a, grvw_b=grvw_b, gwvw_d=gwvw_d,
                arch=ARCH, as_dict=True)
            q, it, ix = fs.split_features(feats)
            if query is None:
                query = q
            assert q == query, "the query features must not depend on the config"
            rows.append((sig, occ, grvw_a, grvw_b, gwvw_d, it, ix))

        # The C++ side holds the features as float32, so whiten the float32 values.
        q32 = np.asarray([query], dtype=np.float32)
        i32 = np.asarray([r[5] for r in rows], dtype=np.float32)
        x32 = np.asarray([r[6] for r in rows], dtype=np.float32)
        qw, iw, xw = mdl.apply_whiten(
            np.repeat(q32, len(rows), axis=0), i32, x32, norms)
        with torch.no_grad():
            scores = net.score_pairs(
                torch.from_numpy(qw), torch.from_numpy(iw), torch.from_numpy(xw)).numpy()

        # Best first, as rank_configs returns them.
        order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[order]
        gaps = np.abs(np.diff(sorted_scores))
        assert gaps.size == 0 or gaps.min() > MIN_SCORE_GAP, \
            "scores too close to pin an order: %s" % sorted_scores
        cases.append({
            "problem": (m, n, k, batch), "label": label, "cell": cell_label,
            "query": query, "rows": [rows[i] + (float(scores[i]),) for i in order],
        })
        print("problem M=%d N=%d K=%d B=%d -> cell %s" % (m, n, k, batch, cell_label))
        for r in cases[-1]["rows"]:
            print("  mt=%s mi=%s cache=%s occ=%d grvw=(%d,%d) gwvw=%d  score=% .6f" % (
                r[0][0:3], r[0][3:6], r[0][6:8], r[1], r[2], r[3], r[4], r[-1]))

    sha = hashlib.sha256()
    with open(sidecar_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)

    out = []
    w = out.append
    w("// Copyright Advanced Micro Devices, Inc., or its affiliates.")
    w("// SPDX-License-Identifier: MIT")
    w("//")
    w("// GENERATED by tests/fixtures/gen_golden_tw_bf16_tn.py. Do not edit; regenerate.")
    w("//")
    w("// Golden vectors for the gfx950 bf16 TN tilewright model, computed by the training side")
    w("// (gemmaiperf ml_recommender: lib/features.py, lib/model.py) on the deployed int4 weights.")
    w("//   manifest              %s" % MANIFEST)
    w("//   sidecar sha256        %s" % sha.hexdigest())
    w("//   FEATURES_VERSION      %s" % fs.FEATURES_VERSION)
    w("//   feature_names_hash    %s" % fs.feature_names_hash())
    w("//   torch                 %s" % torch.__version__)
    w("// Hardware is make_hardware(950) from tests/include/common.hpp.")
    w("")
    w("#pragma once")
    w("")
    w("#include <cstddef>")
    w("")
    w("namespace golden_tw_bf16_tn {")
    w("")
    w("inline constexpr const char* kManifest = \"%s\";" % MANIFEST)
    w("")
    w("inline constexpr std::size_t kQueryDim = %d;" % QD)
    w("inline constexpr std::size_t kItemDim = %d;" % ID)
    w("inline constexpr std::size_t kInteractionDim = %d;" % XD)
    w("")
    w("// One scored config. The expected score is for the problem of the enclosing case.")
    w("struct Config {")
    w("  std::size_t mt_m, mt_n, mt_k, mi_m, mi_n, mi_k;")
    w("  int cache_hints_a, cache_hints_b, occupancy;")
    w("  std::size_t grvw_a, grvw_b, gwvw_d;")
    w("  float item[kItemDim];")
    w("  float interaction[kInteractionDim];")
    w("  float score;")
    w("};")
    w("")
    w("// A bf16 TN problem, its query features, and its configs ordered best score first.")
    w("struct Case {")
    w("  std::size_t m, n, k, batch;")
    w("  const char* cell;  // leaf cell the problem routes to (information only)")
    w("  float query[kQueryDim];")
    w("  std::size_t n_configs;")
    w("  Config configs[%d];" % N_CONFIGS)
    w("};")
    w("")
    w("inline constexpr Case kCases[] = {")
    for c in cases:
        m, n, k, b = c["problem"]
        w("    {%d, %d, %d, %d," % (m, n, k, b))
        w("     \"%s\"," % c["cell"])
        w("     %s," % c_array(c["query"]))
        w("     %d," % len(c["rows"]))
        w("     {")
        for (sig, occ, ga, gb, gd, it, ix, score) in c["rows"]:
            w("         {%d, %d, %d, %d, %d, %d," % tuple(sig[0:6]))
            w("          %d, %d, %d," % (sig[6], sig[7], occ))
            w("          %d, %d, %d," % (ga, gb, gd))
            w("          %s," % c_array(it))
            w("          %s," % c_array(ix))
            w("          %s}," % c_float(score))
        w("     }},")
    w("};")
    w("")
    w("}  // namespace golden_tw_bf16_tn")
    w("")

    with open(args.out, "w", newline="\n") as f:
        f.write("\n".join(out))
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
