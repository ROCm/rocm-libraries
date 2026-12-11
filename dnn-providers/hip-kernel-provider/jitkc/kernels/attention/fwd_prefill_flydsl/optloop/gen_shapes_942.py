#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""gfx942 (MI325X) sweep specs over the gfx950 leg's tuning and held-out sets (gen_shapes.py), so results compare
across GPUs. Writes into optloop/942/:

  cat_<class>.json   the shipped gfx942 catalog's instances for each shape class, paired against the class's
                     priority-100 instance (the autotune emulation that defines the shipped baseline per row)
  tuning.json, heldout.json   the rows with the shipped baseline knobs (filled from the catalog sweep: BASE942)

Classes and their catalog members come from flydsl_sdpa_cdna.catalog.json (gfx942, the base tree's FlyDSL set).
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "942")
sys.path.insert(0, HERE)
_cwd = os.getcwd()
os.chdir(
    tempfile.mkdtemp()
)  # gen_shapes writes its gfx950 specs on import; keep them out of the tree
import gen_shapes  # noqa: E402

os.chdir(_cwd)
TUNING, HELDOUT, shape = gen_shapes.TUNING, gen_shapes.HELDOUT, gen_shapes.shape
DESC = "../../flydsl_sdpa_cdna.jitkcd.json"


def klass(sh):
    k = sh["knobs"]
    d, c = k["head_dim"], k["causal"]
    return "d%d_%s" % (d, "c" if c else "nc")


# Per class: the priority-100 catalog instance (reference) and the class's other catalog instances (variants).
CATALOG = {
    "d128_c": (
        {"block_m": 128, "kv_gpfetch": 0},
        {
            "bm64": {"block_m": 64, "kv_gpfetch": 1},
            "bm256": {"block_m": 256, "kv_gpfetch": 1},
        },
    ),
    "d128_nc": (
        {"block_m": 128, "kv_align": 64},
        {
            "bm128_kva0": {"kv_align": 0},
            "bm64": {"block_m": 64},
            "bm64_kva0": {"block_m": 64, "kv_align": 0},
            "bm256": {"block_m": 256},
            "bm256_kva0": {"block_m": 256, "kv_align": 0},
        },
    ),
    "d64_c": (
        {"block_m": 128, "waves_per_eu": 3},
        {"bm64": {"block_m": 64, "waves_per_eu": 0}},
    ),
    "d256_c": (
        {"block_m": 128, "kv_gpfetch": 0, "k_chunk": 128, "waves_per_eu": 0},
        {"bm64": {"block_m": 64}},
    ),
}

# The shipped baseline per row: the fastest catalog instance from the catalog sweep (journal: gfx942 baseline).
# Catalog sweep result (gfx942 baseline entry): causal d128 block_m 256 (1.10-1.43x over the priority-100 block_m 128
# kv_gpfetch 0 object), non-causal d128 block_m 256 kv_align 64 (1.26-1.36x), d64 block_m 128 waves_per_eu 3 except
# the window-128 row (block_m 64, 1.045x), d256 the priority-100 object (block_m 64 0.51-0.62x).
_BM256 = {"block_m": 256, "kv_gpfetch": 1}
BASE942 = dict(
    {
        n: _BM256
        for n in (
            "l70b_s8k_c q32b_s16k_c l70b_b4s4k_c l8b_s16k_c q8b_b4s8k_c mis7b_s16k_sw mis7b_b4s8k_sw l8b_s8k_c_f16 "
            "l8b_b4s1k_c q25_7b_s6k_c l32_3b_s12k_c mis7b_s12k_sw_f16 l70b_b2s2k_c"
        ).split()
    },
    l8b_s8k_nc={"block_m": 256},
    q32b_b4s2k_nc={"block_m": 256},
    phi3m_b2s3k_nc={"block_m": 256},
    oss_s8k_sw128={"block_m": 64, "waves_per_eu": 0},
)


def base_knobs(sh):
    k = dict(sh["knobs"])
    k.pop("waves_per_eu", None)
    k.update(CATALOG[klass(sh)][0])
    k.update(BASE942.get(sh["name"], {}))
    return k


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = [shape(r) for r in TUNING + HELDOUT]
    for cls, (ref, variants) in CATALOG.items():
        shapes = []
        for sh in rows:
            if klass(sh) != cls:
                continue
            sh = dict(sh, knobs=dict(sh["knobs"]))
            sh["knobs"].pop("waves_per_eu", None)
            sh["knobs"].update(ref)
            shapes.append(sh)
        spec = {
            "descriptor": DESC,
            "target": "gfx942",
            "shapes": shapes,
            "variants": dict(
                {"aa": {"knobs": {}}}, **{n: {"knobs": v} for n, v in variants.items()}
            ),
        }
        with open(os.path.join(OUT, "cat_%s.json" % cls), "w", newline="\n") as f:
            json.dump(spec, f, indent=1)
            f.write("\n")
    for fn, rws in (("tuning.json", TUNING), ("heldout.json", HELDOUT)):
        shapes = []
        for r in rws:
            sh = shape(r)
            sh["knobs"] = base_knobs(sh)
            shapes.append(sh)
        spec = {
            "descriptor": DESC,
            "target": "gfx942",
            "shapes": shapes,
            "variants": {"aa": {"knobs": {}}},
        }
        with open(os.path.join(OUT, fn), "w", newline="\n") as f:
            json.dump(spec, f, indent=1)
            f.write("\n")

    # Milestone: the shipped baseline (knobs above, compiled from the tree before the gfx950 leg, passed as
    # --baseline) against the final configuration (the same per-row knobs; every later default applies).
    for fn, rws in (
        ("milestone_tuning.json", TUNING),
        ("milestone_heldout.json", HELDOUT),
    ):
        shapes = []
        for r in rws:
            sh = shape(r)
            sh["knobs"] = base_knobs(sh)
            sh["cand_knobs"] = dict(FINAL942.get(sh["name"], {}))
            shapes.append(sh)
        spec = {
            "descriptor": DESC,
            "target": "gfx942",
            "shapes": shapes,
            "variants": {"final": {"knobs": {}}},
        }
        with open(os.path.join(OUT, fn), "w", newline="\n") as f:
            json.dump(spec, f, indent=1)
            f.write("\n")


# Final per-row knob changes over the baseline knobs (journal: gfx942 Step 0 re-sweep after the V layout): d256
# causal without a window takes block_m 256 (the rule, also for the held-out row).
FINAL942 = {"g3_12b_s8k_c": {"block_m": 256}, "g3_4b_b4s4k_c": {"block_m": 256}}

if __name__ == "__main__":
    main()
