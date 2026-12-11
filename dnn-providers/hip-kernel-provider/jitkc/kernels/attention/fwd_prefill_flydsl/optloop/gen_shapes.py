#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tuning and held-out shape sets for the gfx950 optimization loop (public model configs).
Writes tuning.json / heldout.json sweep specs (tools/jitkc_sweep.py) with an A/A variant.
"""
import json

# (name, model, batch, hq, hkv, d, seq, causal, window_left, dtype)
TUNING = [
    ("l70b_s8k_c", "Llama-3.1-70B", 1, 64, 8, 128, 8192, 1, -1, "bf16"),
    ("q32b_s16k_c", "Qwen3-32B", 1, 64, 8, 128, 16384, 1, -1, "bf16"),
    ("l70b_b4s4k_c", "Llama-3.1-70B", 4, 64, 8, 128, 4096, 1, -1, "bf16"),
    ("l8b_s16k_c", "Llama-3.1-8B", 1, 32, 8, 128, 16384, 1, -1, "bf16"),
    ("q8b_b4s8k_c", "Qwen3-8B", 4, 32, 8, 128, 8192, 1, -1, "bf16"),
    ("l8b_s8k_nc", "Llama-3.1-8B", 1, 32, 8, 128, 8192, 0, -1, "bf16"),
    ("q32b_b4s2k_nc", "Qwen3-32B", 4, 64, 8, 128, 2048, 0, -1, "bf16"),
    ("mis7b_s16k_sw", "Mistral-7B", 1, 32, 8, 128, 16384, 1, 4095, "bf16"),
    ("mis7b_b4s8k_sw", "Mistral-7B", 4, 32, 8, 128, 8192, 1, 4095, "bf16"),
    ("oss_s8k_c", "gpt-oss-120b", 1, 64, 8, 64, 8192, 1, -1, "bf16"),
    ("oss_b4s4k_c", "gpt-oss-120b", 4, 64, 8, 64, 4096, 1, -1, "bf16"),
    ("oss_s8k_sw128", "gpt-oss-120b", 1, 64, 8, 64, 8192, 1, 127, "bf16"),
    ("g3_12b_s8k_c", "Gemma-3-12B", 1, 16, 8, 256, 8192, 1, -1, "bf16"),
    ("g3_12b_s8k_sw1k", "Gemma-3-12B", 1, 16, 8, 256, 8192, 1, 1023, "bf16"),
    ("l8b_s8k_c_f16", "Llama-3.1-8B", 1, 32, 8, 128, 8192, 1, -1, "f16"),
    ("oss_b4s4k_c_f16", "gpt-oss-120b", 4, 64, 8, 64, 4096, 1, -1, "f16"),
    ("l8b_b4s1k_c", "Llama-3.1-8B", 4, 32, 8, 128, 1024, 1, -1, "bf16"),
]
HELDOUT = [
    ("q25_7b_s6k_c", "Qwen2.5-7B", 1, 28, 4, 128, 6144, 1, -1, "bf16"),
    ("l32_3b_s12k_c", "Llama-3.2-3B", 1, 24, 8, 128, 12288, 1, -1, "bf16"),
    ("phi3m_b2s3k_nc", "Phi-3-medium", 2, 40, 10, 128, 3072, 0, -1, "bf16"),
    ("oss20b_s12k_c_f16", "gpt-oss-20b", 1, 64, 8, 64, 12288, 1, -1, "f16"),
    ("g3_4b_b4s4k_c", "Gemma-3-4B", 4, 8, 4, 256, 4096, 1, -1, "bf16"),
    ("mis7b_s12k_sw_f16", "Mistral-7B", 1, 32, 8, 128, 12288, 1, 4095, "f16"),
    ("l70b_b2s2k_c", "Llama-3.1-70B", 2, 64, 8, 128, 2048, 1, -1, "bf16"),
]


def shape(row):
    name, model, b, hq, hkv, d, s, causal, wl, dt = row
    # the shipped gfx950 catalog instance for this class (flydsl_sdpa_cdna.catalog.json)
    knobs = {
        "dtype": dt,
        "head_dim": d,
        "head_dim_v": d,
        "causal": causal,
        "block_m": 64,
    }
    if d == 256:
        knobs.update(block_m=128, waves_per_eu=1)
    prob = {
        "batch": b,
        "heads_q": hq,
        "heads_kv": hkv,
        "heads_v": hkv,
        "seqlen_q": s,
        "seqlen_kv": s,
        "head_dim_qk": d,
        "head_dim_v": d,
        "causal": causal,
        "bottom_right": 0,
        "window_left": wl,
        "window_right": 0,
        "write_lse": 1,
    }
    return {"name": name, "model": model, "problem": prob, "knobs": knobs}


for fn, rows in (("tuning.json", TUNING), ("heldout.json", HELDOUT)):
    spec = {
        "descriptor": "../flydsl_sdpa_cdna.jitkcd.json",
        "target": "gfx950",
        "shapes": [shape(r) for r in rows],
        "variants": {"aa": {"knobs": {}}},
    }
    json.dump(spec, open(fn, "w", newline="\n"), indent=1)

# Step 0 winners (kernels/attention/NOTES.md, gfx950 Step 0): the baseline every later round is paired against.
STEP0 = {
    "l70b_s8k_c": {
        "block_m": 128
    },  # re-sweep after lpt: 128 ties 256 (causal d128 pinned to 128)
    "q32b_s16k_c": {"block_m": 128},
    "l70b_b4s4k_c": {"block_m": 128},  # re-sweep after lpt: 128 1.085x over 256
    "l8b_s16k_c": {"block_m": 128},
    "q8b_b4s8k_c": {"block_m": 128},
    "l8b_s8k_nc": {"block_m": 256, "k_pipe": 1, "kv_align": 64},
    "q32b_b4s2k_nc": {"block_m": 256, "k_pipe": 1, "kv_align": 64},
    "mis7b_s16k_sw": {"block_m": 128},
    "mis7b_b4s8k_sw": {"block_m": 128},
    "oss_s8k_c": {"block_m": 128, "k_pipe": 1},
    "oss_b4s4k_c": {"block_m": 128, "k_pipe": 1},
    "oss_s8k_sw128": {"block_m": 64, "k_pipe": 1},
    "g3_12b_s8k_c": {"block_m": 128, "k_pipe": 1},
    "g3_12b_s8k_sw1k": {"block_m": 128, "k_pipe": 1},
    "l8b_s8k_c_f16": {"block_m": 128},
    "oss_b4s4k_c_f16": {"block_m": 128, "k_pipe": 1},
    "l8b_b4s1k_c": {"block_m": 128},
}


def step0_rule(knobs, prob):
    """The Step 0 rule for shapes outside the tuning set (held-out)."""
    d, causal = knobs["head_dim"], knobs["causal"]
    wl = prob["window_left"]
    k = {}
    if d == 256:
        return {"k_pipe": 1}
    if 0 <= wl < 2 * 64:
        return {"block_m": 64, "k_pipe": 1}
    if d == 128 and causal:
        k["block_m"] = (
            128  # Step 0 re-sweep after lpt: 128 ties or beats 256 on every causal d128 row
        )
    elif d == 128:
        k.update(block_m=256, k_pipe=1, kv_align=64)
    else:
        k.update(block_m=128, k_pipe=1)
    return k


for fn, rows in (("tuning_step0.json", TUNING), ("heldout_step0.json", HELDOUT)):
    shapes = []
    for r in rows:
        s = shape(r)
        s["knobs"].update(STEP0.get(s["name"]) or step0_rule(s["knobs"], s["problem"]))
        shapes.append(s)
    spec = {
        "descriptor": "../flydsl_sdpa_cdna.jitkcd.json",
        "target": "gfx950",
        "shapes": shapes,
        "variants": {"aa": {"knobs": {}}},
    }
    json.dump(spec, open(fn, "w", newline="\n"), indent=1)
    open(fn, "a", newline="\n").write("\n")


# Milestone specs: the shipped baseline (the base tree's catalog knobs) against the final configuration.
for fn, rows, tuned in (
    ("milestone_tuning.json", TUNING, True),
    ("milestone_heldout.json", HELDOUT, False),
):
    shapes = []
    for r in rows:
        s = shape(r)
        ck = STEP0.get(s["name"]) if tuned else None
        s["cand_knobs"] = dict(
            ck if ck is not None else step0_rule(s["knobs"], s["problem"])
        )
        shapes.append(s)
    spec = {
        "descriptor": "../flydsl_sdpa_cdna.jitkcd.json",
        "target": "gfx950",
        "shapes": shapes,
        "variants": {"final": {"knobs": {}}},
    }
    json.dump(spec, open(fn, "w", newline="\n"), indent=1)
    open(fn, "a", newline="\n").write("\n")
