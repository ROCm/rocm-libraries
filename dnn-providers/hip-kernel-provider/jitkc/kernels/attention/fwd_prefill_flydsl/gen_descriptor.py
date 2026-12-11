# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Writes flydsl_sdpa_cdna.jitkcd.json beside this file: the drop-in descriptor for hipDNN's
FlyDSL CDNA SDPA generic prefill kernel (flash_attn_generic.py, `flash_attn_generic_kernel_0`).

The kernarg list is FlyDSL's (generators/_sdpa_cdna_build.py `_PARAMS["generic"]`): each tensor is
its 8-byte global pointer and a 40-byte by-value FlydslLayout4 {i32 extents[4], i64 strides[3]}
(932 bytes in all). The kernel reads only the pointers; the layouts are named <tensor>_e0..e3,
<tensor>_s0..s2. The descriptor also names the operation the kernel computes (sdpa_fwd) and binds every
argument to it as the hip kernel provider's engine packs a dense problem, and gives Q, K, V, O and LSE
their views (tensor) in the operation's axes. Run from anywhere: python3 gen_descriptor.py; --check compares instead of writing, and
exits 1 when the descriptor is out of date.
"""

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "flydsl_sdpa_cdna.jitkcd.json"


# How the kernel addresses each operand, in the sdpa_fwd operation's logical axes ([b, h, s, d]; LSE [b, h, s]),
# with lets for the runtime head widths (v_mask packs V's above Q/K's in head_dim_qk).
VIEWS = {
    "Q": (
        ["batch_size", "num_heads_q", "seq_len", "d_qk"],
        ["stride_q_b", "stride_q_h", "stride_q_n", "1"],
    ),
    "K": (
        ["batch_size", "num_heads_kv", "seq_len_kv", "d_qk"],
        ["stride_kv_b", "stride_kv_h", "stride_kv_n", "1"],
    ),
    "V": (
        ["batch_size", "num_heads_q / v_group", "seq_len_kv", "d_v"],
        ["stride_v_b", "stride_v_h", "stride_v_n", "1"],
    ),
    "O": (
        ["batch_size", "num_heads_q", "seq_len", "d_v"],
        ["stride_o_b", "stride_o_h", "stride_o_n", "1"],
    ),
    "LSE": (
        ["batch_size", "num_heads_q", "seq_len"],
        ["stride_lse_b", "stride_lse_h", "stride_lse_n"],
    ),
}
LETS = {
    "d_qk": "v_mask == 1 ? head_dim_qk % 65536 : head_dim_qk",
    "d_v": "v_mask == 1 ? head_dim_qk / 65536 : (qk_mask == 1 ? head_dim_qk : head_dim_v)",
    "workgroups": "batch_size * ((seq_len + block_m - 1) / block_m) * num_heads_q",
}
TENSORS = []  # every pointer + layout pair, in kernarg order


def tensor(name, ty, doc=""):
    low = name.lower()
    TENSORS.append(name)
    fields = [{"name": f"{low}_e{i}", "type": "i32"} for i in range(4)]
    fields += [{"name": f"{low}_s{i}", "type": "i64"} for i in range(3)]
    p = {"name": name, "type": ty}
    if name in VIEWS:
        p["tensor"] = {"dims": VIEWS[name][0], "strides": VIEWS[name][1]}
    if doc:
        p["doc"] = doc
    return [
        p,
        {
            "name": name + "_layout",
            "type": "struct",
            "fields": fields,
            "doc": "FlydslLayout4; not read by the kernel",
        },
    ]


def scalar(name, ty="i32", doc=""):
    return [{"name": name, "type": ty, **({"doc": doc} if doc else {})}]


T = "ptr<${dtype},global>"
PARAMS = (
    tensor("Q", T, "[b, s, h, d] through stride_q_b/n/h; head-dim stride 1")
    + tensor("K", T, "through stride_kv_b/n/h")
    + tensor("V", T, "through stride_v_b/n/h")
    + tensor("O", T, "through stride_o_b/n/h")
    + tensor(
        "LSE",
        "ptr<f32,global>",
        "natural-log LSE through stride_lse_*; written when lse_on",
    )
    + scalar("seq_len")
    + scalar("seq_len_kv")
    + tensor(
        "SeqLenQ", "ptr<i32,global>", "per-batch query lengths (varlen_flags bit 0)"
    )
    + tensor(
        "SeqLenKv", "ptr<i32,global>", "per-batch key lengths (varlen_flags bit 0)"
    )
    + tensor("BlockTable", "ptr<i32,global>", "unused by the dense objects")
    + scalar(
        "varlen_flags",
        doc="bit0 padded, bit1 bottom-right, bit2 packed (row offsets), bit3 query counts from the table",
    )
    + scalar("sm_scale", "f32")
    + scalar("num_heads_q")
    + scalar("num_heads_kv")
    + scalar("stride_q_n")
    + scalar("stride_kv_n")
    + scalar("lse_on")
    + scalar("diag_offset", doc="causal: row i sees keys j <= i + diag_offset")
    + scalar("stride_q_b")
    + scalar("stride_q_h")
    + scalar("stride_o_b")
    + scalar("stride_o_n")
    + scalar("stride_o_h")
    + scalar("stride_kv_b")
    + scalar("stride_kv_h")
    + scalar(
        "window_lo", doc="causal: row i sees no key j < i + window_lo (-(1<<30): none)"
    )
    + tensor("Bias", "ptr<i8,global>", "additive bias, read by has_bias objects")
    + scalar("bias_stride0", doc="bias query-row stride (elements)")
    + scalar("stride_bias_b")
    + scalar("stride_bias_h")
    + scalar("stride_v_n")
    + scalar("stride_v_b")
    + scalar("stride_v_h")
    + scalar(
        "head_dim_qk",
        doc="qk_mask objects: Q/K width (v_mask: low 16 bits Q/K, high 16 bits V)",
    )
    + tensor("WsO", "ptr<f32,global>", "split objects only")
    + tensor("WsLse", "ptr<f32,global>", "split objects only")
    + scalar("num_splits")
    + tensor("Sink", "ptr<i16,global>", "per-head logit, dtype by sink_on")
    + scalar("sink_stride")
    + scalar("sink_on", doc="0 off, 1 query dtype, 2 f32, 3 the other 16-bit dtype")
    + scalar("stride_lse_b")
    + scalar("stride_lse_h")
    + scalar("stride_lse_n")
    + scalar("stride_bias_k", doc="bias_kstrided objects: key stride")
    + scalar("bias_f32", doc="bias_kstrided objects: 1 = f32 bias")
    + tensor("RowOffQ", "ptr<i32,global>", "packed sequences' first rows, [B + 1]")
    + tensor("RowOffKv", "ptr<i32,global>")
    + tensor("DropoutSeed", "ptr<i32,global>", "8-byte Philox key")
    + tensor("DropoutOffset", "ptr<i32,global>", "8-byte Philox offset1")
    + scalar("dropout_offset2_lo")
    + scalar("dropout_offset2_hi")
    + scalar("idropout_p", doc="keep iff the Philox word (as i32) > idropout_p")
    + scalar("dropout_scale", "f32")
    + scalar("v_group", doc="query heads per V head")
    + [{"name": "batch_size", "type": "i32", "host_only": True}]
)


def knob(name, values, default, role="tuning", typ=None, doc=""):
    k = {"name": name}
    if typ:
        k["type"] = typ
    k.update({"values": values, "default": default, "role": role})
    if doc:
        k["doc"] = doc
    return k


HD = [64, 96, 128, 160, 192, 224, 256, 512]
KNOBS = [
    knob("dtype", ["f16", "bf16", "f32"], "bf16", "semantic", "enum"),
    knob(
        "head_dim",
        HD,
        128,
        doc="Q/K head dim (qk_mask: the bucket, runtime width head_dim_qk); a ranking key, as hipDNN's other attention engines expose it",
    ),
    knob("causal", [0, 1], 0, "semantic"),
    knob("block_m", [64, 128, 256], 128, doc="query rows per workgroup, 32 per wave"),
    knob(
        "kv_align",
        [0, 64],
        0,
        doc="64: no key-padding mask (seq_len_kv % 64 == 0); 0 also serves aligned graphs, so a ranking key",
    ),
    knob("waves_per_eu", [0, 1, 2, 3], 0, doc="0: FlyDSL's builder default (2)"),
    knob("has_bias", [0, 1], 0, "semantic"),
    knob(
        "kv_gpfetch",
        [0, 1],
        1,
        doc="gfx942-class K/V global prefetch (no effect on gfx950)",
    ),
    knob(
        "prefer_feature",
        ["none", "rows", "seq_q"],
        "none",
        "semantic",
        "enum",
        "matcher preference (no code effect)",
    ),
    knob(
        "prefer_min",
        [0, 49152],
        0,
        doc="matcher preference (no code effect); a ranking key, so candidates stay distinct",
    ),
    knob(
        "prefer_max",
        [0, 256, 18432, 24576],
        0,
        doc="matcher preference (no code effect); a ranking key, so candidates stay distinct",
    ),
    knob("head_dim_v", HD, 128, doc="V/O head dim; a ranking key"),
    knob(
        "qk_mask",
        [0, 1],
        0,
        doc="runtime Q/K width head_dim_qk <= head_dim; a ranked alternative to the exact-width object",
    ),
    knob("dv_split", [1, 2, 4], 1, doc="workgroups (grid z) sharing O's columns"),
    knob(
        "k_chunk",
        [0, 64, 128, 256],
        0,
        doc="K staged in column chunks of this width (0: whole)",
    ),
    knob("has_sink", [0, 1], 0, "semantic"),
    knob(
        "bias_kstrided",
        [0, 1],
        0,
        doc="bias read one key at a time (any key stride, f32 or 16-bit); a ranking key",
    ),
    knob("has_dropout", [0, 1], 0, "semantic"),
    knob(
        "v_mask",
        [0, 1],
        0,
        doc="V width of its own in head_dim_qk's high 16 bits; a ranked alternative to the exact-width object",
    ),
    knob(
        "path",
        ["auto", "n32"],
        "auto",
        typ="enum",
        doc="jitkc: n32 = FlyDSL's path_tag N32 (no 128-key DMA path) for the causal head_dim 128 objects; auto = FlyDSL's choice",
    ),
    knob(
        "k_pipe",
        [0, 1],
        0,
        doc="jitkc: 1 = load the next K tile into registers during this one (FlyDSL's gfx942 prefetch, on every path); 0 = FlyDSL's",
    ),
    knob(
        "v_lds",
        ["flydsl", "tr32"],
        "tr32",
        typ="enum",
        doc="jitkc: the V tile's LDS layout for the gfx950 transposed read; tr32 = rows 32 elements apart "
        "mod the 64-bank period (pad on the staged path, a 32-element XOR on the DMA path), flydsl = FlyDSL's",
    ),
    knob(
        "wg_order",
        ["auto", "flydsl", "lpt", "kvxcd", "kvlpt"],
        "auto",
        typ="enum",
        doc="jitkc: work order of the workgroups; lpt = causal query tiles longest first (not under a window); "
        "kvxcd = each XCD runs whole (batch, KV head) groups, its GQA query heads together, causal tiles long/short "
        "alternating; kvlpt = lpt's order with each (batch, KV head) group on one XCD; auto = lpt on gfx950, kvlpt "
        "on gfx942, flydsl elsewhere",
    ),
    knob(
        "lazy_rescale",
        [0, 1],
        1,
        doc="jitkc: 1 = keep the exponent anchor until a lane's max grows past it by 8 (log2), skipping the O "
        "rescale by a wave vote (gfx950 transposed-read paths and gfx942 16-bit paths, no bias)",
    ),
    knob(
        "vt_lds",
        ["flydsl", "xor"],
        "xor",
        typ="enum",
        doc="jitkc: the transposed V tile's LDS layout on gfx942 16-bit paths; xor = no pad, keys XORed in "
        "8-byte units by row, written by the permuting store at every V width 64-256; flydsl = FlyDSL's 2-element pad",
    ),
    knob(
        "k_lds",
        ["flydsl", "x16"],
        "x16",
        typ="enum",
        doc="jitkc: the K tile's LDS XOR; x16 = 16-byte chunks by row (gfx950 power-of-two widths), flydsl = "
        "FlyDSL's 32-byte chunks",
    ),
]

CONSTRAINTS = [
    "head_dim_v <= head_dim",
    "head_dim_v % (dv_split * 32) == 0",
    "k_chunk == 0 || head_dim % k_chunk == 0",
    "bias_kstrided == 0 || has_bias == 1",
    "v_mask == 0 || (qk_mask == 1 && head_dim_v == head_dim)",
    "target.has_mfma && target.wave_size == 64",
]

# The sdpa_fwd operation in the kernel's arguments, as the hip kernel provider's FlyDSL CDNA engine packs a dense
# problem (FlydslSdpaCdnaCommon.hpp, the generic launch): tensors the problem does not use (the per-batch lengths,
# block table, bias, split workspace, sink, row offsets, dropout seed and offset) are passed as O, and every
# FlydslLayout4 (read by no kernel) is bshdLayout of Q, or of K for K and V. The mask in the kernel's terms
# (maskFor): row i sees keys j <= i + diag_offset, and j >= i + window_lo (-(1 << 30): no window), with
# align = seqlen_kv - seqlen_q bottom-right, else 0.
ALIGN = "(bottom_right != 0 ? seqlen_kv - seqlen_q : 0)"
UNUSED = [
    "SeqLenQ",
    "SeqLenKv",
    "BlockTable",
    "Bias",
    "WsO",
    "WsLse",
    "Sink",
    "RowOffQ",
    "RowOffKv",
    "DropoutSeed",
    "DropoutOffset",
]
BIND = {"Q": "q", "K": "k", "V": "v", "O": "o", "LSE": 'write_lse != 0 ? "lse" : "o"'}
BIND.update({t: "o" for t in UNUSED})
for t in TENSORS:
    seq, heads = (
        ("seqlen_kv", "heads_kv") if t in ("K", "V") else ("seqlen_q", "heads_q")
    )
    for i, e in enumerate(["batch", seq, heads, "head_dim_qk"]):
        BIND[f"{t.lower()}_e{i}"] = e
    for i, e in enumerate(
        [f"{seq} * {heads} * head_dim_qk", f"{heads} * head_dim_qk", "head_dim_qk"]
    ):
        BIND[f"{t.lower()}_s{i}"] = e
BIND.update(
    {
        "seq_len": "seqlen_q",
        "seq_len_kv": "seqlen_kv",
        "varlen_flags": "0",
        "sm_scale": "scale",
        "num_heads_q": "heads_q",
        "num_heads_kv": "heads_kv",
        "lse_on": "write_lse",
        "diag_offset": f"causal == 0 ? 0 : (window_right < 0 || window_right > seqlen_kv - 1 - {ALIGN} ? seqlen_kv - 1 : {ALIGN} + window_right)",
        "window_lo": f"causal == 0 || window_left < 0 || window_left >= {ALIGN} + seqlen_q - 1 ? -1073741824 : {ALIGN} - window_left",
        "bias_stride0": "0",
        "stride_bias_b": "0",
        "stride_bias_h": "0",
        "head_dim_qk": "v_mask == 1 ? head_dim_qk + head_dim_v * 65536 : head_dim_qk",
        "num_splits": "1",
        "sink_stride": "0",
        "sink_on": "0",
        "stride_bias_k": "1",  # BiasStrides' default key stride
        "bias_f32": "0",
        "dropout_offset2_lo": "0",
        "dropout_offset2_hi": "0",
        "idropout_p": "0",
        "dropout_scale": "1",
        "v_group": "heads_q / heads_v",
        "batch_size": "batch",
        "causal": "causal",
        "has_bias": "0",
        "has_sink": "0",
        "has_dropout": "0",
    }
)

DOC = (
    "Drop-in for hipkernel:flydsl_sdpa_cdna (generic prefill): FlyDSL's symbol, 70-argument "
    "932-byte kernarg list (pointer + FlydslLayout4 per tensor), grid and KMD fields, plus jitkc's "
    "own tuning knobs as KMD fields."
)

desc = {
    "schema": "jitkc.descriptor/v0",
    "name": "flydsl_sdpa_cdna",
    "std": "1",
    "entry": "flash_attn_generic_kernel_0",
    "catalog": "flydsl_sdpa_cdna.catalog.json",
    "params": PARAMS,
    "knobs": KNOBS,
    "constraints": CONSTRAINTS,
    "let": LETS,
    "applicability": [
        "seq_len >= 1 && seq_len_kv >= 0 && num_heads_q >= 1 && num_heads_kv >= 1 && v_group >= 1",
        "num_heads_q % num_heads_kv == 0",
        "qk_mask == 1 || head_dim_qk == head_dim",
        "workgroups < 2147483648",
    ],
    "launch": {
        "workgroup": ["block_m * 2"],
        "grid": [
            "workgroups",
            "1",
            "min(dv_split, ceil_div(d_v, head_dim_v / dv_split))",
        ],
    },
    "op": {"name": "sdpa_fwd", "bind": BIND},
    "hipdnn": {
        "engine": "jitkc:flydsl_sdpa_cdna",
        # The graph schema the shared FlyDSL graph matcher gates (its own UED's sdk_version), so
        # hipDNN offers this engine the same graphs as hipkernel:flydsl_sdpa_cdna.
        "sdk_version": "1.6.0",
        # Every knob is a KMD field (no metadata_knobs): the catalog's variants also differ in jitkc's
        # own tuning knobs (k_pipe, ...), so each needs a metadata tuple of its own, and a JIT UKD's
        # metadata is its whole knob vector.
        "doc": DOC,
        "symbols": {
            "graph_match": "hipkernel.flydsl_sdpa_cdna.graph_match",
            "kernel_match": "hipkernel.flydsl_sdpa_cdna.kernel_match",
            "score": "hipkernel.flydsl_sdpa_cdna.score",
            "dispatch": "hipkernel.flydsl_sdpa_cdna.dispatch",
        },
    },
}
TEXT = json.dumps(desc, indent=1) + "\n"
if "--check" in sys.argv[1:]:
    if OUT.read_text() != TEXT:
        print(f"{OUT.name} differs from gen_descriptor.py; rerun without --check")
        sys.exit(1)
    print(f"{OUT.name} matches gen_descriptor.py")
else:
    OUT.write_text(TEXT, newline="\n")
    print(OUT, len(PARAMS), "params")
