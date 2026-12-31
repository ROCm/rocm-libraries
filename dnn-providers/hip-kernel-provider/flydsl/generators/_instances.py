# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""The AOT instance table: one row per kernel object this provider ships.

This module is the single source of truth for *what gets built*. The generator
compiles from it, the packer keys its table of contents off it, and the
descriptor emitter turns each row into a kernelDescriptor with its ``.kmd.json``
metadata and its ``priority``. Adding an instance is a row here, not an edit in
three places that can disagree.

**Two tiers per op.** A specialized instance bakes a knob in and matches that
value exactly; a generic instance leaves the knob to runtime, covers everything,
and is slower. The selector picks the specialist when one applies and falls back
to the generic otherwise, so the declared surface has no holes. Which tier wins
a shape is expressed purely as data -- ``priority`` is the ingestor's tie-break
when no heuristic model is loaded -- so no ranking code is written for it.

For RMSNorm the specialized knob is the row width ``N``: FlyDSL's vectorized
128-bit path caches tiles in a Python list of registers, which only exists under
compile-time loop unrolling, so it genuinely cannot take a runtime ``N``. That path
runs only when ``N`` is a multiple of its 2048-element tile; a baked width off that
grid runs the scalar loop unrolled at its compile-time ``N``, which still measured
faster than the generic tier. The baked widths are chosen by measurement, not by
which ones reach the fast path. The generic tier is the vendored runtime-``N``
variant (``kernels_src`` modification 1), which reads ``N`` from the input tensor
descriptor and predicates the tail.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path

# Ranking is `score desc -> priority desc -> kernelId asc`, and with no
# heuristic model every score ties, so priority is what orders the catalog.
# Two bands, far enough apart to insert tiers between them later.
PRIORITY_SPECIALIZED = 100
PRIORITY_GENERIC = 10

# FlyDSL dtype spellings, as `build_*_module` takes them.
DTYPES = ("bf16", "f16")


@dataclass(frozen=True)
class Instance:
    """One compiled kernel object and everything the pipeline needs about it."""

    op: str
    dtype: str
    priority: int
    # Baked knob values, verbatim into `.kmd.json`. A knob whose value is None is
    # the runtime/generic tier for that axis -- the matcher reads null as "any".
    knobs: dict = field(default_factory=dict)

    @property
    def is_generic(self) -> bool:
        return any(value is None for value in self.knobs.values())

    @property
    def name(self) -> str:
        """Stable instance name: the object's filename stem and TOC key leaf."""
        parts = [self.op, self.dtype]
        for key, value in self.knobs.items():
            if key == "dtype":
                continue
            # A knob added after objects shipped is left out of the name at its
            # default, so existing names -- filenames, TOC keys -- do not move.
            if key in _NAME_OMITTED_WHEN and _NAME_OMITTED_WHEN[key](self.knobs):
                continue
            parts.append(f"{_abbrev(key)}{'generic' if value is None else value}")
        return "_".join(parts)

    def to_record(self) -> dict:
        return {
            "name": self.name,
            "op": self.op,
            "dtype": self.dtype,
            "priority": self.priority,
            "tier": "generic" if self.is_generic else "specialized",
            "knobs": dict(self.knobs),
        }


_ABBREV = {
    "N": "n",
    "block_threads": "bt",
    "head_dim": "d",
    "block_m": "bm",
    "block_n": "bn",
    "dv_split": "dv",
    "has_bias": "bias",
    "head_dim_max": "dmax",
    "decode": "decode",
    "hd_pair": "pair",
    "kernel": "",
    "num_heads": "hq",
    "num_kv_heads": "hkv",
    "kv_align": "kva",
    "any_diagonal": "anydiag",
    "waves_per_eu": "wpe",
    "setprio": "prio",
    "bias_q": "biasq",
    "kv_gpfetch": "gpf",
    "head_dim_v": "vd",
    "qk_mask": "qkm",
    "split_kv": "split",
    "pack_gqa": "gqa",
    "k_chunk": "kc",
    "has_sink": "sink",
    "bias_f32": "f32bias",
    "bias_kstrided": "kstrbias",
    "has_dropout": "dropout",
    "v_mask": "vmask",
    "scale_f32": "f32scale",
    "store_rstd": "rstd",
    "n_max": "nmax",
    "reduce_symbol": "",
    "floor": "fl",
    "dform": "df",
    "padded": "pad",
    "hints": "h",
    "num_waves": "nw",
    "mfma_rows": "mr",
    "dkv_shards": "dks",
    "block_q": "bq",
    "tight_registers": "tr",
    "num_stream_buffers": "nsb",
    "store_db": "sdb",
    "gqa_pack": "gp",
    "bias_stage": "bst",
    "role_order": "ro",
    "u2": "u2",
    "vec_tail": "vt",
    "split_q": "splitq",
}

# Knobs omitted from an instance's name when they add nothing to it; see
# Instance.name. Each was added after objects shipped.
_NAME_OMITTED_WHEN = {
    "dv_split": lambda knobs: knobs["dv_split"] == 1,
    "has_bias": lambda knobs: knobs["has_bias"] == 0,
    "head_dim_max": lambda knobs: knobs["head_dim_max"] == knobs["head_dim"],
    "decode": lambda knobs: knobs["decode"] == 0,
    "hd_pair": lambda knobs: knobs["hd_pair"] == 0,
    "kv_align": lambda knobs: knobs["kv_align"] == 0,
    "any_diagonal": lambda knobs: knobs["any_diagonal"] == 1,
    "waves_per_eu": lambda knobs: knobs["waves_per_eu"] <= 0,
    "setprio": lambda knobs: knobs["setprio"] == 1,
    "bias_q": lambda knobs: knobs["bias_q"] == 0,
    "kv_gpfetch": lambda knobs: knobs["kv_gpfetch"] == 1,
    "head_dim_v": lambda knobs: knobs["head_dim_v"] == knobs["head_dim"],
    "qk_mask": lambda knobs: knobs["qk_mask"] == 0,
    "split_kv": lambda knobs: knobs["split_kv"] in (-1, 0),
    "pack_gqa": lambda knobs: knobs["pack_gqa"] == 0,
    "k_chunk": lambda knobs: knobs["k_chunk"] == 0,
    "has_sink": lambda knobs: knobs["has_sink"] == 0,
    # 0 where the forward spells a default, -1 where a backward row leaves it unset.
    "bias_f32": lambda knobs: knobs["bias_f32"] in (-1, 0),
    "bias_kstrided": lambda knobs: knobs["bias_kstrided"] == 0,
    "has_dropout": lambda knobs: knobs["has_dropout"] == 0,
    "v_mask": lambda knobs: knobs["v_mask"] == 0,
    "scale_f32": lambda knobs: knobs["scale_f32"] == 0,
    "store_rstd": lambda knobs: knobs["store_rstd"] == 0,
    # The generic backward tiers' width bound; a baked object's equals its N.
    "n_max": lambda knobs: knobs["n_max"] == knobs["N"],
    # A symbol, not a choice: every backward object carries the same reduce kernel.
    "reduce_symbol": lambda knobs: True,
    # A pick rule, not a build choice: two objects never differ in it alone.
    "prefer_feature": lambda knobs: True,
    "prefer_min": lambda knobs: True,
    "prefer_max": lambda knobs: True,
    # A symbol, not a choice: the object's name already says it is a decode one.
    "merge_symbol": lambda knobs: True,
    # A symbol, not a choice: every aiw object carries the same padded-row fill kernel.
    "fill_symbol": lambda knobs: True,
    # The backward objects spell an unset knob -1 (or "auto"): the policy's value.
    "hints": lambda knobs: knobs["hints"] == 1,
    "num_waves": lambda knobs: knobs["num_waves"] == -1,
    "block_m": lambda knobs: knobs["block_m"] == -1,
    "block_n": lambda knobs: knobs["block_n"] == -1
    or ("kv_gpfetch" in knobs and knobs["block_n"] == 64),
    "mfma_rows": lambda knobs: knobs["mfma_rows"] == -1,
    "dkv_shards": lambda knobs: knobs["dkv_shards"] == -1,
    "block_q": lambda knobs: knobs["block_q"] == -1,
    "tight_registers": lambda knobs: knobs["tight_registers"] == -1,
    "num_stream_buffers": lambda knobs: knobs["num_stream_buffers"] == -1,
    "store_db": lambda knobs: knobs["store_db"] == -1,
    "gqa_pack": lambda knobs: knobs["gqa_pack"] in (-1, 0),
    "bias_stage": lambda knobs: knobs["bias_stage"] in ("auto", "none"),
    "role_order": lambda knobs: knobs["role_order"] == "auto",
    "u2": lambda knobs: knobs["u2"] == "auto",
    "sink": lambda knobs: knobs["sink"] in (-1, 0),
    "vec_tail": lambda knobs: knobs["vec_tail"] == -1,
    "split_q": lambda knobs: knobs["split_q"] in (-1, 0),
}


def _abbrev(key: str) -> str:
    return _ABBREV.get(key, key.lower())


# --- RMSNorm ----------------------------------------------------------------

# Below this width `build_rmsnorm_module` does not specialize the kernel above --
# it returns `_build_rmsnorm_large_m_small_n_module`, a *different* kernel with a
# different ABI (an extra `m_in` kernarg) and a different launch geometry (grid
# divided by BLOCK_M rather than one block per row). Mirrors SMALL_N_THRESHOLD at
# kernels_src/kernels/norm/rmsnorm_kernel.py:73; the generator asserts the two
# still agree, because a drift here is the kind that produces a correct-looking
# object dispatched with the wrong grid.
#
# That path is worth having -- it is upstream's large-M/small-N specialization --
# but it is a second launch record, so it lands as its own instance family rather
# than hiding inside this one. Until then small N is served by the generic tier.
RMSNORM_SMALL_N_THRESHOLD = 2048

# The specialized widths. Chosen by measurement: each baked width was timed against the
# generic tier (kernel time, bf16, M = 4096 and 16384) on gfx90a, gfx942, gfx950,
# gfx1201 and gfx1100, and kept where baking gained at least 15% on at least two of them.
# Every width listed gained on all five: 1.2-4.2x forward. 3584 (Qwen2-7B) predates the
# measurement. Every other N -- and every N a future model introduces -- is served by the
# generic tier.
#
# N <= 2048 is absent on purpose: `N <= threshold` is the small-N branch above, so asking
# for it here would not produce a specialization of this kernel at all. That family
# measured 1.3-5x over the generic tier at 128 (QK-norm) on four of five archs; it is a
# follow-up with its own launch record.
RMSNORM_SPECIALIZED_N = (2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192, 12288, 16384)

# The kernel's `BLOCK_THREADS`. Single-valued today: it is a launch-geometry
# knob, not a correctness one, so the second value only earns its instances once
# benchmarking says it wins somewhere. Kept in the knob dict so descriptors and
# the native matcher already carry the axis when it grows.
RMSNORM_BLOCK_THREADS = (256,)

# Dtypes built in the generic tier only. f32 baked objects were never measured: the
# width measurement above was bf16. An f32 object baked for one width would not take
# the 128-bit fast path (`elem_bits <= 16` in rmsnorm_kernel.py), but it would run the
# scalar loop unrolled at its compile-time N rather than the generic loop -- the path
# by which 2560, 3072, 3584, 5120 and 7168 gain for 16-bit types -- so whether baking
# f32 pays is open, and a measurement would decide it.
RMSNORM_GENERIC_ONLY_DTYPES = ("f32",)


# `scale_f32`: gamma read as f32 beside bf16/f16 x and y (the kernel's
# `weight_dtype_str="f32"`), the mixed form cuDNN and PyTorch commonly send. 0 is
# gamma in x's own dtype. f32 x has only 0: its gamma is already f32. Both tiers
# are built for it; the 16-bit fast path reads gamma with its own 128-bit copies.
RMSNORM_SCALE_F32 = (0, 1)

# `store_rstd`: the training forward, which also writes inv_rms (one f32 per row,
# the kernel's `store_rstd=True`). Every inference object has a training twin,
# both tiers and both gamma forms: training runs the same widths, and the baked
# tier's fast path is where they matter most.
RMSNORM_STORE_RSTD = (0, 1)


def rmsnorm_instances() -> list[Instance]:
    """The RMSNorm instance table: generic tier first, then the specialists."""
    instances: list[Instance] = []
    for store_rstd, scale_f32 in (
        (r, s) for r in RMSNORM_STORE_RSTD for s in RMSNORM_SCALE_F32
    ):
        dtypes = DTYPES if scale_f32 else DTYPES + RMSNORM_GENERIC_ONLY_DTYPES
        for block_threads in RMSNORM_BLOCK_THREADS:
            for dtype in dtypes:
                instances.append(
                    Instance(
                        op="rmsnorm",
                        dtype=dtype,
                        priority=PRIORITY_GENERIC,
                        knobs={
                            "N": None,
                            "block_threads": block_threads,
                            "scale_f32": scale_f32,
                            "store_rstd": store_rstd,
                        },
                    )
                )
            for dtype in DTYPES:
                for n in RMSNORM_SPECIALIZED_N:
                    instances.append(
                        Instance(
                            op="rmsnorm",
                            dtype=dtype,
                            priority=PRIORITY_SPECIALIZED,
                            knobs={
                                "N": n,
                                "block_threads": block_threads,
                                "scale_f32": scale_f32,
                                "store_rstd": store_rstd,
                            },
                        )
                    )
    _assert_unique(instances)
    return instances


# --- SDPA forward ------------------------------------------------------------

# The vendored kernel (kernels_src/kernels/attention_rdna/flash_attn_func_rdna.py)
# bakes only head_dim, the causal flag, dtype and its tile. Batch, both sequence
# lengths, both head counts (GQA/MQA), every stride, the softmax scale and the
# causal offset are runtime arguments, so each row below serves every shape and
# layout of its (dtype, head_dim, causal) class. That is what keeps this table
# small: the axes it enumerates are model-determined, never request-determined.
#
# head_dim: 64 and 128 cover the large majority of current LLM and diffusion
# attention; 96 is the Phi-family width; 256 is Gemma's. Up to 128 the kernel
# holds Q and every O accumulator in registers. At 256 those alone would fill
# the 256-VGPR file, so its objects re-read Q per K-step and split the output
# columns across SDPA_DV_SPLIT workgroups (kernel modification 13). That is a
# schedule of its own, baked per head_dim like the rest, so the 64-128 objects
# are built exactly as before and pay nothing for it.
SDPA_HEAD_DIMS = (32, 64, 96, 128, 256)


def sdpa_dv_split(head_dim: int) -> int:
    """Workgroups sharing one Q tile's output columns: 2 above 128, else 1."""
    return 2 if head_dim > 128 else 1


# A prefill object's schedule: (block_m, dv_split, hd_pair). Launch geometry, not
# correctness, chosen per class by measurement:
# - 64-row tiles launch twice the workgroups of 128-row ones and win for d64.
#   d128 takes 128 rows everywhere (non-causal d128 uses 128 rows with V^T LDS and
#   K register prefetch; causal/bias d128 re-reads Q per K-step at 64 rows).
# - Above 128, waves work in head-dim pairs (kernel modification 18), which
#   computes QK^T once per row rather than once per column workgroup, at 64 rows so
#   the thread count stays 256.
def sdpa_prefill_schedule(head_dim: int, causal: int, has_bias: int) -> tuple:
    if head_dim > 128:
        return 64, 1, 1
    if head_dim <= 64 and not has_bias:
        return 64, 1, 0
    return SDPA_BLOCK_M, sdpa_dv_split(head_dim), 0


# The generic tier: any head_dim that is a multiple of 8, read at runtime, by an
# object built for the largest it serves (kernel modification 15). An object
# runs at its largest head's cost, so the tiers are cut where the odd head dims
# models use fall: up to 64 (40, 48, 56), 96 (72, 80, 88), 128, 160 (136-160),
# 224 (168-224) and 256. Each maps to its schedule (block_m, dv_split, hd_pair):
# up to 64 a 64-row tile, as for the specialized head_dim 64 (at 96 and 128 it
# measured slower or mixed); above 128 the waves work in head-dim pairs, and the 256 one also splits its
# columns across two workgroups, because its masked loads on top of the d256
# schedule do not fit the register file in one, which is why 224 is a tier of its
# own. Below the specialized tier in priority, and each narrower one above the
# wider, so the narrowest object that serves a head is the one chosen. Each tier
# ships without a bias and with one (f32, or the query's dtype), as the specialized
# head dims do, so a bias graph is served at every head_dim its plain twin is; the
# plain objects build as before.
SDPA_GENERIC_HEAD_DIM_MAX = {
    64: (64, 1, 0),
    96: (128, 1, 0),
    128: (128, 1, 0),
    160: (64, 1, 1),
    224: (64, 1, 1),
    256: (64, 2, 1),
}
PRIORITY_SDPA_GENERIC = {
    32: 50,
    64: 40,
    96: 30,
    128: 20,
    160: 15,
    224: 12,
    256: PRIORITY_GENERIC,
}


def sdpa_generic_schedule(head_dim_max: int, has_bias: int) -> tuple:
    """A generic tier's schedule (block_m, dv_split, hd_pair). A bias object up to 64
    takes the 128-row tile the specialized head_dim 64 bias object takes (the schedule
    measured for it, `sdpa_prefill_schedule`); every other tier keeps its plain object's
    schedule, as the specialized bias objects above 64 keep theirs."""
    if has_bias and head_dim_max == 64:
        return SDPA_BLOCK_M, 1, 0
    return SDPA_GENERIC_HEAD_DIM_MAX[head_dim_max]


# The decode family (flash_attn_decode_rdna.py): split-KV with the GQA group packed
# into 16-row tiles (g * Sq rows; a bias object takes one tile). Its own kernel and its
# own launch geometry, so a separate set of objects in its own engine
# (hipkernel:flydsl_sdpa_rdna_decode); priority ranks only within that engine, so which
# engine serves a graph both take is autotune's (then UHD's) choice. Each object also
# carries the merge kernel that combines its splits, named by `merge_symbol`. The specialized head dims, with and without a
# bias (a baked axis here too: a runtime bias failed the gate, §6), one V head per K
# head; anything else takes the prefill objects. d256 splits its output columns across
# two workgroups, as the prefill object does, to fit the register file.
SDPA_DECODE_HEAD_DIMS = (64, 96, 128, 256)
# Generic decode objects for every other head_dim that is a multiple of 8: up to 96,
# and above it up to 256 with the d256 column split. Columns past the actual head_dim
# are never fetched, so a decode step reads only the bytes its head has; an up-to-128
# tier does not fit the register file. Without a bias and with one, as the generic
# prefill tiers; a bias object takes one 16-row tile, as at a specialized head_dim. Below
# the specialized decode objects in priority, the narrower tier above the wider.
SDPA_DECODE_GENERIC_HEAD_DIM_MAX = {96: 1, 256: 2}
PRIORITY_SDPA_DECODE_GENERIC = {96: 145, 256: 140}
# A generic decode tier up to 512 (kernel modification 30): every multiple of 8 from 264
# to 512, which no RDNA prefill object serves (AOTriton's FlyDSL gfx1201 build serves 384 and
# 512; on gfx11 nothing does), at decode-tile speed and any query length; the output columns
# split four ways as on the 512/512 objects. No bias (as the wide decode objects, N4) and no
# sink. Below the 256 tier and the exact 512/512 objects in priority.
SDPA_DECODE_WIDE_GENERIC_HEAD_DIM_MAX = {512: 4}
PRIORITY_SDPA_DECODE_WIDE_GENERIC = {512: 135}
SDPA_DECODE_MERGE_SYMBOL = "flash_attn_decode_merge_rdna_kernel_1"
# Absorbed multi-head latent attention (DeepSeek-V2/V3, Kimi, GLM: Q/K 576 = a 512-wide
# latent and a 64-wide rotary part, V 512 = the latent) and DeepSeek-V4's 512/512, both
# built for a single KV head (any GQA group is admitted): decode objects only, the output
# columns split across four
# workgroups (dv_split 4) so each holds the d256 objects' 128 columns. No bias.
SDPA_DECODE_WIDE_HEAD_DIMS = ((576, 512), (512, 512))
PRIORITY_SDPA_DECODE = 150
SDPA_DECODE_ROWS = 16


# Two variants of one kernel rather than a runtime flag: causal changes the KV
# loop bound and skips fully-masked tiles, and the non-causal variant carries a
# V prefetch across iterations that the causal one drops for register pressure.
SDPA_CAUSAL = (0, 1)

# The kernel's tile: upstream's RDNA4 defaults, unchanged. Launch geometry, not
# correctness -- kept in the knob dict so a second tile is a row, and so the
# dispatcher reads the grid's block_m from the selected object rather than
# restating it.
SDPA_BLOCK_M = 128
SDPA_BLOCK_N = 32

# An additive f32 bias (`attn_mask`, what `F.sdpa(attn_mask=)` lowers to) is
# per-score work in the inner loop, so it is a baked axis: every (dtype,
# head_dim, causal) class has a bias object beside its plain one, and the plain
# objects compile to the same code as before bias existed (COVERAGE.md §6).
SDPA_HAS_BIAS = (0, 1)
# Which dtype the bias is in: f32 (`bias_q` 0), or the query's (1) -- the dtype
# PyTorch requires of a float `attn_mask`, and Hugging Face builds its padding
# masks in. A bias class ships both; the dtype is a load width, so baked.
SDPA_BIAS_Q = (0, 1)

# A V head_dim of its own (kernel modification 20): multi-head latent attention
# (DeepSeek-V2/V3, Kimi K2, GLM-5) runs its prefill un-absorbed, with Q and K 192
# wide (128 + a 64-wide rotary part) and V 128. One baked pair, both causal
# variants, no bias; its schedule is the QK width's.
SDPA_MLA_HEAD_DIMS = ((192, 128),)

# Attention sinks (prefill modification 21, and the decode kernel's): one logit per
# query head joining each row's softmax, as gpt-oss uses them. A baked axis, so the
# plain objects build as before; the head dims gpt-oss and its relatives use, both
# causal variants, prefill and decode, no bias. A sink object serves only a graph
# with a sink, so it ranks as its plain counterpart does.
SDPA_SINK_HEAD_DIMS = (64, 128)


def _sdpa_rdna_rows() -> list[Instance]:
    """Every RDNA SDPA-forward row, prefill and decode alike, before the two are split
    into their engines' tables (`sdpa_instances`, `sdpa_rdna_decode_instances`)."""
    instances: list[Instance] = []
    for dtype in DTYPES:
        for head_dim in SDPA_HEAD_DIMS:
            for causal in SDPA_CAUSAL:
                for has_bias in SDPA_HAS_BIAS:
                    block_m, dv_split, hd_pair = sdpa_prefill_schedule(
                        head_dim, causal, has_bias
                    )
                    for bias_q in SDPA_BIAS_Q if has_bias else (0,):
                        instances.append(
                            Instance(
                                op="sdpa_rdna",
                                dtype=dtype,
                                priority=PRIORITY_SPECIALIZED,
                                knobs={
                                    "head_dim": head_dim,
                                    "causal": causal,
                                    "block_m": block_m,
                                    "block_n": SDPA_BLOCK_N,
                                    "dv_split": dv_split,
                                    "has_bias": has_bias,
                                    "head_dim_max": head_dim,
                                    "decode": 0,
                                    "merge_symbol": "",
                                    "hd_pair": hd_pair,
                                    "bias_q": bias_q,
                                },
                            )
                        )
        for head_dim, head_dim_v in SDPA_MLA_HEAD_DIMS:
            for causal in SDPA_CAUSAL:
                block_m, dv_split, hd_pair = sdpa_prefill_schedule(head_dim, causal, 0)
                instances.append(
                    Instance(
                        op="sdpa_rdna",
                        dtype=dtype,
                        priority=PRIORITY_SPECIALIZED,
                        knobs={
                            "head_dim": head_dim,
                            "causal": causal,
                            "block_m": block_m,
                            "block_n": SDPA_BLOCK_N,
                            "dv_split": dv_split,
                            "has_bias": 0,
                            "head_dim_max": head_dim,
                            "decode": 0,
                            "merge_symbol": "",
                            "hd_pair": hd_pair,
                            "bias_q": 0,
                            "head_dim_v": head_dim_v,
                        },
                    )
                )
        # MLA with an additive bias: the same pair and schedule, an f32 bias and one
        # in the query's dtype.
        for head_dim, head_dim_v in SDPA_MLA_HEAD_DIMS:
            for causal in SDPA_CAUSAL:
                block_m, dv_split, hd_pair = sdpa_prefill_schedule(head_dim, causal, 1)
                for bias_q in SDPA_BIAS_Q:
                    instances.append(
                        Instance(
                            op="sdpa_rdna",
                            dtype=dtype,
                            priority=PRIORITY_SPECIALIZED,
                            knobs={
                                "head_dim": head_dim,
                                "causal": causal,
                                "block_m": block_m,
                                "block_n": SDPA_BLOCK_N,
                                "dv_split": dv_split,
                                "has_bias": 1,
                                "head_dim_max": head_dim,
                                "decode": 0,
                                "merge_symbol": "",
                                "hd_pair": hd_pair,
                                "bias_q": bias_q,
                                "head_dim_v": head_dim_v,
                            },
                        )
                    )
        # Generic head_dim, without a bias and with one (f32, or the query's dtype), as
        # the specialized head dims have them.
        for head_dim_max in SDPA_GENERIC_HEAD_DIM_MAX:
            for causal in SDPA_CAUSAL:
                for has_bias in SDPA_HAS_BIAS:
                    block_m, dv_split, hd_pair = sdpa_generic_schedule(
                        head_dim_max, has_bias
                    )
                    for bias_q in SDPA_BIAS_Q if has_bias else (0,):
                        instances.append(
                            Instance(
                                op="sdpa_rdna",
                                dtype=dtype,
                                priority=PRIORITY_SDPA_GENERIC[head_dim_max],
                                knobs={
                                    "head_dim": None,
                                    "causal": causal,
                                    "block_m": block_m,
                                    "block_n": SDPA_BLOCK_N,
                                    "dv_split": dv_split,
                                    "has_bias": has_bias,
                                    "head_dim_max": head_dim_max,
                                    "decode": 0,
                                    "merge_symbol": "",
                                    "hd_pair": hd_pair,
                                    "bias_q": bias_q,
                                },
                            )
                        )
        for head_dim in SDPA_DECODE_HEAD_DIMS:
            for causal in SDPA_CAUSAL:
                for has_bias in SDPA_HAS_BIAS:
                    for bias_q in SDPA_BIAS_Q if has_bias else (0,):
                        instances.append(
                            Instance(
                                op="sdpa_rdna",
                                dtype=dtype,
                                priority=PRIORITY_SDPA_DECODE,
                                knobs={
                                    "head_dim": head_dim,
                                    "causal": causal,
                                    "block_m": SDPA_DECODE_ROWS,
                                    "block_n": SDPA_BLOCK_N,
                                    "dv_split": sdpa_dv_split(head_dim),
                                    "has_bias": has_bias,
                                    "head_dim_max": head_dim,
                                    "decode": 1,
                                    "merge_symbol": SDPA_DECODE_MERGE_SYMBOL,
                                    "hd_pair": 0,
                                    "bias_q": bias_q,
                                },
                            )
                        )
        for head_dim, head_dim_v in SDPA_DECODE_WIDE_HEAD_DIMS:
            for causal in SDPA_CAUSAL:
                instances.append(
                    Instance(
                        op="sdpa_rdna",
                        dtype=dtype,
                        priority=PRIORITY_SDPA_DECODE,
                        knobs={
                            "head_dim": head_dim,
                            "causal": causal,
                            "block_m": SDPA_DECODE_ROWS,
                            "block_n": SDPA_BLOCK_N,
                            "dv_split": head_dim_v // 128,
                            "has_bias": 0,
                            "head_dim_max": head_dim,
                            "decode": 1,
                            "merge_symbol": SDPA_DECODE_MERGE_SYMBOL,
                            "hd_pair": 0,
                            "bias_q": 0,
                            "head_dim_v": head_dim_v,
                        },
                    )
                )
        for head_dim in SDPA_SINK_HEAD_DIMS:
            for causal in SDPA_CAUSAL:
                block_m, dv_split, hd_pair = sdpa_prefill_schedule(head_dim, causal, 0)
                for decode in (0, 1):
                    instances.append(
                        Instance(
                            op="sdpa_rdna",
                            dtype=dtype,
                            priority=(
                                PRIORITY_SDPA_DECODE if decode else PRIORITY_SPECIALIZED
                            ),
                            knobs={
                                "head_dim": head_dim,
                                "causal": causal,
                                "block_m": SDPA_DECODE_ROWS if decode else block_m,
                                "block_n": SDPA_BLOCK_N,
                                "dv_split": (
                                    sdpa_dv_split(head_dim) if decode else dv_split
                                ),
                                "has_bias": 0,
                                "head_dim_max": head_dim,
                                "decode": decode,
                                "merge_symbol": (
                                    SDPA_DECODE_MERGE_SYMBOL if decode else ""
                                ),
                                "hd_pair": 0 if decode else hd_pair,
                                "bias_q": 0,
                                "has_sink": 1,
                            },
                        )
                    )
        # A bias with a sink: the sink head dims, both bias dtypes, prefill and decode,
        # each on its bias schedule; the kernels compose the two (the sink epilogue already
        # takes the bias's natural-log domain). CDNA serves the pair too.
        for head_dim in SDPA_SINK_HEAD_DIMS:
            for causal in SDPA_CAUSAL:
                block_m, dv_split, hd_pair = sdpa_prefill_schedule(head_dim, causal, 1)
                for bias_q in SDPA_BIAS_Q:
                    for decode in (0, 1):
                        instances.append(
                            Instance(
                                op="sdpa_rdna",
                                dtype=dtype,
                                priority=(
                                    PRIORITY_SDPA_DECODE
                                    if decode
                                    else PRIORITY_SPECIALIZED
                                ),
                                knobs={
                                    "head_dim": head_dim,
                                    "causal": causal,
                                    "block_m": SDPA_DECODE_ROWS if decode else block_m,
                                    "block_n": SDPA_BLOCK_N,
                                    "dv_split": (
                                        sdpa_dv_split(head_dim) if decode else dv_split
                                    ),
                                    "has_bias": 1,
                                    "head_dim_max": head_dim,
                                    "decode": decode,
                                    "merge_symbol": (
                                        SDPA_DECODE_MERGE_SYMBOL if decode else ""
                                    ),
                                    "hd_pair": 0 if decode else hd_pair,
                                    "bias_q": bias_q,
                                    "has_sink": 1,
                                },
                            )
                        )
        for head_dim_max, dv_split in SDPA_DECODE_GENERIC_HEAD_DIM_MAX.items():
            for causal in SDPA_CAUSAL:
                for has_bias in SDPA_HAS_BIAS:
                    for bias_q in SDPA_BIAS_Q if has_bias else (0,):
                        instances.append(
                            Instance(
                                op="sdpa_rdna",
                                dtype=dtype,
                                priority=PRIORITY_SDPA_DECODE_GENERIC[head_dim_max],
                                knobs={
                                    "head_dim": None,
                                    "causal": causal,
                                    "block_m": SDPA_DECODE_ROWS,
                                    "block_n": SDPA_BLOCK_N,
                                    "dv_split": dv_split,
                                    "has_bias": has_bias,
                                    "head_dim_max": head_dim_max,
                                    "decode": 1,
                                    "merge_symbol": SDPA_DECODE_MERGE_SYMBOL,
                                    "hd_pair": 0,
                                    "bias_q": bias_q,
                                },
                            )
                        )
        # The wide tier with a bias too (on gfx11 nothing else serves
        # 264-504, and a bias there declined), f32 or the query's dtype, as the generic tiers.
        for head_dim_max, dv_split in SDPA_DECODE_WIDE_GENERIC_HEAD_DIM_MAX.items():
            for causal in SDPA_CAUSAL:
                for has_bias in SDPA_HAS_BIAS:
                    for bias_q in SDPA_BIAS_Q if has_bias else (0,):
                        instances.append(
                            Instance(
                                op="sdpa_rdna",
                                dtype=dtype,
                                priority=PRIORITY_SDPA_DECODE_WIDE_GENERIC[
                                    head_dim_max
                                ],
                                knobs={
                                    "head_dim": None,
                                    "causal": causal,
                                    "block_m": SDPA_DECODE_ROWS,
                                    "block_n": SDPA_BLOCK_N,
                                    "dv_split": dv_split,
                                    "has_bias": has_bias,
                                    "head_dim_max": head_dim_max,
                                    "decode": 1,
                                    "merge_symbol": SDPA_DECODE_MERGE_SYMBOL,
                                    "hd_pair": 0,
                                    "bias_q": bias_q,
                                },
                            )
                        )
    # Every other object's V is as wide as its Q and K (a generic one's too: both
    # are the runtime head_dim).
    # Only the sink objects add one.
    for instance in instances:
        instance.knobs.setdefault("head_dim_v", instance.knobs["head_dim"])
        instance.knobs.setdefault("has_sink", 0)
    return instances


# One kernel family per engine. The prefill kernel (flash_attn_func_rdna.py) and the
# decode kernel (flash_attn_decode_rdna.py) are different algorithms -- one workgroup per
# query tile against split-KV with the GQA group packed into 16-row tiles and a merge
# pass -- with their own argument lists and launches, so each is an engine of its own
# (`hipkernel:flydsl_sdpa_rdna`, `hipkernel:flydsl_sdpa_rdna_decode`) rather than a knob
# that picks between them. Which serves a graph both can is the heuristic's to decide.
# Each family drops the knobs that only told the two apart: `decode` from both, the
# merge kernel's symbol from the prefill objects, `hd_pair` (always 0) from the decode
# ones.
_SDPA_RDNA_PREFILL_ONLY = ("decode", "merge_symbol")
_SDPA_RDNA_DECODE_ONLY = ("decode", "hd_pair")


def _without(instance: Instance, op: str, dropped: tuple[str, ...]) -> Instance:
    knobs = {k: v for k, v in instance.knobs.items() if k not in dropped}
    return Instance(
        op=op, dtype=instance.dtype, priority=instance.priority, knobs=knobs
    )


# RDNA prefill dropout twins (has_dropout, kernel modification 27), the training forward's
# common classes: the specialized head dims, no bias, no sink. gfx11-generic only: on gfx12 the
# aiw objects serve dropout (COVERAGE.md section 5.10). Every other class declines a dropping graph.
SDPA_RDNA_DROPOUT_TARGETS = ("gfx11-generic",)
# The 256 twins' (block_m, dv_split, hd_pair) per dtype: head-dim pairs without a column
# split, so QK^T and the Philox draws run once per row rather than once per column half
# (1.5-1.9x faster on gfx1101); f16 takes the 32-row tile, where 64 rows spill 3 VGPRs.
SDPA_RDNA_DROPOUT_256 = {"bf16": (64, 1, 1), "f16": (32, 1, 1)}
# Dropout on the generic tiers (AOTriton's dropout widths: every multiple of 8 up to 256, the
# in-contract ones 8-96, 160, 192, 224 beside the exact 64/96/128/256): each tier's plain
# schedule (sdpa_generic_schedule), without a bias and with one (f32, or the query's dtype), as
# the generic tiers have them. No 128 tier (it would serve only 104-120, which AOTriton's suite
# does not run) and no 224 tier (its plain objects already sit at 243-256 VGPRs and cannot split
# their columns): 168-248 run on the 256 tier, whose extra columns cost 14-33% at 192-224
# (COVERAGE.md section 5.8, deferred). Ranked as the tiers.
SDPA_RDNA_DROPOUT_GENERIC_TIERS = (64, 96, 160, 256)
# Where a tier's schedule spills with the Philox draws (the prefill objects take no spill), the
# next that holds them, keyed by (head_dim_max, causal, has_bias, dtype).
SDPA_RDNA_DROPOUT_GENERIC_OVERRIDES: dict[tuple[int, int, int, str], tuple] = {}

# Any Q/K head dim apart from V's (PyTorch's memory-efficient SDPA admits every pair; AOTriton
# serves each on the rung that holds the wider, gfx11 up to 256; MiniCPM3's 96/64, say): pair
# tiers whose Q and K are masked at Q/K's runtime width and V and O at V's (kernel
# modification 32), each a multiple of 8 up to the tier, on the generic tiers' schedules.
# Prefill only (a pair at a decode step runs on them too); no bias or sink, as MLA. They serve
# only pairs whose widths differ, so no equal-width graph gains a candidate; below every generic
# tier, the narrower first. On gfx12 the aiw objects serve every pair to 512 as well.
SDPA_PAIR_HEAD_DIM_MAX = (64, 128, 256)
PRIORITY_SDPA_PAIR = {64: 8, 128: 7, 256: 6}
# The pair tiers with a bias, f32 or the query's dtype, on the generic
# tiers' bias schedules: gfx11-generic only, as on gfx12 the aiw padded tiers serve a pair
# with a mask.
SDPA_PAIR_BIAS_TARGETS = ("gfx11-generic",)

# Exact f32 (kernel modification 34: both products as f32 FMAs on the VALU, as AOTriton runs
# f32 on RDNA), on gfx11-generic and gfx12-generic: generic tiers whose Q/K/V width is any
# multiple of 8 up to the tier, causal or not, without and with an f32 bias, without and with
# dropout, plus v_mask=1 pair tiers (without and with an f32 bias on both targets, since
# sdpa_aiw serves 16-bit only) for unequal Q/K and V widths. No sink, no static head-dim
# pairs, no bias_q. Ranked as the generic/pair tiers; they serve only f32 graphs, which
# nothing else on RDNA takes.
SDPA_RDNA_F32_TIERS = (32, 64, 128, 256)
# Each tier's (block_m, dv_split); 256 splits its output columns, as the 16-bit 256 objects.
SDPA_RDNA_F32_SCHEDULE = {32: (128, 1), 64: (128, 1), 128: (128, 1), 256: (128, 2)}


def sdpa_instances(arch: str) -> list[Instance]:
    """The RDNA SDPA prefill table for one target: (dtype, head_dim, causal, has_bias,
    has_sink, has_dropout)."""
    instances = []
    for row in _sdpa_rdna_rows():
        if row.knobs["decode"]:
            continue
        instance = _without(row, "sdpa_rdna", _SDPA_RDNA_PREFILL_ONLY)
        instance.knobs["has_dropout"] = 0
        instance.knobs["v_mask"] = 0
        instances.append(instance)
    # The pair tiers (kernel modification 32): any Q/K and V head dims that differ.
    pair_bias = (0, 1) if arch in SDPA_PAIR_BIAS_TARGETS else (0,)
    for dtype in DTYPES:
        for head_dim_max in SDPA_PAIR_HEAD_DIM_MAX:
            for has_bias in pair_bias:
                block_m, dv_split, hd_pair = sdpa_generic_schedule(
                    head_dim_max, has_bias
                )
                for bias_q in SDPA_BIAS_Q if has_bias else (0,):
                    for causal in SDPA_CAUSAL:
                        instances.append(
                            Instance(
                                op="sdpa_rdna",
                                dtype=dtype,
                                priority=PRIORITY_SDPA_PAIR[head_dim_max],
                                knobs={
                                    "head_dim": None,
                                    "causal": causal,
                                    "block_m": block_m,
                                    "block_n": SDPA_BLOCK_N,
                                    "dv_split": dv_split,
                                    "has_bias": has_bias,
                                    "head_dim_max": head_dim_max,
                                    "hd_pair": hd_pair,
                                    "bias_q": bias_q,
                                    "head_dim_v": None,
                                    "has_sink": 0,
                                    "has_dropout": 0,
                                    "v_mask": 1,
                                },
                            )
                        )
    if arch in SDPA_RDNA_DROPOUT_TARGETS:
        for dtype in DTYPES:
            for head_dim in SDPA_HEAD_DIMS:
                for causal in SDPA_CAUSAL:
                    # The plain twin's schedule; at 256 the head-dim pairs per dtype
                    # (SDPA_RDNA_DROPOUT_256).
                    block_m, dv_split, hd_pair = (
                        SDPA_RDNA_DROPOUT_256[dtype]
                        if head_dim == 256
                        else sdpa_prefill_schedule(head_dim, causal, 0)
                    )
                    instances.append(
                        Instance(
                            op="sdpa_rdna",
                            dtype=dtype,
                            priority=PRIORITY_SPECIALIZED,
                            knobs={
                                "head_dim": head_dim,
                                "causal": causal,
                                "block_m": block_m,
                                "block_n": SDPA_BLOCK_N,
                                "dv_split": dv_split,
                                "has_bias": 0,
                                "head_dim_max": head_dim,
                                "hd_pair": hd_pair,
                                "bias_q": 0,
                                "head_dim_v": head_dim,
                                "has_sink": 0,
                                "has_dropout": 1,
                                "v_mask": 0,
                            },
                        )
                    )
                    # Dropout with an additive bias, f32 and in the query's dtype:
                    # the bias schedule, but at 256 a two-way column split (the bias and
                    # the keep masks on top of the head-dim pairs' registers spill).
                    block_m, dv_split, hd_pair = (
                        (64, 2, 1)
                        if head_dim == 256
                        else sdpa_prefill_schedule(head_dim, causal, 1)
                    )
                    for bias_q in SDPA_BIAS_Q:
                        instances.append(
                            Instance(
                                op="sdpa_rdna",
                                dtype=dtype,
                                priority=PRIORITY_SPECIALIZED,
                                knobs={
                                    "head_dim": head_dim,
                                    "causal": causal,
                                    "block_m": block_m,
                                    "block_n": SDPA_BLOCK_N,
                                    "dv_split": dv_split,
                                    "has_bias": 1,
                                    "head_dim_max": head_dim,
                                    "hd_pair": hd_pair,
                                    "bias_q": bias_q,
                                    "head_dim_v": head_dim,
                                    "has_sink": 0,
                                    "has_dropout": 1,
                                    "v_mask": 0,
                                },
                            )
                        )
    if arch in SDPA_RDNA_DROPOUT_TARGETS:
        for dtype in DTYPES:
            for head_dim_max in SDPA_RDNA_DROPOUT_GENERIC_TIERS:
                for causal in SDPA_CAUSAL:
                    for has_bias in SDPA_HAS_BIAS:
                        block_m, dv_split, hd_pair = (
                            SDPA_RDNA_DROPOUT_GENERIC_OVERRIDES.get(
                                (head_dim_max, causal, has_bias, dtype)
                            )
                            or sdpa_generic_schedule(head_dim_max, has_bias)
                        )
                        for bias_q in SDPA_BIAS_Q if has_bias else (0,):
                            instances.append(
                                Instance(
                                    op="sdpa_rdna",
                                    dtype=dtype,
                                    priority=PRIORITY_SDPA_GENERIC[head_dim_max],
                                    knobs={
                                        "head_dim": None,
                                        "causal": causal,
                                        "block_m": block_m,
                                        "block_n": SDPA_BLOCK_N,
                                        "dv_split": dv_split,
                                        "has_bias": has_bias,
                                        "head_dim_max": head_dim_max,
                                        "hd_pair": hd_pair,
                                        "bias_q": bias_q,
                                        "head_dim_v": None,
                                        "has_sink": 0,
                                        "has_dropout": 1,
                                        "v_mask": 0,
                                    },
                                )
                            )
    # Exact f32 (kernel modification 34), on both targets.
    for head_dim_max in SDPA_RDNA_F32_TIERS:
        block_m, dv_split = SDPA_RDNA_F32_SCHEDULE[head_dim_max]
        for causal in SDPA_CAUSAL:
            for has_bias in SDPA_HAS_BIAS:
                for has_dropout in (0, 1):
                    instances.append(
                        Instance(
                            op="sdpa_rdna",
                            dtype="f32",
                            priority=PRIORITY_SDPA_GENERIC[head_dim_max],
                            knobs={
                                "head_dim": None,
                                "causal": causal,
                                "block_m": block_m,
                                "block_n": SDPA_BLOCK_N,
                                "dv_split": dv_split,
                                "has_bias": has_bias,
                                "head_dim_max": head_dim_max,
                                "hd_pair": 0,
                                "bias_q": 0,
                                "head_dim_v": None,
                                "has_sink": 0,
                                "has_dropout": has_dropout,
                                "v_mask": 0,
                            },
                        )
                    )
    # Exact f32 pair tiers (kernel modifications 32 and 34): any Q/K and V head dims that differ,
    # without and with an f32 bias on both RDNA targets (sdpa_aiw serves 16-bit only).
    for head_dim_max in SDPA_PAIR_HEAD_DIM_MAX:
        block_m, dv_split = SDPA_RDNA_F32_SCHEDULE[head_dim_max]
        for has_bias in (0, 1):
            for causal in SDPA_CAUSAL:
                instances.append(
                    Instance(
                        op="sdpa_rdna",
                        dtype="f32",
                        priority=PRIORITY_SDPA_PAIR[head_dim_max],
                        knobs={
                            "head_dim": None,
                            "causal": causal,
                            "block_m": block_m,
                            "block_n": SDPA_BLOCK_N,
                            "dv_split": dv_split,
                            "has_bias": has_bias,
                            "head_dim_max": head_dim_max,
                            "hd_pair": 0,
                            "bias_q": 0,
                            "head_dim_v": None,
                            "has_sink": 0,
                            "has_dropout": 0,
                            "v_mask": 1,
                        },
                    )
                )
    # Additional d64 non-causal plain tiles with distinct fallback priorities
    # (99 for 128x64, 98 for 64x64) below 64x32 (100) so non-autotune selection
    # is deterministic while autotune benchmarks all three.
    extra_d64 = []
    for inst in instances:
        k = inst.knobs
        if (
            k["head_dim"] == 64
            and not k["causal"]
            and not k["has_bias"]
            and not k.get("has_sink")
            and not k.get("has_dropout")
            and inst.dtype in ("bf16", "f16")
        ):
            for offset, (bm, bn) in enumerate(((128, 64), (64, 64)), start=1):
                extra_d64.append(
                    Instance(
                        op=inst.op,
                        dtype=inst.dtype,
                        priority=inst.priority - offset,
                        knobs={**k, "block_m": bm, "block_n": bn},
                    )
                )
    instances += extra_d64
    # Short-Sq d96g non-causal plain tiles: bm=32 preferred for seq_q in [0, 33),
    # and on gfx11-generic bm=64 preferred for seq_q in [33, 65).
    extra_d96g_tiles = (
        (
            (32, 1, PRIORITY_SDPA_GENERIC[96] - 1, 0, 33),
            (64, 0, PRIORITY_SDPA_GENERIC[96] - 2, 33, 65),
        )
        if arch == "gfx11-generic"
        else ((32, 0, PRIORITY_SDPA_GENERIC[96] - 1, 0, 33),)
    )
    for dtype in ("bf16", "f16"):
        for bm, hd_pair, prio, p_min, p_max in extra_d96g_tiles:
            instances.append(
                Instance(
                    op="sdpa_rdna",
                    dtype=dtype,
                    priority=prio,
                    knobs={
                        "head_dim": None,
                        "causal": 0,
                        "block_m": bm,
                        "block_n": SDPA_BLOCK_N,
                        "dv_split": 1,
                        "has_bias": 0,
                        "head_dim_max": 96,
                        "hd_pair": hd_pair,
                        "bias_q": 0,
                        "head_dim_v": None,
                        "has_sink": 0,
                        "has_dropout": 0,
                        "v_mask": 0,
                        "prefer_feature": "seq_q",
                        "prefer_min": p_min,
                        "prefer_max": p_max,
                    },
                )
            )
    for inst in instances:
        inst.knobs.setdefault("prefer_feature", "none")
        inst.knobs.setdefault("prefer_min", 0)
        inst.knobs.setdefault("prefer_max", 0)
    _assert_unique(instances)
    return instances


def sdpa_rdna_decode_instances() -> list[Instance]:
    """The RDNA SDPA decode table: split-KV objects, each carrying its merge kernel."""
    instances = [
        _without(row, "sdpa_rdna_decode", _SDPA_RDNA_DECODE_ONLY)
        for row in _sdpa_rdna_rows()
        if row.knobs["decode"]
    ]
    _assert_unique(instances)
    return instances


def _assert_unique(instances: list[Instance]) -> None:
    """Instance names are filenames and TOC keys; a collision silently drops one."""
    seen: dict[str, Instance] = {}
    for instance in instances:
        if instance.name in seen:
            raise ValueError(
                f"duplicate instance name {instance.name!r}: {seen[instance.name]} "
                f"and {instance}. Names are derived from the knob dict, so two rows "
                "differing only in an axis absent from the name collide."
            )
        seen[instance.name] = instance


# RMSNorm backward (rmsnorm_bwd_kernel.py, the deterministic two-stage builder):
# a 512-thread partial kernel walks rows, writes dx, and leaves one f32 dgamma row
# per program in a workspace; a reduce kernel in the same object sums those rows into
# dgamma, in gamma's dtype. Same forms as the forward: bf16/f16/f32, and bf16/f16
# with an f32 gamma. Baked widths for the 16-bit types (the vec8 path at N >= 4096).
#
# The generic tiers bound the width (`n_max`) instead of taking any: the partial
# kernel holds each thread's dgamma columns in registers across rows, so the bound
# sizes them. Measured on gfx942 and gfx11-generic: 1024 -> ~22 VGPRs, 8192 -> ~115,
# 16384 -> ~240, all without VGPR spills; 32768 spills and 65536 spills ~450, so
# widths past 16384 are declined until a variant that accumulates elsewhere exists.
# The narrower tier ranks first, so a graph runs on the least masked-off work that
# serves it.
# No shipped object spills VGPRs or uses scratch, but the n_max 16384 partial kernels
# on the CDNA targets spill a few SGPRs (15-16 on gfx90a, 3 on gfx942 and gfx950).
RMSNORM_BWD_GENERIC_N_MAX = {1024: 30, 8192: 20, 16384: 10}
# Baked backward widths, chosen as the forward's are: each gained 1.2-8.4x over the
# generic tier at M >= 4096 on all five measured archs. 128, 512 and 1024 stay generic:
# within ~25% there, and above 15% on at most two archs. The partial kernel takes any
# baked N (the vec8 path from 4096), unlike the forward, so the list reaches below 2560.
RMSNORM_BWD_SPECIALIZED_N = (
    1536,
    2048,
    2560,
    3072,
    3584,
    4096,
    5120,
    6144,
    7168,
    8192,
    12288,
    16384,
)
RMSNORM_BWD_REDUCE_SYMBOL = "rmsnorm_bwd_dweight_reduce_kernel_1"


def rmsnorm_bwd_instances() -> list[Instance]:
    """The RMSNorm backward table: generic tiers first, then the baked widths."""
    instances: list[Instance] = []
    for scale_f32 in RMSNORM_SCALE_F32:
        dtypes = DTYPES if scale_f32 else DTYPES + RMSNORM_GENERIC_ONLY_DTYPES
        for dtype in dtypes:
            for n_max, priority in RMSNORM_BWD_GENERIC_N_MAX.items():
                instances.append(
                    Instance(
                        op="rmsnorm_bwd",
                        dtype=dtype,
                        priority=priority,
                        knobs={
                            "N": None,
                            "n_max": n_max,
                            "scale_f32": scale_f32,
                            "reduce_symbol": RMSNORM_BWD_REDUCE_SYMBOL,
                        },
                    )
                )
        for dtype in DTYPES:
            for n in RMSNORM_BWD_SPECIALIZED_N:
                instances.append(
                    Instance(
                        op="rmsnorm_bwd",
                        dtype=dtype,
                        priority=PRIORITY_SPECIALIZED,
                        knobs={
                            "N": n,
                            "n_max": n,
                            "scale_f32": scale_f32,
                            "reduce_symbol": RMSNORM_BWD_REDUCE_SYMBOL,
                        },
                    )
                )
    _assert_unique(instances)
    return instances


# --- SDPA forward, CDNA ---------------------------------------------------------

# FlyDSL's own CDNA kernels (kernels_src/kernels/attention_cdna/): the dual-wave
# software-pipelined kernel (gfx950 only; head_dim 64 and 128) and the generic one
# (powers of two from 64 to 256). Unlike every table above, which tables an op for all of its targets,
# this one differs by target, so it takes the arch.
#
# What ships was chosen by measurement, not by hand (COVERAGE.md section 7.6): every
# candidate schedule was built and timed on each target against the forward
# attention graphs of the dnn-benchmarking workloads, and the set below is the
# smallest found that comes within a few percent of the best candidate on that corpus.
#
# A class -- (dtype, head_dim, causal, bias) -- ships one or more tiers. The first is
# its default; the others are companions for the shapes where another schedule
# wins, most often short queries (decode, small prefill), where the dual-wave
# kernel's 256-row tile is mostly idle. A companion that the class's rule prefers
# for a shape ranks above the default there (see `prefer` below); otherwise it ranks
# below it and is reached by autotune only.


@dataclass(frozen=True)
class CdnaTier:
    """One object family of a class: a schedule, and when it is preferred."""

    kernel: str
    block_m: int
    block_n: int = 64
    path_tag: str = ""
    # 0 is the kernel's own default.
    waves_per_eu: int = 0
    # The dual-wave kernel's s_setprio scheduling hint.
    setprio: int = 1
    # The generic kernel's KV global prefetch (gfx942).
    kv_gpfetch: int = 1
    # (feature, min, max): preferred when the graph's feature lies in [min, max),
    # a max of 0 being unbounded. "rows" is batch x query heads x query length;
    # "seq_q" the query length. ("none", 0, 0) for a tier with no preference.
    prefer: tuple[str, int, int] = ("none", 0, 0)
    # Also ship the object that skips the KV tail mask, for key lengths a
    # multiple of SDPA_CDNA_KV_ALIGN (generic, non-causal only), ranked above this one.
    kv_aligned: bool = False
    # Also ship the plain causal build, exact at diagonal offset 0 only, ranked above
    # this one (dual-wave, causal only).
    offset_zero: bool = False
    # Emit the any_diagonal=1 build alongside offset_zero when False.
    any_diagonal: bool = True
    # Keys split across workgroups for short-query, long-context graphs (generic only,
    # vendored-kernel modification 14).
    split_kv: int = 0
    # A GQA group's query heads packed into the row tile (generic only, no bias;
    # vendored-kernel modification 15).
    pack_gqa: int = 0
    # O's columns split across workgroups (generic only; vendored-kernel modification 16).
    dv_split: int = 1
    # K staged in column chunks this wide, several passes per KV tile (generic only;
    # vendored-kernel modification 18); 0 for the whole head at once.
    k_chunk: int = 0
    # Adds an attention sink's logit to the softmax (generic only; vendored-kernel
    # modification 19).
    has_sink: int = 0
    # A bias read one key at a time, at a runtime key stride, in f32 or the query's dtype
    # (generic bias builds only; vendored-kernel modification 31).
    bias_kstrided: int = 0
    # Drops attention probabilities, AOTriton's Philox mask (generic prefill builds
    # only; vendored-kernel modification 33).
    has_dropout: int = 0


SDPA_CDNA_KV_ALIGN = 64
# Within a tier the specialized variant (kv_aligned / offset_zero) ranks above the
# plain one; a companion tier ranks below the default tier unless its rule prefers it.
PRIORITY_SDPA_CDNA_DEFAULT = PRIORITY_SPECIALIZED
PRIORITY_SDPA_CDNA_DEFAULT_SPECIALIZED = 110
PRIORITY_SDPA_CDNA_COMPANION = 80
PRIORITY_SDPA_CDNA_COMPANION_SPECIALIZED = 85
PRIORITY_SDPA_CDNA_COMPANION_SMALL_Q = 86
# The decode objects, in their own engine (hipkernel:flydsl_sdpa_cdna_decode): priority
# ranks them only against each other; which engine serves a graph is autotune's (then
# UHD's) choice.
PRIORITY_SDPA_CDNA_DECODE = 90

_DW, _GEN = "dualwave", "generic"
# The short-query companion: the generic kernel's 64-row tile.
_SHORT_Q = 256
_SDPA_CDNA_DUALWAVE = {
    # Non-causal: setprio off measured ~1% faster than upstream's default.
    (64, 0): (
        CdnaTier(_DW, 256, setprio=0),
        CdnaTier(_DW, 128, setprio=0),
        CdnaTier(_GEN, 64),
        CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
    ),
    # d64 causal: the any-diagonal build measured as fast as the offset-0 one, so it
    # ships alone.
    (64, 1): (
        CdnaTier(_DW, 256),
        CdnaTier(_DW, 128),
        CdnaTier(_GEN, 64),
        CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
    ),
    (128, 0): (
        CdnaTier(_DW, 256, setprio=0),
        CdnaTier(_DW, 128, setprio=0),
        CdnaTier(_GEN, 64),
        CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
    ),
    (128, 1): (
        CdnaTier(_DW, 256, offset_zero=True),
        CdnaTier(_DW, 128, offset_zero=True, setprio=0),
        CdnaTier(_GEN, 64),
        CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
    ),
}
SDPA_CDNA_TIERS: dict[str, dict[tuple[int, int], tuple[CdnaTier, ...]]] = {
    # gfx90a (CDNA2) takes the generic kernel's gfx942 path (vendored-kernel modification
    # 24). The tiers are the greedy cover of a measured MI210 sweep: per class, the fewest
    # tiles within 3% of the best measured at every shape, bf16 and f16 together. Only
    # the bm=32 short-query tiers carry a `prefer` rule; autotune picks among the rest.
    "gfx90a": {
        (32, 0): (
            CdnaTier(_GEN, 256, block_n=128, path_tag="N128"),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        (32, 1): (
            CdnaTier(_GEN, 256, block_n=128, path_tag="N128"),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        (64, 0): (
            CdnaTier(_GEN, 128, kv_aligned=True),
            CdnaTier(_GEN, 128, waves_per_eu=1),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        (64, 1): (
            CdnaTier(_GEN, 128, waves_per_eu=1),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        (128, 0): (
            CdnaTier(_GEN, 256, waves_per_eu=3, kv_aligned=True),
            CdnaTier(_GEN, 128, block_n=32, kv_gpfetch=1),
            CdnaTier(_GEN, 128, kv_gpfetch=0, waves_per_eu=2),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        (128, 1): (
            CdnaTier(_GEN, 256, waves_per_eu=3, kv_gpfetch=0),
            CdnaTier(_GEN, 128, waves_per_eu=1),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        # K in 128-column chunks with both LDS tiles padded, as on gfx942: 1.4-2.0x faster
        # than the whole K tile unpadded, at every measured shape (no 64-row companion: the
        # 128-row tile is the faster at every size measured).
        (256, 0): (
            CdnaTier(_GEN, 128, kv_gpfetch=0, k_chunk=128, kv_aligned=True),
            CdnaTier(_GEN, 32, block_n=32, prefer=("seq_q", 0, 33)),
        ),
        (256, 1): (
            CdnaTier(_GEN, 128, kv_gpfetch=0, k_chunk=128),
            CdnaTier(_GEN, 32, block_n=32, prefer=("seq_q", 0, 33)),
        ),
    },
    "gfx950": {
        **_SDPA_CDNA_DUALWAVE,
        (32, 0): (
            CdnaTier(_GEN, 128),
            CdnaTier(_GEN, 128, block_n=128, path_tag="N128", waves_per_eu=3),
            CdnaTier(_GEN, 256, block_n=128, path_tag="N128"),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        (32, 1): (
            CdnaTier(_GEN, 128),
            CdnaTier(_GEN, 128, block_n=128, path_tag="N128", waves_per_eu=3),
            CdnaTier(_GEN, 256, block_n=128, path_tag="N128"),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        # The generic kernel needs one wave per SIMD at 256 to hold its tile.
        (256, 0): (
            CdnaTier(_GEN, 128, waves_per_eu=1, kv_aligned=True),
            CdnaTier(_GEN, 64, waves_per_eu=1, kv_aligned=True),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        (256, 1): (
            CdnaTier(_GEN, 128, waves_per_eu=1),
            CdnaTier(_GEN, 64, waves_per_eu=1, prefer=("seq_q", 0, _SHORT_Q)),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
    },
    "gfx942": {
        (32, 0): (
            CdnaTier(_GEN, 256, block_n=128, path_tag="N128"),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        (32, 1): (
            CdnaTier(_GEN, 256, block_n=128, path_tag="N128"),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        (64, 0): (
            CdnaTier(_GEN, 128, waves_per_eu=3, kv_aligned=True),
            CdnaTier(_GEN, 64, kv_aligned=True, prefer=("rows", 0, 24576)),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        (64, 1): (
            CdnaTier(_GEN, 128, waves_per_eu=3),
            CdnaTier(_GEN, 64, prefer=("rows", 0, 24576)),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        # Upstream's own launcher switches 128 -> 256 rows by problem size.
        (128, 0): (
            CdnaTier(_GEN, 128, kv_aligned=True),
            CdnaTier(_GEN, 64, kv_aligned=True, prefer=("rows", 0, 18432)),
            CdnaTier(_GEN, 256, kv_aligned=True, prefer=("rows", 49152, 0)),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        (128, 1): (
            CdnaTier(_GEN, 128, kv_gpfetch=0),
            CdnaTier(_GEN, 64, prefer=("rows", 0, 24576)),
            CdnaTier(_GEN, 256, prefer=("rows", 65536, 0)),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        # head_dim 256 on gfx942's 64 KiB of LDS: K staged in 128-column chunks
        # (modification 18, without the KV global prefetch, which the chunked loads do not
        # take) keeps the K and transposed-V tiles padded (_sdpa_cdna_build._lds_pads), so
        # the V^T reads do not conflict. 1.7-2.1x faster than the whole K tile with both
        # unpadded on every measured shape (COVERAGE.md section 7.5, item 6).
        (256, 0): (
            CdnaTier(_GEN, 128, kv_gpfetch=0, k_chunk=128, kv_aligned=True),
            CdnaTier(
                _GEN,
                64,
                kv_gpfetch=0,
                k_chunk=128,
                kv_aligned=True,
                prefer=("rows", 0, 24576),
            ),
            CdnaTier(_GEN, 32, block_n=32, prefer=("seq_q", 0, 33)),
        ),
        (256, 1): (
            CdnaTier(_GEN, 128, kv_gpfetch=0, k_chunk=128),
            CdnaTier(
                _GEN,
                64,
                kv_gpfetch=0,
                k_chunk=128,
                prefer=("rows", 0, 24576),
            ),
            CdnaTier(_GEN, 32, block_n=32, prefer=("seq_q", 0, 33)),
        ),
    },
}
# head_dim 256 on gfx950's dual-wave kernel: AOTriton's geometry for it, 4 waves of 32 rows
# (a 128-row tile), one wave per SIMD to hold the 133 KiB of K and V tiles (vendored-kernel
# modification 43). Its own classes, so the generic objects at 256 keep their ranks; each
# engine ranks only its own objects. No bias (its staging tile does not fit beside them).
SDPA_CDNA_DUALWAVE_WIDE_TIERS: dict[
    str, dict[tuple[int, int], tuple[CdnaTier, ...]]
] = {
    "gfx950": {
        (192, 0): (CdnaTier(_DW, 128, waves_per_eu=1, setprio=0),),
        (192, 1): (CdnaTier(_DW, 128, waves_per_eu=1),),
        # Non-causal: setprio off measured 0.5% faster, as at 64 and 128.
        (256, 0): (CdnaTier(_DW, 128, waves_per_eu=1, setprio=0),),
        # Causal: the offset-0 build 1-5% faster than the any-diagonal one, ranked above it.
        (256, 1): (CdnaTier(_DW, 128, waves_per_eu=1, offset_zero=True),),
    },
    "gfx942": {},
    "gfx90a": {},
}
SDPA_CDNA_DUALWAVE_SINK_TIERS: dict[
    str, dict[tuple[int, int], tuple[CdnaTier, ...]]
] = {
    "gfx950": {
        (head_dim, causal): (
            CdnaTier(
                _DW,
                256,
                setprio=0 if causal == 0 else 1,
                has_sink=1,
            ),
        )
        for head_dim in (64, 128)
        for causal in (0, 1)
    },
    "gfx942": {},
    "gfx90a": {},
}
# Asymmetric MLA prefill (Q/K 192, V/O 128, exact qk_mask=0) on gfx950's dual-wave
# kernel: 4 waves (block_m=128), one wave per SIMD, async LDS staging (~85 KiB LDS,
# 0 spills, 1.38x-1.92x over the generic 256-bucket MLA fallback).
SDPA_CDNA_DUALWAVE_MLA_TIERS: dict[
    str, dict[tuple[int, int, int], tuple[CdnaTier, ...]]
] = {
    "gfx950": {
        (192, 128, 0): (CdnaTier(_DW, 128, waves_per_eu=1, setprio=1),),
        (192, 128, 1): (CdnaTier(_DW, 128, waves_per_eu=1, setprio=1),),
    },
    "gfx942": {},
    "gfx90a": {},
}
# The head_dim 256 tiles gfx942 and gfx90a shipped before K was staged in chunks there (both
# LDS tiles unpadded). The dropout objects at 256 keep them (SDPA_CDNA_DROPOUT_OVERRIDES): the
# chunked tile was measured without the Philox draws.
_SDPA_CDNA_256_WHOLE_K = {
    ("gfx942", 0): CdnaTier(_GEN, 128, kv_aligned=True),
    ("gfx942", 1): CdnaTier(_GEN, 128),
    ("gfx90a", 0): CdnaTier(_GEN, 128, waves_per_eu=3),
    ("gfx90a", 1): CdnaTier(_GEN, 128, waves_per_eu=1),
}
# An additive bias in the query's dtype is a compile-time axis of both kernels (the
# dual-wave kernel upstream's, the generic one modification 12). Bias graphs are rare in
# the corpus, so a bias class ships its default tier only, with upstream's scheduling on
# the dual-wave kernel.
SDPA_CDNA_BIAS_TIERS: dict[str, dict[tuple[int, int], tuple[CdnaTier, ...]]] = {
    # The generic kernel's companions serve what the dual-wave kernel declines: a
    # window, K and V with their own strides, a strided LSE. Never preferred.
    "gfx950": {
        (64, 0): (CdnaTier(_DW, 256), CdnaTier(_GEN, 64)),
        (64, 1): (CdnaTier(_DW, 256), CdnaTier(_GEN, 64)),
        (128, 0): (CdnaTier(_DW, 256), CdnaTier(_GEN, 64)),
        # The 64-row tile spills here with a bias; one wave per SIMD holds 128 rows.
        (128, 1): (
            CdnaTier(_DW, 256, offset_zero=True),
            CdnaTier(_GEN, 128, waves_per_eu=1),
        ),
        (256, 0): (CdnaTier(_GEN, 128, waves_per_eu=1),),
        (256, 1): (CdnaTier(_GEN, 128, waves_per_eu=1),),
    },
    # gfx90a: gfx942's, the same 64 KiB of LDS and the same code path.
    "gfx90a": {
        (64, 0): (CdnaTier(_GEN, 128),),
        (64, 1): (CdnaTier(_GEN, 128),),
        (128, 0): (CdnaTier(_GEN, 128), CdnaTier(_GEN, 64)),
        (128, 1): (CdnaTier(_GEN, 128, kv_gpfetch=0),),
        (256, 0): (CdnaTier(_GEN, 128),),
        (256, 1): (CdnaTier(_GEN, 128),),
    },
    "gfx942": {
        # Three waves per EU spill with a bias; the kernel's default does not.
        (64, 0): (CdnaTier(_GEN, 128),),
        (64, 1): (CdnaTier(_GEN, 128),),
        (128, 0): (CdnaTier(_GEN, 128),),
        (128, 1): (CdnaTier(_GEN, 128, kv_gpfetch=0),),
        (256, 0): (CdnaTier(_GEN, 128),),
        (256, 1): (CdnaTier(_GEN, 128),),
    },
}

# Multi-head latent attention, un-absorbed prefill (DeepSeek-V2/V3, Kimi K2, GLM-5):
# Q and K 192 wide, V 128 (vendored-kernel modification 13). Served by the generic
# kernel built for a 256-wide Q/K bucket whose actual width is a runtime argument
# (`qk_mask`), with V and O 128 wide (`head_dim_v`); V is staged at the bucket's
# width, so the LDS is the head_dim 256 objects'. Keyed (bucket, head_dim_v, causal).
SDPA_CDNA_MLA_TIERS: dict[str, dict[tuple[int, int, int], tuple[CdnaTier, ...]]] = {
    "gfx950": {
        (256, 128, 0): (CdnaTier(_GEN, 128, waves_per_eu=1),),
        (256, 128, 1): (CdnaTier(_GEN, 128, waves_per_eu=1),),
    },
    "gfx942": {
        (256, 128, 0): (CdnaTier(_GEN, 128),),
        (256, 128, 1): (CdnaTier(_GEN, 128),),
    },
    "gfx90a": {
        (256, 128, 0): (CdnaTier(_GEN, 128),),
        (256, 128, 1): (CdnaTier(_GEN, 128),),
    },
}

# Decode (vendored-kernel modifications 14, 15): the generic kernel's 64-row tile with its
# keys split across workgroups and a GQA group's query heads packed into its rows, so a
# short query over a long context fills the device and reads each KV head once. Preferred
# below SDPA_CDNA_DECODE_SEQ_Q query positions.
SDPA_CDNA_DECODE_SEQ_Q = 16
SDPA_CDNA_DECODE_TIERS: dict[str, dict[tuple[int, int], tuple[CdnaTier, ...]]] = {
    arch: {
        **{
            (head_dim, causal): (
                CdnaTier(
                    _GEN,
                    64,
                    split_kv=1,
                    pack_gqa=1,
                    prefer=("seq_q", 0, SDPA_CDNA_DECODE_SEQ_Q),
                ),
                CdnaTier(
                    _GEN,
                    32,
                    block_n=32,
                    waves_per_eu=2 if head_dim == 64 else 0,
                    split_kv=1,
                    pack_gqa=1,
                    prefer=("seq_q", 0, SDPA_CDNA_DECODE_SEQ_Q),
                ),
            )
            for head_dim in (64, 128)
            for causal in (0, 1)
        },
        **{
            (256, causal): (
                CdnaTier(
                    _GEN,
                    64,
                    waves_per_eu=1 if arch == "gfx950" else 0,
                    split_kv=1,
                    pack_gqa=1,
                    kv_gpfetch=1 if arch == "gfx950" else 0,
                    k_chunk=0 if arch == "gfx950" else 128,
                    prefer=("seq_q", 0, SDPA_CDNA_DECODE_SEQ_Q),
                ),
                CdnaTier(
                    _GEN,
                    32,
                    block_n=32,
                    waves_per_eu=1 if arch == "gfx950" else 0,
                    split_kv=1,
                    pack_gqa=1,
                    kv_gpfetch=1 if arch == "gfx950" else 0,
                    k_chunk=0 if arch == "gfx950" else 128,
                    prefer=("seq_q", 0, SDPA_CDNA_DECODE_SEQ_Q),
                ),
            )
            for causal in (0, 1)
        },
        **{
            (512, causal): (
                CdnaTier(
                    _GEN,
                    64,
                    waves_per_eu=1,
                    split_kv=1,
                    pack_gqa=1,
                    dv_split=2,
                    kv_gpfetch=0 if arch in ("gfx942", "gfx90a") else 1,
                    k_chunk=128 if arch in ("gfx942", "gfx90a") else 0,
                    prefer=("seq_q", 0, SDPA_CDNA_DECODE_SEQ_Q),
                ),
            )
            for causal in (0, 1)
        },
    }
    for arch in ("gfx950", "gfx942", "gfx90a")
}
SDPA_CDNA_DECODE_BUCKET_TIERS: dict[
    str, dict[tuple[int, int], tuple[CdnaTier, ...]]
] = {
    arch: {
        (64, causal): (
            CdnaTier(
                _GEN,
                32,
                split_kv=1,
                pack_gqa=1,
                prefer=("seq_q", 0, SDPA_CDNA_DECODE_SEQ_Q),
            ),
        )
        for causal in (0, 1)
    }
    for arch in ("gfx950", "gfx942", "gfx90a")
}

# Absorbed multi-head latent attention (Q/K 576, V 512) and DeepSeek-V4's 512/512, both
# with one KV head: decode objects built for a 1024-wide Q/K bucket whose actual width is
# a runtime argument (`qk_mask`) -- the narrowest width the cooperative K load maps onto
# the workgroup -- with V 512 split into four 128-wide column slices across workgroups
# (`dv_split`), Q re-read per K-step, the keys split and the group packed (vendored-kernel
# modifications 13-16). gfx950 only: the K tile alone is 128 KiB of LDS. Keyed
# (bucket, head_dim_v, causal).
SDPA_CDNA_WIDE_TIERS: dict[str, dict[tuple[int, int, int], tuple[CdnaTier, ...]]] = {
    "gfx950": {
        (1024, 512, causal): (CdnaTier(_GEN, 64, split_kv=1, pack_gqa=1, dv_split=4),)
        for causal in (0, 1)
    },
    # gfx942's (and gfx90a's) 64 KiB of LDS holds no K tile this wide: a 768 bucket staged
    # in three 256-column chunks per KV tile (modification 18), without the KV global
    # prefetch.
    **{
        arch: {
            (768, 512, causal): (
                CdnaTier(
                    _GEN,
                    64,
                    split_kv=1,
                    pack_gqa=1,
                    dv_split=4,
                    kv_gpfetch=0,
                    k_chunk=256,
                ),
            )
            for causal in (0, 1)
        }
        for arch in ("gfx942", "gfx90a")
    },
}

# Prefill at an exact 512/512 head dim (the Stable Diffusion / Flux VAE mid-block, one head
# x 512 channels): the generic kernel's prefill tile with O's 512 columns split four ways
# across workgroups (`dv_split`, modification 16) and Q streamed past 256 columns. gfx950's
# 160 KiB of LDS holds the whole K tile; gfx942's and gfx90a's 64 KiB stage K in 256-column
# chunks (`k_chunk`, modification 18), without the KV global prefetch. The decode engine's
# wide objects serve 512/512 too; both are candidates. Keyed (head_dim, causal).
SDPA_CDNA_WIDE_PREFILL_TIERS: dict[str, dict[tuple[int, int], tuple[CdnaTier, ...]]] = {
    "gfx950": {
        (384, causal): (
            CdnaTier(_GEN, 128, waves_per_eu=1, dv_split=1, kv_aligned=causal == 0),
        )
        for causal in (0, 1)
    }
    | {
        (512, causal): (
            CdnaTier(_GEN, 128, waves_per_eu=1, dv_split=2, kv_aligned=causal == 0),
            CdnaTier(
                _GEN,
                64,
                block_n=32,
                dv_split=1,
                waves_per_eu=1,
                kv_aligned=causal == 0,
            ),
            CdnaTier(
                _GEN,
                32,
                block_n=32,
                dv_split=1,
                waves_per_eu=1,
                prefer=("seq_q", 0, 33),
            ),
        )
        for causal in (0, 1)
    },
    **{
        arch: {
            (384, causal): (CdnaTier(_GEN, 128, dv_split=1, kv_gpfetch=0, k_chunk=128),)
            for causal in (0, 1)
        }
        | {
            (512, causal): (
                CdnaTier(
                    _GEN,
                    64,
                    block_n=32,
                    dv_split=1,
                    waves_per_eu=1,
                    kv_aligned=causal == 0,
                ),
                CdnaTier(_GEN, 128, dv_split=2, kv_gpfetch=0, k_chunk=256),
                CdnaTier(
                    _GEN,
                    32,
                    block_n=32,
                    dv_split=1,
                    waves_per_eu=1,
                    prefer=("seq_q", 0, 33),
                ),
            )
            for causal in (0, 1)
        }
        for arch in ("gfx942", "gfx90a")
    },
}

# Every other head dim that is a multiple of 8 (vendored-kernel modifications 13, 17, 26):
# objects built for a bucket width whose Q, K and V widths are all the graph's runtime head
# dim, ranked below every object built for an exact head dim. A bucket serves every head
# dim up to its width, so several may serve one graph; the narrower ranks first, since it
# does the least wasted matrix work (a fixed order by width, not a shape rule; autotune
# still compares every bucket that serves). Each class's first tier is its default; any
# others are measured companions ranked below every bucket's default.
PRIORITY_SDPA_CDNA_BUCKET = {
    32: 75,
    64: 70,
    96: 65,
    128: 60,
    160: 55,
    192: 50,
    224: 45,
    256: 40,
    512: 35,
}
PRIORITY_SDPA_CDNA_BUCKET_COMPANION_OFFSET = 41

# Head dims 264-504 (every multiple of 8 between the 256 bucket and the exact 512/512
# objects): a 512 bucket whose V and O follow Q and K's runtime width while O's columns are
# split two ways (vendored-kernel modification 39), on the exact 512/512 objects' bm=128
# tiles. The grid launches only the column slice(s) that hold the graph's width.
SDPA_CDNA_WIDE_BUCKET_TIERS: dict[str, dict[tuple[int, int], tuple[CdnaTier, ...]]] = {
    arch: {
        (512, causal): (
            next(
                t
                for t in SDPA_CDNA_WIDE_PREFILL_TIERS[arch][(512, causal)]
                if t.block_m == 128 and t.dv_split == 2
            ),
        )
        for causal in (0, 1)
    }
    for arch in ("gfx950", "gfx942", "gfx90a")
}

# Any Q/K head dim apart from V's (PyTorch's memory-efficient SDPA admits every pair, and
# AOTriton serves each on the rung that holds the wider; MiniCPM3's 96/64, say): bucket
# objects whose Q and K are masked at Q/K's runtime width and V and O at V's
# (vendored-kernel modification 40), both multiples of 8 up to the bucket. Each bucket's
# default tier (the 512 bucket's for 512). They serve only pairs whose widths differ: equal
# widths keep the buckets above, so no equal-width graph gains a candidate. The narrower
# bucket ranks first; the exact MLA 192/128 objects rank above them all.
SDPA_CDNA_PAIR_BUCKETS = tuple(
    (bucket, causal) for bucket in (64, 128, 256, 512) for causal in (0, 1)
)
PRIORITY_SDPA_CDNA_PAIR = {64: 28, 128: 26, 256: 24, 512: 22}
# Three waves per EU spill with V's own width (2-6 VGPRs, non-causal); the kernel's default
# does not, as on the d64 bias buckets.
SDPA_CDNA_PAIR_OVERRIDES: dict[tuple[str, int, int], CdnaTier] = {
    (arch, 64, causal): CdnaTier(_GEN, 128)
    for arch in ("gfx942", "gfx90a")
    for causal in (0, 1)
}


def _pair_bucket_tier(arch: str, bucket: int, causal: int) -> CdnaTier:
    tiers = SDPA_CDNA_WIDE_BUCKET_TIERS if bucket == 512 else SDPA_CDNA_BUCKET_TIERS
    return SDPA_CDNA_PAIR_OVERRIDES.get(
        (arch, bucket, causal), tiers[arch][(bucket, causal)][0]
    )


def _bucket(*tiers: CdnaTier) -> tuple[CdnaTier, ...]:
    return tiers


SDPA_CDNA_BUCKET_TIERS: dict[str, dict[tuple[int, int], tuple[CdnaTier, ...]]] = {
    "gfx950": {
        (32, causal): _bucket(
            CdnaTier(_GEN, 128), CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33))
        )
        for causal in (0, 1)
    }
    | {(64, causal): _bucket(CdnaTier(_GEN, 128)) for causal in (0, 1)}
    | {
        (96, causal): _bucket(
            CdnaTier(_GEN, 128), CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33))
        )
        for causal in (0, 1)
    }
    | {
        (128, 0): _bucket(
            CdnaTier(_GEN, 128),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
            CdnaTier(_DW, 256, waves_per_eu=2, setprio=0),
            CdnaTier(_DW, 128, waves_per_eu=2, setprio=0),
        ),
        (128, 1): _bucket(
            CdnaTier(_GEN, 128),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
            CdnaTier(_DW, 256, waves_per_eu=1),
            CdnaTier(_DW, 128, waves_per_eu=1),
        ),
    }
    | {(160, causal): _bucket(CdnaTier(_GEN, 128, waves_per_eu=1)) for causal in (0, 1)}
    | {(224, causal): _bucket(CdnaTier(_GEN, 128, waves_per_eu=1)) for causal in (0, 1)}
    | {
        (256, causal): _bucket(CdnaTier(_GEN, 128, waves_per_eu=1)) for causal in (0, 1)
    },
    "gfx942": {
        (32, causal): _bucket(
            CdnaTier(_GEN, 128), CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33))
        )
        for causal in (0, 1)
    }
    | {(64, causal): _bucket(CdnaTier(_GEN, 128, waves_per_eu=3)) for causal in (0, 1)}
    | {
        (96, causal): _bucket(
            CdnaTier(_GEN, 128), CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33))
        )
        for causal in (0, 1)
    }
    | {
        (128, causal): _bucket(
            CdnaTier(_GEN, 256, kv_gpfetch=0),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        )
        for causal in (0, 1)
    }
    | {(160, causal): _bucket(CdnaTier(_GEN, 128)) for causal in (0, 1)}
    | {(192, causal): _bucket(CdnaTier(_GEN, 128)) for causal in (0, 1)}
    | {(224, causal): _bucket(CdnaTier(_GEN, 64, kv_gpfetch=0)) for causal in (0, 1)}
    # At 256 the masks' selects tip the tile into spills: 128 rows always, 64 rows while
    # the next K tile is carried in registers (KV global prefetch).
    | {(256, causal): _bucket(CdnaTier(_GEN, 64, kv_gpfetch=0)) for causal in (0, 1)},
    # gfx90a: gfx942's at 32, 64, 128 and 256 (the same 64 KiB of LDS and code path), and the
    # widths that are not powers of two (modification 26). Their tiles are the greedy
    # cover of an MI210 sweep over bf16 and f16 (every tile within 3% of the best at each
    # shape; 0 wrong of 336 configs): block_m, waves per SIMD, KV global prefetch. Only
    # tiles that spill no VGPR in either dtype were candidates: the 256-row tiles at 192
    # and 224 measured ~20% faster on long sequences but spill 22-46 VGPRs.
    "gfx90a": {
        (32, causal): _bucket(
            CdnaTier(_GEN, 128), CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33))
        )
        for causal in (0, 1)
    }
    | {(64, causal): _bucket(CdnaTier(_GEN, 128, waves_per_eu=3)) for causal in (0, 1)}
    | {
        (128, causal): _bucket(
            CdnaTier(_GEN, 128), CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33))
        )
        for causal in (0, 1)
    }
    | {(256, causal): _bucket(CdnaTier(_GEN, 64, kv_gpfetch=0)) for causal in (0, 1)}
    | {
        (96, 0): _bucket(
            CdnaTier(_GEN, 256, waves_per_eu=2),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        (96, 1): _bucket(
            CdnaTier(_GEN, 128, waves_per_eu=1),
            CdnaTier(_GEN, 256, waves_per_eu=1),
            CdnaTier(_GEN, 128, waves_per_eu=3, kv_gpfetch=0),
            CdnaTier(_GEN, 32, prefer=("seq_q", 0, 33)),
        ),
        (160, 0): _bucket(CdnaTier(_GEN, 256, waves_per_eu=1)),
        (160, 1): _bucket(
            CdnaTier(_GEN, 256, waves_per_eu=1, kv_gpfetch=0),
            CdnaTier(_GEN, 128, waves_per_eu=1),
        ),
        (192, 0): _bucket(CdnaTier(_GEN, 128, waves_per_eu=3)),
        (192, 1): _bucket(CdnaTier(_GEN, 128, waves_per_eu=3)),
        (224, 0): _bucket(CdnaTier(_GEN, 128, waves_per_eu=2)),
        (224, 1): _bucket(CdnaTier(_GEN, 128, waves_per_eu=3)),
    },
}


# A bias on the bucket objects: one bias object beside each bucket class's default tier,
# so a bias graph at a head dim no exact object serves runs as RDNA's generic head-dim
# tiers serve it. The tier is the plain bucket's where it holds the bias without a spill,
# else the next that does (`_bucket_bias_tier`); the plain bucket objects are unchanged.
def _bucket_bias_tier(arch: str, bucket: int, causal: int) -> CdnaTier:
    tier = SDPA_CDNA_BUCKET_TIERS[arch][(bucket, causal)][0]
    return SDPA_CDNA_BUCKET_BIAS_OVERRIDES.get((arch, bucket, causal), tier)


SDPA_CDNA_BUCKET_BIAS_OVERRIDES: dict[tuple[str, int, int], CdnaTier] = {
    # Three waves per EU spill with a bias, as on the exact d64 bias objects.
    **{
        (arch, 64, causal): CdnaTier(_GEN, 128)
        for arch in ("gfx942", "gfx90a")
        for causal in (0, 1)
    },
}

# Attention sinks (GPT-OSS; vendored-kernel modification 19): a per-head logit in the
# softmax's denominator, a baked axis like the bias so no other object pays for it. At
# head dims 64 and 128, both causal variants: the generic kernel's tier for prefill
# (gfx950's dual-wave kernel takes no sink) and the split, packed one for decode, which
# its rule prefers below SDPA_CDNA_DECODE_SEQ_Q positions.
SDPA_CDNA_SINK_TIERS: dict[str, dict[tuple[int, int], tuple[CdnaTier, ...]]] = {
    "gfx950": {
        (head_dim, causal): (
            CdnaTier(_GEN, 64, has_sink=1),
            CdnaTier(
                _GEN,
                64,
                split_kv=1,
                pack_gqa=1,
                has_sink=1,
                prefer=("seq_q", 0, SDPA_CDNA_DECODE_SEQ_Q),
            ),
        )
        for head_dim in (64, 128)
        for causal in (0, 1)
    },
    "gfx942": {
        (head_dim, causal): (
            CdnaTier(
                _GEN,
                128,
                waves_per_eu=3 if head_dim == 64 else 0,
                kv_gpfetch=0 if (head_dim, causal) == (128, 1) else 1,
                has_sink=1,
            ),
            CdnaTier(
                _GEN,
                64,
                split_kv=1,
                pack_gqa=1,
                has_sink=1,
                prefer=("seq_q", 0, SDPA_CDNA_DECODE_SEQ_Q),
            ),
        )
        for head_dim in (64, 128)
        for causal in (0, 1)
    },
    # gfx90a: gfx942's tiers, with no `prefer` rule (autotune picks until UHD ranks).
    "gfx90a": {
        (head_dim, causal): (
            CdnaTier(
                _GEN,
                128,
                waves_per_eu=3 if head_dim == 64 else 0,
                kv_gpfetch=0 if (head_dim, causal) == (128, 1) else 1,
                has_sink=1,
            ),
            CdnaTier(_GEN, 64, split_kv=1, pack_gqa=1, has_sink=1),
        )
        for head_dim in (64, 128)
        for causal in (0, 1)
    },
}


# A bias and a sink together (vendored-kernel modification 19 under 28): a bias object
# beside each prefill sink object, its tier, or the next that holds both without a spill.
# The decode sink tiers pack the GQA group into rows, which addresses no per-head bias, so
# a bias with a sink runs on these at any query length.
def _sink_bias_tiers(arch: str, key: tuple[int, int]) -> tuple[CdnaTier, ...]:
    tiers = [t for t in SDPA_CDNA_SINK_TIERS[arch][key] if not t.split_kv]
    return tuple(SDPA_CDNA_SINK_BIAS_OVERRIDES.get((arch, *key), t) for t in tiers)


SDPA_CDNA_SINK_BIAS_OVERRIDES: dict[tuple[str, int, int], CdnaTier] = {
    # Three waves per EU spill with a bias, as on the exact d64 bias objects.
    **{
        (arch, 64, causal): CdnaTier(_GEN, 128, has_sink=1)
        for arch in ("gfx942", "gfx90a")
        for causal in (0, 1)
    },
    # The 64-row tile spills here with a bias and a sink; one wave per SIMD holds 128
    # rows, as on the exact bias objects.
    ("gfx950", 128, 1): CdnaTier(_GEN, 128, waves_per_eu=1, has_sink=1),
}

# A bias read one key at a time (vendored-kernel modification 31): a broadcast along the
# keys, any key length and row pitch, and an f32 bias, which the vectorized bias objects
# above decline. One object per bucket class at 64, 128 and 256 (Q, K and V following
# the graph's head dim), so every head dim the buckets serve takes any bias; the bucket's
# bias tier, ranked below every vectorized bias object (`PRIORITY_SDPA_CDNA_BIAS_KSTRIDED`).
SDPA_CDNA_KSTRIDED_BUCKETS = (64, 128, 256)
PRIORITY_SDPA_CDNA_BIAS_KSTRIDED_OFFSET = 20
# Where the bucket's bias tier spills with the bias read one key at a time.
SDPA_CDNA_KSTRIDED_OVERRIDES: dict[tuple[str, int, int], CdnaTier] = {
    # One wave per SIMD holds 128 rows, as on the exact bias objects.
    **{
        ("gfx950", 128, causal): CdnaTier(_GEN, 128, waves_per_eu=1, bias_kstrided=1)
        for causal in (0, 1)
    },
    # The 256-row non-causal 128 bucket (8 waves -> 256 VGPR cap) spills with a strided bias;
    # 128 rows holds 0 VGPR spills.
    ("gfx942", 128, 0): CdnaTier(_GEN, 128, bias_kstrided=1),
}

# A sink with a bias the vectorized objects do not read -- f32, broadcast along the keys, a
# key length or row pitch off their vectors (COVERAGE.md section 7.5 item 16): a strided
# build (vendored-kernel modification 31) of each prefill sink-and-bias tier, ranked below
# its vectorized twin as the strided buckets are below theirs.
# Where the tier spills with the bias read one key at a time, the next that holds it.
SDPA_CDNA_SINK_KSTRIDED_OVERRIDES: dict[tuple[str, int, int], CdnaTier] = {
    ("gfx950", 128, causal): CdnaTier(
        _GEN, 128, waves_per_eu=1, has_sink=1, bias_kstrided=1
    )
    for causal in (0, 1)
}


def _sink_kstrided_tiers(arch: str, key: tuple[int, int]) -> tuple[CdnaTier, ...]:
    return tuple(
        SDPA_CDNA_SINK_KSTRIDED_OVERRIDES.get((arch, *key), replace(t, bias_kstrided=1))
        for t in _sink_bias_tiers(arch, key)
    )


# Dropout (vendored-kernel modification 33), the exact objects COVERAGE.md section 7.9 states:
# bf16/f16 x causal or not x head_dim 64, 128 and 256, no bias, no sink, each class's first
# generic tier (gfx950's dual-wave objects take no dropout, so there its generic companion's)
# with the KV tail masked. Every other class declines a dropping graph until a model needs it.
SDPA_CDNA_DROPOUT_HEAD_DIMS = (64, 128, 256)
# Where the class's tier spills with the Philox draws, the next that holds them.
SDPA_CDNA_DROPOUT_OVERRIDES: dict[tuple[str, int, int], CdnaTier] = {
    # The whole-K 256 tiles the dropout objects were measured on (_SDPA_CDNA_256_WHOLE_K).
    **{
        (arch, 256, causal): tier
        for (arch, causal), tier in _SDPA_CDNA_256_WHOLE_K.items()
    },
    # Three waves per EU spill, as with a bias; the kernel's default does not.
    **{
        (arch, 64, causal): CdnaTier(_GEN, 128)
        for arch in ("gfx942", "gfx90a")
        for causal in (0, 1)
    },
    # gfx90a's 256-row tile spills at 128; the bias classes' 128-row tiles do not.
    ("gfx90a", 128, 0): CdnaTier(_GEN, 128),
    ("gfx90a", 128, 1): CdnaTier(_GEN, 128, kv_gpfetch=0),
    # The 64-row tile spills 6 here; one wave per SIMD holds 128 rows, as with a bias.
    ("gfx950", 128, 1): CdnaTier(_GEN, 128, waves_per_eu=1),
}


def _dropout_tier(arch: str, head_dim: int, causal: int) -> CdnaTier:
    tier = SDPA_CDNA_DROPOUT_OVERRIDES.get((arch, head_dim, causal)) or next(
        t for t in SDPA_CDNA_TIERS[arch][(head_dim, causal)] if t.kernel == _GEN
    )
    return replace(
        tier,
        has_dropout=1,
        kv_aligned=False,
        offset_zero=False,
        prefer=("none", 0, 0),
    )


# The dropout objects without a bias, tuned against AOTriton's own dropout cost (COVERAGE.md
# section 7.9, cost): on gfx942 and gfx950 each non-causal one also ships the key-aligned
# build its plain class has, ranked above it (3-6% faster at key lengths a multiple of 64).
SDPA_CDNA_DROPOUT_KV_ALIGNED_ARCHS = ("gfx942", "gfx950")
# Where another tile holds the Philox draws faster than the class's: gfx950's 64-row tile at
# 64 (its class's generic companion) is ~20% slower than the 128-row one at S1024-S4096.
SDPA_CDNA_DROPOUT_UNBIASED_OVERRIDES: dict[tuple[str, int, int], CdnaTier] = {
    ("gfx950", 64, 0): CdnaTier(_GEN, 128, kv_aligned=True),
}
# Companions with the plain class's preference rule: gfx942's 256-row tile at 128 (without
# the KV global prefetch, which spills with the Philox draws) is ~20% faster from 49152 rows
# on and much slower below.
SDPA_CDNA_DROPOUT_COMPANIONS: dict[tuple[str, int, int], tuple[CdnaTier, ...]] = {
    ("gfx942", 128, 0): (
        CdnaTier(_GEN, 256, kv_gpfetch=0, kv_aligned=True, prefer=("rows", 49152, 0)),
    ),
}


def _dropout_tiers(arch: str, head_dim: int, causal: int) -> tuple[CdnaTier, ...]:
    """A dropout class's objects (no bias): its tier, then its companions."""
    key = (arch, head_dim, causal)
    tier = _dropout_tier(arch, head_dim, causal)
    if key in SDPA_CDNA_DROPOUT_UNBIASED_OVERRIDES:
        tier = replace(SDPA_CDNA_DROPOUT_UNBIASED_OVERRIDES[key], has_dropout=1)
    elif arch in SDPA_CDNA_DROPOUT_KV_ALIGNED_ARCHS:
        class_tier = next(t for t in SDPA_CDNA_TIERS[arch][key[1:]] if t.kernel == _GEN)
        tier = replace(tier, kv_aligned=class_tier.kv_aligned)
    return (tier,) + tuple(
        replace(t, has_dropout=1) for t in SDPA_CDNA_DROPOUT_COMPANIONS.get(key, ())
    )


# Dropout on the buckets (with a bias, at head_dim 96, and with V heads of their own): a
# dropout build of each bucket at 64, 128 and 256 (Q, K and V the graph's runtime head dim, so every multiple of 8
# up to them, and V with heads of its own, vendored-kernel modification 42), plain, with a
# vectorized bias and with a bias read one key at a time (f32, broadcast along the keys, off
# the 16-byte rows). Each ranks as its bucket does, so the exact dropout objects (a class
# default's priority) stay first wherever they apply; the strided build below the vectorized.
SDPA_CDNA_DROPOUT_BUCKETS = (64, 128, 256)
# Where the bucket's tier spills with the Philox draws (and the bias), the next that holds them.
SDPA_CDNA_DROPOUT_BUCKET_OVERRIDES: dict[tuple[str, int, int, int, int], CdnaTier] = {
    # As the exact dropout objects: three waves per EU spill at 64 (the kernel's default
    # occupancy does not); gfx90a's 128 takes 128 rows (causal without the KV global
    # prefetch); gfx950's causal 128 one wave per SIMD on 128 rows.
    **{
        (arch, 64, causal, 0, 0): CdnaTier(_GEN, 128, has_dropout=1)
        for arch in ("gfx942", "gfx90a")
        for causal in (0, 1)
    },
    ("gfx90a", 128, 0, 0, 0): CdnaTier(_GEN, 128, has_dropout=1),
    ("gfx90a", 128, 1, 0, 0): CdnaTier(_GEN, 128, kv_gpfetch=0, has_dropout=1),
    ("gfx950", 128, 1, 0, 0): CdnaTier(_GEN, 128, waves_per_eu=1, has_dropout=1),
}


def _dropout_bucket_tier(
    arch: str, bucket: int, causal: int, has_bias: int, kstrided: int
) -> CdnaTier:
    key = (arch, bucket, causal, has_bias, kstrided)
    if key in SDPA_CDNA_DROPOUT_BUCKET_OVERRIDES:
        return SDPA_CDNA_DROPOUT_BUCKET_OVERRIDES[key]
    if kstrided:
        base = SDPA_CDNA_KSTRIDED_OVERRIDES.get(
            (arch, bucket, causal),
            replace(_bucket_bias_tier(arch, bucket, causal), bias_kstrided=1),
        )
    elif has_bias:
        base = _bucket_bias_tier(arch, bucket, causal)
    else:
        base = SDPA_CDNA_BUCKET_TIERS[arch][(bucket, causal)][0]
    return replace(
        base,
        has_dropout=1,
        kv_aligned=False,
        offset_zero=False,
        prefer=("none", 0, 0),
    )


# A bias on the 512 bucket and the pair buckets, vectorized
# and read one key at a time, on each bucket's default tier, ranked as the bucket's own and
# the strided below. The pair buckets with a bias serve un-absorbed MLA 192/128 with a bias
# (on the 256 pair bucket) too.
SDPA_CDNA_WIDE_BIAS_OVERRIDES: dict[tuple[str, int, int, int], CdnaTier] = {}
SDPA_CDNA_PAIR_BIAS_OVERRIDES: dict[tuple[str, int, int, int], CdnaTier] = {
    # One wave per SIMD holds 128 rows with the bias read one key at a time, as on the
    # strided buckets.
    **{
        ("gfx950", 128, causal, 1): CdnaTier(_GEN, 128, waves_per_eu=1, bias_kstrided=1)
        for causal in (0, 1)
    },
    ("gfx942", 128, 0, 1): CdnaTier(_GEN, 128, bias_kstrided=1),
}


# Exact f32 operands (vendored-kernel modification 35), the plain objects COVERAGE.md section
# 7.11 states: no bias, sink or dropout. f32 runs the generic kernel's gfx942-class path on
# every arch, at about a quarter of bf16's rate (f32 MFMA), so the tiles are chosen for
# occupancy: on gfx942 and gfx90a every f32 tile fills most of the 64 KiB LDS, one workgroup
# per CU, and only a 256-row tile (8 waves) puts two waves on each SIMD. Per arch: the
# buckets up to 64 and 128 (`qk_mask`, V following Q/K, so any multiple of 8 up to them),
# and up to 256 on gfx950; on gfx942 and gfx90a head_dim 256 exactly, Q re-read per K-step,
# K chunked and O's columns split across two workgroups (`dv_split`), which a bucket cannot
# take (modification 17). On gfx942 and gfx90a the causal 64 bucket keeps 128 rows (the
# 256-row tile measured slower there), and so does the 128 bucket, whose 256-row tile spills
# 37-38 VGPRs with the bucket's masks; gfx950's 160 KiB holds 256 rows everywhere unspilled.
_F32_942 = {
    (64, 0): CdnaTier(_GEN, 256),
    (64, 1): CdnaTier(_GEN, 128),
    (128, 0): CdnaTier(_GEN, 128, k_chunk=64),
    (128, 1): CdnaTier(_GEN, 128, k_chunk=64),
    (256, 0): CdnaTier(_GEN, 256, k_chunk=64, dv_split=2),
    (256, 1): CdnaTier(_GEN, 256, k_chunk=64, dv_split=2),
}
SDPA_CDNA_F32_TIERS: dict[str, dict[tuple[int, int], CdnaTier]] = {
    "gfx942": _F32_942,
    # gfx942's: the same 64 KiB LDS and code path.
    "gfx90a": dict(_F32_942),
    # Timed on gfx950 against the other tiles that hold (B1 H32 S4096, B4 H16 S1024): the causal
    # 64 and 128 classes on 128 rows (the 128 unchunked, 66 KiB) by 14-21%; at 256 one unsplit
    # 128-row bucket, one wave per SIMD (the 160 KiB holds the whole tile): 17-19% faster than
    # the split one and, unsplit, a bucket, so every head dim to 256 is served.
    "gfx950": {
        (64, 0): CdnaTier(_GEN, 256),
        (64, 1): CdnaTier(_GEN, 128),
        (128, 0): CdnaTier(_GEN, 256, k_chunk=64),
        (128, 1): CdnaTier(_GEN, 128),
        (256, 0): CdnaTier(_GEN, 128, waves_per_eu=1),
        (256, 1): CdnaTier(_GEN, 128, waves_per_eu=1),
    },
}

# f32 with dropout and with a bias (AOTriton's fp32 suite runs both, and both together:
# `test_op_fwd_with_matrix_bias` drops at p 0.5), and at a scale that needs scaled scores,
# which reroutes to the bias builds with a zero bias. Builds of the f32 buckets: dropout, a
# bias read one key at a time (f32, at any key stride and row pitch; the vectorized bias
# reads 2-byte elements, so f32 takes the strided one), and both, causal and not. On gfx942
# and gfx90a the exact 256 tile is also built as a 256 bucket: modification 39 lets a bucket
# split O's columns, so every f32 head dim from 136 to 248 has an object there too (its LDS
# is the exact tile's).
SDPA_CDNA_F32_BUCKET_256: dict[str, dict[tuple[int, int], CdnaTier]] = {
    arch: {
        (256, causal): CdnaTier(_GEN, 256, k_chunk=64, dv_split=2) for causal in (0, 1)
    }
    for arch in ("gfx942", "gfx90a")
}
# Where an f32 bucket's tier spills with the Philox draws or the strided bias, the next
# that holds them, keyed by (arch, bucket, causal, has_dropout, bias_kstrided).
SDPA_CDNA_F32_VARIANT_OVERRIDES: dict[tuple[str, int, int, int, int], CdnaTier] = {
    # The non-causal 256 bucket's 256-row tile spills 24-26 VGPRs with the strided bias (with
    # and without dropout); 128 rows hold it (the same LDS).
    (arch, 256, 0, dropout, 1): CdnaTier(
        _GEN, 128, k_chunk=64, dv_split=2, bias_kstrided=1, has_dropout=dropout
    )
    for arch in ("gfx942", "gfx90a")
    for dropout in (0, 1)
} | {
    # gfx950's 128 bucket: the non-causal 256-row tile spills 50-52 with the strided bias (66-68
    # at 128 rows), and the causal 128-row tile 2-26 with dropout or the bias; one wave per
    # SIMD holds each, as the 16-bit causal 128 bucket's dropout build.
    **{
        ("gfx950", 128, 0, dropout, 1): CdnaTier(
            _GEN, 128, waves_per_eu=1, k_chunk=64, bias_kstrided=1, has_dropout=dropout
        )
        for dropout in (0, 1)
    },
    **{
        ("gfx950", 128, 1, dropout, kstrided): CdnaTier(
            _GEN, 128, waves_per_eu=1, bias_kstrided=kstrided, has_dropout=dropout
        )
        for dropout, kstrided in ((1, 0), (0, 1), (1, 1))
    },
}

# Exact f32 d32 and d64 tiles (bm=128, qk_mask=0), with contiguous vec4 f32 bias
# (bias_kstrided=0) and strided fallback on d32 (d64 falls back to the 64 bucket).
SDPA_CDNA_F32_EXACT_TIERS: dict[
    str, dict[tuple[int, int], tuple[CdnaTier, tuple[tuple[int, int], ...]]]
] = {
    arch: {
        (32, causal): (
            CdnaTier(_GEN, 128, waves_per_eu=2 if arch == "gfx942" else 0),
            ((0, 0), (1, 0), (1, 1)),
        )
        for causal in (0, 1)
    }
    | {
        (64, causal): (
            CdnaTier(_GEN, 128),
            ((0, 0), (1, 0)),
        )
        for causal in (0, 1)
    }
    for arch in ("gfx942", "gfx90a", "gfx950")
}


def _f32_bucket_tiers(arch: str) -> dict[tuple[int, int], CdnaTier]:
    """The f32 buckets of @p arch: the tiers that keep O's columns whole, and the 256 bucket
    that splits them where the exact 256 does."""
    tiers = {
        key: tier
        for key, tier in SDPA_CDNA_F32_TIERS[arch].items()
        if tier.dv_split == 1
    }
    tiers.update(SDPA_CDNA_F32_BUCKET_256.get(arch, {}))
    return tiers


SDPA_CDNA_MERGE_SYMBOL = "flash_attn_generic_merge_kernel_1"

# Everything else is a kernel argument (vendored-kernel modifications 2-8).
SDPA_CDNA_DTYPES = ("bf16", "f16")


def _cdna_instance(
    dtype,
    head_dim,
    causal,
    has_bias,
    tier,
    priority,
    kv_align,
    any_diagonal,
    head_dim_v=None,
    qk_mask=0,
    v_mask=0,
):
    feature, low, high = tier.prefer
    return Instance(
        op="sdpa_cdna",
        dtype=dtype,
        priority=priority,
        knobs={
            "kernel": tier.kernel,
            "head_dim": head_dim,
            "causal": causal,
            "block_m": tier.block_m,
            "block_n": 128 if tier.path_tag == "N128" else tier.block_n,
            "kv_align": kv_align,
            "any_diagonal": any_diagonal,
            "waves_per_eu": tier.waves_per_eu,
            "has_bias": has_bias,
            "setprio": tier.setprio,
            "kv_gpfetch": tier.kv_gpfetch,
            "prefer_feature": feature,
            "prefer_min": low,
            "prefer_max": high,
            "head_dim_v": head_dim if head_dim_v is None else head_dim_v,
            "qk_mask": qk_mask,
            "split_kv": tier.split_kv,
            "pack_gqa": tier.pack_gqa,
            "dv_split": tier.dv_split,
            "k_chunk": tier.k_chunk,
            "has_sink": tier.has_sink,
            "bias_kstrided": tier.bias_kstrided,
            "has_dropout": tier.has_dropout,
            # V and O at a runtime width of their own, apart from Q and K's (a pair
            # bucket; vendored-kernel modification 40).
            "v_mask": v_mask,
            # The split objects' second kernel, which combines the splits; same code
            # object (vendored-kernel modification 14).
            "merge_symbol": SDPA_CDNA_MERGE_SYMBOL if tier.split_kv else "",
        },
    )


def _sdpa_cdna_rows(arch: str) -> list[Instance]:
    """Every CDNA SDPA-forward row for one target, all three families alike, before they
    are split into their engines' tables (`sdpa_cdna_instances`,
    `sdpa_cdna_dualwave_instances`, `sdpa_cdna_decode_instances`)."""
    if arch not in SDPA_CDNA_TIERS:
        raise KeyError(
            f"no CDNA SDPA kernel for {arch!r}; known: {', '.join(sorted(SDPA_CDNA_TIERS))}"
        )
    classes = [(key, 0, tiers) for key, tiers in SDPA_CDNA_TIERS[arch].items()]
    # The decode tiers rank as companions: below each class's default.
    classes += [
        (key, 0, (None,) + tiers) for key, tiers in SDPA_CDNA_DECODE_TIERS[arch].items()
    ]
    classes += [(key, 1, tiers) for key, tiers in SDPA_CDNA_BIAS_TIERS[arch].items()]
    classes += [(key, 0, tiers) for key, tiers in SDPA_CDNA_SINK_TIERS[arch].items()]
    classes += [
        (key, 1, _sink_bias_tiers(arch, key)) for key in SDPA_CDNA_SINK_TIERS[arch]
    ]
    # The dropout objects: each class's tier is its default; gfx942's 128 companion ranks below.
    classes += [
        ((head_dim, causal), 0, _dropout_tiers(arch, head_dim, causal))
        for head_dim in SDPA_CDNA_DROPOUT_HEAD_DIMS
        for causal in (0, 1)
    ]
    # Dropout with a bias (COVERAGE.md section 7.9): a vectorized-bias build of
    # each dropout object, the bias in the query's dtype added to the scores and the mask drawn
    # after the softmax's sum, as AOTriton composes them; each its class's only object. Every
    # dropout tier holds the bias without a spill. A bias only the strided objects read
    # declines with dropout until a model needs it.
    classes += [
        ((head_dim, causal), 1, (_dropout_tier(arch, head_dim, causal),))
        for head_dim in SDPA_CDNA_DROPOUT_HEAD_DIMS
        for causal in (0, 1)
    ]
    classes += [
        (key, 0, tiers) for key, tiers in SDPA_CDNA_DUALWAVE_WIDE_TIERS[arch].items()
    ]
    classes += [
        (key, 0, tiers) for key, tiers in SDPA_CDNA_DUALWAVE_SINK_TIERS[arch].items()
    ]
    instances: list[Instance] = []
    for dtype in SDPA_CDNA_DTYPES:
        for (head_dim, causal), has_bias, tiers in classes:
            for index, tier in enumerate(tiers):
                if tier is None:
                    continue
                kernel_index = sum(
                    1
                    for t in tiers[:index]
                    if t is not None and t.kernel == tier.kernel
                )
                if kernel_index == 0:
                    plain, special = (
                        PRIORITY_SDPA_CDNA_DEFAULT,
                        PRIORITY_SDPA_CDNA_DEFAULT_SPECIALIZED,
                    )
                elif tier.block_m == 32 and tier.prefer and tier.prefer[0] == "seq_q":
                    plain = special = PRIORITY_SDPA_CDNA_COMPANION_SMALL_Q
                else:
                    companion_index = kernel_index - 1
                    plain = PRIORITY_SDPA_CDNA_COMPANION - companion_index
                    special = PRIORITY_SDPA_CDNA_COMPANION_SPECIALIZED - companion_index
                if tier.split_kv:
                    decode_index = sum(
                        1 for t in tiers[:index] if t is not None and t.split_kv
                    )
                    plain = (
                        PRIORITY_SDPA_CDNA_DEFAULT_SPECIALIZED
                        if head_dim == 512
                        else PRIORITY_SDPA_CDNA_DECODE - decode_index
                    )
                variants = [(0, 1, plain)] if tier.any_diagonal else []
                if tier.kv_aligned and not causal:
                    effective_bn = 128 if tier.path_tag == "N128" else tier.block_n
                    assert SDPA_CDNA_KV_ALIGN % effective_bn == 0, (
                        f"kv_aligned requires SDPA_CDNA_KV_ALIGN ({SDPA_CDNA_KV_ALIGN}) "
                        f"to be a multiple of effective block_n ({effective_bn})"
                    )
                    variants.append((SDPA_CDNA_KV_ALIGN, 1, special))
                if tier.offset_zero and causal:
                    variants.append((0, 0, special))
                for kv_align, any_diagonal, priority in variants:
                    instances.append(
                        _cdna_instance(
                            dtype,
                            head_dim,
                            causal,
                            has_bias,
                            tier,
                            priority,
                            kv_align,
                            any_diagonal,
                        )
                    )
        for (head_dim, head_dim_v, causal), tiers in SDPA_CDNA_DUALWAVE_MLA_TIERS[
            arch
        ].items():
            for index, tier in enumerate(tiers):
                priority = (
                    PRIORITY_SDPA_CDNA_DEFAULT
                    if index == 0
                    else PRIORITY_SDPA_CDNA_COMPANION
                )
                instances.append(
                    _cdna_instance(
                        dtype,
                        head_dim,
                        causal,
                        0,
                        tier,
                        priority,
                        0,
                        1,
                        head_dim_v=head_dim_v,
                        qk_mask=0,
                    )
                )
        for (bucket, head_dim_v, causal), tiers in [
            *SDPA_CDNA_MLA_TIERS[arch].items(),
            *SDPA_CDNA_WIDE_TIERS[arch].items(),
        ]:
            for index, tier in enumerate(tiers):
                priority = (
                    PRIORITY_SDPA_CDNA_DEFAULT
                    if index == 0
                    else PRIORITY_SDPA_CDNA_COMPANION
                )
                instances.append(
                    _cdna_instance(
                        dtype,
                        bucket,
                        causal,
                        0,
                        tier,
                        priority,
                        0,
                        1,
                        head_dim_v=head_dim_v,
                        qk_mask=1,
                    )
                )
        for (bucket, causal), tiers in SDPA_CDNA_DECODE_BUCKET_TIERS[arch].items():
            for tier in tiers:
                instances.append(
                    _cdna_instance(
                        dtype,
                        bucket,
                        causal,
                        0,
                        tier,
                        PRIORITY_SDPA_CDNA_DECODE - 2,
                        0,
                        1,
                        head_dim_v=bucket,
                        qk_mask=1,
                    )
                )
        for (bucket, causal), tiers in SDPA_CDNA_BUCKET_TIERS[arch].items():
            for index, tier in enumerate(tiers):
                kernel_index = sum(1 for t in tiers[:index] if t.kernel == tier.kernel)
                priority = (
                    PRIORITY_SDPA_CDNA_BUCKET[bucket]
                    - (PRIORITY_SDPA_CDNA_BUCKET_COMPANION_OFFSET if index else 0)
                    - kernel_index
                )
                instances.append(
                    _cdna_instance(
                        dtype,
                        bucket,
                        causal,
                        0,
                        tier,
                        priority,
                        0,
                        1,
                        head_dim_v=bucket,
                        qk_mask=1,
                    )
                )
        for bucket, causal in SDPA_CDNA_BUCKET_TIERS[arch]:
            tier = _bucket_bias_tier(arch, bucket, causal)
            variants = [(tier, PRIORITY_SDPA_CDNA_BUCKET[bucket])]
            if bucket in SDPA_CDNA_KSTRIDED_BUCKETS:
                variants.append(
                    (
                        SDPA_CDNA_KSTRIDED_OVERRIDES.get(
                            (arch, bucket, causal), replace(tier, bias_kstrided=1)
                        ),
                        PRIORITY_SDPA_CDNA_BUCKET[bucket]
                        - PRIORITY_SDPA_CDNA_BIAS_KSTRIDED_OFFSET,
                    )
                )
            for variant, priority in variants:
                instances.append(
                    _cdna_instance(
                        dtype,
                        bucket,
                        causal,
                        1,
                        variant,
                        priority,
                        0,
                        1,
                        head_dim_v=bucket,
                        qk_mask=1,
                    )
                )
        # The exact 512/512 prefill objects.
        for (head_dim, causal), tiers in SDPA_CDNA_WIDE_PREFILL_TIERS[arch].items():
            for index, tier in enumerate(tiers):
                if index == 0:
                    plain, special = (
                        PRIORITY_SDPA_CDNA_DEFAULT,
                        PRIORITY_SDPA_CDNA_DEFAULT_SPECIALIZED,
                    )
                elif tier.block_m == 32 and tier.prefer[0] == "seq_q":
                    plain = special = PRIORITY_SDPA_CDNA_COMPANION_SMALL_Q
                else:
                    companion_index = sum(1 for t in tiers[1:index] if t is not None)
                    plain = PRIORITY_SDPA_CDNA_COMPANION - companion_index
                    special = PRIORITY_SDPA_CDNA_COMPANION_SPECIALIZED - companion_index
                variants = [(0, plain)]
                if tier.kv_aligned and not causal:
                    effective_bn = 128 if tier.path_tag == "N128" else tier.block_n
                    assert SDPA_CDNA_KV_ALIGN % effective_bn == 0, (
                        f"kv_aligned requires SDPA_CDNA_KV_ALIGN ({SDPA_CDNA_KV_ALIGN}) "
                        f"to be a multiple of effective block_n ({effective_bn})"
                    )
                    variants.append((SDPA_CDNA_KV_ALIGN, special))
                for kv_align, priority in variants:
                    instances.append(
                        _cdna_instance(
                            dtype,
                            head_dim,
                            causal,
                            0,
                            tier,
                            priority,
                            kv_align,
                            1,
                            head_dim_v=head_dim,
                        )
                    )
        # The 512 bucket (head dims 264-504).
        for (bucket, causal), tiers in SDPA_CDNA_WIDE_BUCKET_TIERS[arch].items():
            for index, tier in enumerate(tiers):
                instances.append(
                    _cdna_instance(
                        dtype,
                        bucket,
                        causal,
                        0,
                        tier,
                        PRIORITY_SDPA_CDNA_BUCKET[bucket]
                        - (PRIORITY_SDPA_CDNA_BUCKET_COMPANION_OFFSET if index else 0),
                        0,
                        1,
                        head_dim_v=bucket,
                        qk_mask=1,
                    )
                )
        # The pair buckets (any Q/K and V head dims that differ): each bucket's default
        # tier, built to read V's width apart from Q and K's.
        for bucket, causal in SDPA_CDNA_PAIR_BUCKETS:
            instances.append(
                _cdna_instance(
                    dtype,
                    bucket,
                    causal,
                    0,
                    _pair_bucket_tier(arch, bucket, causal),
                    PRIORITY_SDPA_CDNA_PAIR[bucket],
                    0,
                    1,
                    head_dim_v=bucket,
                    qk_mask=1,
                    v_mask=1,
                )
            )
        # The parity-gap rows: dropout on the buckets; a bias on the 512 bucket and the pair
        # buckets.
        for bucket in SDPA_CDNA_DROPOUT_BUCKETS:
            for causal in (0, 1):
                for has_bias, kstrided in ((0, 0), (1, 0), (1, 1)):
                    instances.append(
                        _cdna_instance(
                            dtype,
                            bucket,
                            causal,
                            has_bias,
                            _dropout_bucket_tier(
                                arch, bucket, causal, has_bias, kstrided
                            ),
                            PRIORITY_SDPA_CDNA_BUCKET[bucket]
                            - (
                                PRIORITY_SDPA_CDNA_BIAS_KSTRIDED_OFFSET
                                if kstrided
                                else 0
                            ),
                            0,
                            1,
                            head_dim_v=bucket,
                            qk_mask=1,
                        )
                    )
        for (bucket, causal), tiers in SDPA_CDNA_WIDE_BUCKET_TIERS[arch].items():
            for kstrided in (0, 1):
                tier = SDPA_CDNA_WIDE_BIAS_OVERRIDES.get(
                    (arch, bucket, causal, kstrided),
                    replace(tiers[0], bias_kstrided=kstrided),
                )
                instances.append(
                    _cdna_instance(
                        dtype,
                        bucket,
                        causal,
                        1,
                        tier,
                        PRIORITY_SDPA_CDNA_BUCKET[bucket]
                        - (PRIORITY_SDPA_CDNA_BIAS_KSTRIDED_OFFSET if kstrided else 0),
                        0,
                        1,
                        head_dim_v=bucket,
                        qk_mask=1,
                    )
                )
        for bucket, causal in SDPA_CDNA_PAIR_BUCKETS:
            for kstrided in (0, 1):
                tier = SDPA_CDNA_PAIR_BIAS_OVERRIDES.get(
                    (arch, bucket, causal, kstrided),
                    replace(
                        _pair_bucket_tier(arch, bucket, causal), bias_kstrided=kstrided
                    ),
                )
                instances.append(
                    _cdna_instance(
                        dtype,
                        bucket,
                        causal,
                        1,
                        tier,
                        PRIORITY_SDPA_CDNA_PAIR[bucket]
                        - (PRIORITY_SDPA_CDNA_BIAS_KSTRIDED_OFFSET if kstrided else 0),
                        0,
                        1,
                        head_dim_v=bucket,
                        qk_mask=1,
                        v_mask=1,
                    )
                )
        # The strided sink-and-bias objects (COVERAGE.md section 7.5 item 16).
        for head_dim, causal in SDPA_CDNA_SINK_TIERS[arch]:
            for tier in _sink_kstrided_tiers(arch, (head_dim, causal)):
                instances.append(
                    _cdna_instance(
                        dtype,
                        head_dim,
                        causal,
                        1,
                        tier,
                        PRIORITY_SDPA_CDNA_DEFAULT
                        - PRIORITY_SDPA_CDNA_BIAS_KSTRIDED_OFFSET,
                        0,
                        1,
                    )
                )
    # Exact f32 (modification 35): every tile that keeps O's columns whole is a bucket, ranked
    # as the 16-bit buckets are; a split one serves its head dim exactly, as a class default.
    for (head_dim, causal), tier in SDPA_CDNA_F32_TIERS[arch].items():
        bucket = tier.dv_split == 1
        instances.append(
            _cdna_instance(
                "f32",
                head_dim,
                causal,
                0,
                tier,
                (
                    PRIORITY_SDPA_CDNA_BUCKET[head_dim]
                    if bucket
                    else PRIORITY_SDPA_CDNA_DEFAULT
                ),
                0,
                1,
                head_dim_v=head_dim,
                qk_mask=int(bucket),
            )
        )
    # f32 with dropout, a strided bias, or both, on every f32 bucket; and the 256 bucket that
    # splits O's columns, plain, where the exact 256 does (gfx942, gfx90a).
    for (bucket, causal), tier in _f32_bucket_tiers(arch).items():
        variants = (
            [(0, 0)]
            if (bucket, causal) not in SDPA_CDNA_F32_TIERS[arch]
            or (SDPA_CDNA_F32_TIERS[arch][(bucket, causal)].dv_split != 1)
            else []
        )
        variants += [(1, 0), (0, 1), (1, 1)]
        for has_dropout, kstrided in variants:
            instances.append(
                _cdna_instance(
                    "f32",
                    bucket,
                    causal,
                    kstrided,
                    SDPA_CDNA_F32_VARIANT_OVERRIDES.get(
                        (arch, bucket, causal, has_dropout, kstrided),
                        replace(tier, has_dropout=has_dropout, bias_kstrided=kstrided),
                    ),
                    PRIORITY_SDPA_CDNA_BUCKET[bucket]
                    - (PRIORITY_SDPA_CDNA_BIAS_KSTRIDED_OFFSET if kstrided else 0),
                    0,
                    1,
                    head_dim_v=bucket,
                    qk_mask=1,
                )
            )
    # f32 pair buckets (any Q/K and V head dims up to 64 or 128 that differ):
    # each bucket's exact f32 tier with V's width masked separately.
    for bucket in (64, 128):
        for causal in (0, 1):
            # waves_per_eu=1 holds the causal 128 f32 pair tile on gfx950 without VGPR spills.
            tier = (
                CdnaTier(_GEN, 128, waves_per_eu=1)
                if arch == "gfx950" and bucket == 128 and causal == 1
                else SDPA_CDNA_F32_TIERS[arch][(bucket, causal)]
            )
            instances.append(
                _cdna_instance(
                    "f32",
                    bucket,
                    causal,
                    0,
                    tier,
                    PRIORITY_SDPA_CDNA_PAIR[bucket],
                    0,
                    1,
                    head_dim_v=bucket,
                    qk_mask=1,
                    v_mask=1,
                )
            )
    # Exact f32 d32 and d64 (qk_mask=0, bm=128) with contiguous vec4 bias.
    for (head_dim, causal), (tier, bias_variants) in SDPA_CDNA_F32_EXACT_TIERS[
        arch
    ].items():
        for has_bias, kstrided in bias_variants:
            instances.append(
                _cdna_instance(
                    "f32",
                    head_dim,
                    causal,
                    has_bias,
                    replace(tier, bias_kstrided=kstrided),
                    PRIORITY_SDPA_CDNA_DEFAULT
                    - (PRIORITY_SDPA_CDNA_BIAS_KSTRIDED_OFFSET if kstrided else 0),
                    0,
                    1,
                    head_dim_v=head_dim,
                    qk_mask=0,
                )
            )
    return instances


# One kernel family per engine. The rows above hold three: the dual-wave kernel
# (gfx950), the generic kernel, and the generic kernel in split-KV mode with the GQA
# group packed into its rows and a merge pass -- a different algorithm, with its own
# launch and workspace. Each is an engine of its own (`hipkernel:flydsl_sdpa_cdna`,
# `..._cdna_dualwave`, `..._cdna_decode`) rather than a `kernel` or `split_kv` knob
# picking between them; which serves a graph several can is the heuristic's to decide.
#
# Each family drops the knobs that only told the families apart, each of which holds
# one value within it (asserted below, so the generators can restore them exactly
# and every object builds as it did): `SDPA_CDNA_FAMILY_CONSTANTS`. Its preference
# rule stays where it ranks objects of the same family -- the generic kernel's tiles
# against each other -- and goes where it only ever ranked one family against another:
# the decode objects' (the dual-wave ones have none).
SDPA_CDNA_FAMILY_CONSTANTS = {
    "sdpa_cdna": {
        "kernel": "generic",
        "setprio": 1,
        "any_diagonal": 1,
        "split_kv": 0,
        "pack_gqa": 0,
        "merge_symbol": "",
    },
    "sdpa_cdna_dualwave": {
        "block_n": 64,
        "kernel": "dualwave",
        "kv_align": 0,
        "kv_gpfetch": 1,
        "split_kv": 0,
        "pack_gqa": 0,
        "dv_split": 1,
        "k_chunk": 0,
        "bias_kstrided": 0,
        "has_dropout": 0,
        "v_mask": 0,
        "merge_symbol": "",
        "prefer_feature": "none",
        "prefer_min": 0,
        "prefer_max": 0,
    },
    "sdpa_cdna_decode": {
        "kernel": "generic",
        "setprio": 1,
        "any_diagonal": 1,
        "kv_align": 0,
        "split_kv": 1,
        "pack_gqa": 1,
        "bias_kstrided": 0,
        "has_dropout": 0,
        "v_mask": 0,
    },
}
# The decode objects' rule preferred them over the prefill objects for short queries;
# another engine's objects now, so it is dropped rather than restored.
_SDPA_CDNA_DECODE_DROPPED = ("prefer_feature", "prefer_min", "prefer_max")


def _sdpa_cdna_family(arch: str, op: str, belongs) -> list[Instance]:
    constants = SDPA_CDNA_FAMILY_CONSTANTS[op]
    dropped = set(constants) | (
        set(_SDPA_CDNA_DECODE_DROPPED) if op == "sdpa_cdna_decode" else set()
    )
    instances = []
    for row in _sdpa_cdna_rows(arch):
        if not belongs(row.knobs):
            continue
        for key, value in constants.items():
            if row.knobs[key] != value:
                raise ValueError(
                    f"{row.name}: {op} restores '{key}' as {value!r}, but the row has "
                    f"{row.knobs[key]!r}; it is not one family's constant"
                )
        knobs = {k: v for k, v in row.knobs.items() if k not in dropped}
        instances.append(
            Instance(op=op, dtype=row.dtype, priority=row.priority, knobs=knobs)
        )
    _assert_unique(instances)
    return instances


def sdpa_cdna_instances(arch: str) -> list[Instance]:
    """The CDNA generic kernel's prefill table for one target."""
    return _sdpa_cdna_family(
        arch,
        "sdpa_cdna",
        lambda k: k["kernel"] == "generic" and not k["split_kv"],
    )


def sdpa_cdna_dualwave_instances(arch: str) -> list[Instance]:
    """The dual-wave kernel's table for one target (gfx950 only; empty elsewhere)."""
    return _sdpa_cdna_family(
        arch, "sdpa_cdna_dualwave", lambda k: k["kernel"] == "dualwave"
    )


def sdpa_cdna_decode_instances(arch: str) -> list[Instance]:
    """The CDNA split-KV decode table for one target: each object carries its merge kernel."""
    return _sdpa_cdna_family(arch, "sdpa_cdna_decode", lambda k: bool(k["split_kv"]))


# --- SDPA forward, RDNA4: AOTriton's FlyDSL kernel -------------------------------

# AOTriton's FlyDSL gfx1201 forward (kernels_src/kernels/attention_rdna4/), vendored with
# the modifications its README lists. A kernel family of its own, so an engine of its own
# (`hipkernel:flydsl_sdpa_aiw`), gfx12-generic only: it is faster than the RDNA kernel on
# medium and long sequences and slower on short ones, and which serves a graph both can is
# the heuristic's to decide. Its schedule (tile, waves, prefetch distances, row subtiles)
# is the kernel's own tuning table's answer for each row (`fmha_tuning_gfx1201.plan`); the
# generator records it with the object, as knobs a ranker can read.
#
# Rows, bf16 and f16 x causal 0/1: the exact head dims 64, 128 and 256, each plain, with an
# additive mask in the query's dtype and with an f32 one; attention sinks at 64 and 128,
# each plain or with either mask (the kernel takes the sink and the mask in one
# natural-log domain, README modification 9);
# multi-head latent attention's un-absorbed 192/128; and padded tiers -- an object built
# for a tile on the kernel's ladder that serves any head_dim up to it that is a multiple of
# 8, the real one a runtime argument -- at the RDNA generic tiers' widths and at the
# kernel's 384 and 512 tiles (head dims 264-512, which AOTriton's gfx1201 build ships and no
# other family serves at a prefill tile), each plain and with either mask, as the exact head
# dims. A padded tier ranks below an exact object, the narrower tier above the wider.
SDPA_AIW_TARGETS = ("gfx12-generic",)
SDPA_AIW_HEAD_DIMS = (32, 64, 128, 256)
SDPA_AIW_PLAIN_HEAD_DIMS = (80,)
SDPA_AIW_SINK_HEAD_DIMS = (64, 128)
SDPA_AIW_MLA_HEAD_DIMS = ((192, 128),)
SDPA_AIW_PADDED_TIERS = (64, 96, 128, 160, 224, 256, 384, 512)
SDPA_AIW_PLAIN_PADDED_TIERS = (80,)
PRIORITY_SDPA_AIW_PADDED = {
    64: 40,
    80: 35,
    96: 30,
    128: 20,
    160: 15,
    224: 12,
    256: PRIORITY_GENERIC,
    384: 8,
    512: 6,
}
# Mask variants: (has_bias, bias_f32). The mask in Q's dtype is (1, 0).
SDPA_AIW_BIAS = ((0, 0), (1, 0), (1, 1))
# Dropout twins (AOTriton's ENABLE_DROPOUT, a Philox draw per score, so a compile-time axis):
# the training forward's common classes, the exact head dims with no mask and no sink. Every
# other class declines a dropout graph until a model needs it (COVERAGE §5.10).
SDPA_AIW_DROPOUT_HEAD_DIMS = (64, 128, 256)
# On gfx12, where only these objects drop (COVERAGE.md section 5.10): dropout with a mask
# whose keys are strided (the mask read one key at a time, `bias_kstrided`, ranked below
# its contiguous twin), and dropout at head_dim 96 and the other multiples of 8 up to it (the
# padded 96 tier's dropout builds, plain and with either mask); and AOTriton's dropout
# widths 136-248 (160, 192 and 224 in its suite) on the padded 160 and 224 tiers' dropout
# builds, alike (192 runs on the 224 tier).
PRIORITY_SDPA_AIW_KSTRIDED_OFFSET = 20
SDPA_AIW_DROPOUT_PADDED_TIERS = (96, 160, 224)
# The padded-row fill kernel every aiw object carries beside its main kernel (aiw
# modification 10), launched by the native for padded graphs.
SDPA_AIW_FILL_SYMBOL = "flash_attn_aiw_padfill_kernel_1"


def _aiw_instance(
    dtype,
    head_dim,
    causal,
    priority,
    head_dim_max,
    head_dim_v=None,
    has_bias=0,
    bias_f32=0,
    has_sink=0,
    has_dropout=0,
    bias_kstrided=0,
    block_m=None,
    prefer_feature="none",
    prefer_min=0,
    prefer_max=0,
) -> Instance:
    knobs = {
        "head_dim": head_dim,
        "causal": causal,
        "head_dim_max": head_dim_max,
        "head_dim_v": head_dim if head_dim_v is None else head_dim_v,
        "has_bias": has_bias,
        "bias_f32": bias_f32,
        "bias_kstrided": bias_kstrided,
        "has_sink": has_sink,
        "has_dropout": has_dropout,
        "fill_symbol": SDPA_AIW_FILL_SYMBOL,
        "prefer_feature": prefer_feature,
        "prefer_min": prefer_min,
        "prefer_max": prefer_max,
    }
    if block_m is not None:
        knobs["block_m"] = block_m
    return Instance(
        op="sdpa_aiw",
        dtype=dtype,
        priority=priority,
        knobs=knobs,
    )


def sdpa_aiw_instances(arch: str) -> list[Instance]:
    """AOTriton's gfx1201 kernel's table for one target (gfx12-generic only; empty elsewhere)."""
    if arch not in SDPA_AIW_TARGETS:
        return []
    instances: list[Instance] = []
    for dtype in DTYPES:
        for causal in SDPA_CAUSAL:
            for head_dim in SDPA_AIW_HEAD_DIMS:
                for has_bias, bias_f32 in SDPA_AIW_BIAS:
                    instances.append(
                        _aiw_instance(
                            dtype,
                            head_dim,
                            causal,
                            PRIORITY_SPECIALIZED,
                            head_dim,
                            has_bias=has_bias,
                            bias_f32=bias_f32,
                        )
                    )
            for head_dim in SDPA_AIW_PLAIN_HEAD_DIMS:
                instances.append(
                    _aiw_instance(
                        dtype,
                        head_dim,
                        causal,
                        PRIORITY_SPECIALIZED,
                        head_dim,
                    )
                )
            for head_dim in SDPA_AIW_SINK_HEAD_DIMS:
                for has_bias, bias_f32 in SDPA_AIW_BIAS:
                    instances.append(
                        _aiw_instance(
                            dtype,
                            head_dim,
                            causal,
                            PRIORITY_SPECIALIZED,
                            head_dim,
                            has_bias=has_bias,
                            bias_f32=bias_f32,
                            has_sink=1,
                        )
                    )
            for head_dim, head_dim_v in SDPA_AIW_MLA_HEAD_DIMS:
                instances.append(
                    _aiw_instance(
                        dtype,
                        head_dim,
                        causal,
                        PRIORITY_SPECIALIZED,
                        head_dim,
                        head_dim_v=head_dim_v,
                    )
                )
            for head_dim in SDPA_AIW_DROPOUT_HEAD_DIMS:
                instances.append(
                    _aiw_instance(
                        dtype,
                        head_dim,
                        causal,
                        PRIORITY_SPECIALIZED,
                        head_dim,
                        has_dropout=1,
                    )
                )
            # Dropout with an additive mask: BERT-class fine-tuning passes a padding
            # mask with dropout_p. Both mask dtypes, both causal variants; no sink, no MLA,
            # no padded tier.
            for head_dim in SDPA_AIW_DROPOUT_HEAD_DIMS:
                for has_bias, bias_f32 in SDPA_AIW_BIAS:
                    if not has_bias:
                        continue
                    instances.append(
                        _aiw_instance(
                            dtype,
                            head_dim,
                            causal,
                            PRIORITY_SPECIALIZED,
                            head_dim,
                            has_bias=has_bias,
                            bias_f32=bias_f32,
                            has_dropout=1,
                        )
                    )
                    instances.append(
                        _aiw_instance(
                            dtype,
                            head_dim,
                            causal,
                            PRIORITY_SPECIALIZED - PRIORITY_SDPA_AIW_KSTRIDED_OFFSET,
                            head_dim,
                            has_bias=has_bias,
                            bias_f32=bias_f32,
                            has_dropout=1,
                            bias_kstrided=1,
                        )
                    )
            for tier in SDPA_AIW_DROPOUT_PADDED_TIERS:
                for has_bias, bias_f32 in SDPA_AIW_BIAS:
                    instances.append(
                        _aiw_instance(
                            dtype,
                            None,
                            causal,
                            PRIORITY_SDPA_AIW_PADDED[tier],
                            tier,
                            has_bias=has_bias,
                            bias_f32=bias_f32,
                            has_dropout=1,
                        )
                    )
            for tier in SDPA_AIW_PADDED_TIERS:
                for has_bias, bias_f32 in SDPA_AIW_BIAS:
                    instances.append(
                        _aiw_instance(
                            dtype,
                            None,
                            causal,
                            PRIORITY_SDPA_AIW_PADDED[tier],
                            tier,
                            has_bias=has_bias,
                            bias_f32=bias_f32,
                        )
                    )
            for tier in SDPA_AIW_PLAIN_PADDED_TIERS:
                instances.append(
                    _aiw_instance(
                        dtype,
                        None,
                        causal,
                        PRIORITY_SDPA_AIW_PADDED[tier],
                        tier,
                    )
                )
            if causal == 0:
                for tier in SDPA_AIW_PLAIN_PADDED_TIERS:
                    instances.append(
                        _aiw_instance(
                            dtype,
                            None,
                            0,
                            PRIORITY_SDPA_AIW_PADDED[tier] - 1,
                            tier,
                            block_m=32,
                            prefer_feature="seq_q",
                            prefer_min=0,
                            prefer_max=33,
                        )
                    )
    _assert_unique(instances)
    return instances


def sdpa_dropout_mask_instances() -> list[Instance]:
    """The RNG dump's keep-mask writer: one object per target, every value at runtime.

    Not an attention axis and never selected for a graph: the dropping SDPA engines' natives
    launch it after the attention launch when the graph names an RNG dump. f32 is the dump's
    dtype, the only one hipDNN's references read."""
    return [
        Instance(
            op="sdpa_dropout_mask",
            dtype="f32",
            priority=PRIORITY_SPECIALIZED,
            knobs={"block_threads": 256},
        )
    ]


def sdpa_head_pad_instances() -> list[Instance]:
    """The head-dim padding copy: one object per target, every value at runtime.

    Not an attention axis and never selected for a graph: the SDPA engines' natives launch it
    around an attention launch for a graph whose Q/K or V/O head dim is not a multiple of 8,
    copying the operands into a padded workspace and O back (FlydslSdpaHeadPad.hpp). It moves
    16-bit units, so its one object serves every dtype the attention objects take; the row
    names it f16."""
    return [
        Instance(
            op="sdpa_head_pad",
            dtype="f16",
            priority=PRIORITY_SPECIALIZED,
            knobs={"block_threads": 256},
        )
    ]


# --- SDPA backward: the pinned objects (gfx950, gfx11-generic, gfx12-generic, gfx942, gfx90a) -----------

# One row per pinned object of the FlyDSL SDPA backward, one op per kernel
# (``sdpa_bwd_<kernel>``). The tables below (``SDPA_BWD_TABLES``, ``SDPA_BWD_GFX11_TABLES``, ``SDPA_BWD_GFX12_TABLES``, ``SDPA_BWD_GFX942_TABLES``,
# ``SDPA_BWD_GFX90A_TABLES``) are generated by ``tools/sdpa_bwd_tables_from_sweep.py`` from the S1 catalogue
# (and, for a row built in this tree, from its ``--tree-pins`` file) and carry no other edit; ``_sdpa_bwd_instances`` spells every row, whatever the arch, by the builder family that owns it
# (gfx942 and gfx90a: the 16-bit rows are RDNA-family rows, the fp32 rows CDNA-family rows). A table row is ``(dtype, tile, cls, dform, dropout, padded, floor, hdv, hints,
# *knobs)``: the sweep's Spec fields in key order (``generators/_sdpa_bwd_spec.py``),
# then the kernel's perf knobs in ``SDPA_BWD_KNOBS`` order, ``-1`` (``"auto"`` for the
# word knobs) where the policy decides. A row may stop before the trailing feature
# knobs (``SDPA_BWD_FEATURE_KNOBS``): they read as unset.
#
# An instance row spells the same Spec: ``head_dim`` is the tile, ``head_dim_v`` the V
# head dim (the tile where the Spec says 0), ``causal`` / ``has_bias`` the class, then
# ``dropout``, ``padded``, ``hints``, ``floor``, ``dform`` and the kernel's knobs under
# their sweep names. ``_sdpa_bwd_spec.to_spec`` maps a row back to its Spec.
SDPA_BWD_KINDS = ("prep", "dkdv", "dq", "merged", "dbias_reduce", "dsink_reduce")
SDPA_BWD_TARGET = "gfx950"
# The dBias reduce kernel of a dB-storing `bias` object of the merged or dQ kernel, by dtype: the
# second kernel their launchers emit (FlyDSL suffixes it `_1`, as the split-KV merge kernel's).
SDPA_BWD_REDUCE_SYMBOL = {
    "bf16": "fmha_bwd_dbias_reduce_gfx950_kernel_1",
    "f16": "fmha_bwd_dbias_reduce_gfx950_kernel_1",
    "fp32": "fmha_bwd_dbias_reduce_f32_gfx950_kernel_1",
}
# The kernels whose rows carry a `reduce_symbol` knob.
SDPA_BWD_REDUCE_KINDS = ("merged", "dq")
# The split kinds ranked by `_sdpa_bwd_split_priority`, whose last key puts a policy-default row
# (no explicit perf knob) above a knob-carrying row that is equal in every other key.
SDPA_BWD_POLICY_KINDS = ("prep", "dkdv", "dq")
# The (dtype, tile) cells whose dB-storing `bias` merged rows with baked dropout (`store_db` unset, `dropout` 1) rank one below the
# flat merged tier. Each cell has a `store_db=0` dropout twin that serves the same graph when it asks for no dBias; the twin keeps the
# tier, so it is chosen there, and a graph that asks for dBias (which declines every `store_db=0` row) reaches the dB-storing row. The cells
# not listed (bf16 64, 128, 224, 256; f16 224, 256) hold dB-storing dropout rows that predate this rule and keep the flat tier, which their
# selection and descriptors already carry.
SDPA_BWD_MERGED_DB_DROPOUT_BELOW = frozenset(
    {("bf16", 32), ("bf16", 96), ("bf16", 192)}
    | {("f16", tile) for tile in (32, 64, 96, 128, 192)}
)
SDPA_BWD_KNOBS = {
    "prep": ("sink", "vec_tail"),
    "dkdv": (
        "num_waves",
        "mfma_rows",
        "dkv_shards",
        "block_q",
        "waves_per_eu",
        "tight_registers",
        "num_stream_buffers",
        "gqa_pack",
        "bias_f32",
        "u2",
        "split_q",
        "schedule",
    ),
    "dq": (
        "num_waves",
        "block_m",
        "block_n",
        "mfma_rows",
        "waves_per_eu",
        "store_db",
        "bias_stage",
        "bias_f32",
        "u2",
    ),
    "merged": (
        "num_waves",
        "mfma_rows",
        "dkv_shards",
        "role_order",
        "store_db",
        "gqa_pack",
    ),
    "dbias_reduce": (),
    "dsink_reduce": (),
}
# gfx11-generic. The split kinds ship; the dBias reduce rows are the companions of the dQ rows that store dB (one per
# dtype, ``sdpa_bwd_dq`` carries them), and the merged and dSink kernels have no gfx11 build.
SDPA_BWD_GFX11_TARGET = "gfx11-generic"
# gfx942 and gfx90a (MFMA16): 16-bit rows are RDNA-family rows over the MFMA16 layer, fp32 rows CDNA-family rows
# (``_sdpa_bwd_spec.family``, which ``_sdpa_bwd_row_is_cdna`` spells here).
SDPA_BWD_CDNA9_TARGETS = ("gfx942", "gfx90a")
SDPA_BWD_GFX11_KINDS = ("prep", "dkdv", "dq", "dbias_reduce")
SDPA_BWD_GFX11_SPLIT_KINDS = ("prep", "dkdv", "dq")
SDPA_BWD_GFX1250_TARGET = "gfx1250"
# The head-dim rungs of gfx11-generic (``_sdpa_bwd_spec.GENERIC_LADDER``, held equal by ``tests/test_sdpa_bwd_spec.py``: this module imports no generator module).
SDPA_BWD_GFX11_LADDER = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256)
# gfx12-generic: the same table grammar and rows as gfx11-generic, plus the wide rungs (``_sdpa_bwd_spec.GFX12_LADDER`` for 16-bit,
# ``GFX12_FP32_LADDER`` for fp32; ``tests/test_sdpa_bwd_gfx11_priority.py`` holds them equal).
SDPA_BWD_GFX12_TARGET = "gfx12-generic"
SDPA_BWD_GFX12_LADDER = SDPA_BWD_GFX11_LADDER + (320, 384, 448, 512)
SDPA_BWD_GFX12_FP32_LADDER = SDPA_BWD_GFX11_LADDER + (512,)
# The small-Sq rows of gfx11-generic: tile-16 rows that pin the 16-row query tile (``block_q`` of dK/dV, ``block_m`` of dQ). A row's priority
# is the formula of its tile and ``store_db`` plus the boost: 32 exceeds the whole span of the formula over tile 16 (2 values), so such a
# row outranks every other tile-16 row of its (op, dtype, class, dropout), and the 0/1 order of the ``store_db`` twins is the formula's.
SDPA_BWD_GFX11_SMALL_SQ_BLOCK = 16
SDPA_BWD_GFX11_SMALL_SQ_KNOB = {"dkdv": "block_q", "dq": "block_m"}
SDPA_BWD_GFX11_SMALL_SQ_BOOST = 32
# The standalone dBias reduce kernel of a dB-storing `bias` dQ row, by dtype.
SDPA_BWD_GFX11_REDUCE_SYMBOL = {
    "bf16": "fmha_bwd_dbias_reduce_gfx11_kernel_0",
    "f16": "fmha_bwd_dbias_reduce_gfx11_kernel_0",
    "fp32": "fmha_bwd_dbias_reduce_f32_gfx11_kernel_0",
}
# The columns of a gfx11 table row after the ten head fields: the knobs of the Spec grammar's generic families
# (``_sdpa_bwd_spec.GENERIC_TABLE_KNOBS``; ``tests/test_sdpa_bwd_tables.py`` holds the two equal).
SDPA_BWD_GFX11_KNOBS = {
    "prep": ("sink",),
    "dkdv": (
        "num_waves",
        "block_q",
        "waves_per_eu",
        "split_head_dim",
        "contraction_shards",
        "transposed_source",
        "sched_strategy",
        "dump",
        "rne",
        "block_kv",
        "bias_f32",
        "u2",
        "split_q",
    ),
    "dq": (
        "num_waves",
        "block_m",
        "block_n",
        "waves_per_eu",
        "store_db",
        "bias_stage",
        "contraction_shards",
        "kt_lds_layout",
        "lpt_tile_order",
        "dump",
        "rne",
        "bias_f32",
        "u2",
        "split_kv",
    ),
    "dbias_reduce": (),
    "dsink_reduce": (),
}
# The feature knobs (``_sdpa_bwd_spec.FEATURE_KNOBS``) and their unset spellings, and the trailing columns of a table row that a row
# that sets none of them leaves out (``_sdpa_bwd_spec.OPTIONAL_TABLE_KNOBS``: the feature knobs and prep's ``vec_tail``;
# ``tests/test_sdpa_bwd_tables.py`` holds them equal).
SDPA_BWD_FEATURE_KNOBS = {"bias_f32": -1, "u2": "auto"}
SDPA_BWD_OPTIONAL_KNOBS = {
    **SDPA_BWD_FEATURE_KNOBS,
    "vec_tail": -1,
    "split_q": -1,
    "split_kv": -1,
    "sink": -1,
    "schedule": "auto",
}


def sdpa_bwd_perf_knobs(names: tuple, perf: tuple) -> dict:
    """The knob record of a table row's columns @p perf under the column names @p names.

    A row may stop before its trailing optional columns (``SDPA_BWD_OPTIONAL_KNOBS``); they read as unset. Any other missing or surplus
    column is an error.
    """
    missing = names[len(perf) :]
    if len(perf) > len(names) or any(
        name not in SDPA_BWD_OPTIONAL_KNOBS for name in missing
    ):
        raise ValueError(f"{len(perf)} knob columns for {names}")
    return {
        **dict(zip(names, perf, strict=False)),
        **{name: SDPA_BWD_OPTIONAL_KNOBS[name] for name in missing},
    }


# The columns of a gfx942 or gfx90a table row after the ten head fields: the 16-bit (RDNA-family) rows' knobs
# (``_sdpa_bwd_spec.KNOBS_CDNA9``; ``tests/test_sdpa_bwd_cdna9.py`` holds the two equal; the feature knobs are the last columns, after
# ``grid_order`` in dK/dV); a CDNA-family fp32 row takes the columns of ``SDPA_BWD_KNOBS`` instead.
SDPA_BWD_CDNA9_KNOBS = {
    "prep": ("sink", "vec_tail"),
    "dkdv": (
        "num_waves",
        "block_q",
        "waves_per_eu",
        "split_head_dim",
        "contraction_shards",
        "transposed_source",
        "sched_strategy",
        "dump",
        "rne",
        "grid_order",
        "bias_f32",
        "u2",
        "split_q",
    ),
    "dq": tuple(SDPA_BWD_GFX11_KNOBS["dq"]),
    "dbias_reduce": (),
    "dsink_reduce": (),
    "merged": ("num_waves", "rne"),
}


_SDPA_BWD_NONDETERMINISTIC_CSV = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "data"
    / "sdpa_bwd_nondeterministic.csv"
)


def _sdpa_bwd_spec_hash(kind: str, row: tuple, perf_knobs: dict) -> str:
    """The Spec hash of a table row (``_sdpa_bwd_spec.Spec.hash``): sha256 of the canonical key, first 12 hex digits.

    Spelled here rather than imported: a generator module's imports are inputs of every op that reaches it, and the Spec
    grammar is the backward ops' alone. ``tests/test_sdpa_bwd_spec.py`` holds this to ``to_spec(...).hash()``.
    """
    dtype, tile, cls, dform, dropout, padded, floor, hdv, hints = row[:9]
    head = f"{kind},{dtype},{tile},{cls},{dform},{dropout},{padded},{floor},{0 if hdv == tile else hdv},{hints}"
    knobs = "".join(
        f";{name}={value}"
        for name, value in perf_knobs.items()
        if value not in (-1, "auto")
    )
    return hashlib.sha256((head + knobs).encode()).hexdigest()[:12]


def _sdpa_bwd_nondeterministic_hashes() -> frozenset[str]:
    """The gfx950 Spec hashes of ``tests/data/sdpa_bwd_nondeterministic.csv``.

    Read here, not through ``_sdpa_bwd_nondet`` (the list's loader): an import would make that module an input of every op's digest.
    ``tests/test_sdpa_bwd_nondeterministic.py`` holds this to the loader.
    """
    with _SDPA_BWD_NONDETERMINISTIC_CSV.open(newline="", encoding="utf-8") as handle:
        return frozenset(
            row["hash"] for row in csv.DictReader(handle) if row["arch"] == "gfx950"
        )


# BEGIN GENERATED sdpa_bwd tables
# Source: the sweep's pinned objects (tools/sdpa_bwd_tables_from_sweep.py).
# fmt: off
SDPA_BWD_TABLES = {
    "prep": (  # 108 rows
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 160, "plain", "bk", 0, 0, "tail", 0, 1),
        ("bf16", 160, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 192, "plain", "bk", 0, 0, "tail", 0, 1),
        ("bf16", 192, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 224, "plain", "bk", 0, 0, "tail", 0, 1),
        ("bf16", 224, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 256, "plain", "bk", 0, 0, "tail", 0, 1),
        ("bf16", 256, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 512, "plain", "bk", 0, 0, "tail", 0, 1),
        ("bf16", 512, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 0, 1),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 0, 1, 1),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 96, "plain", "bk", 0, 0, "tail", 0, 1),
        ("bf16", 96, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 160, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 160, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 192, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 192, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("f16", 192, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 224, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 224, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 256, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 256, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 512, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 512, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 0, 1),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 0, 1, 1),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 96, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 96, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 128, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 128, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("fp32", 128, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 160, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 160, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("fp32", 160, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 192, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 192, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("fp32", 192, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 224, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 224, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("fp32", 224, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 256, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 256, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("fp32", 256, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 512, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 512, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("fp32", 512, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 512, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 64, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 64, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("fp32", 64, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 96, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 96, "plain", "bk", 0, 0, "tail", 0, 1, 1),
        ("fp32", 96, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1),
    ),
    "dkdv": (  # 1383 rows
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, 1, "auto", 1),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 128, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk", 1),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv", 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 128, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk", 1),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv", 1),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 128, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 128, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 128, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 128, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 160, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "causal", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, -1, -1, -1, -1, 1),
        ("bf16", 160, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, 1, -1),
        ("bf16", 160, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "causal", "bk", 1, 0, "tail", 0, 1, -1, 16, -1, -1, -1, -1, -1, 1),
        ("bf16", 160, "causal", "bk", 1, 0, "tail", 0, 1, 4, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 160, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "plain", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, -1, -1, -1, -1, 1),
        ("bf16", 160, "plain", "bk", 0, 0, "tail", 0, 1, 4, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 160, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "plain", "bk", 1, 0, "tail", 0, 1, -1, 16, -1, -1, -1, -1, -1, 1),
        ("bf16", 160, "plain", "bk", 1, 0, "tail", 0, 1, 4, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 160, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 160, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 160, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 192, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 192, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 192, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 192, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 192, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 192, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 192, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 192, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 192, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 192, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 192, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 192, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 192, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 192, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 192, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 192, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 192, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 192, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 192, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "bias", "bk", 0, 0, "tail", 0, 1, 4, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 224, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "bias", "bk", 1, 0, "tail", 0, 1, 4, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 224, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "causal", "bk", 0, 0, "tail", 0, 1, 4, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 224, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "causal", "bk", 1, 0, "tail", 0, 1, 4, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 224, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "plain", "bk", 0, 0, "tail", 0, 1, 4, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 224, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "plain", "bk", 1, 0, "tail", 0, 1, 4, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 224, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 224, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 224, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 0, 1, "120", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 256, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 0, 1, "120", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 256, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 256, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("bf16", 256, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("bf16", 256, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, -1, -1, -1, -1, 1),
        ("bf16", 32, "causal", "bk", 0, 0, "tail", 0, 1, 1, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 0, 0, "tail", 0, 1, 1, 32, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, 16, -1, -1, -1, -1, -1, 1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, 16, -1, -1, -1, -1, -1, 1),
        ("bf16", 32, "causal", "bk", 1, 0, "tail", 0, 1, 1, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 1, 0, "tail", 0, 1, 1, 32, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 1, 1, "tail", 0, 1, 1, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 1, 1, "tail", 0, 1, 2, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, -1, -1, -1, -1, 1),
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1, 4, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, 16, -1, -1, -1, -1, -1, 1),
        ("bf16", 32, "plain", "bk", 1, 0, "tail", 0, 1, 1, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 1, 0, "tail", 0, 1, 1, 32, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 1, 1, "tail", 0, 1, 1, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 1, 1, "tail", 0, 1, 1, 32, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 1, 1, "tail", 0, 1, 2, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 32, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 32, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 512, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 512, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 512, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 512, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 512, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 512, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, 1, "auto", 1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, 32, 2, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, -1, -1, -1, -1, 1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 64, "bias", "bk", 0, 1, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 0, 1, "tail", 0, 1, -1, 16, -1, 32, 2, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, 16, -1, 32, 2, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 0, 1, 4, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 1, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 1, "tail", 0, 1, -1, 16, -1, 32, 2, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 1, "tail", 0, 1, 1, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 1, "tail", 0, 1, 1, 32, 1, -1, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 1, "tail", 0, 1, 2, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 64, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 64, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "bias", "rt", 1, 0, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "bias", "rt", 1, 0, "tail", 0, 1, -1, 16, -1, 32, 2, -1, -1, -1),
        ("bf16", 64, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 64, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "bias", "rt", 1, 1, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "bias", "rt", 1, 1, "tail", 0, 1, -1, 16, -1, 32, 2, -1, -1, -1),
        ("bf16", 64, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk", 1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv", 1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 64, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 64, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 64, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 64, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 64, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("bf16", 64, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, 32, 1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, -1, -1, -1, -1, 1),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk", 1),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv", 1),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, 16, -1, 32, 1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, 16, -1, 32, 1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, 16, -1, -1, -1, -1, -1, 1),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 0, 1, 4, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 1, 1, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 1, 1, "tail", 0, 1, -1, 16, -1, 32, 1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 1, 1, "tail", 0, 1, 2, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 1, 1, "tail", 0, 1, 4, 16, 1, -1, -1, -1, -1, -1),
        ("bf16", 64, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 64, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "plain", "rt", 1, 0, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "plain", "rt", 1, 0, "tail", 0, 1, -1, 16, -1, 32, 1, -1, -1, -1),
        ("bf16", 64, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 64, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 64, "plain", "rt", 1, 1, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("bf16", 64, "plain", "rt", 1, 1, "tail", 0, 1, -1, 16, -1, 32, 1, -1, -1, -1),
        ("bf16", 64, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("bf16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 96, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("bf16", 96, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("bf16", 96, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("bf16", 96, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, 1, "auto", 1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 128, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("f16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk", 1),
        ("f16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("f16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv", 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 128, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("f16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("f16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk", 1),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv", 1),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("f16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("f16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 128, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 128, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 128, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 128, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 160, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 160, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 192, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 192, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 192, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 192, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 192, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 192, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 192, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 192, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 192, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 192, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 192, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 192, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 192, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 192, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 224, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 224, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 1, "120", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 256, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 1, "120", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 256, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 256, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, -1, -1, -1, -1),
        ("f16", 256, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 64, 2, -1, -1, -1),
        ("f16", 256, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 32, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 32, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 512, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 512, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 512, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 512, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 512, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 512, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, 1, "auto", 1),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, 32, 2, -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 64, "bias", "bk", 0, 1, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "tail", 0, 1, -1, 16, -1, 32, 2, -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, 16, -1, 32, 2, -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 1, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 1, "tail", 0, 1, -1, 16, -1, 32, 2, -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 64, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "bias", "rt", 1, 0, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "bias", "rt", 1, 0, "tail", 0, 1, -1, 16, -1, 32, 2, -1, -1, -1),
        ("f16", 64, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 64, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "bias", "rt", 1, 1, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "bias", "rt", 1, 1, "tail", 0, 1, -1, 16, -1, 32, 2, -1, -1, -1),
        ("f16", 64, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk", 1),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv", 1),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 64, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("f16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("f16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 64, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 64, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 64, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, 32, 2, -1, -1, -1),
        ("f16", 64, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, 16, -1, 32, 1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk", 1),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv", 1),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "auto", 1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, 16, -1, 32, 1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, 16, -1, 32, 1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dk"),
        ("f16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, "dv"),
        ("f16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 1, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 1, "tail", 0, 1, -1, 16, -1, 32, 1, -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 64, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "plain", "rt", 1, 0, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "plain", "rt", 1, 0, "tail", 0, 1, -1, 16, -1, 32, 1, -1, -1, -1),
        ("f16", 64, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 64, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 64, "plain", "rt", 1, 1, "tail", 0, 1, -1, 16, -1, 32, -1, -1, -1, -1),
        ("f16", 64, "plain", "rt", 1, 1, "tail", 0, 1, -1, 16, -1, 32, 1, -1, -1, -1),
        ("f16", 64, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 1, -1, -1, -1),
        ("f16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("f16", 96, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, -1, -1),
        ("f16", 96, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, 2, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
    ),
    "dq": (  # 958 rows
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "direct", 1),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, 0, "direct"),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, 0, "direct", 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 96, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 128, "bias", "bk", 0, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "bias", "bk", 0, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "direct", 1),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, 0, "direct"),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, 0, "direct", 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 96, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 128, "bias", "bk", 1, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "bias", "bk", 1, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "bias", "rt", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "bias", "rt", 1, 0, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "bias", "rt", 1, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "bias", "rt", 1, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "causal", "bk", 0, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "causal", "bk", 1, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "causal", "bk", 1, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "causal", "rt", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "causal", "rt", 1, 0, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "causal", "rt", 1, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "causal", "rt", 1, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "plain", "bk", 1, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "plain", "bk", 1, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "plain", "rt", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "plain", "rt", 1, 0, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "plain", "rt", 1, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 128, "plain", "rt", 1, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "bk", 0, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "bk", 0, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "bk", 0, 0, "tail", 128, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 160, "bias", "bk", 0, 1, "g1", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "bk", 0, 1, "g1", 128, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 160, "bias", "bk", 0, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "bk", 0, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "bk", 1, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "bk", 1, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "bk", 1, 1, "g1", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "bk", 1, 1, "g1", 128, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 160, "bias", "bk", 1, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "bk", 1, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "rt", 1, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "rt", 1, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "rt", 1, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "bias", "rt", 1, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "bk", 0, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "bk", 0, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "bk", 0, 1, "g1", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "bk", 0, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "bk", 0, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "bk", 1, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "bk", 1, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "bk", 1, 1, "g1", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "bk", 1, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "bk", 1, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "rt", 1, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "rt", 1, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "rt", 1, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "causal", "rt", 1, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "bk", 0, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "bk", 0, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "bk", 0, 1, "g1", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "bk", 1, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "bk", 1, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "bk", 1, 1, "g1", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "bk", 1, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "bk", 1, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "rt", 1, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "rt", 1, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "rt", 1, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 160, "plain", "rt", 1, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "bk", 0, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "bk", 0, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "bk", 0, 0, "tail", 160, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 192, "bias", "bk", 0, 1, "g1", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "bk", 0, 1, "g1", 160, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 192, "bias", "bk", 0, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "bk", 0, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "bk", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "bk", 1, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "bk", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 192, "bias", "bk", 1, 1, "g1", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "bk", 1, 1, "g1", 160, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 192, "bias", "bk", 1, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "bk", 1, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "rt", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "rt", 1, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "rt", 1, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "bias", "rt", 1, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "bk", 0, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "bk", 0, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "bk", 0, 1, "g1", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "bk", 0, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "bk", 0, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "bk", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "bk", 1, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "bk", 1, 1, "g1", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "bk", 1, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "bk", 1, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "rt", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "rt", 1, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "rt", 1, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "causal", "rt", 1, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "plain", "bk", 0, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "plain", "bk", 0, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "plain", "bk", 0, 1, "g1", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "plain", "bk", 0, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "plain", "bk", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "plain", "bk", 1, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "plain", "bk", 1, 1, "g1", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "plain", "bk", 1, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "plain", "bk", 1, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "plain", "rt", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "plain", "rt", 1, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "plain", "rt", 1, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 192, "plain", "rt", 1, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "bk", 0, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "bk", 0, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "bk", 0, 1, "g1", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "bk", 0, 1, "g1", 192, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 224, "bias", "bk", 0, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "bk", 0, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "bk", 1, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "bk", 1, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "bk", 1, 1, "g1", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "bk", 1, 1, "g1", 192, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 224, "bias", "bk", 1, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "bk", 1, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "rt", 1, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "rt", 1, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "rt", 1, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "bias", "rt", 1, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "bk", 0, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "bk", 0, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "bk", 0, 1, "g1", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "bk", 0, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "bk", 0, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "bk", 1, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "bk", 1, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "bk", 1, 1, "g1", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "bk", 1, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "bk", 1, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "rt", 1, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "rt", 1, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "rt", 1, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "causal", "rt", 1, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "bk", 0, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "bk", 0, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "bk", 0, 1, "g1", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "bk", 1, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "bk", 1, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "bk", 1, 1, "g1", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "bk", 1, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "bk", 1, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "rt", 1, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "rt", 1, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "rt", 1, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 224, "plain", "rt", 1, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "bias", "bk", 0, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "bias", "bk", 0, 1, "g1", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "bias", "bk", 0, 1, "g1", 224, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 256, "bias", "bk", 0, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "bias", "bk", 1, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "bias", "bk", 1, 1, "g1", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "bias", "bk", 1, 1, "g1", 224, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 256, "bias", "bk", 1, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "bias", "rt", 1, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "bias", "rt", 1, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "causal", "bk", 0, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "causal", "bk", 0, 1, "120", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "causal", "bk", 0, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "causal", "bk", 1, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "causal", "bk", 1, 1, "g1", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "causal", "bk", 1, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "causal", "rt", 1, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "causal", "rt", 1, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "plain", "bk", 0, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "plain", "bk", 0, 1, "120", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "plain", "bk", 1, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "plain", "bk", 1, 1, "g1", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "plain", "bk", 1, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "plain", "rt", 1, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 256, "plain", "rt", 1, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "bias", "bk", 0, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "bias", "bk", 0, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "bias", "bk", 1, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "bias", "rt", 1, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "bias", "rt", 1, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "causal", "bk", 0, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "causal", "bk", 1, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "causal", "bk", 1, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "causal", "rt", 1, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "causal", "rt", 1, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "plain", "bk", 1, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "plain", "rt", 1, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 32, "plain", "rt", 1, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "bias", "bk", 0, 0, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "bias", "bk", 0, 1, "g1", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "bias", "bk", 0, 1, "g1", 384, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 512, "bias", "bk", 0, 1, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "bias", "bk", 1, 0, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "bias", "bk", 1, 1, "g1", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "bias", "bk", 1, 1, "g1", 384, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 512, "bias", "bk", 1, 1, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "causal", "bk", 0, 0, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "causal", "bk", 0, 1, "g1", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "causal", "bk", 0, 1, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "causal", "bk", 1, 0, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "causal", "bk", 1, 1, "g1", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "causal", "bk", 1, 1, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "plain", "bk", 0, 0, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "plain", "bk", 0, 1, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "plain", "bk", 1, 0, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "plain", "bk", 1, 1, "g1", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 512, "plain", "bk", 1, 1, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "direct", 1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, 0, "direct"),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, 0, "direct", 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 32, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 64, "bias", "bk", 0, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "bk", 0, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "direct", 1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, 0, "direct"),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, 0, "direct", 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 32, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 64, "bias", "bk", 1, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "bk", 1, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "rt", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "rt", 1, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "rt", 1, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "bias", "rt", 1, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "bk", 0, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "bk", 0, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "bk", 1, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "bk", 1, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "rt", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "rt", 1, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "rt", 1, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "causal", "rt", 1, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "bk", 1, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "bk", 1, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "rt", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "rt", 1, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "rt", 1, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 64, "plain", "rt", 1, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "bk", 0, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "bk", 0, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "bk", 0, 0, "tail", 64, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 96, "bias", "bk", 0, 1, "g1", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "bk", 0, 1, "g1", 64, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 96, "bias", "bk", 0, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "bk", 0, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "bk", 1, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "bk", 1, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "bk", 1, 0, "tail", 64, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 96, "bias", "bk", 1, 1, "g1", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "bk", 1, 1, "g1", 64, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("bf16", 96, "bias", "bk", 1, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "bk", 1, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "rt", 1, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "rt", 1, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "rt", 1, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "bias", "rt", 1, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "causal", "bk", 0, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "causal", "bk", 0, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "causal", "bk", 0, 1, "g1", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "causal", "bk", 0, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "causal", "bk", 0, 1, "tail", 64, 1, -1, -1, -1, -1, 2, -1, "auto"),
        ("bf16", 96, "causal", "bk", 1, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "causal", "bk", 1, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "causal", "bk", 1, 1, "g1", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "causal", "bk", 1, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "causal", "bk", 1, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "causal", "rt", 1, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "causal", "rt", 1, 0, "tail", 64, 1, -1, -1, -1, -1, 2, -1, "auto"),
        ("bf16", 96, "causal", "rt", 1, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "causal", "rt", 1, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "bk", 0, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "bk", 0, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "bk", 0, 1, "g1", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "bk", 1, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "bk", 1, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "bk", 1, 1, "g1", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "bk", 1, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "bk", 1, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "rt", 1, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "rt", 1, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "rt", 1, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("bf16", 96, "plain", "rt", 1, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "direct", 1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, 0, "direct"),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, 0, "direct", 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 96, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 128, "bias", "bk", 0, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "bk", 0, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "direct", 1),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, 0, "direct"),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, 0, "direct", 1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 96, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 128, "bias", "bk", 1, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "bk", 1, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "rt", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "rt", 1, 0, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "rt", 1, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "bias", "rt", 1, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 128, "causal", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "causal", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "causal", "bk", 0, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "causal", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "causal", "bk", 1, 0, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 128, "causal", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "causal", "bk", 1, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "causal", "bk", 1, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 128, "causal", "rt", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "causal", "rt", 1, 0, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 128, "causal", "rt", 1, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "causal", "rt", 1, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "plain", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "plain", "bk", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "plain", "bk", 1, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "plain", "bk", 1, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 128, "plain", "rt", 1, 0, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "plain", "rt", 1, 0, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 128, "plain", "rt", 1, 1, "tail", 96, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 128, "plain", "rt", 1, 1, "tail", 96, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "bk", 0, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "bk", 0, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "bk", 0, 1, "g1", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "bk", 0, 1, "g1", 128, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 160, "bias", "bk", 0, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "bk", 0, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "bk", 1, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "bk", 1, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "bk", 1, 1, "g1", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "bk", 1, 1, "g1", 128, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 160, "bias", "bk", 1, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "bk", 1, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "rt", 1, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "rt", 1, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "rt", 1, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "bias", "rt", 1, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "bk", 0, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "bk", 0, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "bk", 0, 1, "g1", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "bk", 0, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "bk", 0, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "bk", 1, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "bk", 1, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "bk", 1, 1, "g1", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "bk", 1, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "bk", 1, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "rt", 1, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "rt", 1, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "rt", 1, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "causal", "rt", 1, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "bk", 0, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "bk", 0, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "bk", 0, 1, "g1", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "bk", 1, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "bk", 1, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "bk", 1, 1, "g1", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "bk", 1, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "bk", 1, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "rt", 1, 0, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "rt", 1, 0, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "rt", 1, 1, "tail", 128, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 160, "plain", "rt", 1, 1, "tail", 128, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "bk", 0, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "bk", 0, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "bk", 0, 0, "tail", 160, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 192, "bias", "bk", 0, 1, "g1", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "bk", 0, 1, "g1", 160, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 192, "bias", "bk", 0, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "bk", 0, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "bk", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "bk", 1, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "bk", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 192, "bias", "bk", 1, 1, "g1", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "bk", 1, 1, "g1", 160, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 192, "bias", "bk", 1, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "bk", 1, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "rt", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "rt", 1, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "rt", 1, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "bias", "rt", 1, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "bk", 0, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "bk", 0, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "bk", 0, 1, "g1", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "bk", 0, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "bk", 0, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "bk", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "bk", 1, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "bk", 1, 1, "g1", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "bk", 1, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "bk", 1, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "rt", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "rt", 1, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "rt", 1, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "causal", "rt", 1, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "plain", "bk", 0, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "plain", "bk", 0, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "plain", "bk", 0, 1, "g1", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "plain", "bk", 0, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "plain", "bk", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "plain", "bk", 1, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "plain", "bk", 1, 1, "g1", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "plain", "bk", 1, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "plain", "bk", 1, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "plain", "rt", 1, 0, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "plain", "rt", 1, 0, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 192, "plain", "rt", 1, 1, "tail", 160, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 192, "plain", "rt", 1, 1, "tail", 160, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "bk", 0, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "bk", 0, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "bk", 0, 1, "g1", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "bk", 0, 1, "g1", 192, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 224, "bias", "bk", 0, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "bk", 0, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "bk", 1, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "bk", 1, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "bk", 1, 1, "g1", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "bk", 1, 1, "g1", 192, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 224, "bias", "bk", 1, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "bk", 1, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "rt", 1, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "rt", 1, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "rt", 1, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "bias", "rt", 1, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "bk", 0, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "bk", 0, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "bk", 0, 1, "g1", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "bk", 0, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "bk", 0, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "bk", 1, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "bk", 1, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "bk", 1, 1, "g1", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "bk", 1, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "bk", 1, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "rt", 1, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "rt", 1, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "rt", 1, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "causal", "rt", 1, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "bk", 0, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "bk", 0, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "bk", 0, 1, "g1", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "bk", 1, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "bk", 1, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "bk", 1, 1, "g1", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "bk", 1, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "bk", 1, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "rt", 1, 0, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "rt", 1, 0, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "rt", 1, 1, "tail", 192, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 224, "plain", "rt", 1, 1, "tail", 192, 1, 4, 128, -1, -1, -1, -1, "auto"),
        ("f16", 256, "bias", "bk", 0, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "bias", "bk", 0, 1, "g1", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "bias", "bk", 0, 1, "g1", 224, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 256, "bias", "bk", 0, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "bias", "bk", 1, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "bias", "bk", 1, 1, "g1", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "bias", "bk", 1, 1, "g1", 224, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 256, "bias", "bk", 1, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "bias", "rt", 1, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "bias", "rt", 1, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "causal", "bk", 0, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "causal", "bk", 0, 1, "120", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "causal", "bk", 0, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "causal", "bk", 1, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "causal", "bk", 1, 1, "g1", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "causal", "bk", 1, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "causal", "rt", 1, 0, "tail", 224, 1, -1, -1, -1, -1, 2, -1, "auto"),
        ("f16", 256, "causal", "rt", 1, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "plain", "bk", 0, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "plain", "bk", 0, 1, "120", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "plain", "bk", 1, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "plain", "bk", 1, 1, "g1", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "plain", "bk", 1, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "plain", "rt", 1, 0, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 256, "plain", "rt", 1, 1, "tail", 224, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "bias", "bk", 0, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "bias", "bk", 0, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "bias", "bk", 1, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "bias", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "bias", "rt", 1, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "bias", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "bias", "rt", 1, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "causal", "bk", 0, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "causal", "bk", 1, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "causal", "bk", 1, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "causal", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "causal", "rt", 1, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "causal", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "causal", "rt", 1, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "plain", "bk", 1, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "plain", "rt", 1, 0, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "plain", "rt", 1, 0, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 32, "plain", "rt", 1, 1, "tail", 0, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 32, "plain", "rt", 1, 1, "tail", 0, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 512, "bias", "bk", 0, 0, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "bias", "bk", 0, 1, "g1", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "bias", "bk", 0, 1, "g1", 384, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 512, "bias", "bk", 0, 1, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "bias", "bk", 1, 0, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "bias", "bk", 1, 1, "g1", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "bias", "bk", 1, 1, "g1", 384, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 512, "bias", "bk", 1, 1, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "causal", "bk", 0, 0, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "causal", "bk", 0, 1, "g1", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "causal", "bk", 0, 1, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "causal", "bk", 1, 0, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "causal", "bk", 1, 1, "g1", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "causal", "bk", 1, 1, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "plain", "bk", 0, 0, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "plain", "bk", 0, 1, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "plain", "bk", 1, 0, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "plain", "bk", 1, 1, "g1", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 512, "plain", "bk", 1, 1, "tail", 384, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "direct", 1),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, 0, "direct"),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, 0, "direct", 1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 32, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 64, "bias", "bk", 0, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 0, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "direct", 1),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, 0, "direct"),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, 0, "direct", 1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 32, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 64, "bias", "bk", 1, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 1, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "rt", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "rt", 1, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "rt", 1, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "bias", "rt", 1, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "bk", 0, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "bk", 0, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "bk", 1, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "bk", 1, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "bk", 1, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "rt", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "rt", 1, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "rt", 1, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "causal", "rt", 1, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "bk", 1, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "bk", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto", -1, "dq"),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "bk", 1, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "bk", 1, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "rt", 1, 0, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "rt", 1, 0, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "rt", 1, 1, "tail", 32, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 64, "plain", "rt", 1, 1, "tail", 32, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "bk", 0, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "bk", 0, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "bk", 0, 0, "tail", 64, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 96, "bias", "bk", 0, 1, "g1", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "bk", 0, 1, "g1", 64, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 96, "bias", "bk", 0, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "bk", 0, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "bk", 1, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "bk", 1, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "bk", 1, 0, "tail", 64, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 96, "bias", "bk", 1, 1, "g1", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "bk", 1, 1, "g1", 64, 1, -1, -1, -1, -1, -1, 0, "auto"),
        ("f16", 96, "bias", "bk", 1, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "bk", 1, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "rt", 1, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "rt", 1, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "rt", 1, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "bias", "rt", 1, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "causal", "bk", 0, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "causal", "bk", 0, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "causal", "bk", 0, 1, "g1", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "causal", "bk", 0, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "causal", "bk", 0, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "causal", "bk", 1, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "causal", "bk", 1, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "causal", "bk", 1, 1, "g1", 64, 1, -1, -1, -1, -1, 2, -1, "auto"),
        ("f16", 96, "causal", "bk", 1, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "causal", "bk", 1, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "causal", "rt", 1, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "causal", "rt", 1, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "causal", "rt", 1, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "causal", "rt", 1, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "bk", 0, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "bk", 0, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "bk", 0, 1, "g1", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "bk", 1, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "bk", 1, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "bk", 1, 1, "g1", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "bk", 1, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "bk", 1, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "rt", 1, 0, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "rt", 1, 0, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "rt", 1, 1, "tail", 64, 1, -1, -1, -1, -1, -1, -1, "auto"),
        ("f16", 96, "plain", "rt", 1, 1, "tail", 64, 1, 2, 64, -1, -1, -1, -1, "auto"),
        ("fp32", 128, "bias", "bk", 0, 0, "tail", 96, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "bias", "bk", 0, 0, "tail", 96, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "bias", "bk", 0, 1, "g1", 96, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "bias", "bk", 1, 0, "tail", 96, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "bias", "bk", 1, 0, "tail", 96, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 96, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 96, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "causal", "bk", 0, 0, "tail", 96, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "causal", "bk", 0, 0, "tail", 96, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 96, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 96, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "causal", "bk", 1, 0, "tail", 96, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "causal", "bk", 1, 0, "tail", 96, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 96, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 96, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "plain", "bk", 0, 0, "tail", 96, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "plain", "bk", 0, 0, "tail", 96, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 96, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 96, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "plain", "bk", 1, 0, "tail", 96, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "plain", "bk", 1, 0, "tail", 96, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 96, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 96, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "bias", "bk", 0, 0, "tail", 128, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "bias", "bk", 0, 0, "tail", 128, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "bias", "bk", 0, 1, "g1", 128, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "bias", "bk", 0, 1, "g1", 128, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "bias", "bk", 1, 0, "tail", 128, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "bias", "bk", 1, 0, "tail", 128, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "bias", "bk", 1, 1, "g1", 128, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "bias", "bk", 1, 1, "g1", 128, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "causal", "bk", 0, 0, "tail", 128, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "causal", "bk", 0, 0, "tail", 128, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "causal", "bk", 0, 1, "g1", 128, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "causal", "bk", 0, 1, "g1", 128, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "causal", "bk", 1, 0, "tail", 128, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "causal", "bk", 1, 0, "tail", 128, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "causal", "bk", 1, 1, "g1", 128, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "causal", "bk", 1, 1, "g1", 128, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "plain", "bk", 0, 0, "tail", 128, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "plain", "bk", 0, 0, "tail", 128, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "plain", "bk", 0, 1, "g1", 128, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "plain", "bk", 0, 1, "g1", 128, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "plain", "bk", 1, 0, "tail", 128, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "plain", "bk", 1, 0, "tail", 128, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "plain", "bk", 1, 1, "g1", 128, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 160, "plain", "bk", 1, 1, "g1", 128, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "bias", "bk", 0, 0, "tail", 160, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "bias", "bk", 0, 0, "tail", 160, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "bias", "bk", 0, 1, "g1", 160, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "bias", "bk", 0, 1, "g1", 160, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "bias", "bk", 1, 0, "tail", 160, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "bias", "bk", 1, 0, "tail", 160, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "bias", "bk", 1, 1, "g1", 160, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "bias", "bk", 1, 1, "g1", 160, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "causal", "bk", 0, 0, "tail", 160, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "causal", "bk", 0, 0, "tail", 160, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "causal", "bk", 0, 1, "g1", 160, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "causal", "bk", 0, 1, "g1", 160, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "causal", "bk", 1, 0, "tail", 160, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "causal", "bk", 1, 0, "tail", 160, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "causal", "bk", 1, 1, "g1", 160, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "causal", "bk", 1, 1, "g1", 160, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "plain", "bk", 0, 0, "tail", 160, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "plain", "bk", 0, 0, "tail", 160, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "plain", "bk", 0, 1, "g1", 160, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "plain", "bk", 0, 1, "g1", 160, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "plain", "bk", 1, 0, "tail", 160, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "plain", "bk", 1, 0, "tail", 160, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "plain", "bk", 1, 1, "g1", 160, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 192, "plain", "bk", 1, 1, "g1", 160, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "bias", "bk", 0, 0, "tail", 192, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "bias", "bk", 0, 0, "tail", 192, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "bias", "bk", 0, 1, "g1", 192, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "bias", "bk", 0, 1, "g1", 192, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "bias", "bk", 1, 0, "tail", 192, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "bias", "bk", 1, 0, "tail", 192, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "bias", "bk", 1, 1, "g1", 192, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "bias", "bk", 1, 1, "g1", 192, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "causal", "bk", 0, 0, "tail", 192, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "causal", "bk", 0, 0, "tail", 192, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "causal", "bk", 0, 1, "g1", 192, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "causal", "bk", 0, 1, "g1", 192, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "causal", "bk", 1, 0, "tail", 192, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "causal", "bk", 1, 0, "tail", 192, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "causal", "bk", 1, 1, "g1", 192, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "causal", "bk", 1, 1, "g1", 192, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "plain", "bk", 0, 0, "tail", 192, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "plain", "bk", 0, 0, "tail", 192, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "plain", "bk", 0, 1, "g1", 192, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "plain", "bk", 0, 1, "g1", 192, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "plain", "bk", 1, 0, "tail", 192, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "plain", "bk", 1, 0, "tail", 192, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "plain", "bk", 1, 1, "g1", 192, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 224, "plain", "bk", 1, 1, "g1", 192, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 0, 0, "tail", 224, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 0, 0, "tail", 224, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 224, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 224, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 1, 0, "tail", 224, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 1, 0, "tail", 224, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 224, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 224, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 0, 0, "tail", 224, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 0, 0, "tail", 224, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 224, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 224, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 1, 0, "tail", 224, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 1, 0, "tail", 224, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 224, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 224, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 0, 0, "tail", 224, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 0, 0, "tail", 224, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 224, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 224, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 1, 0, "tail", 224, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 1, 0, "tail", 224, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 224, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 224, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "bias", "bk", 0, 0, "tail", 256, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "bias", "bk", 0, 0, "tail", 256, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "bias", "bk", 0, 1, "g1", 256, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "bias", "bk", 0, 1, "g1", 256, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "bias", "bk", 1, 0, "tail", 256, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "bias", "bk", 1, 0, "tail", 256, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "bias", "bk", 1, 1, "g1", 256, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "bias", "bk", 1, 1, "g1", 256, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "causal", "bk", 0, 0, "tail", 256, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "causal", "bk", 0, 0, "tail", 256, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 256, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 256, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "causal", "bk", 1, 0, "tail", 256, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "causal", "bk", 1, 0, "tail", 256, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "causal", "bk", 1, 1, "g1", 256, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "causal", "bk", 1, 1, "g1", 256, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "plain", "bk", 0, 0, "tail", 256, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "plain", "bk", 0, 0, "tail", 256, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 256, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 256, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "plain", "bk", 1, 0, "tail", 256, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "plain", "bk", 1, 0, "tail", 256, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "plain", "bk", 1, 1, "g1", 256, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 512, "plain", "bk", 1, 1, "g1", 256, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "bias", "bk", 0, 0, "tail", 32, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "bias", "bk", 0, 0, "tail", 32, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "bias", "bk", 0, 1, "g1", 32, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "bias", "bk", 0, 1, "g1", 32, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "bias", "bk", 1, 0, "tail", 32, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "bias", "bk", 1, 0, "tail", 32, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "bias", "bk", 1, 1, "g1", 32, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "bias", "bk", 1, 1, "g1", 32, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "causal", "bk", 0, 0, "tail", 32, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "causal", "bk", 0, 0, "tail", 32, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 32, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 32, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "causal", "bk", 1, 0, "tail", 32, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "causal", "bk", 1, 0, "tail", 32, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "causal", "bk", 1, 1, "g1", 32, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "causal", "bk", 1, 1, "g1", 32, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 0, 0, "tail", 32, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 0, 0, "tail", 32, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 0, 0, "tail", 32, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 0, 0, "tail", 32, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 32, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 32, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 1, 0, "tail", 32, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 1, 0, "tail", 32, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 1, 1, "g1", 32, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 1, 1, "g1", 32, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "bias", "bk", 0, 0, "tail", 64, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "bias", "bk", 0, 0, "tail", 64, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "bias", "bk", 0, 1, "g1", 64, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "bias", "bk", 0, 1, "g1", 64, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "bias", "bk", 1, 0, "tail", 64, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "bias", "bk", 1, 0, "tail", 64, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "bias", "bk", 1, 1, "g1", 64, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "bias", "bk", 1, 1, "g1", 64, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "causal", "bk", 0, 0, "tail", 64, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "causal", "bk", 0, 0, "tail", 64, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "causal", "bk", 0, 1, "g1", 64, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "causal", "bk", 0, 1, "g1", 64, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "causal", "bk", 1, 0, "tail", 64, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "causal", "bk", 1, 0, "tail", 64, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "causal", "bk", 1, 1, "g1", 64, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "causal", "bk", 1, 1, "g1", 64, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "plain", "bk", 0, 0, "tail", 64, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "plain", "bk", 0, 0, "tail", 64, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "plain", "bk", 0, 1, "g1", 64, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "plain", "bk", 0, 1, "g1", 64, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "plain", "bk", 1, 0, "tail", 64, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "plain", "bk", 1, 0, "tail", 64, 1, -1, 32, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "plain", "bk", 1, 1, "g1", 64, 1, -1, 16, 16, -1, -1, -1, "auto"),
        ("fp32", 96, "plain", "bk", 1, 1, "g1", 64, 1, -1, 32, 16, -1, -1, -1, "auto"),
    ),
    "dbias_reduce": (  # 3 rows
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1),
    ),
    "dsink_reduce": (  # 3 rows
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1),
    ),
    "merged": (  # 334 rows
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, 1),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, 2, 32, 2, "auto", -1, -1),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("bf16", 160, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 160, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, 1),
        ("bf16", 160, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 160, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, 1),
        ("bf16", 160, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 160, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 160, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 160, "causal", "bk", 0, 0, "tail", 0, 1, 4, 16, 1, "auto", -1, -1),
        ("bf16", 160, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 160, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 160, "causal", "bk", 1, 0, "tail", 0, 1, 4, 16, 1, "auto", -1, -1),
        ("bf16", 160, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 160, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 160, "plain", "bk", 0, 0, "tail", 0, 1, 4, 16, 1, "auto", -1, -1),
        ("bf16", 160, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 160, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 160, "plain", "bk", 1, 0, "tail", 0, 1, 4, 16, 1, "auto", -1, -1),
        ("bf16", 160, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 192, "bias", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, "auto", 0, -1),
        ("bf16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, 1),
        ("bf16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, 1),
        ("bf16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 192, "bias", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, "auto", 0, -1),
        ("bf16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 192, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 192, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 192, "causal", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 192, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 192, "causal", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("bf16", 192, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 192, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 192, "plain", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 192, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 192, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("bf16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 192, "plain", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("bf16", 224, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 224, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 224, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 224, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 224, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 224, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 224, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 224, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 224, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 224, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 224, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 224, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, 1),
        ("bf16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, 1),
        ("bf16", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 32, "bias", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, "auto", 0, -1),
        ("bf16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 32, "causal", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 32, "causal", "bk", 0, 0, "tail", 0, 1, 4, 16, 1, "auto", -1, -1),
        ("bf16", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 4, 16, 1, "auto", -1, -1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 32, "causal", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 32, "causal", "bk", 1, 0, "tail", 0, 1, 4, 16, 1, "auto", -1, -1),
        ("bf16", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 4, 16, 1, "auto", -1, -1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 32, "plain", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 32, "plain", "bk", 1, 0, "tail", 0, 1, 4, 16, 1, "auto", -1, -1),
        ("bf16", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, "auto", 0, -1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, "auto", 0, -1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 0, 1, 4, 16, 1, "auto", 0, -1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 0, 1, 4, 16, 1, "auto", -1, -1),
        ("bf16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, 1),
        ("bf16", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 96, "bias", "bk", 1, 0, "tail", 0, 1, 2, 16, 1, "auto", 0, -1),
        ("bf16", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("bf16", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("bf16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("bf16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 96, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 96, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 96, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 96, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("bf16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("bf16", 96, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("bf16", 96, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("bf16", 96, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("bf16", 96, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, 1),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 128, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 128, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, 1),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, 1),
        ("f16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 128, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 192, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 192, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 192, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 192, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 192, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 192, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 192, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 192, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 224, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 224, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 224, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 224, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 224, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 224, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 224, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 224, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 224, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 224, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 224, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 224, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 256, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 256, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 256, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 32, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 32, "bias", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 32, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 32, "bias", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 32, "causal", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("f16", 32, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 32, "causal", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 32, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 32, "causal", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 32, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 32, "plain", "bk", 1, 1, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 64, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 64, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 64, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", 0, -1),
        ("f16", 96, "bias", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", 0, -1),
        ("f16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("f16", 96, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 96, "causal", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 2, 16, 1, "auto", -1, -1),
        ("f16", 96, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "auto", -1, -1),
        ("f16", 96, "plain", "bk", 1, 0, "tail", 0, 1, -1, -1, -1, "lpt", -1, -1),
    ),
}
# fmt: on
# END GENERATED sdpa_bwd tables

# BEGIN GENERATED sdpa_bwd gfx11-generic tables
# Source: the sweep's pinned objects (tools/sdpa_bwd_tables_from_sweep.py).
# fmt: off
SDPA_BWD_GFX11_TABLES = {
    "prep": (  # 66 rows
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 48, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 48, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 80, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 80, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 16, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 16, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 192, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 48, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 48, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 80, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 80, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 128, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 16, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 16, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 160, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 192, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 224, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 256, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 48, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 48, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 64, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 80, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 80, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 96, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1),
    ),
    "dkdv": (  # 296 rows
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, 1, "auto", 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk", 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv", 1),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk", 1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv", 1),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, 1, "auto", 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk", 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv", 1),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk", 1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv", 1),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, 1, "auto", 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk", 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv", 1),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk", 1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv", 1),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, 1, "auto", 1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk", 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv", 1),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk", 1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv", 1),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
    ),
    "dq": (  # 244 rows
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "auto", 1),
        ("bf16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
    ),
    "dbias_reduce": (  # 3 rows
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1),
    ),
    "dsink_reduce": (  # 3 rows
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1),
    ),
}
# fmt: on
# END GENERATED sdpa_bwd gfx11-generic tables

# BEGIN GENERATED sdpa_bwd gfx12-generic tables
# Source: the sweep's pinned objects (tools/sdpa_bwd_tables_from_sweep.py).
# fmt: off
SDPA_BWD_GFX12_TABLES = {
    "prep": (  # 84 rows
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 320, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 320, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 384, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 384, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 448, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 448, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 48, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 48, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 512, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 512, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 80, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 80, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 16, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 16, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 192, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 320, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 320, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 384, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 384, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 448, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 448, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 48, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 48, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 512, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 512, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 80, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 80, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 128, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 16, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 16, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 160, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 192, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 224, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 256, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 48, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 48, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 512, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 512, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 64, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 80, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 80, "plain", "bk", 0, 1, "tail", 0, 1, 1),
        ("fp32", 96, "plain", "bk", 0, 1, "tail", 0, 1),
        ("fp32", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1),
    ),
    "dkdv": (  # 380 rows
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, 1, "auto", 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, 1),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk", 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv", 1),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk", 1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv", 1),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 320, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, 2, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 320, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, 2, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 320, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, 2, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 320, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, 2, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 320, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, 2, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 320, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, 2, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 384, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 384, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 384, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 384, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 384, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 384, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 448, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 448, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 448, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 448, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 448, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 448, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 48, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, 1, -1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, 1, "auto", 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, 1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk", 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv", 1),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "auto", 1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk", 1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv", 1),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dk"),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1, -1, "dv"),
        ("bf16", 80, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 80, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 80, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("bf16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, -1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, 1, "auto", 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, 1),
        ("f16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk", 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv", 1),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk", 1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv", 1),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 320, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, 2, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 320, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, 2, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 320, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, 2, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 320, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, 2, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 320, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, 2, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 320, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, 2, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 384, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 384, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 384, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 384, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 384, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 384, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 448, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 448, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 448, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 448, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 448, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 448, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, 3, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "derived", "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, 1, "auto", 1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, 1),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk", 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv", 1),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk", 1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv", 1),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dk"),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "dv"),
        ("f16", 80, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 80, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 80, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1, -1, "auto", 1),
        ("fp32", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
        ("fp32", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, -1),
    ),
    "dq": (  # 298 rows
        ("bf16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "auto", 1),
        ("bf16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 384, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 384, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 384, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 384, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 384, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 384, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", 0, -1, 1),
        ("bf16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", 0, -1, 1),
        ("bf16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", 0, -1, 1),
        ("bf16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", 0, -1, 1),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", 0, -1, 1),
        ("bf16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", 0, -1, 1),
        ("bf16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 80, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 80, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 80, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, 1),
        ("bf16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("f16", 128, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 128, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 384, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 384, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 384, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 384, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 384, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 384, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", 0, -1, -1),
        ("f16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", 0, -1, -1),
        ("f16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", 0, -1, -1),
        ("f16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", 0, -1, -1),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", 0, -1, -1),
        ("f16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 1, -1, "auto", -1, "auto", 0, -1, -1),
        ("f16", 64, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 64, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 80, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 80, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 80, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 3, -1, "auto", -1, "staged", -1, -1, -1),
        ("f16", 96, "bias", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 0, 0, "tail", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
    ),
    "dbias_reduce": (  # 3 rows
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1),
    ),
    "dsink_reduce": (  # 3 rows
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1),
    ),
}
# fmt: on
# END GENERATED sdpa_bwd gfx12-generic tables

# BEGIN GENERATED sdpa_bwd gfx942 tables
# Source: the sweep's pinned objects (tools/sdpa_bwd_tables_from_sweep.py).
# fmt: off
SDPA_BWD_GFX942_TABLES = {
    "prep": (  # 66 rows
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 48, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 48, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 512, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 512, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 80, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 80, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 16, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 16, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 192, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 48, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 48, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 512, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 512, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 80, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 80, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 160, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 192, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 224, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 512, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 512, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 96, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
    ),
    "dkdv": (  # 302 rows
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", 1, "auto", 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dk"),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dk", 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dv"),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dv", 1),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dk"),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dv"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dk"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dk", 1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dv"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dv", 1),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, 8, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, 8, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dk"),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, 8, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dv"),
        ("bf16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, 64, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", 1, "auto", 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dk"),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dk", 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dv"),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dv", 1),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dk"),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dv"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dk"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dk", 1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dv"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dv", 1),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dk"),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "dv"),
        ("bf16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", 1, "auto", 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dk"),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dk", 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dv"),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dv", 1),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dk"),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dv"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dk"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dk", 1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dv"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dv", 1),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dk"),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dv"),
        ("f16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", 1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", 1, "auto", 1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dk"),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dk", 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dv"),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dv", 1),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dk"),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dv"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dk"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dk", 1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dv"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dv", 1),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dk"),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "dv"),
        ("f16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("fp32", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "ds"),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "ds"),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "ds"),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "ds"),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "ds"),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "ds"),
        ("fp32", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "pw"),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "pw"),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "pw"),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "pw"),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "pw"),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "pw"),
        ("fp32", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
    ),
    "dq": (  # 236 rows
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "auto", 1),
        ("bf16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "causal", "bk", 0, 0, "tail", 0, 1, 4, -1, 32, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "plain", "bk", 0, 0, "tail", 0, 1, 4, -1, 32, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 0, "tail", 0, 1, 4, -1, 32, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 0, "tail", 0, 1, 4, -1, 32, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
    ),
    "dbias_reduce": (  # 3 rows
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1),
    ),
    "dsink_reduce": (  # 3 rows
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1),
    ),
    "merged": (  # 52 rows
        ("bf16", 128, "bias", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("f16", 128, "bias", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 128, "causal", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 128, "causal", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 128, "causal", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 64, "bias", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 64, "causal", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 64, "causal", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 4, -1),
    ),
}
# fmt: on
# END GENERATED sdpa_bwd gfx942 tables


# BEGIN GENERATED sdpa_bwd gfx90a tables
# Source: the sweep's pinned objects (tools/sdpa_bwd_tables_from_sweep.py).
# fmt: off
SDPA_BWD_GFX90A_TABLES = {
    "prep": (  # 66 rows
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 48, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 48, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 512, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 512, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 80, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 80, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 16, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 16, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 160, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 192, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 224, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 48, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 48, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 512, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 512, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 80, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 80, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 128, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 160, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 160, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 192, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 192, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 224, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 224, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 256, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 256, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 32, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 512, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 512, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 64, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
        ("fp32", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("fp32", 96, "plain", "bk", 0, 1, "tail", 0, 1, -1, 1),
    ),
    "dkdv": (  # 302 rows
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", 1, "auto", 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dk"),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dk", 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dv"),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dv", 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dk"),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dv"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dk"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dk", 1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dv"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dv", 1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dk"),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dv"),
        ("bf16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 32, "causal", "bk", 1, 1, "g1", 0, 1, 8, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 0, 1, 16, -1, -1, 1, 4, "auto", "auto", -1, 1, "auto"),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto"),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", 1, "auto", 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dk"),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dk", 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dv"),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dv", 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dk"),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dv"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dk"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dk", 1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dv"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dv", 1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "auto", -1, "auto", 1),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dk"),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest", -1, "dv"),
        ("bf16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("bf16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, 1, "head_fastest"),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", 1, "auto", 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dk"),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dk", 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dv"),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dv", 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dk"),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dv"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dk"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dk", 1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dv"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dv", 1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dk"),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dv"),
        ("f16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto"),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", 1, "auto", 1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", 1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dk"),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dk", 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dv"),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dv", 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dk"),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dv"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dk"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dk", 1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dv"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dv", 1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "auto", -1, "auto", 1),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dk"),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest", -1, "dv"),
        ("f16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("f16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", "auto", -1, -1, "head_fastest"),
        ("fp32", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "ds"),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "ds"),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "ds"),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "ds"),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "ds"),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "ds"),
        ("fp32", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "pw"),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "pw"),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "pw"),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "pw"),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "pw"),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", -1, "pw"),
        ("fp32", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 32, -1, -1, -1, -1),
        ("fp32", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1, -1, "auto", 1),
        ("fp32", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
        ("fp32", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, 16, -1, -1, -1, -1),
    ),
    "dq": (  # 241 rows
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "auto", 1),
        ("bf16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "causal", "bk", 0, 0, "tail", 0, 1, 4, -1, 32, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "plain", "bk", 0, 0, "tail", 0, 1, 4, -1, 32, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, 1, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1, -1, "dq"),
        ("bf16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("bf16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 16, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 16, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "auto", 1),
        ("f16", 16, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 0, "tail", 0, 1, 4, -1, 32, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 0, 1, "g1", 0, 1, 4, -1, 16, -1, -1, "auto", 2, "auto", -1, -1, -1),
        ("f16", 256, "plain", "bk", 1, 1, "g1", 0, 1, 4, -1, 16, -1, -1, "auto", 2, "auto", -1, -1, -1),
        ("f16", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 48, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, 0, "auto", -1, "auto", -1, -1, -1, 1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1, -1, "dq"),
        ("f16", 80, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 80, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("f16", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, -1, -1, -1, -1, "auto", -1, "auto", -1, -1, -1),
        ("fp32", 128, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 128, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 128, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 128, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 128, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 128, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 160, "bias", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 160, "bias", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 160, "causal", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 160, "causal", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 160, "plain", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 160, "plain", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 192, "bias", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 192, "bias", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 192, "causal", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 192, "causal", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 192, "plain", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 192, "plain", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 224, "bias", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 224, "bias", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 224, "causal", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 224, "causal", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 224, "plain", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 224, "plain", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "bias", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "causal", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 0, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 256, "plain", "bk", 1, 1, "g1", 0, 1, -1, 32, -1, -1, -1, -1, "auto"),
        ("fp32", 32, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 32, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 32, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 32, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 32, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 32, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 512, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 512, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 512, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 512, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 512, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 512, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 64, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 96, "bias", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 96, "bias", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 96, "causal", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 96, "causal", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 96, "plain", "bk", 0, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
        ("fp32", 96, "plain", "bk", 1, 1, "g1", 0, 1, -1, 16, -1, -1, -1, -1, "auto"),
    ),
    "dbias_reduce": (  # 3 rows
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1),
    ),
    "dsink_reduce": (  # 3 rows
        ("bf16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("f16", 32, "plain", "bk", 0, 0, "tail", 0, 1),
        ("fp32", 32, "plain", "bk", 0, 0, "tail", 0, 1),
    ),
    "merged": (  # 52 rows
        ("bf16", 128, "bias", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 128, "causal", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 64, "bias", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 64, "causal", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 2, 1),
        ("bf16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 4, 1),
        ("f16", 128, "bias", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 128, "causal", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 128, "causal", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 128, "causal", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 128, "plain", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 32, "causal", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 32, "plain", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 64, "bias", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 64, "causal", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 64, "causal", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 64, "causal", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 64, "plain", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 96, "causal", "bk", 0, 1, "tail", 0, 1, 4, -1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 1, -1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 2, -1),
        ("f16", 96, "plain", "bk", 0, 1, "tail", 0, 1, 4, -1),
    ),
}
# fmt: on
# END GENERATED sdpa_bwd gfx90a tables


def _sdpa_bwd_rdna_row(kind: str, arch: str, row: tuple) -> Instance:
    """The instance row of one RDNA-family table row, spelled as the gfx950 rows of the op are.

    The KMD of an op is one for every arch, so a row carries the fields of the gfx950 row, with ``-1`` (``"auto"``) where
    the field has no RDNA meaning, and the build fills the schedule and geometry fields the knob record resolves
    (``_sdpa_bwd_rdna_build.geometry_of``). A prep row's ``floor`` is the rung below its tile as a number (a ``g1`` floor would serve every rung from the graph's head dim
    up, not only the rung of its own). A bias dQ
    row stores dB (``store_db`` 1) unless its Spec says ``store_db=0``, reads the bias directly (``bias_stage`` ``"none"``: the
    bias is never staged) and names the standalone reduce kernel its companion object holds. A gfx942 or gfx90a row has no
    feature-knob column: ``bias_f32`` and ``u2`` read as unset.

    A gfx11-generic row's priority is ``PRIORITY_SPECIALIZED + 1 + 2 * ((256 - tile) // 16) + stores_no_db``: the smaller
    rung of the arch's ladder outranks the larger, so the default plan takes the smallest rung that covers the problem, and
    within a rung a bias dQ row that stores no dB (``store_db`` 0) outranks its dB-storing twin (131 down to 101 on the gfx11 rungs).
    A small-Sq row (a gfx11 tile-16 row whose query tile knob, ``block_q`` for dK/dV and ``block_m`` for dQ, is
    ``SDPA_BWD_GFX11_SMALL_SQ_BLOCK``) ranks ``SDPA_BWD_GFX11_SMALL_SQ_BOOST`` above the formula for its tile and ``store_db``, so it
    outranks every other tile-16 row and keeps the ``store_db`` 0/1 order of its twins.
    A gfx12-generic row's is ``PRIORITY_SPECIALIZED + 1 + 4 * ((256 - tile) // 16) + 2 * (padded == 0) + stores_no_db``: the
    exact twin (``padded`` 0) of a rung outranks its padded row and a padded row outranks the next rung's exact one (101 to 162 on
    the rungs 16 to 256, 85, 69, 53 and 37 on the wide rungs 320, 384, 448 and 512), so a bias graph without dB takes the exact
    dB-storing row over the padded ``store_db`` 0 row. No ties within an (op, dtype, class, dropout, store_db); ``_sdpa_bwd_instances``
    re-ranks a gfx942 or gfx90a row. The dBias reduce rows
    are the dQ op's companions and are no instance.
    """
    op = f"sdpa_bwd_{kind}"
    names = (
        SDPA_BWD_CDNA9_KNOBS if arch in SDPA_BWD_CDNA9_TARGETS else SDPA_BWD_GFX11_KNOBS
    )[kind]
    dtype, tile, cls, dform, dropout, padded, floor, hdv, hints, *perf = row
    pins = {**SDPA_BWD_FEATURE_KNOBS, **sdpa_bwd_perf_knobs(names, perf)}
    bias = cls == "bias"
    if kind == "prep" and floor == "tail":
        ladder = SDPA_BWD_GFX11_LADDER
        if arch == SDPA_BWD_GFX12_TARGET:
            ladder = (
                SDPA_BWD_GFX12_FP32_LADDER if dtype == "fp32" else SDPA_BWD_GFX12_LADDER
            )
        floor = str(max(r for r in (0, *ladder) if r < tile))
    common = {
        "head_dim": tile,
        "head_dim_v": hdv or tile,
        "causal": int(cls == "causal"),
        "has_bias": int(bias),
        "has_dropout": dropout,
        "padded": padded,
        "hints": hints,
        "floor": floor,
        "dform": dform,
    }
    if kind == "prep":
        knobs = {
            **common,
            "sink": 1 if pins.get("sink") == 1 else 0,
            **(
                {"vec_tail": pins["vec_tail"]} if pins.get("vec_tail", -1) != -1 else {}
            ),
        }
    elif kind == "dkdv":
        knobs = {
            **common,
            "num_waves": pins["num_waves"],
            "mfma_rows": -1,
            "dkv_shards": -1,
            "block_q": pins["block_q"],
            "waves_per_eu": pins["waves_per_eu"],
            "tight_registers": -1,
            "num_stream_buffers": -1,
            "gqa_pack": 0,
            "bias_f32": pins["bias_f32"],
            "u2": pins["u2"],
            **({"split_q": 1} if pins.get("split_q") == 1 else {}),
        }
    elif kind == "merged":
        knobs = {
            **common,
            "num_waves": pins["num_waves"],
            "mfma_rows": -1,
            "dkv_shards": -1,
            "role_order": "auto",
            "store_db": -1,
            "gqa_pack": 0,
            "reduce_symbol": SDPA_BWD_GFX11_REDUCE_SYMBOL[dtype] if bias else "",
        }
    else:
        store_db = (0 if pins["store_db"] == 0 else 1) if bias else -1
        knobs = {
            **common,
            "num_waves": pins["num_waves"],
            "block_m": pins["block_m"],
            "block_n": pins["block_n"],
            "mfma_rows": -1,
            "waves_per_eu": pins["waves_per_eu"],
            "store_db": store_db,
            "bias_stage": "none" if bias else "auto",
            "bias_f32": pins["bias_f32"],
            "u2": pins["u2"],
            "reduce_symbol": (
                SDPA_BWD_GFX11_REDUCE_SYMBOL["fp32" if pins["bias_f32"] == 1 else dtype]
                if bias and store_db
                else ""
            ),
            **({"split_kv": 1} if pins.get("split_kv") == 1 else {}),
        }
    return Instance(
        op=op,
        dtype=dtype,
        priority=PRIORITY_SPECIALIZED
        + 1
        + (
            4 * ((256 - tile) // 16) + 2 * (padded == 0)
            if arch == SDPA_BWD_GFX12_TARGET
            else 2 * ((256 - tile) // 16)
        )
        + (bias and knobs.get("store_db") == 0)
        + (
            SDPA_BWD_GFX11_SMALL_SQ_BOOST
            if arch == SDPA_BWD_GFX11_TARGET
            and tile == SDPA_BWD_GFX11_LADDER[0]
            and kind in SDPA_BWD_GFX11_SMALL_SQ_KNOB
            and knobs[SDPA_BWD_GFX11_SMALL_SQ_KNOB[kind]]
            == SDPA_BWD_GFX11_SMALL_SQ_BLOCK
            else 0
        )
        + (4096 if knobs.get("split_q") == 1 or knobs.get("split_kv") == 1 else 0),
        knobs=knobs,
    )


# The tiles of the 16-bit ladder (``_sdpa_bwd_spec.LADDER``, held equal by ``tests/test_sdpa_bwd_spec.py``); fp32 skips 384.
SDPA_BWD_TILE_RUNGS = (32, 64, 96, 128, 160, 192, 224, 256, 384, 512)
# Tighter floor ranks above looser: tail (e.g. 224) > explicit numeric floor (e.g. 120) > g1 (16).
SDPA_BWD_FLOOR_RANK = {"g1": 0, "120": 1, "tail": 2}


def _sdpa_bwd_split_priority(
    tile: int,
    padded: int,
    floor: str,
    dform: str,
    stores_no_db: bool,
    policy_default: bool,
    fp32_geom_pref: bool = False,
    split_q: bool = False,
) -> int:
    """The priority of a gfx950 split row: its place in the lexicographic key, as gfx11's rung proximity is.

    The key, most significant first: padded 0 before 1; the smaller tile (the exact one when the graph's head dim is a rung,
    else the nearest covering rung); the tighter floor (``tail`` before numeric floor before ``g1``); baked dropout
    (``bk``) before runtime (``rt``); a bias row that stores no dB (``store_db`` 0) before its dB-storing twin; a
    policy-default row before a knob-carrying one. The worst key maps to ``PRIORITY_SPECIALIZED``; every other
    key is one distinct step above it, so two rows tie only when their keys are equal.
    """
    if floor not in SDPA_BWD_FLOOR_RANK:
        raise ValueError(f"sdpa_bwd split row floor {floor!r} has no ranking")
    code = 1 - padded
    code = code * len(SDPA_BWD_TILE_RUNGS) + (
        len(SDPA_BWD_TILE_RUNGS) - 1 - SDPA_BWD_TILE_RUNGS.index(tile)
    )
    code = code * len(SDPA_BWD_FLOOR_RANK) + SDPA_BWD_FLOOR_RANK[floor]
    code = code * 2 + (dform == "bk")
    code = code * 2 + bool(stores_no_db)
    code = code * 2 + bool(policy_default)
    code = code * 2 + bool(fp32_geom_pref)
    return PRIORITY_SPECIALIZED + code + (4096 if split_q else 0)


def _sdpa_bwd_cdna_row(kind: str, row: tuple, nondeterministic: frozenset) -> Instance:
    """The instance row of one CDNA-family table row (gfx950, or the fp32 rows of gfx942 and gfx90a).

    A row of a split kind (``SDPA_BWD_POLICY_KINDS``) ranks by ``_sdpa_bwd_split_priority``; it is a policy-default row when it sets no
    perf knob and is not in @p nondeterministic (gfx950's nondeterministic hashes). That is gfx950's rule; the rows of gfx942 and gfx90a
    are re-ranked by rung (``_sdpa_bwd_instances``).
    """
    op = f"sdpa_bwd_{kind}"
    names = SDPA_BWD_KNOBS[kind]
    dtype, tile, cls, dform, dropout, padded, floor, hdv, hints, *perf = row
    perf_knobs = sdpa_bwd_perf_knobs(names, perf)
    instance = Instance(
        op=op,
        dtype=dtype,
        priority=PRIORITY_SPECIALIZED,
        knobs={
            "head_dim": tile,
            "head_dim_v": hdv or tile,
            "causal": int(cls == "causal"),
            "has_bias": int(cls == "bias"),
            "has_dropout": dropout,
            "padded": padded,
            "hints": hints,
            "floor": floor,
            "dform": dform,
            # A row that leaves ``vec_tail`` unset does not spell it: the KMD default is its unset value.
            **{
                name: value
                for name, value in perf_knobs.items()
                if (name, value)
                not in (
                    ("vec_tail", -1),
                    ("split_q", -1),
                    ("split_kv", -1),
                    ("schedule", "auto"),
                )
            },
            **(
                {
                    "reduce_symbol": (
                        SDPA_BWD_REDUCE_SYMBOL[
                            "fp32" if perf_knobs.get("bias_f32") == 1 else dtype
                        ]
                        if cls == "bias" and perf_knobs.get("store_db") != 0
                        else ""
                    )
                }
                if kind in SDPA_BWD_REDUCE_KINDS
                else {}
            ),
        },
    )
    if (
        kind == "merged"
        and cls == "bias"
        and dropout
        and perf_knobs.get("store_db") != 0
        and (dtype, tile) in SDPA_BWD_MERGED_DB_DROPOUT_BELOW
    ):
        instance = replace(instance, priority=PRIORITY_SPECIALIZED - 1)
    if kind in SDPA_BWD_POLICY_KINDS:
        policy_default = (
            all(v in (-1, "auto") for v in perf_knobs.values())
            and _sdpa_bwd_spec_hash(
                kind,
                (dtype, tile, cls, dform, dropout, padded, floor, hdv, hints),
                perf_knobs,
            )
            not in nondeterministic
        )
        fp32_geom_pref = False
        if dtype == "fp32":
            if kind == "dkdv":
                fp32_geom_pref = perf_knobs.get("block_q") == 32
            elif kind == "dq":
                fp32_geom_pref = (tile == 32 and perf_knobs.get("block_m") == 16) or (
                    tile == 64 and perf_knobs.get("block_m") == 32
                )
        instance = replace(
            instance,
            priority=_sdpa_bwd_split_priority(
                tile,
                padded,
                floor,
                dform,
                cls == "bias" and perf_knobs.get("store_db") == 0,
                policy_default,
                fp32_geom_pref,
                perf_knobs.get("split_q") == 1,
            ),
        )
    return instance


def _sdpa_bwd_row_is_cdna(arch: str, dtype: str, kind: str | None = None) -> bool:
    """``_sdpa_bwd_spec.family(arch, dtype, kind) == "cdna"``, spelled here because importing the Spec module would make it an input of every op
    (``tests/test_sdpa_bwd_spec.py`` holds the two equal)."""
    return (
        arch == SDPA_BWD_TARGET
        or kind == "dsink_reduce"
        or (
            arch in SDPA_BWD_CDNA9_TARGETS
            and dtype == "fp32"
            and kind != "dbias_reduce"
        )
    )


def _sdpa_bwd_tables(arch: str) -> dict | None:
    """The generated table of @p arch (none: the arch has no SDPA backward content)."""
    return {
        SDPA_BWD_TARGET: SDPA_BWD_TABLES,
        SDPA_BWD_GFX11_TARGET: SDPA_BWD_GFX11_TABLES,
        SDPA_BWD_GFX12_TARGET: SDPA_BWD_GFX12_TABLES,
        "gfx942": SDPA_BWD_GFX942_TABLES,
        "gfx90a": SDPA_BWD_GFX90A_TABLES,
    }.get(arch)


GFX1250_BWD_FP16_TRANSPOSE_POLICY = 20
GFX1250_BWD_LONG_PLAIN_D128_DQ_POLICY = 61
GFX1250_BWD_LONG_PLAIN_D128_RING_POLICY = 62
GFX1250_BWD_EXACT_BIAS_POLICY = 63
GFX1250_BWD_SPLIT_Q_POLICY = 64
GFX1250_BWD_SPLIT_Q_F16_POLICY = 65
GFX1250_BWD_SPLIT_Q_SPLITS = 4
GFX1250_BWD_SPLIT_Q_MERGE = "c2_runtime_bf16_merge"
GFX1250_BWD_SPLIT_Q_F16_MERGE = "c2_runtime_f16_merge"
GFX1250_BWD_D64_DQ_TDM_POLICY = 21
GFX1250_BWD_D64_DKDV_TDM_SHORT_POLICY = 22
GFX1250_BWD_D64_DKDV_TDM_LONG_POLICY = 23
GFX1250_BWD_D128_DQ_TDM_POLICY = 24
GFX1250_BWD_D128_NARROW_DKDV_POLICY = 25
GFX1250_BWD_D256_DQ_WIDE_POLICY = 26
GFX1250_BWD_D256_DKDV_Q16_POLICY = 27
GFX1250_BWD_D128_CAUSAL_INTERVAL_POLICY = 28
GFX1250_BWD_FP16_DKDV_LOW_VGPR_POLICY = 29
GFX1250_BWD_FP16_D256_PAIRED_RELAY_POLICY = 30
GFX1250_BWD_FP16_D64_RELAY_POLICY = 31
GFX1250_BWD_BF16_D64_TDM_POLICY = 32
GFX1250_BWD_BF16_D64_DQ_SYNC_POLICY = 33
GFX1250_BWD_D32_PAIRED_TDM_POLICY = 34
GFX1250_BWD_BF16_PLAIN_TRANSPOSE_POLICY = 35
GFX1250_BWD_D256_PINNED_PRODUCER_POLICY = 36
GFX1250_BWD_D128_HEAD_PACKED_POLICY = 37
GFX1250_BWD_D128_HEAD_PACKED8_POLICY = 38
GFX1250_BWD_D128_Q64_DKDV_POLICY = 39
# (policy, exact-length donor policy, number of partials).
GFX1250_BWD_D64_MQA_SCHEDULES = (
    (40, 5007, 4),
    (41, 5028, 4),
    (42, 5007, 8),
    (43, 5028, 8),
    (44, 5007, 2),
    (45, 5028, 2),
)
GFX1250_BWD_D64_MQA_SPLITS = {
    policy: splits for policy, _, splits in GFX1250_BWD_D64_MQA_SCHEDULES
}
GFX1250_BWD_D64_MQA_MERGES = {
    policy: f"c{splits}_d64_merge"
    for policy, splits in GFX1250_BWD_D64_MQA_SPLITS.items()
}
GFX1250_BWD_D64_MQA_SHORT_DQ_POLICY = 46
GFX1250_BWD_FP16_D256_MQA_C1_POLICY = 47
GFX1250_BWD_FP16_D256_MQA_C4_POLICY = 48
GFX1250_BWD_FP16_D256_MQA_C8_POLICY = 49
GFX1250_BWD_FP16_D256_MQA_DQ_POLICY = 50
GFX1250_BWD_BF16_D256_MQA_DKDV_POLICY = 51
GFX1250_BWD_BF16_D256_MQA_DQ_POLICY = 52
GFX1250_BWD_FP16_D256_MQA_MERGES = {
    GFX1250_BWD_FP16_D256_MQA_C4_POLICY: "c4_d256_f16_merge",
    GFX1250_BWD_FP16_D256_MQA_C8_POLICY: "c8_d256_f16_merge",
}
GFX1250_BWD_D256_MQA_SCHEDULES = {
    "dkdv": (
        (GFX1250_BWD_FP16_D256_MQA_C1_POLICY, "f16", 1),
        *((policy, "f16", 1) for policy in GFX1250_BWD_FP16_D256_MQA_MERGES),
        (GFX1250_BWD_BF16_D256_MQA_DKDV_POLICY, "bf16", 0),
    ),
    "dq": (
        (GFX1250_BWD_FP16_D256_MQA_DQ_POLICY, "f16", 1),
        (GFX1250_BWD_BF16_D256_MQA_DQ_POLICY, "bf16", 0),
    ),
}
# Policy: (operand type, WMMA rung, physical head width, causal).
GFX1250_BWD_DIRECT_SCHEDULES = {
    53: ("f16", 64, 59, 0),
    54: ("bf16", 128, 111, 1),
    55: ("f16", 256, 203, 0),
}
GFX1250_BWD_D128_TDM_RING_POLICY = 56
GFX1250_BWD_D192_MIXED_DQ_POLICY = 57
GFX1250_BWD_FP16_D128_RING_DONORS = {
    58: GFX1250_BWD_FP16_TRANSPOSE_POLICY,
    59: GFX1250_BWD_FP16_DKDV_LOW_VGPR_POLICY,
}

GFX1250_BWD_FP32_WMMA = {1102: 32, 1100: 64, 1101: 128, 1103: 256}
GFX1250_BWD_FP32_BIAS_WMMA = {1121: 64, 1122: 128}
GFX1250_BWD_FP32_BIAS_MERGE = "c2_runtime_fp32_merge"
GFX1250_BWD_FP32_HEAD_MERGES = {
    1103: "c5_d203_fp32_merge",
    1121: GFX1250_BWD_FP32_BIAS_MERGE,
    1122: GFX1250_BWD_FP32_BIAS_MERGE,
}
GFX1250_BWD_FP32_RUNTIME_WMMA = {1110: 32, 1111: 64, 1112: 128, 1113: 256}


# Exact head-width objects can still consume per-batch sequence lengths.
GFX1250_BWD_LENGTH_MASK_SCHEDULES = (
    (5001, "f16", 128, 1, (4, 64, 32)),
    (5002, "f16", 128, 0, (4, 64, 32)),
    (5005, "bf16", 128, 1, (4, 64, 32)),
    (5007, "bf16", 64, 0, (4, 32, 64)),
    (5013, "f16", 128, 0, (8, 32, 64)),
    (5026, "bf16", 128, 0, (8, 32, 64)),
    (5028, "bf16", 64, 1, (4, 32, 64)),
)


_GFX1250_BWD_RUNGS = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256)
GFX1250_BWD_GRIDS = {
    "prep": "qblocks_by_heads_by_seqs",
    "dkdv": "kvblocks_by_kheads_by_seqs",
    "dq": "qheads_by_qblocks_by_seqs",
    "dv": "kvblocks_by_vheads_by_seqs",
}


def _gfx1250_bwd_shapes(kind: str, paired_features: bool):
    if kind == "prep":
        yield "plain", 0, -1, "auto", -1
        return
    for cls in ("bias", "causal", "plain"):
        for dropout in (0, 1):
            yield cls, dropout, -1, "auto", 1 if cls == "bias" else -1
            if not paired_features:
                continue
            if cls == "bias":
                yield cls, dropout, 1, "auto", 1
                if kind == "dq":
                    yield cls, dropout, 1, "auto", 0
            elif kind == "dkdv":
                yield cls, dropout, -1, "dk", -1
                yield cls, dropout, -1, "dv", -1
            else:
                yield cls, dropout, -1, "dq", -1


def _gfx1250_bwd_base_instances(kind: str) -> list[Instance]:
    """Qualified padded catalog; keep lexical rung order for stable packing."""
    instances = []
    floor_by_tile = dict(
        zip(_GFX1250_BWD_RUNGS, (0, *_GFX1250_BWD_RUNGS[:-1]), strict=True)
    )
    for dtype in (*DTYPES, "fp32"):
        for tile in sorted(_GFX1250_BWD_RUNGS, key=str):
            priority = PRIORITY_SPECIALIZED + 1 + 2 * ((256 - tile) // 16)
            paired_features = dtype in DTYPES and tile in (64, 128)
            for cls, dropout, bias_f32, u2, store_db in _gfx1250_bwd_shapes(
                kind, paired_features
            ):
                bias = cls == "bias"
                knobs = dict(
                    head_dim=tile,
                    head_dim_v=tile,
                    causal=int(cls == "causal"),
                    has_bias=int(bias),
                    has_dropout=dropout,
                    padded=1,
                    hints=1,
                    floor=str(floor_by_tile[tile]) if kind == "prep" else "g1",
                    dform="bk",
                )
                if kind == "prep":
                    knobs.update(sink=0)
                elif kind == "dkdv":
                    if dtype == "fp32":
                        waves = 8 if tile >= 192 else 4
                        block_q, block_kv = (16 if 96 <= tile <= 160 else 32), 16
                    else:
                        waves = 4 if tile <= 64 else 8 if tile <= 128 else 16
                        block_q = 32 if tile in (16, 32, 80) else 16
                        block_kv = 128 if tile == 80 else 64
                    knobs.update(
                        num_waves=waves,
                        mfma_rows=-1,
                        dkv_shards=-1,
                        block_q=block_q,
                        waves_per_eu=-1,
                        tight_registers=-1,
                        num_stream_buffers=-1,
                        gqa_pack=0,
                        bias_f32=bias_f32,
                        u2=u2,
                        block_threads=32 * waves,
                        block_kv=block_kv,
                    )
                else:
                    if dtype == "fp32":
                        waves = 8 if tile >= 224 else 4
                        block_m, block_n, wpe = (32 if tile <= 96 else 16), 16, -1
                    else:
                        waves = 16 if tile == 16 or tile >= 192 else 8
                        block_m = (
                            256
                            if tile == 16
                            else 64 if tile in (128, 160, 256) else 128
                        )
                        block_n, wpe = (32 if tile <= 96 else 16), 2
                    # Saved split plans use these historical ELF entry names.
                    reduce_symbol = (
                        "fmha_bwd_dbias_reduce_f32_gfx11_kernel_0"
                        if dtype == "fp32" or bias_f32 == 1
                        else "fmha_bwd_dbias_reduce_gfx11_kernel_0"
                    )
                    knobs.update(
                        num_waves=waves,
                        block_m=block_m,
                        block_n=block_n,
                        mfma_rows=-1,
                        waves_per_eu=wpe,
                        store_db=store_db,
                        bias_stage="none" if bias else "auto",
                        bias_f32=bias_f32,
                        u2=u2,
                        reduce_symbol=reduce_symbol if store_db == 1 else "",
                        block_threads=32 * waves,
                        bias_stage_resolved="direct" if bias else "na",
                    )
                knobs["grid"] = GFX1250_BWD_GRIDS["dv" if u2 == "dv" else kind]
                instances.append(
                    Instance(
                        f"sdpa_bwd_{kind}", dtype, priority + (store_db == 0), knobs
                    )
                )
    for tile, prep_floor in ((320, "256"), (384, "320")):
        priority = PRIORITY_SPECIALIZED + 1 + 2 * ((256 - tile) // 16)
        instances.extend(
            replace(
                instance,
                priority=priority,
                knobs={
                    **instance.knobs,
                    "head_dim": tile,
                    "head_dim_v": tile,
                    "floor": prep_floor if kind == "prep" else "g1",
                    **({"block_kv": 32} if kind == "dkdv" else {}),
                },
            )
            for instance in tuple(instances)
            if instance.dtype in DTYPES and instance.knobs["head_dim"] == 256
        )
    return instances


def _sdpa_bwd_gfx1250_instances(kind: str) -> list[Instance]:
    """Concrete padded ladder and qualified problem-specific schedules."""
    if kind not in ("prep", "dkdv", "dq"):
        return []
    instances = _gfx1250_bwd_base_instances(kind)
    # The corpus has plain/causal widths above 384. Use the 256 schedule
    # at a 512 capacity; the generator checks actual LDS and launch geometry.
    priority_512 = PRIORITY_SPECIALIZED + 1 + 2 * ((256 - 512) // 16)
    instances.extend(
        replace(
            instance,
            priority=priority_512,
            knobs={
                **instance.knobs,
                "head_dim": 512,
                "head_dim_v": 512,
                "floor": "256" if instance.dtype == "fp32" else "384",
            },
        )
        for instance in tuple(instances)
        if instance.knobs["head_dim"] == 256
        and not instance.knobs["has_bias"]
        and not instance.knobs["has_dropout"]
    )
    if kind in ("dkdv", "dq"):
        anchor = next(
            instance
            for instance in instances
            if instance.dtype == "bf16"
            and instance.knobs["head_dim"] == 128
            and instance.knobs["causal"] == 1
            and not instance.knobs["has_bias"]
            and not instance.knobs["has_dropout"]
            and instance.knobs["floor"] == "g1"
        )
        geometry = (
            dict(block_q=32, block_kv=64)
            if kind == "dkdv"
            else dict(block_m=64, block_n=32)
        )
        instances.append(
            replace(
                anchor,
                priority=max(instance.priority for instance in instances) + 1,
                knobs=anchor.knobs
                | geometry
                | dict(padded=0, floor="tail", bwd_policy=1),
            )
        )
        long_row = instances[-1]
        instances.append(
            replace(
                long_row,
                priority=long_row.priority + 1,
                knobs=long_row.knobs | {"bwd_policy": 3},
            )
        )
        if kind == "dkdv":
            instances.append(
                replace(
                    long_row,
                    knobs=long_row.knobs
                    | dict(
                        num_waves=4,
                        block_threads=128,
                        block_kv=32,
                        bwd_policy=GFX1250_BWD_D128_NARROW_DKDV_POLICY,
                    ),
                )
            )
            instances.append(
                replace(
                    long_row,
                    priority=long_row.priority + 2,
                    knobs=long_row.knobs | {"bwd_policy": 2},
                )
            )
            for policy in (6, 7):
                instances.append(
                    replace(
                        long_row,
                        priority=long_row.priority + policy - 3,
                        knobs=long_row.knobs | {"bwd_policy": policy},
                    )
                )
            instances.append(
                replace(
                    long_row,
                    priority=long_row.priority + 1,
                    knobs=long_row.knobs | {"bwd_policy": 9},
                )
            )
        if kind == "dq":
            instances.append(
                replace(
                    long_row,
                    priority=long_row.priority + 2,
                    knobs=long_row.knobs
                    | dict(num_waves=4, block_threads=128, bwd_policy=4),
                )
            )
            wide = next(
                row
                for row in instances
                if row.dtype == "bf16"
                and row.knobs["head_dim"] == 256
                and row.knobs["causal"]
                and row.knobs["floor"] == "g1"
                and not row.knobs["has_bias"]
                and not row.knobs["has_dropout"]
            )
            instances.append(
                replace(
                    wide,
                    priority=max(row.priority for row in instances) + 1,
                    knobs=wide.knobs
                    | dict(
                        padded=0,
                        floor="tail",
                        block_m=32,
                        block_n=16,
                        num_waves=4,
                        block_threads=128,
                        bwd_policy=16,
                    ),
                )
            )
            instances.append(
                replace(
                    wide,
                    priority=instances[-1].priority,
                    knobs=wide.knobs
                    | dict(
                        padded=0,
                        floor="tail",
                        block_m=64,
                        block_n=16,
                        num_waves=16,
                        block_threads=512,
                        bwd_policy=GFX1250_BWD_D256_DQ_WIDE_POLICY,
                    ),
                )
            )
            wide_plain = next(
                row
                for row in instances
                if row.dtype == "bf16"
                and row.knobs["head_dim"] == 256
                and not row.knobs["causal"]
                and row.knobs["floor"] == "g1"
                and not row.knobs["has_bias"]
                and not row.knobs["has_dropout"]
            )
            instances.append(
                replace(
                    wide_plain,
                    priority=max(row.priority for row in instances) + 1,
                    knobs=wide_plain.knobs
                    | dict(
                        padded=0,
                        floor="tail",
                        block_m=32,
                        block_n=16,
                        num_waves=4,
                        block_threads=128,
                        bwd_policy=16,
                    ),
                )
            )
        else:
            for causal in (0, 1):
                mixed = next(
                    row
                    for row in instances
                    if row.dtype == "bf16"
                    and row.knobs["head_dim"] == 192
                    and row.knobs["causal"] == causal
                    and row.knobs["floor"] == "g1"
                    and not row.knobs["has_bias"]
                    and not row.knobs["has_dropout"]
                )
                instances.append(
                    replace(
                        mixed,
                        priority=max(row.priority for row in instances) + 1,
                        knobs=mixed.knobs
                        | dict(
                            head_dim_v=128,
                            num_waves=4,
                            block_threads=128,
                            block_q=32,
                            block_kv=64,
                            bwd_policy=5,
                        ),
                    )
                )
            wide = next(
                row
                for row in instances
                if row.dtype == "bf16"
                and row.knobs["head_dim"] == 256
                and row.knobs["causal"] == 1
                and row.knobs["floor"] == "g1"
                and not row.knobs["has_dropout"]
                and not row.knobs["has_bias"]
            )
            instances.append(
                replace(
                    wide,
                    priority=max(row.priority for row in instances) + 1,
                    knobs=wide.knobs
                    | dict(
                        padded=0,
                        floor="tail",
                        num_waves=4,
                        block_threads=128,
                        block_q=32,
                        block_kv=16,
                        bwd_policy=8,
                    ),
                )
            )
            instances.append(
                replace(
                    instances[-1],
                    knobs=instances[-1].knobs | {"bwd_policy": 19},
                )
            )
            instances.append(
                replace(
                    instances[-1],
                    knobs=instances[-1].knobs
                    | dict(
                        num_waves=16,
                        block_threads=512,
                        block_q=16,
                        block_kv=64,
                        bwd_policy=GFX1250_BWD_D256_DKDV_Q16_POLICY,
                    ),
                )
            )
            wide_plain = next(
                row
                for row in instances
                if row.dtype == "bf16"
                and row.knobs["head_dim"] == 256
                and row.knobs["causal"] == 0
                and row.knobs["floor"] == "g1"
                and not row.knobs["has_dropout"]
                and not row.knobs["has_bias"]
            )
            instances.append(
                replace(
                    wide_plain,
                    priority=max(row.priority for row in instances) + 1,
                    knobs=wide_plain.knobs
                    | dict(
                        padded=0,
                        floor="tail",
                        num_waves=4,
                        block_threads=128,
                        block_q=32,
                        block_kv=16,
                        bwd_policy=8,
                    ),
                )
            )
            for causal in (0, 1):
                wide_fp16 = next(
                    row
                    for row in instances
                    if row.dtype == "f16"
                    and row.knobs["head_dim"] == 256
                    and row.knobs["causal"] == causal
                    and row.knobs["floor"] == "g1"
                    and not row.knobs["has_dropout"]
                    and not row.knobs["has_bias"]
                )
                instances.append(
                    replace(
                        wide_fp16,
                        priority=max(row.priority for row in instances) + 1,
                        knobs=wide_fp16.knobs
                        | dict(
                            padded=0,
                            floor="tail",
                            num_waves=4,
                            block_threads=128,
                            block_q=32,
                            block_kv=16,
                            bwd_policy=GFX1250_BWD_FP16_D256_PAIRED_RELAY_POLICY,
                        ),
                    )
                )
        plain = next(
            row
            for row in instances
            if row.dtype == "bf16"
            and row.knobs["head_dim"] == 128
            and row.knobs["floor"] == "g1"
            and not row.knobs["causal"]
            and not row.knobs["has_bias"]
            and not row.knobs["has_dropout"]
        )
        exact = (
            dict(block_q=32, block_kv=64, num_waves=8, block_threads=256)
            if kind == "dkdv"
            else dict(block_m=64, block_n=32, num_waves=4, block_threads=128)
        )
        instances.append(
            replace(
                plain,
                priority=max(row.priority for row in instances) + 1,
                knobs=plain.knobs | exact | dict(padded=0, floor="tail", bwd_policy=13),
            )
        )
        instances.append(
            replace(
                anchor,
                priority=max(row.priority for row in instances) + 1,
                knobs=anchor.knobs
                | exact
                | dict(padded=0, floor="tail", bwd_policy=15),
            )
        )
        if kind == "dkdv":
            for row, policy in ((plain, 17), (anchor, 18)):
                instances.append(
                    replace(
                        row,
                        priority=max(incumbent.priority for incumbent in instances) + 1,
                        knobs=row.knobs
                        | exact
                        | dict(padded=0, floor="tail", bwd_policy=policy),
                    )
                )
            instances.append(
                replace(
                    instances[-1],
                    priority=instances[-1].priority + 1,
                    knobs=instances[-1].knobs
                    | {"bwd_policy": GFX1250_BWD_D128_CAUSAL_INTERVAL_POLICY},
                )
            )
        else:
            for row in (plain, anchor):
                instances.append(
                    replace(
                        row,
                        priority=max(incumbent.priority for incumbent in instances) + 1,
                        knobs=row.knobs
                        | exact
                        | dict(
                            padded=0,
                            floor="tail",
                            bwd_policy=GFX1250_BWD_D128_DQ_TDM_POLICY,
                        ),
                    )
                )
        fp16_transpose = (
            dict(block_q=32, block_kv=64, num_waves=8, block_threads=256)
            if kind == "dkdv"
            else dict(block_m=64, block_n=32, num_waves=8, block_threads=256)
        )
        for causal in (0, 1):
            base = next(
                row
                for row in instances
                if row.dtype == "f16"
                and row.knobs["head_dim"] == 128
                and row.knobs["floor"] == "g1"
                and row.knobs["causal"] == causal
                and not any(row.knobs[k] for k in ("has_bias", "has_dropout"))
            )
            instances.append(
                replace(
                    base,
                    priority=max(row.priority for row in instances) + 1,
                    knobs=base.knobs
                    | fp16_transpose
                    | dict(
                        padded=0,
                        floor="tail",
                        bwd_policy=GFX1250_BWD_FP16_TRANSPOSE_POLICY,
                    ),
                )
            )
            if kind == "dkdv" and causal:
                instances.append(
                    replace(
                        instances[-1],
                        priority=instances[-1].priority + 1,
                        knobs=instances[-1].knobs
                        | {"bwd_policy": GFX1250_BWD_FP16_DKDV_LOW_VGPR_POLICY},
                    )
                )
        if kind == "dq":
            for causal in (0, 1):
                base = next(
                    row
                    for row in instances
                    if row.dtype == "bf16"
                    and row.knobs["head_dim"] == 64
                    and row.knobs["floor"] == "g1"
                    and row.knobs["causal"] == causal
                    and not any(row.knobs[k] for k in ("has_bias", "has_dropout"))
                )
                instances.append(
                    replace(
                        base,
                        priority=max(row.priority for row in instances) + 1,
                        knobs=base.knobs
                        | dict(
                            padded=0,
                            floor="tail",
                            block_m=64,
                            block_n=32,
                            num_waves=4,
                            block_threads=128,
                            bwd_policy=GFX1250_BWD_D64_DQ_TDM_POLICY,
                        ),
                    )
                )
        else:
            for policy, waves, block_q, causal in (
                (GFX1250_BWD_D64_DKDV_TDM_SHORT_POLICY, 2, 64, 0),
                (GFX1250_BWD_D64_DKDV_TDM_SHORT_POLICY, 2, 64, 1),
                (GFX1250_BWD_D64_DKDV_TDM_LONG_POLICY, 4, 32, 1),
            ):
                base = next(
                    row
                    for row in instances
                    if row.dtype == "bf16"
                    and row.knobs["head_dim"] == 64
                    and row.knobs["floor"] == "g1"
                    and row.knobs["causal"] == causal
                    and not any(row.knobs[k] for k in ("has_bias", "has_dropout"))
                )
                instances.append(
                    replace(
                        base,
                        priority=max(row.priority for row in instances) + 1,
                        knobs=base.knobs
                        | dict(
                            padded=0,
                            floor="tail",
                            block_q=block_q,
                            block_kv=waves * 16,
                            num_waves=waves,
                            block_threads=waves * 32,
                            bwd_policy=policy,
                        ),
                    )
                )
        for policy, dtype, width, causal, geometry in GFX1250_BWD_LENGTH_MASK_SCHEDULES:
            waves, block_q, block_kv = geometry
            if kind == "dq" and policy == 5013:
                continue  # It uses the dQ from schedule 5002.
            base = next(
                row
                for row in instances
                if row.dtype == dtype
                and row.knobs["head_dim"] == width
                and row.knobs["padded"] == 1
                and row.knobs["floor"] == "g1"
                and row.knobs["causal"] == causal
                and not any(row.knobs[k] for k in ("has_bias", "has_dropout"))
            )
            if kind == "dkdv":
                tile = dict(
                    num_waves=waves,
                    block_threads=32 * waves,
                    block_q=block_q,
                    block_kv=block_kv,
                )
            else:
                tile = dict(
                    num_waves=8,
                    block_threads=256,
                    block_m=128 if width == 64 else 64,
                    block_n=32,
                )
            instances.append(
                replace(
                    base,
                    priority=max(row.priority for row in instances) + 1,
                    knobs=base.knobs
                    | tile
                    | dict(padded=0, floor="tail", bwd_policy=policy),
                )
            )
        if kind == "dkdv":
            base = next(
                row
                for row in instances
                if row.dtype == "bf16"
                and row.knobs["head_dim"] == 256
                and row.knobs["floor"] == "g1"
                and not any(row.knobs[k] for k in ("causal", "has_bias", "has_dropout"))
            )
            instances.append(
                replace(
                    base,
                    priority=max(row.priority for row in instances) + 1,
                    knobs=base.knobs
                    | dict(
                        num_waves=8,
                        block_threads=256,
                        block_q=16,
                        block_kv=32,
                        bwd_policy=6005,
                    ),
                )
            )
        for width, policy in ((32, 1002), (64, 1000), (128, 1001)):
            base = next(
                row
                for row in instances
                if row.dtype == "fp32"
                and row.knobs["head_dim"] == width
                and row.knobs["floor"] == "g1"
                and not any(row.knobs[k] for k in ("causal", "has_bias", "has_dropout"))
            )
            tile = (
                dict(block_q=32, block_kv=32)
                if kind == "dkdv"
                else dict(block_m=32, block_n=16 if width == 128 else 32)
            )
            instances.append(
                replace(
                    base,
                    priority=max(row.priority for row in instances) + 1,
                    knobs=base.knobs
                    | tile
                    | dict(
                        padded=0,
                        floor="tail",
                        num_waves=2,
                        block_threads=64,
                        bwd_policy=policy,
                    ),
                )
            )
            wmma = instances[-1]
            instances.append(
                replace(
                    wmma,
                    knobs=wmma.knobs | {"bwd_policy": policy + 10},
                )
            )
    if kind in ("dkdv", "dq"):
        for causal in (0, 1):
            for dtype in ("f16", "bf16"):
                if kind == "dq" and dtype == "bf16" and causal:
                    continue  # The existing D64 dQ TDM row covers causal.
                base = next(
                    row
                    for row in instances
                    if row.dtype == dtype
                    and row.knobs["head_dim"] == 64
                    and row.knobs["floor"] == "g1"
                    and row.knobs["causal"] == causal
                    and not any(row.knobs[k] for k in ("has_bias", "has_dropout"))
                )
                waves = 8 if kind == "dkdv" and dtype == "f16" else 4
                geometry = (
                    dict(block_q=32, block_kv=64)
                    if kind == "dkdv"
                    else dict(block_m=64, block_n=32, waves_per_eu=2)
                )
                policy = (
                    GFX1250_BWD_FP16_D64_RELAY_POLICY
                    if dtype == "f16"
                    else (
                        GFX1250_BWD_BF16_D64_TDM_POLICY
                        if kind == "dkdv"
                        else GFX1250_BWD_BF16_D64_DQ_SYNC_POLICY
                    )
                )
                instances.append(
                    replace(
                        base,
                        priority=max(row.priority for row in instances) + 1,
                        knobs=base.knobs
                        | geometry
                        | dict(
                            padded=0,
                            floor="tail",
                            num_waves=waves,
                            block_threads=waves * 32,
                            bwd_policy=policy,
                        ),
                    )
                )
    if kind == "dkdv":
        for dtype, causal in (("bf16", 0), ("f16", 1)):
            base = next(
                row
                for row in instances
                if row.dtype == dtype
                and row.knobs["head_dim"] == 32
                and row.knobs["floor"] == "g1"
                and row.knobs["causal"] == causal
                and not any(row.knobs[k] for k in ("has_bias", "has_dropout"))
            )
            instances.append(
                replace(
                    base,
                    priority=max(row.priority for row in instances) + 1,
                    knobs=base.knobs
                    | dict(
                        padded=0,
                        floor="tail",
                        block_q=32,
                        block_kv=64,
                        num_waves=4,
                        block_threads=128,
                        bwd_policy=GFX1250_BWD_D32_PAIRED_TDM_POLICY,
                    ),
                )
            )
    if kind in ("dkdv", "dq"):
        for width in (64, 128):
            base = next(
                row
                for row in instances
                if row.dtype == "bf16"
                and row.knobs["head_dim"] == width
                and row.knobs["floor"] == "g1"
                and not any(row.knobs[k] for k in ("causal", "has_bias", "has_dropout"))
            )
            geometry = (
                dict(block_q=32, block_kv=64)
                if kind == "dkdv"
                else dict(block_m=128 if width == 64 else 64, block_n=32)
            )
            instances.append(
                replace(
                    base,
                    priority=max(row.priority for row in instances) + 1,
                    knobs=base.knobs
                    | geometry
                    | dict(
                        padded=0,
                        floor="tail",
                        bwd_policy=GFX1250_BWD_BF16_PLAIN_TRANSPOSE_POLICY,
                    ),
                )
            )
    if kind in ("dkdv", "dq"):
        for dtype in DTYPES:
            for width in (64, 128):
                base = next(
                    row
                    for row in instances
                    if row.dtype == dtype
                    and row.knobs["head_dim"] == width
                    and row.knobs["floor"] == "g1"
                    and row.knobs["has_bias"] == 1
                    and row.knobs["bias_f32"] == -1
                    and not row.knobs["has_dropout"]
                )
                if kind == "dkdv":
                    instances.append(
                        replace(
                            base,
                            priority=max(row.priority for row in instances) + 1,
                            knobs=base.knobs
                            | dict(
                                block_q=32,
                                block_kv=32 if width == 64 else 64,
                                padded=0,
                                floor="tail",
                                bwd_policy=GFX1250_BWD_EXACT_BIAS_POLICY,
                            ),
                        )
                    )
                else:
                    base_prio = max(row.priority for row in instances) + 1
                    for store_db in (1, 0):
                        instances.append(
                            replace(
                                base,
                                priority=base_prio + (store_db == 0),
                                knobs=base.knobs
                                | dict(
                                    block_m=64,
                                    block_n=32,
                                    num_waves=4 if width == 64 else 8,
                                    block_threads=128 if width == 64 else 256,
                                    padded=0,
                                    floor="tail",
                                    store_db=store_db,
                                    reduce_symbol=(
                                        base.knobs["reduce_symbol"]
                                        if store_db == 1
                                        else ""
                                    ),
                                    bwd_policy=GFX1250_BWD_EXACT_BIAS_POLICY,
                                ),
                            )
                        )
    if kind == "dkdv":
        base = next(row for row in instances if row.knobs.get("bwd_policy") == 19)
        instances.append(
            replace(
                base,
                priority=base.priority + 1,
                knobs=base.knobs
                | {"bwd_policy": GFX1250_BWD_D256_PINNED_PRODUCER_POLICY},
            )
        )
        base = next(
            row
            for row in instances
            if row.knobs.get("bwd_policy") == GFX1250_BWD_D128_NARROW_DKDV_POLICY
        )
        instances.append(
            replace(
                base,
                priority=max(row.priority for row in instances) + 1,
                knobs=base.knobs | {"bwd_policy": GFX1250_BWD_D128_HEAD_PACKED_POLICY},
            )
        )
        instances.append(
            replace(
                instances[-1],
                priority=instances[-1].priority + 1,
                knobs=base.knobs | {"bwd_policy": GFX1250_BWD_D128_HEAD_PACKED8_POLICY},
            )
        )
        instances.append(
            replace(
                base,
                priority=instances[-1].priority + 1,
                knobs=base.knobs
                | dict(
                    block_q=64,
                    bwd_policy=GFX1250_BWD_D128_Q64_DKDV_POLICY,
                ),
            )
        )
        base_priority = max(row.priority for row in instances)
        for policy, donor_policy, splits in GFX1250_BWD_D64_MQA_SCHEDULES:
            base = next(
                row for row in instances if row.knobs.get("bwd_policy") == donor_policy
            )
            instances.append(
                replace(
                    base,
                    priority=base_priority
                    + {2: 0, 4: 1 + base.knobs["causal"], 8: 3}[splits],
                    knobs=base.knobs | dict(block_kv=32, bwd_policy=policy),
                )
            )
    elif kind == "dq":
        base = next(row for row in instances if row.knobs.get("bwd_policy") == 5007)
        instances.append(
            replace(
                base,
                priority=max(row.priority for row in instances) + 1,
                knobs=base.knobs
                | dict(
                    block_m=64,
                    num_waves=4,
                    block_threads=128,
                    bwd_policy=GFX1250_BWD_D64_MQA_SHORT_DQ_POLICY,
                ),
            )
        )
    for policy, dtype, causal in GFX1250_BWD_D256_MQA_SCHEDULES.get(kind, ()):
        base = next(
            row
            for row in instances
            if row.dtype == dtype
            and row.knobs["head_dim"] == 256
            and row.knobs["causal"] == causal
            and row.knobs["padded"] == 1
            and row.knobs["floor"] == "g1"
            and not (row.knobs["has_bias"] or row.knobs["has_dropout"])
            and row.knobs["u2"] == "auto"
        )
        if kind == "dkdv":
            waves = 8 if dtype == "f16" else 4
            geometry = dict(block_q=16, block_kv=4 * waves, num_waves=waves)
        else:
            waves = 4
            geometry = dict(block_m=32, block_n=16, num_waves=waves)
        instances.append(
            replace(
                base,
                priority=max(row.priority for row in instances) + 1,
                knobs=base.knobs
                | geometry
                | dict(
                    padded=0,
                    floor="tail",
                    block_threads=32 * waves,
                    bwd_policy=policy,
                ),
            )
        )
    if kind in ("dkdv", "dq"):
        for policy, (dtype, tile, _, causal) in GFX1250_BWD_DIRECT_SCHEDULES.items():
            base = next(
                row
                for row in instances
                if row.dtype == dtype
                and row.knobs["head_dim"] == row.knobs["head_dim_v"] == tile
                and row.knobs["causal"] == causal
                and row.knobs["padded"] == 1
                and row.knobs["floor"] == "g1"
                and row.knobs["u2"] == "auto"
                and not any(
                    row.knobs.get(key)
                    for key in ("bwd_policy", "has_bias", "has_dropout")
                )
            )
            instances.append(replace(base, knobs=base.knobs | {"bwd_policy": policy}))
        runtime_priority = min(row.priority for row in instances) - 1
        for policy, width in GFX1250_BWD_FP32_WMMA.items():
            if kind == "dq" and width == 128:
                continue
            base = next(
                row
                for row in instances
                if row.dtype == "fp32"
                and row.knobs["head_dim"] == width
                and row.knobs["floor"] == "g1"
                and not any(
                    row.knobs[key] for key in ("causal", "has_bias", "has_dropout")
                )
            )
            waves = 1 if kind == "dq" and width == 64 else 2
            geometry = (
                dict(block_q=32, block_kv=32)
                if kind == "dkdv"
                else dict(block_m=waves * 16, block_n=32 if width == 32 else 16)
            )
            instances.append(
                replace(
                    base,
                    priority=max(row.priority for row in instances) + 1,
                    knobs=base.knobs
                    | geometry
                    | dict(
                        padded=int(width == 256),
                        floor="g1" if width == 256 else "tail",
                        num_waves=waves,
                        block_threads=waves * 32,
                        bwd_policy=policy,
                    ),
                )
            )
        for policy, width in GFX1250_BWD_FP32_RUNTIME_WMMA.items():
            for causal in (0, 1):
                base = next(
                    row
                    for row in instances
                    if row.dtype == "fp32"
                    and row.knobs["head_dim"] == width
                    and row.knobs["floor"] == "g1"
                    and row.knobs["causal"] == causal
                    and not any(row.knobs[key] for key in ("has_bias", "has_dropout"))
                )
                waves = 1 if kind == "dq" and width == 64 else 2
                geometry = (
                    dict(block_q=32, block_kv=32)
                    if kind == "dkdv"
                    else dict(block_m=waves * 16, block_n=32 if width == 32 else 16)
                )
                instances.append(
                    replace(
                        base,
                        priority=runtime_priority,
                        knobs=base.knobs
                        | geometry
                        | dict(
                            num_waves=waves,
                            block_threads=waves * 32,
                            bwd_policy=policy,
                        ),
                    )
                )
        for policy, width in GFX1250_BWD_FP32_BIAS_WMMA.items():
            bias_base = next(
                row
                for row in instances
                if row.dtype == "fp32"
                and row.knobs["head_dim"] == width
                and row.knobs["floor"] == "g1"
                and row.knobs["causal"] == 0
                and row.knobs["has_bias"] == 1
                and not row.knobs["has_dropout"]
            )
            waves = 4 if kind == "dq" and width == 64 else 2
            geometry = (
                dict(block_q=32, block_kv=32)
                if kind == "dkdv"
                else dict(block_m=waves * 16, block_n=32 if width == 64 else 16)
            )
            instances.append(
                replace(
                    bias_base,
                    priority=max(row.priority for row in instances) + 1,
                    knobs=bias_base.knobs
                    | geometry
                    | dict(
                        num_waves=waves,
                        block_threads=waves * 32,
                        bwd_policy=policy,
                    ),
                )
            )
    if kind in ("dkdv", "dq"):
        donors = (17, 18) if kind == "dkdv" else (13, 15)
        priority = max(row.priority for row in instances) + 1
        for donor in donors:
            row = next(r for r in instances if r.knobs.get("bwd_policy") == donor)
            instances.append(
                replace(
                    row,
                    priority=priority,
                    knobs=row.knobs | {"bwd_policy": GFX1250_BWD_D128_TDM_RING_POLICY},
                )
            )
    if kind == "dkdv":
        priority = max(row.priority for row in instances) + 1
        for policy, donor in GFX1250_BWD_FP16_D128_RING_DONORS.items():
            row = next(
                r
                for r in instances
                if r.knobs.get("bwd_policy") == donor and r.knobs["causal"]
            )
            instances.append(
                replace(
                    row,
                    priority=priority,
                    knobs=row.knobs | {"bwd_policy": policy},
                )
            )
    if kind == "dq":
        priority = max(row.priority for row in instances) + 1
        for causal in (0, 1):
            row = next(
                r
                for r in instances
                if r.dtype == "bf16"
                and r.knobs["head_dim"] == 192
                and r.knobs["padded"] == 1
                and r.knobs["floor"] == "g1"
                and r.knobs["causal"] == causal
                and not (r.knobs["has_bias"] or r.knobs["has_dropout"])
            )
            instances.append(
                replace(
                    row,
                    priority=priority,
                    knobs=row.knobs
                    | dict(
                        block_m=64,
                        block_n=32,
                        num_waves=4,
                        block_threads=128,
                        head_dim_v=128,
                        bwd_policy=GFX1250_BWD_D192_MIXED_DQ_POLICY,
                    ),
                )
            )
    if kind == "dq":
        base = next(
            row
            for row in instances
            if row.dtype == "f16"
            and row.knobs["head_dim"] == 128
            and row.knobs["floor"] == "g1"
            and not any(row.knobs[k] for k in ("causal", "has_bias", "has_dropout"))
        )
        instances.append(
            replace(
                base,
                priority=base.priority + 1,
                knobs=base.knobs
                | dict(
                    block_n=32,
                    bwd_policy=GFX1250_BWD_LONG_PLAIN_D128_DQ_POLICY,
                ),
            )
        )
        ring = next(
            row
            for row in instances
            if row.knobs.get("bwd_policy") == GFX1250_BWD_D128_TDM_RING_POLICY
            and row.knobs["causal"] == 0
        )
        instances.append(
            replace(
                ring,
                knobs=ring.knobs
                | {"bwd_policy": GFX1250_BWD_LONG_PLAIN_D128_RING_POLICY},
            )
        )
    if kind == "dkdv":
        priority = max(row.priority for row in instances) + 1
        for width in (64, 128):
            waves = 4 if width == 64 else 8
            block_kv = 32 if width == 64 else 64
            for causal in (0, 1):
                base = next(
                    row
                    for row in instances
                    if row.dtype == "bf16"
                    and row.knobs["head_dim"] == width
                    and row.knobs["padded"] == 1
                    and row.knobs["floor"] == "g1"
                    and row.knobs["causal"] == causal
                    and row.knobs["u2"] == "auto"
                    and not any(row.knobs[key] for key in ("has_bias", "has_dropout"))
                )
                instances.append(
                    replace(
                        base,
                        priority=priority,
                        knobs=base.knobs
                        | dict(
                            padded=0,
                            floor="tail",
                            block_q=32,
                            block_kv=block_kv,
                            num_waves=waves,
                            block_threads=waves * 32,
                            bwd_policy=GFX1250_BWD_SPLIT_Q_POLICY,
                        ),
                    )
                )
        for dtype, policy in (
            ("bf16", GFX1250_BWD_SPLIT_Q_POLICY),
            ("f16", GFX1250_BWD_SPLIT_Q_F16_POLICY),
        ):
            for width in (64, 128):
                waves = 4 if width == 64 else 8
                block_kv = 32 if width == 64 else 64
                bias_base = next(
                    row
                    for row in instances
                    if row.dtype == dtype
                    and row.knobs["head_dim"] == width
                    and row.knobs["floor"] == "g1"
                    and row.knobs["causal"] == 0
                    and row.knobs["has_bias"] == 1
                    and row.knobs["bias_f32"] == -1
                    and not row.knobs["has_dropout"]
                )
                instances.append(
                    replace(
                        bias_base,
                        priority=max(row.priority for row in instances) + 1,
                        knobs=bias_base.knobs
                        | dict(
                            padded=0,
                            floor="tail",
                            block_q=32,
                            block_kv=block_kv,
                            num_waves=waves,
                            block_threads=waves * 32,
                            bwd_policy=policy,
                        ),
                    )
                )
    pruned_policies = frozenset(
        {
            1,
            4,
            15,
            18,
            19,
            GFX1250_BWD_D64_DKDV_TDM_LONG_POLICY,
            GFX1250_BWD_D128_NARROW_DKDV_POLICY,
            GFX1250_BWD_D128_CAUSAL_INTERVAL_POLICY,
            GFX1250_BWD_FP16_DKDV_LOW_VGPR_POLICY,
            GFX1250_BWD_BF16_D64_DQ_SYNC_POLICY,
            GFX1250_BWD_D128_HEAD_PACKED_POLICY,
            GFX1250_BWD_D128_HEAD_PACKED8_POLICY,
            GFX1250_BWD_LONG_PLAIN_D128_DQ_POLICY,
            GFX1250_BWD_D128_DQ_TDM_POLICY,
        }
    )
    return [
        instance
        for instance in instances
        if instance.knobs.get("bwd_policy") not in pruned_policies
    ]


def _sdpa_bwd_instances(kind: str, arch: str) -> list[Instance]:
    """The ``sdpa_bwd_<kind>`` table of @p arch: each row spelled by its builder family (``_sdpa_bwd_spec.family``), none for an arch without content.

    A gfx950 row of a split kind (``SDPA_BWD_POLICY_KINDS``) ranks by ``_sdpa_bwd_split_priority``: the lexicographic key padded 0
    before 1, the smaller tile, the tighter floor (``tail`` before ``g1``), baked dropout before runtime, then a bias row that stores
    no dB (``store_db`` 0) before its dB-storing twin, then a policy-default row (no perf knob, not in the nondeterministic list)
    before a knob-carrying one (a row of a feature family, ``bias_f32`` or ``u2``, carries a knob). No two policy-default rows that
    serve one graph tie (probed by ``test_sdpa_bwd_gfx950_priority``); the engine orders equal priorities by descriptor id. The rows of
    gfx11-generic and gfx12-generic rank by rung proximity (``_sdpa_bwd_rdna_row``), those of gfx942 and gfx90a by rung alone.

    A merged row has the flat ``PRIORITY_SPECIALIZED`` tier, except the dB-storing dropout rows of ``SDPA_BWD_MERGED_DB_DROPOUT_BELOW``,
    one below it: a graph without dBias takes the ``store_db=0`` twin of such a cell.

    The standalone dBias reduce rows (``dbias_reduce``) of an RDNA-family arch are the dQ op's companions, no instance.
    """
    if arch == SDPA_BWD_GFX1250_TARGET:
        return _sdpa_bwd_gfx1250_instances(kind)
    tables = _sdpa_bwd_tables(arch)
    if tables is None or kind not in tables:
        return []
    cdna_kinds = (
        SDPA_BWD_KINDS
        if arch == SDPA_BWD_TARGET
        else (
            (*SDPA_BWD_GFX11_SPLIT_KINDS, "dsink_reduce", "merged")
            if arch in SDPA_BWD_CDNA9_TARGETS
            else (*SDPA_BWD_GFX11_SPLIT_KINDS, "dsink_reduce")
        )
    )
    if kind not in cdna_kinds:
        return []
    nondeterministic = (
        _sdpa_bwd_nondeterministic_hashes()
        if arch == SDPA_BWD_TARGET and kind in SDPA_BWD_POLICY_KINDS
        else frozenset()
    )
    instances = [
        (
            _sdpa_bwd_cdna_row(kind, row, nondeterministic)
            if _sdpa_bwd_row_is_cdna(arch, row[0], kind)
            else _sdpa_bwd_rdna_row(kind, arch, row)
        )
        for row in tables[kind]
    ]
    if arch in SDPA_BWD_CDNA9_TARGETS:
        # One priority formula for every row of the arch, whichever builder spells it: the smaller rung outranks the larger, so a
        # padded graph takes the smallest rung that covers it, not the 512 half-head object. Intra-rung tie-breakers stay within [0, 7]
        # so they never cross a rung (step = 8).
        instances = [
            replace(
                i,
                priority=PRIORITY_SPECIALIZED
                + 1
                + ((512 - i.knobs["head_dim"]) // 16) * 8
                + (
                    4
                    if kind == "dq"
                    and i.knobs.get("has_bias") == 1
                    and i.knobs.get("store_db") == 0
                    else 0
                )
                + (
                    2
                    if kind == "dkdv"
                    and i.knobs.get("schedule", "auto") in ("auto", None)
                    else 0
                )
                + (
                    1
                    if kind == "dq"
                    and i.knobs.get("head_dim") == 256
                    and i.knobs.get("padded") == 0
                    and i.knobs.get("num_waves") == 4
                    and i.knobs.get("block_n") == 32
                    else 0
                )
                + (
                    1
                    if arch == "gfx90a"
                    and kind == "dq"
                    and i.dtype == "fp32"
                    and i.knobs.get("head_dim") == 256
                    and i.knobs.get("block_m") == 32
                    else 0
                )
                + (
                    4096
                    if i.knobs.get("split_q") == 1 or i.knobs.get("split_kv") == 1
                    else 0
                ),
            )
            for i in instances
        ]
    _assert_unique(instances)
    return instances


def sdpa_bwd_prep_instances(arch: str) -> list[Instance]:
    return _sdpa_bwd_instances("prep", arch)


def sdpa_bwd_dkdv_instances(arch: str) -> list[Instance]:
    return _sdpa_bwd_instances("dkdv", arch)


def sdpa_bwd_dq_instances(arch: str) -> list[Instance]:
    return _sdpa_bwd_instances("dq", arch)


def sdpa_bwd_merged_instances(arch: str) -> list[Instance]:
    return _sdpa_bwd_instances("merged", arch)


def sdpa_bwd_dbias_reduce_instances(arch: str) -> list[Instance]:
    return _sdpa_bwd_instances("dbias_reduce", arch)


def sdpa_bwd_dsink_reduce_instances(arch: str) -> list[Instance]:
    return _sdpa_bwd_instances("dsink_reduce", arch)


# The padded-row zeroing kernel (``sdpa_bwd_tailzero``): one object per arch family and dtype, launched after the gradient
# launches of a graph with ``padding_mask`` (a companion of the dQ and merged rows; no pin, the generator is its provenance).
# Spelled like the reduce rows: the dtype and a fixed 256-thread block.
SDPA_BWD_TAILZERO_TARGETS = (
    SDPA_BWD_TARGET,
    SDPA_BWD_GFX11_TARGET,
    SDPA_BWD_GFX12_TARGET,
)
SDPA_BWD_TAILZERO_DTYPES = ("f16", "bf16", "fp32")
SDPA_BWD_TAILZERO_THREADS = 256


def sdpa_bwd_tailzero_instances(arch: str) -> list[Instance]:
    if arch not in SDPA_BWD_TAILZERO_TARGETS:
        return []
    return [
        Instance(
            op="sdpa_bwd_tailzero",
            dtype=dtype,
            priority=PRIORITY_SPECIALIZED,
            knobs={"block_threads": SDPA_BWD_TAILZERO_THREADS},
        )
        for dtype in SDPA_BWD_TAILZERO_DTYPES
    ]


def sdpa_gfx1250_instances(arch: str) -> list[Instance]:
    """Broad runtime tiers; independent QK/V widths use the masked pair path."""
    if arch != "gfx1250":
        return []
    instances = []
    for dtype in DTYPES:
        for width in (64, 128, 256, 512):
            for causal in SDPA_CAUSAL:
                # A bias may be FLOAT or the query dtype; sinks may accompany bias,
                # but the existing sink/dropout intersection remains unsupported.
                for has_bias, bias_q in ((0, 0), (1, 0), (1, 1)):
                    for has_sink in (0, 1):
                        instances.append(
                            Instance(
                                "sdpa_gfx1250",
                                dtype,
                                20 - width // 64,
                                {
                                    "head_dim": None,
                                    "causal": causal,
                                    "block_m": 32,
                                    "block_n": 32,
                                    "dv_split": max(1, width // 128),
                                    "has_bias": has_bias,
                                    "head_dim_max": width,
                                    "hd_pair": int(width > 64),
                                    "bias_q": bias_q,
                                    "head_dim_v": None,
                                    "has_sink": has_sink,
                                    "has_dropout": 0,
                                    "v_mask": 1,
                                    "q_resident": int(width == 64),
                                },
                            )
                        )
                # Existing dropout supports equal and independent paired widths through 256.
                if width <= 256:
                    for has_bias, bias_q in ((0, 0), (1, 0), (1, 1)):
                        instances.append(
                            Instance(
                                "sdpa_gfx1250",
                                dtype,
                                20 - width // 64,
                                {
                                    "head_dim": None,
                                    "causal": causal,
                                    "block_m": 32,
                                    "block_n": 32,
                                    "dv_split": max(1, width // 128),
                                    "has_bias": has_bias,
                                    "head_dim_max": width,
                                    "hd_pair": int(width > 64),
                                    "bias_q": bias_q,
                                    "head_dim_v": None,
                                    "has_sink": 0,
                                    "has_dropout": 1,
                                    "v_mask": 1,
                                    "q_resident": 0,
                                },
                            )
                        )
        # Keep the exact MLA objects preferred. The generic 1024 tier masks only Q/K;
        # V and O must be 512 wide, including for the runtime tier.
        for width, baked in ((576, 576), (1024, 1024), (1024, None)):
            for causal in SDPA_CAUSAL:
                for has_bias, bias_q in ((0, 0), (1, 0), (1, 1)):
                    for has_sink in (0, 1):
                        instances.append(
                            Instance(
                                "sdpa_gfx1250",
                                dtype,
                                (
                                    PRIORITY_SPECIALIZED
                                    if baked is not None
                                    else PRIORITY_GENERIC
                                ),
                                {
                                    "head_dim": baked,
                                    "causal": causal,
                                    "block_m": 32,
                                    "block_n": 32,
                                    "dv_split": 4,
                                    "has_bias": has_bias,
                                    "head_dim_max": width,
                                    "hd_pair": 1,
                                    "bias_q": bias_q,
                                    "head_dim_v": 512,
                                    "has_sink": has_sink,
                                    "has_dropout": 0,
                                    "v_mask": 0,
                                    "q_resident": 0,
                                },
                            )
                        )
    # D256 causal prefill: keep Q resident and compute the full V width once
    # rather than repeating QK and softmax in two output-column workgroups.
    instances.extend(
        replace(
            row,
            priority=row.priority + 1,
            knobs=row.knobs | {"dv_split": 1, "q_resident": 1},
        )
        for row in tuple(instances)
        if row.dtype == "bf16"
        and row.knobs["head_dim_max"] == 256
        and row.knobs["causal"]
        and not any(row.knobs[k] for k in ("has_bias", "has_sink", "has_dropout"))
    )
    wide_transport = next(
        row
        for row in instances
        if row.dtype == "bf16"
        and row.knobs["head_dim_max"] == 256
        and row.knobs["causal"]
        and row.knobs["q_resident"]
        and not any(row.knobs[k] for k in ("has_bias", "has_sink", "has_dropout"))
    )
    instances.append(
        replace(
            wide_transport,
            priority=wide_transport.priority + 1,
            knobs=wide_transport.knobs | {"wide_transport": 1},
        )
    )
    for dtype in DTYPES:
        for width in (64, 192):
            capacity = 256 if width == 192 else width
            donor = next(
                row
                for row in instances
                if row.dtype == dtype
                and row.knobs["head_dim"] is None
                and row.knobs["head_dim_max"] == capacity
                and row.knobs["head_dim_v"] is None
                and row.knobs["causal"]
                and row.knobs["q_resident"] == int(width == 64 or dtype == "bf16")
                and not any(
                    row.knobs.get(k)
                    for k in ("has_bias", "has_sink", "has_dropout", "wide_transport")
                )
            )
            knobs = {"wide_transport": 1}
            if width == 192:
                knobs.update(
                    head_dim=192, head_dim_max=192, head_dim_v=128, v_mask=0, dv_split=1
                )
            instances.append(
                replace(donor, priority=donor.priority + 1, knobs=donor.knobs | knobs)
            )
    # Keep the packed fast path first. These exact direct rows are the
    # workspace-cap fallback when head packing cannot fit.
    for dtype, width, causal in (("f16", 64, 0), ("bf16", 128, 1), ("f16", 256, 0)):
        donor = next(
            row
            for row in instances
            if row.dtype == dtype
            and row.knobs["head_dim"] is None
            and row.knobs["head_dim_v"] is None
            and row.knobs["head_dim_max"] == width
            and row.knobs["causal"] == causal
            and not any(row.knobs[k] for k in ("has_bias", "has_sink", "has_dropout"))
        )
        instances.append(
            replace(donor, priority=0, knobs=donor.knobs | {"direct_odd": 1})
        )
    # gfx1250 serves d<=32 FP32 via dedicated fp32_wmma1 objects; generic FP32 tiers stay (64, 128, 256).
    for width in (64, 128, 256):
        for causal in SDPA_CAUSAL:
            for has_bias in SDPA_HAS_BIAS:
                for has_dropout in (0, 1):
                    instances.append(
                        Instance(
                            "sdpa_gfx1250",
                            "f32",
                            20 - width // 64,
                            {
                                "head_dim": None,
                                "causal": causal,
                                "block_m": 32,
                                "block_n": 32,
                                "dv_split": max(1, width // 64),
                                "has_bias": has_bias,
                                "head_dim_max": width,
                                "hd_pair": 0,
                                "bias_q": 0,
                                "head_dim_v": None,
                                "has_sink": 0,
                                "has_dropout": has_dropout,
                                "v_mask": 1,
                                "q_resident": 0,
                            },
                        )
                    )
    # Unmasked FP32 with exact widths uses true K=4 WMMA for both products.
    for capacity, block_m, block_n in (
        (16, 32, 64),
        (32, 32, 64),
        (64, 16, 32),
        (128, 16, 32),
    ):
        instances.append(
            Instance(
                "sdpa_gfx1250",
                "f32",
                PRIORITY_SPECIALIZED,
                {
                    "head_dim": capacity,
                    "causal": 0,
                    "block_m": block_m,
                    "block_n": block_n,
                    "dv_split": 1,
                    "has_bias": 0,
                    "head_dim_max": capacity,
                    "hd_pair": 0,
                    "bias_q": 0,
                    "head_dim_v": capacity,
                    "has_sink": 0,
                    "has_dropout": 0,
                    "v_mask": 0,
                    "q_resident": 0,
                    "fp32_wmma": 1,
                },
            )
        )
    instances.append(
        Instance(
            "sdpa_gfx1250",
            "f32",
            PRIORITY_SPECIALIZED,
            {
                "head_dim": None,
                "causal": 0,
                "block_m": 64,
                "block_n": 64,
                "dv_split": 2,
                "has_bias": 0,
                "head_dim_max": 256,
                "hd_pair": 0,
                "bias_q": 0,
                "head_dim_v": None,
                "has_sink": 0,
                "has_dropout": 0,
                "v_mask": 1,
                "q_resident": 0,
                "fp32_wmma": 1,
                "direct_odd": 1,
            },
        )
    )
    # Dense, unbiased FP32 only. Stream K to LDS and stage one 64-column V tile.
    for causal in SDPA_CAUSAL:
        instances.append(
            Instance(
                "sdpa_gfx1250",
                "f32",
                12,
                {
                    "head_dim": None,
                    "causal": causal,
                    "block_m": 32,
                    "block_n": 32,
                    "dv_split": 8,
                    "has_bias": 0,
                    "head_dim_max": 512,
                    "hd_pair": 0,
                    "bias_q": 0,
                    "head_dim_v": None,
                    "has_sink": 0,
                    "has_dropout": 0,
                    "v_mask": 1,
                    "q_resident": 0,
                },
            )
        )
    _assert_unique(instances)
    return instances


def sdpa_gfx1250_prefill_instances(arch: str) -> list[Instance]:
    """A small exact AITER cohort; the broad engine supplies runtime coverage."""
    if arch != "gfx1250":
        return []
    instances = []
    for dtype in DTYPES:
        for qk_width, v_width in ((64, 64), (128, 128), (192, 128), (256, 256)):
            query_tiles = 1 if v_width == 256 else 2
            block_n = 64
            for gqa_ratio in (1, 4, 8):
                for masked in (0, 1):
                    for has_sink in (
                        (0, 1) if masked and (qk_width, v_width) == (128, 128) else (0,)
                    ):
                        instances.append(
                            Instance(
                                "sdpa_gfx1250_prefill",
                                dtype,
                                PRIORITY_SPECIALIZED,
                                {
                                    "head_dim": qk_width,
                                    "head_dim_v": v_width,
                                    "head_dim_max": qk_width,
                                    "gqa_ratio": gqa_ratio,
                                    "query_tiles": query_tiles,
                                    "causal": masked,
                                    "has_bias": 0,
                                    "has_sink": has_sink,
                                    "has_dropout": 0,
                                    "block_m": 128 * query_tiles,
                                    "block_n": block_n,
                                    "block_threads": 256,
                                },
                            )
                        )
    # Keep every existing fallback. One runtime-length causal specialization
    # per dtype outranks it only in the native matcher's dense aligned region.
    instances.extend(
        replace(row, priority=row.priority + 1, knobs=row.knobs | {"aligned_causal": 1})
        for row in tuple(instances)
        if row.knobs["head_dim"] == 256
        and row.knobs["gqa_ratio"] == 4
        and row.knobs["causal"]
    )
    # A short dense top-left prefix can fit in one KV tile even when physical
    # KV is much longer. Keep the proven D128 family and the measured D64/D256 cohorts.
    instances.extend(
        replace(
            row,
            priority=row.priority + 1,
            knobs=row.knobs
            | {
                "query_tiles": 1,
                "block_m": 128,
                "block_n": 128 if row.knobs["head_dim"] <= 128 else 64,
                "single_kv_tile": 1,
            },
        )
        for row in tuple(instances)
        if row.knobs["causal"]
        and not row.knobs.get("aligned_causal")
        and not row.knobs["has_sink"]
        and (
            row.knobs["head_dim"] == 128
            or (row.knobs["head_dim"], row.knobs["gqa_ratio"], row.dtype)
            in ((64, 1, "f16"), (256, 8, "bf16"))
        )
    )
    # A smaller streaming tile reduces register pressure for dense D128 causal prefill.
    instances.extend(
        replace(
            row,
            priority=row.priority + 1,
            knobs=row.knobs | {"query_tiles": 1, "block_m": 128, "block_n": 64},
        )
        for row in tuple(instances)
        if row.knobs["head_dim"] == 128
        and row.knobs["causal"]
        and not row.knobs["has_sink"]
        and not row.knobs.get("single_kv_tile")
    )
    # The native matcher restricts these M256/N128 rows to the measured
    # tuples. Within that region they outrank the M128/N64 causal fallback.
    instances.extend(
        replace(
            row,
            priority=row.priority + 2,
            knobs=row.knobs | {"block_n": 128, "carry_zero": 1},
        )
        for row in tuple(instances)
        if row.dtype == "bf16"
        and row.knobs["head_dim"] == 128
        and row.knobs["query_tiles"] == 2
        and row.knobs["gqa_ratio"] in (1, 4)
        and not row.knobs["has_sink"]
    )
    causal_gqa8 = next(
        row
        for row in instances
        if row.dtype == "bf16"
        and row.knobs["head_dim"] == 128
        and row.knobs["query_tiles"] == 2
        and row.knobs["gqa_ratio"] == 8
        and row.knobs["causal"]
        and not row.knobs["has_sink"]
    )
    instances.extend(
        replace(
            causal_gqa8,
            priority=causal_gqa8.priority + 2,
            knobs=causal_gqa8.knobs
            | {"gqa_ratio": ratio, "block_n": 128, "carry_zero": 1},
        )
        for ratio in (8, 16)
    )
    _assert_unique(instances)
    return instances


def sdpa_bwd_decode_instances(arch: str) -> list[Instance]:
    if arch != "gfx1250":
        return []
    # Heads Q/KV, key length, width, producer waves, keys per wave, stream Q/dO.
    schedules = (
        (16, 2, 2048, 256, 2, 8, 1),
        (16, 2, 16384, 256, 4, 8, 0),
        (16, 16, 2048, 256, 2, 8, 1),
        (32, 4, 512, 128, 4, 8, 1),
        (32, 4, 1024, 128, 4, 8, 1),
        (32, 4, 16384, 128, 4, 16, 1),
        (32, 4, 32768, 128, 4, 8, 1),
        (32, 8, 512, 128, 4, 8, 1),
        (32, 8, 4096, 128, 2, 8, 1),
        (32, 8, 16384, 128, 4, 8, 1),
        (32, 8, 32768, 128, 4, 8, 0),
        (64, 4, 1024, 128, 4, 8, 1),
        (64, 4, 16384, 128, 4, 16, 1),
        (64, 4, 32768, 128, 4, 8, 1),
        (64, 8, 512, 128, 4, 8, 1),
        (64, 8, 4096, 128, 4, 8, 1),
        (64, 8, 16384, 128, 4, 16, 1),
        (64, 8, 32768, 128, 4, 8, 1),
        (128, 8, 16384, 128, 4, 8, 1),
        (128, 8, 32768, 128, 4, 8, 1),
    )
    dense = [
        Instance(
            "sdpa_bwd_decode",
            "bf16",
            0,
            dict(
                heads_q=h,
                heads_kv=k,
                keys=s,
                width=d,
                tiles=s // (w * p),
                producer_threads=w * 32,
                streamed_q=stream,
            ),
        )
        for h, k, s, d, w, p, stream in schedules
    ]
    # Padded B4/H9 MHA, plain or top-left causal; use longer tiles on causal
    # rows to reduce scratch without giving up a repeatable latency win.
    odd = [
        Instance(
            "sdpa_bwd_decode",
            dtype,
            0,
            dict(
                heads_q=9,
                heads_kv=9,
                keys=147,
                width=width,
                tiles=10 if causal else 37,
                producer_threads=128,
                streamed_q=0,
                causal=causal,
            ),
        )
        for dtype, width, causal in (
            ("bf16", 59, 0),
            ("bf16", 111, 0),
            ("bf16", 111, 1),
            ("f16", 59, 0),
            ("f16", 59, 1),
            ("f16", 111, 0),
            ("f16", 111, 1),
        )
    ]
    # A negative width identifies a runtime-width object and its FP32
    # partial pitch. Exact D59/D111 rows remain preferred at equal fit.
    generic = [
        replace(row, priority=-1, knobs=row.knobs | {"width": -pitch})
        for row in odd
        if row.knobs["width"] == 111
        for pitch in (32, 64, 96, 128)
    ]
    return dense + odd + generic


OPS = {
    "rmsnorm": rmsnorm_instances,
    "rmsnorm_bwd": rmsnorm_bwd_instances,
    "sdpa_rdna": sdpa_instances,
    "sdpa_rdna_decode": sdpa_rdna_decode_instances,
    "sdpa_cdna": sdpa_cdna_instances,
    "sdpa_cdna_dualwave": sdpa_cdna_dualwave_instances,
    "sdpa_cdna_decode": sdpa_cdna_decode_instances,
    "sdpa_aiw": sdpa_aiw_instances,
    "sdpa_dropout_mask": sdpa_dropout_mask_instances,
    "sdpa_head_pad": sdpa_head_pad_instances,
    "sdpa_gfx1250": sdpa_gfx1250_instances,
    "sdpa_gfx1250_prefill": sdpa_gfx1250_prefill_instances,
    "sdpa_bwd_prep": sdpa_bwd_prep_instances,
    "sdpa_bwd_dkdv": sdpa_bwd_dkdv_instances,
    "sdpa_bwd_dq": sdpa_bwd_dq_instances,
    "sdpa_bwd_decode": sdpa_bwd_decode_instances,
    "sdpa_bwd_merged": sdpa_bwd_merged_instances,
    "sdpa_bwd_dbias_reduce": sdpa_bwd_dbias_reduce_instances,
    "sdpa_bwd_dsink_reduce": sdpa_bwd_dsink_reduce_instances,
    "sdpa_bwd_tailzero": sdpa_bwd_tailzero_instances,
}
# Ops whose table differs by target and so takes the arch.
_PER_TARGET_OPS = (
    {
        "sdpa_cdna",
        "sdpa_cdna_dualwave",
        "sdpa_cdna_decode",
        "sdpa_aiw",
        "sdpa_rdna",
        "sdpa_gfx1250",
        "sdpa_gfx1250_prefill",
        "sdpa_bwd_decode",
    }
    | {f"sdpa_bwd_{kind}" for kind in SDPA_BWD_KINDS}
    | {"sdpa_bwd_tailzero"}
)


def instances_for(op: str, arch: str | None = None) -> list[Instance]:
    if op not in OPS:
        raise KeyError(f"unknown op {op!r}; known: {', '.join(sorted(OPS))}")
    if op in _PER_TARGET_OPS:
        if arch is None:
            raise ValueError(
                f"op {op!r} tables its instances per target; pass the arch"
            )
        return OPS[op](arch)
    return OPS[op]()
