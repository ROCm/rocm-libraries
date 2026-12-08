# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Local fork of attention_bwd_rdna/fmha_bwd_dkdv_gfx11.py for concrete gfx1250
# with FlyDSL 0.5.0. Keep wire arguments and the donor v8 schedule in sync.
#
# Provenance carried over from the sweep snapshot:
# Adapted from: https://github.com/ROCm/aiter
#   commit:   8253efc4059516f492df597b80ce5311e9fda8bd
#   path:     aiter/ops/flydsl/kernels/flash_attn_func_gfx1201.py
# via the gfx11 forward `attention_rdna/flash_attn_func_rdna.py` (ROCm/rocm-libraries PR #14111 @ d850254d45e: WMMA ABI split, xor-16
# exchange) and the AOTriton gfx1201 dK/dV kernel `fmha_bwd_dkdv_gfx1201_kernel.py` (MIT, reference for the transposed loop only;
# its notice is kept in `fmha_tuning_bwd_dkdv_gfx11.py`, where `lds_bytes` and the legality walk-down are re-expressed).

"""dK/dV backward attention on concrete gfx1250, using the RDNA4 v8 schedule.

The gfx950 runtime ABI (`fmha_bwd_dkdv_gfx950.py`: argument names, order and annotations of the launcher); the launcher keeps its gfx950
name. K and V are resident (one 16-row KV tile per team of waves), Q and dO stream through LDS, dK^T and dV^T accumulate in registers.

Layout (`rdna_layout_gfx11.py`, orientation `Q_ROWS`): one wave32 lane holds eight K values (`8 * klane + t`) per operand
of each logical 16-wide contraction. The native WMMA pads the second K group with zero. Accumulator element r is row
`8 * klane + r`, column `lane % 16`; P/dS already have the order needed by the next operand.

    S    [q][kv]  = Q . K^T      A = Q rows (K = d, row-major LDS)         B = K pack (resident, lane l16 = kv)
    dP   [q][kv]  = dO . V^T     A = dO rows                               B = V pack
    dV^T [d][kv] += dO^T . P     A = dO^T (K = q; LDS transposed tile)     B = P through `acc_to_operand`
    dK^T [d][kv] += Q^T . dS     A = Q^T                                   B = dS through `acc_to_operand`

S, P, dP and dS have rows = q, so LSE and Delta are per accumulator element (row `2r + klane`, staged once per Q block in LDS); the
accumulators have rows = head dim, so the epilogue (`acc_to_rows8`, one xor-16 trade) stores `acc_elems` contiguous head-dim elements per lane (8 on WMMA, 4 on MFMA16).
The softmax scale is applied to dK at the epilogue.

Residency (role-owned). A team of waves owns 16 KV rows: 1 wave unsplit (K and V packs, dK and dV accumulators), 2 under
`split_head_dim`, `2 * contraction_shards` (C) with the shards. Wave (shard c, role r): the K role holds the K pack of columns
`[c hd/C, (c+1) hd/C)` and the dK accumulator of the same columns, the V role the V pack and the dV accumulator of its columns. S
(dP) is the sum of the K (V) role waves' partials: every wave writes its partial to its LDS slot, one barrier, every wave reads the
slots it needs (C = 1: the partner's, a relay; C > 1: the 2C partials, summed per role), so every wave of a team has S and dP and
computes the same elementwise P and dS. The accumulating GEMM of a wave contracts q with its own role's operand: dS (dK role) or P
(dV role) as the B operand, Q^T or dO^T as the A operand, its shard's columns only. The only column constraint is that hd / C is a
multiple of 16.

LDS: Q, dO row-major (pitch hd + 4), Q^T, dO^T (`transposed_source="tile"`, written by the staging thread from the registers it loaded:
gfx11 has no `global_load_tr`; or `"derived"`: the A operand is read strided out of the row-major tile and the transposed tiles do not
exist), the Q block's LSE (premultiplied by log2 e) and Delta, and the team exchange.

bf16: P and dS are narrowed by truncation (`fmha.bf16_trunc_pack_v8`, round toward zero) unless the `rne` knob is set (`rne=1`: round to nearest
even, `fmha_common_gfx11.bf16_rne_pack_v8`); truncation leaves the bf16 dK/dV error at 1.6-1.7x a round-to-nearest reference.
The gfx1250 RNE dK/dV contractions also use the upper half of K32 for the signed BF16 rounding residual of dS or P.

Dropout counter: the plane base is `Philox.grid_plane`'s 64-bit product by default; `rt_flags` bit 2 (`fmha_common_gfx11.RT_FLAG_AOTRITON_CTR`)
selects AOTriton's sign-extended 32-bit plane product, for a backward that follows an AOTriton forward.

Scope: classes `plain`, `causal` and `bias`, each with baked dropout (`bk,1`) or without, exact head dims (hdim_qk = hdim_vo = tile) or
padded (`padded=1`: the runtime `hdim_qk` / `hdim_vo` <= tile), any sequence lengths, MHA / GQA and varlen addressing through the shared
decoders. Other classes and `dform=rt` raise `ValueError`.

Padded head: a column at or past its runtime extent is zero on every load (K, V, Q, dO: the products and the transposed tiles carry
zeros, never the caller's bytes) and is never stored. Q, K and dK run to `hdim_qk`, dO, V and dV to `hdim_vo`; under `split_head_dim`
each wave masks at its own role's bound (K role `hdim_qk`, V role `hdim_vo`).

Dropout (compile time, `meta.dropout`): the mask is the gfx950 map (`philox.py`, Philox 4x32-10 with a 64-bit counter; the width table falls
back to 32 for gfx11). Element (q, kv) of sequence z and query head h draws counter `offset + (z Hq + h) max_seqlen_q ceil(max_seqlen_k / 4) +
q ceil(max_seqlen_k / 4) + kv / 4`, slot `kv % 4`, `offset = *philox_offset1 + philox_offset2`, seed `*philox_seed_ptr`; `idropout_p` is the i32
keep threshold (`philox.dropout_threshold`), `dropout_scale` = 1 / (1 - p). Each wave32 lane owns one key column and eight query rows.
Four adjacent lanes share the same Philox counter for a query row. They distribute the eight draws, then exchange packed keep bits.
dV takes `keep * scale * P`; dS uses the undropped P and dropped dP. Each GQA query head draws a distinct plane.

GQA / varlen: the workgroup of (kv tile, kv head, sequence) loops over its group's query heads and their Q blocks in one flat
loop (iteration -> (group member, block)), accumulating dK / dV of the KV head in registers in a fixed order: deterministic, no atomics.
The Q and K sides take their lengths from `fmha.decode_addressing`; each tensor starts at its own origin (`fmha.tensor_origin_gated`: `off[z] * mul` when ragged, `z * stride_batch` when dense, Q and K reading their offsets from `seqinfo_q1` / `seqinfo_k1`). LSE' and Delta come from the compact `[B, H, max_seqlen_q]` workspace the prep writes.

Class `causal` (compile time) takes the mask at run time through `window_left` / `window_right`, the gfx950 ABI's pair. Bit 3 of
`rt_flags` makes the distances relative to the sequence's bottom-right diagonal; otherwise the legacy pair is resolved per sequence.
A key c is visible to query i iff i - wl <= c <= i + wr after resolution. A KV tile visits only
the Q blocks the union of its columns' bands reaches (`n_blocks` may be 0, the GQA group loop and the dump header count executed
blocks); the mask is applied to P and dS after the exponential (a row no key reaches carries LSE' = +inf and every element of it is
dead), never to S. A workgroup whose tile sees no query runs no block and still stores its zero accumulators, so every dK/dV element of
the sequence is written.

Class `bias` (compile time; mutually exclusive with `causal`, as on gfx950) adds the caller's bias, in natural units, to the scaled
score: P = exp2((sm_scale S + bias - lse) log2e) with the natural lse. The bias is `(batch, q head, q row, kv col)`
at `stride_b_batch` / `stride_b_head` / `stride_b_seq_q`, kv column contiguous; a
broadcast dim has stride 0 (`rdna_layout_gfx11.bias_offset`). The lane of S element r reads the bias at (q row `acc_row(r)` of the
sub-tile, its kv column): `acc_elems` scalar loads, each a plain global load at a q row and kv column clamped into the sequence (a row or column
past it is dead and its P is selected to 0, so the clamped value never reaches the answer). There is no byte bound derived from
`seqlen_q * stride_b_seq_q`: a row-broadcast bias (`stride_b_seq_q == 0`, shape `(B, H, 1, Sk)`) is read in full, every q row at the
same `seqlen_k` entries, where a bound pinned to 0 would read zeros. The exponent chain drops `nnan` (as
gfx950's `fm_bias` drops `ninf`: a `-inf` bias, the caller's "never attend", must reach `exp2`, which returns exactly 0). dK/dV
does not store dB; dB = dS is the dQ kernel's store.

`bias_f32=1` (bias builds): the bias is FLOAT beside 16-bit Q/K/V; each entry is one 4-byte load used as is, and `stride_b_*` count 4-byte elements.

`u2` (Hk != Hv, `Hq % Hk == 0`, `Hq % Hv == 0`; plain and causal, no bias): the launcher takes `num_head_v` right after `num_head_k` (a separate
kernel and launcher, so the default objects' kernarg list is untouched). `u2=dk` builds dK only: K stays resident for the grid's K head, V is read
again every iteration from the V head of the iteration's query head (`head_q / (Hq / Hv)`), and the dV GEMM, accumulators and store do not exist.
`u2=dv` builds dV only: the grid runs over V heads (grid y = `num_head_v`, a V head's group is `Hq / Hv` query heads), K is read again every
iteration from the K head of the query head (`head_q / (Hq / Hk)`), and dP, dS, V and the dK GEMM, accumulators and store do not exist. A
`split_head_dim` team keeps both roles in every wave pair: the build only re-reads each role's pack per iteration (K role and V role by the
rule above) and the role it does not produce stores nothing. The dropout plane is the query head's (`z Hq + head_q`) in both launches.

`dump=1` object (debug): one extra launcher argument `dump: fx.Pointer` before `stream`; workgroup (0, 0, 0) stores its S, P, dP, dS
and accumulator tiles, lane ordered, at iterations 0, 1 and last, in the layout of `h/arms_rdna_dump.py` (version 1). Dump code is a
predicated store; every index expression is shared with the production object.
"""

import math as host_math
import os
import sys


from kernels.attention_bwd_cdna import fmha_common_gfx1201 as fmha
from kernels.attention_rdna4.philox import Philox, keep_mask
from kernels.attention_bwd_rdna import fmha_common_gfx11 as cmn
from kernels.attention_bwd_rdna import rdna_layout_gfx11 as lay
from kernels.attention_bwd_gfx1250._window import resolve_window
from kernels.attention_bwd_gfx1250._wmma import wmma_k16
from kernels.attention_bwd_rdna.fmha_tuning_bwd_dkdv_gfx11 import (
    LDS_PAD,
    ROWS_PER_WAVE,
    BwdDkDvKnobs,
)  # noqa: F401
from kernels.attention_bwd_gfx1250.tuning import dkdv_lds_layout as lds_layout
from kernels.common import buffer_ops
from kernels.attention_gfx1250_prefill.fmha_buffer_managers import (
    ProducerCtx,
    _tdm_band_descriptor,
)

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import scf as _scf
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

KERNEL_NAME = "fmha_bwd_dkdv_gfx1250_kernel"
_LOG2E = host_math.log2(host_math.e)

# `amdgpu-use-amdgpu-trackers`: the option the register-pressure skeletons were measured with and the generic-target build path sets.
_COMPILE_HINTS = {
    "fast_fp_math": True,
    "unsafe_fp_math": True,
    "llvm_options": {
        "enable-post-misched": False,
        "lsr-drop-solution": True,
        "amdgpu-use-amdgpu-trackers": True,
    },
}

# Dump buffer (`h/arms_rdna_dump.py`, version 1).
_DUMP_MAGIC = 0x52444E41
_DUMP_NOT_STORED = -1  # 0xFFFFFFFF as a signed word
_DUMP_HEADER_F32 = 64  # 256 bytes
_DUMP_TILE_F32 = 256  # lanes x accumulator elements: 32 x 8 (WMMA) = 64 x 4 (MFMA16)


def _pointer_load(result_type, ptr):
    return _llvm.LoadOp(result_type, fmha.llvm_value(ptr)).result


def _pointer_store(value, ptr):
    return _llvm.StoreOp(fmha.llvm_value(value), fmha.llvm_value(ptr))


def _cat(parts):
    """One vector from adjacent vectors (element order kept)."""
    parts = [Vec(p) for p in parts]
    while len(parts) > 1:
        merged = []
        for i in range(0, len(parts), 2):
            n = parts[i].numel + parts[i + 1].numel
            merged.append(parts[i].shuffle(parts[i + 1], list(range(n))))
        parts = merged
    return parts[0]


def _when(cond, body):
    """`body()` under an `scf.if` on `cond` (a helper outside the kernel body must build the IfOp itself)."""
    with cmn._if_then(_scf.IfOp(fx.as_ir_value(cond))):
        body()


def build_fmha_bwd_dkdv_gfx11_module_primary(
    meta,
    knobs,
    runtime_axes=(),
    *,
    split_kv=False,
    native_k32=False,
    split_count=2,
    prefix_keys=0,
    score_relay=False,
    paired_score_relay=False,
    paired_tdm=False,
    tdm_transport=False,
    causal_intervals=False,
    write_full_partials=False,
    query_heads_per_token=0,
    direct_width=0,
    ring_tdm=False,
):
    """Build the concrete gfx1250 dK/dV kernel from the donor meta and gfx1250 tuning record."""
    if knobs.arch != "gfx1250":
        raise ValueError("this dK/dV kernel requires the concrete gfx1250 target")
    if not knobs.legal:
        raise ValueError(f"the dK/dV knob record is not legal: {knobs.illegal_reason}")
    pack_query_heads = query_heads_per_token != 0
    if pack_query_heads and (
        query_heads_per_token not in (8, 16)
        or (meta.dtype, meta.tile, meta.hdim_qk, meta.hdim_vo, meta.cls)
        != ("bf16", 128, 128, 128, "causal")
        or (knobs.block_q, knobs.block_kv, knobs.num_waves, knobs.contraction_shards)
        != (32, 32, 4, 1)
        or not (knobs.rne and knobs.split_head_dim and knobs.transpose_load)
        or meta.padded
        or meta.dropout
        or knobs.u2
        or knobs.dump
        or split_kv
        or native_k32
        or score_relay
        or tdm_transport
    ):
        raise ValueError("query-head packing requires exact BF16 D128 causal Q32/BK32")
    if paired_score_relay and not score_relay:
        raise ValueError("paired score contraction requires score relay")
    relay_shape = (meta.dtype, meta.tile, meta.hdim_qk, meta.hdim_vo)
    relay_tile = (
        knobs.block_q,
        knobs.block_kv,
        knobs.num_waves,
        knobs.contraction_shards,
    )
    bf16_relay = (
        relay_shape == ("bf16", 128, 128, 128)
        and relay_tile == (32, 64, 8, 1)
        and knobs.rne
    )
    fp16_relay = paired_score_relay and (
        (relay_shape == ("f16", 256, 256, 256) and relay_tile == (32, 16, 4, 2))
        or (relay_shape == ("f16", 128, 128, 128) and relay_tile == (32, 64, 8, 1))
    )
    fp16_d64_relay = relay_shape == ("f16", 64, 64, 64) and relay_tile == (32, 64, 8, 1)
    if score_relay and (
        split_kv
        or prefix_keys
        or native_k32
        or not (bf16_relay or fp16_relay or fp16_d64_relay)
        or meta.cls not in ("plain", "causal")
        or meta.padded
        or meta.dropout
        or knobs.u2
        or knobs.dump
        or not getattr(knobs, "transpose_load", False)
        or not knobs.split_head_dim
    ):
        raise ValueError("score relay requires an exact transposed split-role tile")
    if causal_intervals and (
        not score_relay or not bf16_relay or paired_score_relay or meta.cls != "causal"
    ):
        raise ValueError("causal intervals require the dense top-left D128 score relay")
    if split_count != 2 and not (split_kv and split_count in (3, 4, 8)):
        raise ValueError("unsupported dK/dV partial count")
    if prefix_keys and (
        not split_kv
        or split_count != 2
        or prefix_keys < 0
        or prefix_keys % 64
        or knobs.grid_order == "head_fastest"
    ):
        raise ValueError(
            "prefix dK/dV requires two splits of whole KV tiles in KV-first order"
        )
    if split_kv and not (
        (
            meta.dtype == "bf16"
            and knobs.rne
            and knobs.transpose_load
            and knobs.contraction_shards == 1
            and (
                (
                    write_full_partials
                    and not prefix_keys
                    and split_count in (2, 4, 8)
                    and meta.cls in ("plain", "causal")
                    and meta.tile == meta.hdim_qk == meta.hdim_vo == 64
                    and (knobs.block_q, knobs.block_kv, knobs.num_waves) == (32, 32, 4)
                )
                or (
                    not write_full_partials
                    and split_count <= 4
                    and meta.cls == "causal"
                    and meta.tile == 128
                    and (knobs.block_q, knobs.block_kv, knobs.num_waves) == (32, 64, 8)
                )
            )
            or (
                meta.dtype == "f16"
                and meta.cls == "causal"
                and meta.tile == meta.hdim_qk == meta.hdim_vo == 256
                and write_full_partials
                and not prefix_keys
                and split_count in (4, 8)
                and knobs.contraction_shards == 2
                and (knobs.block_q, knobs.block_kv, knobs.num_waves) == (16, 32, 8)
            )
        )
        and not meta.padded
        and not meta.dropout
        and not knobs.u2
        and not knobs.dump
        and knobs.split_head_dim
    ):
        raise ValueError("split dK/dV requires a qualified exact head tile")
    if write_full_partials and not split_kv:
        raise ValueError("full partial writes require a split dK/dV producer")
    if tuple(runtime_axes):
        raise ValueError(
            f"runtime axes {tuple(runtime_axes)} are not built: dropout is baked (dform=bk)"
        )
    dtype_str = meta.dtype
    if dtype_str not in ("f16", "bf16"):
        raise ValueError(f"dK/dV supports f16/bf16, got {dtype_str!r}")
    if meta.cls not in ("plain", "causal", "bias"):
        raise ValueError(
            f"the gfx11 dK/dV builds classes 'plain', 'causal' and 'bias'; got cls={meta.cls!r}"
        )
    if not meta.padded and not (meta.hdim_qk == meta.hdim_vo == meta.tile):
        raise ValueError(
            f"an exact build needs hdim_qk == hdim_vo == tile ({meta.tile}); got ({meta.hdim_qk}, {meta.hdim_vo})"
        )
    if meta.hdim_qk > meta.tile or meta.hdim_vo > meta.tile:
        raise ValueError(
            f"hdim ({meta.hdim_qk}, {meta.hdim_vo}) exceeds the tile {meta.tile}"
        )
    mixed_width = (
        (meta.tile, meta.hdim_qk, meta.hdim_vo, knobs.block_dmodel_v)
        == (192, 192, 128, 128)
        and meta.padded
        and not knobs.split_head_dim
        and dtype_str == "bf16"
        and meta.cls in ("plain", "causal")
        and not meta.dropout
        and not knobs.u2
        and not knobs.dump
    )
    if knobs.block_dmodel != meta.tile or (
        knobs.block_dmodel_v != meta.tile and not mixed_width
    ):
        raise ValueError("the knob record was resolved for another tile")
    tdm_transport = tdm_transport or paired_tdm
    tdm_geometry = (knobs.block_q, knobs.block_kv, knobs.num_waves)
    d64_tdm = (
        dtype_str == "bf16"
        and meta.tile == meta.hdim_qk == meta.hdim_vo == 64
        and tdm_geometry in ((64, 32, 2), (32, 64, 4))
    )
    d32_tdm = (
        paired_tdm
        and meta.tile == meta.hdim_qk == meta.hdim_vo == 32
        and tdm_geometry == (32, 64, 4)
    )
    if tdm_transport and not (
        native_k32
        and not split_kv
        and not score_relay
        and (d64_tdm or d32_tdm)
        and meta.cls in ("plain", "causal")
        and not (meta.padded or meta.dropout or knobs.u2 or knobs.dump)
        and not knobs.split_head_dim
        and (dtype_str != "bf16" or knobs.rne)
        and knobs.transpose_load
    ):
        raise ValueError("TDM dK/dV requires a qualified exact tile with unsplit roles")
    if native_k32 and not (mixed_width or tdm_transport):
        raise ValueError("unsupported native K32 dK/dV geometry")
    if ring_tdm and not (
        paired_score_relay
        and dtype_str in ("bf16", "f16")
        and meta.tile == meta.hdim_qk == meta.hdim_vo == 128
        and tdm_geometry == (32, 64, 8)
        and meta.cls in ("plain", "causal")
        and not (meta.padded or meta.dropout or split_kv or causal_intervals)
        and knobs.transpose_load
    ):
        raise ValueError("the producer ring requires an exact D128 paired score relay")

    BLOCK_DMODEL = knobs.block_dmodel
    BLOCK_DMODEL_V = knobs.block_dmodel_v
    BLOCK_M = knobs.block_q
    # Pack one full GQA head group per token in the WMMA query rows.
    HEADS_PER_TOKEN = query_heads_per_token or 1
    Q_TOKENS = BLOCK_M // HEADS_PER_TOKEN
    NUM_WAVES = knobs.num_waves
    SPLIT_HEAD_DIM = knobs.split_head_dim
    CONTRACTION_SHARDS = knobs.contraction_shards
    TRANSPOSED_SOURCE = knobs.transposed_source
    TRANSPOSE_LOAD = getattr(knobs, "transpose_load", False)
    KEEP_TR_TILES = TRANSPOSED_SOURCE == "tile"
    WAVES_PER_EU = knobs.waves_per_eu
    SCHED_STRATEGY = knobs.sched_strategy
    DUMP = bool(knobs.dump)
    RNE = bool(knobs.rne)
    COMPENSATE_BF16 = dtype_str == "bf16" and RNE
    PADDED_HEAD = bool(meta.padded)
    CAUSAL = meta.cls == "causal"
    BIAS = meta.cls == "bias"
    # f32 bias (`bias_f32=1`): the bias is FLOAT beside 16-bit Q/K/V; each entry is one 4-byte load used as is.
    BIAS_F32 = BIAS and bool(knobs.bias_f32)
    # `u2` (Hk != Hv): "dk" builds dK only (V re-read per query head from its own V head), "dv" builds dV only (grid over V heads, K re-read per
    # query head from its own K head); both take the `num_head_v` kernarg. "" builds dK and dV from one head count.
    KV_ROLE = knobs.u2
    if KV_ROLE and (DUMP or BIAS):
        raise ValueError("u2 builds have no dump object and no bias")
    DROPOUT = bool(meta.dropout)
    PHILOX = Philox.for_arch(knobs.arch)
    if DROPOUT and PHILOX.width != 32:
        raise ValueError(
            "the gfx11 dropout map is Philox 4x32 (the gfx950 map); the width table must fall back to 32 for this arch"
        )
    PHILOX_RN = PHILOX.randoms_per_offset

    WMMA_M = WMMA_N = WMMA_K = 16
    ABI = lay.abi_for(knobs.arch)  # gfx1250 retains the donor v8 logical layout
    OPW = lay.op_width(ABI)
    WARP_SIZE = lay.warp_size(ABI)
    ACC = lay.acc_elems(ABI)  # f32 accumulator elements per lane of a 16x16 tile
    if DROPOUT:
        assert ACC == 8 and WARP_SIZE == 32 and PHILOX_RN == 4
        assert ROWS_PER_WAVE == 16

    HEAD_FASTEST = knobs.grid_order == "head_fastest"
    TEAM_WAVES = knobs.team_waves
    NUM_TEAMS = NUM_WAVES // TEAM_WAVES
    BLOCK_N = ROWS_PER_WAVE * NUM_TEAMS  # BLOCK_KV
    BLOCK_SIZE = NUM_WAVES * WARP_SIZE
    D_STEPS = BLOCK_DMODEL // WMMA_K
    DV_STEPS = BLOCK_DMODEL_V // WMMA_K
    Q_SUBTILES = BLOCK_M // WMMA_M
    # Role-owned residency: a wave of the split holds D_STEPS_SHARD packs and accumulators.
    D_STEPS_SHARD = D_STEPS // CONTRACTION_SHARDS
    N_ACC = D_STEPS_SHARD if SPLIT_HEAD_DIM else D_STEPS + DV_STEPS
    # A split team runs both roles in every wave pair, so a one-gradient build there only skips the other role's store; without the split
    # the other gradient's GEMM and accumulators are not built (a dV-only build also drops dP and dS).
    NO_DV = KV_ROLE == "dk" and not SPLIT_HEAD_DIM
    NO_DK = KV_ROLE == "dv" and not SPLIT_HEAD_DIM
    DV_ACC0 = 0 if NO_DK else D_STEPS
    if NO_DV:
        N_ACC = D_STEPS
    if NO_DK:
        N_ACC = DV_STEPS
    assert BLOCK_M % WMMA_M == 0 and BLOCK_M > 0
    assert D_STEPS % CONTRACTION_SHARDS == 0 and (
        not SPLIT_HEAD_DIM or BLOCK_DMODEL == BLOCK_DMODEL_V
    )

    # ---- LDS layout (one definition, shared with `lds_bytes`) ----
    LY = lds_layout(
        BLOCK_M,
        BLOCK_DMODEL,
        BLOCK_DMODEL_V,
        NUM_WAVES,
        SPLIT_HEAD_DIM,
        TRANSPOSED_SOURCE,
        transpose_load=TRANSPOSE_LOAD,
    )
    QRM_BASE, QRM_STRIDE = LY.qrm_base, LY.qrm_stride
    QTR_BASE, QTR_STRIDE = LY.qtr_base, LY.qtr_stride
    DORM_BASE, DORM_STRIDE = LY.dorm_base, LY.dorm_stride
    DOTR_BASE, DOTR_STRIDE = LY.dotr_base, LY.dotr_stride
    ROWQ_BYTE0 = LY.rowq_base * 2
    PDS_BYTE0 = LY.pds_base * 2
    PDS_SLOT_F32 = LY.pds_slot_f32
    PDS_TEAM_F32 = TEAM_WAVES * PDS_SLOT_F32
    PDS_BUF_F32 = NUM_WAVES * PDS_SLOT_F32
    LDS_TOTAL = LY.total
    VEC_WIDTH = 8
    _ROWQ_BATCHES = (BLOCK_M + BLOCK_SIZE - 1) // BLOCK_SIZE

    QRM_TPR, QRM_RPB, QRM_BATCHES, QRM_GUARD = fmha.load_geom(
        BLOCK_DMODEL, VEC_WIDTH, BLOCK_SIZE, BLOCK_M
    )
    DORM_TPR, DORM_RPB, DORM_BATCHES, DORM_GUARD = fmha.load_geom(
        BLOCK_DMODEL_V, VEC_WIDTH, BLOCK_SIZE, BLOCK_M
    )

    # ---- Dump buffer geometry ----
    N_RES = BLOCK_N // 16
    N_STR = BLOCK_M // 16
    N_DK = BLOCK_DMODEL // 16
    N_DV = BLOCK_DMODEL_V // 16
    _DUMP_S_F32 = N_RES * N_STR * _DUMP_TILE_F32
    DUMP_OFF_S, DUMP_OFF_P, DUMP_OFF_DP, DUMP_OFF_DS = (
        0,
        _DUMP_S_F32,
        2 * _DUMP_S_F32,
        3 * _DUMP_S_F32,
    )
    DUMP_OFF_DVACC = 4 * _DUMP_S_F32
    DUMP_OFF_DKACC = DUMP_OFF_DVACC + N_RES * N_DV * _DUMP_TILE_F32
    DUMP_SLOT_F32 = DUMP_OFF_DKACC + N_RES * N_DK * _DUMP_TILE_F32

    _DUMP_HEADER_WORDS = [
        (0, _DUMP_MAGIC),
        (1, 1),
        (3, BLOCK_N),
        (4, BLOCK_M),
        (6, BLOCK_DMODEL),
        (7, BLOCK_DMODEL_V),
        (8, _DUMP_NOT_STORED),
        (9, _DUMP_NOT_STORED),
        (10, _DUMP_NOT_STORED),
    ]

    elem_numeric_cls = {"f16": fx.Float16, "bf16": fx.BFloat16}[dtype_str]
    fastmath = fmha.FastMath("noninf")
    # Exponent chain of a bias object: contract only. No `nnan`/`ninf` (a -inf bias entry must reach exp2) and no `reassoc` (it would let the
    # compiler undo "combine in natural units, scale by log2 e last").
    fastmath_e = fmha.FastMath("safe")
    fastmath_e.flags = fx.arith.FastMathFlags.contract
    if not BIAS:
        fastmath_e = fastmath

    @fx.struct
    class SharedStorage:
        qdo: fx.Array[elem_numeric_cls, LDS_TOTAL * (3 if ring_tdm else 1), 16]

    def _body(
        Q,
        K,
        V,
        Bias,
        DO,
        DK,
        DV,
        LSE,
        Delta,
        seqinfo_q0,
        seqinfo_q1,
        seqinfo_k0,
        seqinfo_k1,
        mul_Q,
        mul_K,
        off_V,
        mul_V,
        off_DO,
        mul_DO,
        off_DK,
        mul_DK,
        off_DV,
        mul_DV,
        varlen_bits,
        num_seqlens,
        max_seqlen_q,
        max_seqlen_k,
        window_left,
        window_right,
        philox_seed_ptr,
        philox_offset1,
        philox_offset2,
        idropout_p,
        dropout_scale,
        num_head_q,
        num_head_k,
        hdim_qk,
        hdim_vo,
        sm_scale,
        stride_q_batch,
        stride_q_head,
        stride_q_seq,
        stride_k_batch,
        stride_k_head,
        stride_k_seq,
        stride_v_batch,
        stride_v_head,
        stride_v_seq,
        stride_do_batch,
        stride_do_head,
        stride_do_seq,
        stride_dk_batch,
        stride_dk_head,
        stride_dk_seq,
        stride_dv_batch,
        stride_dv_head,
        stride_dv_seq,
        stride_b_batch,
        stride_b_head,
        stride_b_seq_q,
        rt_flags,
        DUMP_PTR,
        num_head_v=None,
        part_k=None,
        part_v=None,
    ):
        elem_type = elem_numeric_cls.ir_type
        elem_dtype = elem_numeric_cls
        f32_ty = ir.F32Type.get()
        i32_ty = ir.IntegerType.get_signless(32)

        def _to_global_ptr_i64(ptr):
            return fx.as_ir_value(fx.Int64(fx.ptrtoint(ptr)))

        q_ptr = fmha.pointer_to_llvm_ptr(Q)
        do_ptr = fmha.pointer_to_llvm_ptr(DO)
        k_ptr = fmha.pointer_to_llvm_ptr(K)
        v_ptr = fmha.pointer_to_llvm_ptr(V)
        dk_ptr = fmha.pointer_to_llvm_ptr(DK)
        dv_ptr = fmha.pointer_to_llvm_ptr(DV)
        l_ptr = fmha.pointer_to_llvm_ptr(LSE)
        delta_ptr = fmha.pointer_to_llvm_ptr(Delta)
        if const_expr(DUMP):
            dump_ptr = fmha.pointer_to_llvm_ptr(DUMP_PTR)
        if const_expr(BIAS):
            bias_ptr = fmha.pointer_to_llvm_ptr(Bias)

        v4_ty = Vec.make_type(4, elem_dtype)
        vxf16_type = Vec.make_type(VEC_WIDTH, elem_dtype)

        # ---- Varlen prologue (the forward's, through the shared decoders) ----
        z_i32 = fx.Int32(gpu.block_idx.z)
        if const_expr(prefix_keys):
            total_tiles = (max_seqlen_k + fx.Int32(BLOCK_N - 1)) // fx.Int32(BLOCK_N)
            second = fx.Int32(gpu.block_idx.x) >= total_tiles
            owner_x = fx.Int32(gpu.block_idx.x) - second.select(
                total_tiles, fx.Int32(0)
            )
            split_id = second.select(fx.Int32(1), fx.Int32(0))
            prefix_owner = owner_x < fx.Int32(prefix_keys // BLOCK_N)
        elif const_expr(split_kv):
            split_id = z_i32 % fx.Int32(split_count)
            z_i32 = z_i32 // fx.Int32(split_count)
        seqlen_q_i32, _, _ = fmha.decode_addressing(
            varlen_bits, 0, max_seqlen_q, seqinfo_q0, seqinfo_q1, z_i32
        )
        seqlen_k_i32, _, _ = fmha.decode_addressing(
            varlen_bits, 8, max_seqlen_k, seqinfo_k0, seqinfo_k1, z_i32
        )

        seqlen_q_v = fx.Index(seqlen_q_i32)
        seqlen_k_v = fx.Index(seqlen_k_i32)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_root = lds.qdo.ptr

        tid, wave_id, lane, lane16, klane = fmha.wave_lanes(WARP_SIZE)
        klane_is_zero = fx.Int32(klane) == fx.Int32(0)
        c_zero_v8f32 = Vec.filled(ACC, 0.0, fx.Float32)

        def _exchange(v):
            return fx.Float32(v).shuffle_xor(fx.Int32(16), fx.Int32(WARP_SIZE))

        def wmma_acc(a_op, b_op, c_v8):
            return Vec(wmma_k16(elem_dtype, a_op, b_op, c_v8))

        def _bf16_finite(value):
            bits = fx.BFloat16(value).bitcast(fx.Int16)
            return (bits & fx.Int16(0x7FFF)) < fx.Int16(0x7F80)

        def wmma_compensated(a_op, b_op, residual, c_v8):
            # The original product handles non-finite inputs. Repeating an
            # infinite A in the residual half could add an unwanted inf * 0.
            a = Vec(a_op)
            high_a = Vec.from_elements(
                [
                    _bf16_finite(a[i]).select(fx.BFloat16(a[i]), fx.BFloat16(0.0))
                    for i in range_constexpr(OPW)
                ],
                elem_dtype,
            )
            return Vec(
                wmma_k16(elem_dtype, a_op, b_op, c_v8, a_hi=high_a, b_hi=residual)
            )

        # One KV tile per workgroup column: grid (kv_tile, head_k, batch) for `kv_fastest`, (head_k, kv_tile, batch) for `head_fastest`.
        if const_expr(HEAD_FASTEST):
            head_k = fx.Index(gpu.block_idx.x)
            kv_tile_idx = fx.Index(gpu.block_idx.y)
        else:
            kv_tile_idx = (
                fx.Index(owner_x)
                if const_expr(prefix_keys)
                else fx.Index(gpu.block_idx.x)
            )
            head_k = fx.Index(gpu.block_idx.y)
        start_k_i32 = fx.Int32(kv_tile_idx) * fx.Int32(BLOCK_N)
        start_k = fx.Index(start_k_i32)

        # Under varlen the grid is sized from max_seqlen_k: whole workgroups can lie past this sequence's end.
        _alive = start_k_i32 < seqlen_k_i32
        _k_start_addr = fx.Index(start_k if _alive else fx.Index(0))

        _q_last_i32 = fmha.common_utils.smax(seqlen_q_i32 - fx.Int32(1), fx.Int32(0))
        _k_last_i32 = fmha.common_utils.smax(seqlen_k_i32 - fx.Int32(1), fx.Int32(0))
        q_seq_last = fx.Index(_q_last_i32)
        k_seq_last = fx.Index(_k_last_i32)

        # MQA/GQA: the KV head is shared by `group` query heads and dK/dV sum over all of them, folded into the Q-block loop.
        group_i32 = num_head_q // num_head_k
        if const_expr(KV_ROLE == "dv"):
            # The grid runs over V heads: a V head's group is the query heads that read it.
            group_i32 = num_head_q // num_head_v

        if const_expr(KV_ROLE):
            # The other head count's group size, once per workgroup: its head for a query head is `head_q / _other_group_i32`.
            if const_expr(KV_ROLE == "dk"):
                _other_group_i32 = num_head_q // num_head_v
            else:
                _other_group_i32 = num_head_q // num_head_k

        q_st = (
            fx.Index(stride_q_batch),
            fx.Index(stride_q_head),
            fx.Index(stride_q_seq),
        )
        k_st = (
            fx.Index(stride_k_batch),
            fx.Index(stride_k_head),
            fx.Index(stride_k_seq),
        )
        v_st = (
            fx.Index(stride_v_batch),
            fx.Index(stride_v_head),
            fx.Index(stride_v_seq),
        )
        do_st = (
            fx.Index(stride_do_batch),
            fx.Index(stride_do_head),
            fx.Index(stride_do_seq),
        )
        dk_st = (
            fx.Index(stride_dk_batch),
            fx.Index(stride_dk_head),
            fx.Index(stride_dk_seq),
        )
        dv_st = (
            fx.Index(stride_dv_batch),
            fx.Index(stride_dv_head),
            fx.Index(stride_dv_seq),
        )

        # Each tensor starts where its own offsets say (ragged) or at its batch stride (dense); see `fmha.tensor_origin_gated`.
        _q_origin = fmha.tensor_origin_gated(
            seqinfo_q1, mul_Q, z_i32, stride_q_batch, seqlen_q_i32
        )
        _do_origin = fmha.tensor_origin_gated(
            off_DO, mul_DO, z_i32, stride_do_batch, seqlen_q_i32
        )
        _k_origin = fmha.tensor_origin_gated(
            seqinfo_k1, mul_K, z_i32, stride_k_batch, seqlen_k_i32
        )
        _v_origin = fmha.tensor_origin_gated(
            off_V, mul_V, z_i32, stride_v_batch, seqlen_k_i32
        )
        _dk_origin = fmha.tensor_origin_gated(
            off_DK, mul_DK, z_i32, stride_dk_batch, seqlen_k_i32
        )
        _dv_origin = fmha.tensor_origin_gated(
            off_DV, mul_DV, z_i32, stride_dv_batch, seqlen_k_i32
        )

        sm_log2e = fastmath.mul(sm_scale, fx.Float32(_LOG2E))

        # Column masks: an element is valid iff its column is below the runtime extent (inactive for an exact object).
        qk_cols = fmha.MaskedAxis(
            fx.Index(hdim_qk), active=PADDED_HEAD, elem_dtype=elem_dtype
        )
        vo_cols = fmha.MaskedAxis(
            fx.Index(hdim_vo), active=PADDED_HEAD, elem_dtype=elem_dtype
        )

        def load_global_f16xN(base_ptr, base64, off32, n=VEC_WIDTH):
            if const_expr(direct_width):
                # Direct rows have pitches that are multiples of the physical
                # width; never issue a vector crossing the end of that row.
                col = (fx.Int64(base64) + fx.Int64(off32)) % fx.Int64(direct_width)
                values = []
                for j in range_constexpr(n):
                    valid = col + fx.Int64(j) < fx.Int64(direct_width)
                    safe = valid.select(fx.Int64(off32) + fx.Int64(j), fx.Int64(off32))
                    v = elem_dtype(
                        _pointer_load(
                            elem_type, fmha.split_ptr(base_ptr, base64, safe, elem_type)
                        )
                    )
                    values.append(valid.select(v, elem_dtype(0.0)))
                return Vec.from_elements(values, elem_dtype).ir_value()
            return _pointer_load(
                Vec.make_type(n, elem_dtype),
                fmha.split_ptr(base_ptr, base64, off32, elem_type),
            )

        def store_global_v8f16(base_ptr, base64, off32, val):
            if const_expr(direct_width):
                for j in range_constexpr(ACC):
                    _pointer_store(
                        Vec(val)[j],
                        fmha.split_ptr(
                            base_ptr, base64, fx.Int64(off32) + fx.Int64(j), elem_type
                        ),
                    )
            else:
                _pointer_store(val, fmha.split_ptr(base_ptr, base64, off32, elem_type))

        def store_global_elem(base_ptr, base64, off32, val):
            _pointer_store(val, fmha.split_ptr(base_ptr, base64, off32, elem_type))

        def direct_delta(row):
            # The direct ABI binds saved O, not a materialized Delta plane, to
            # this row-state pointer. O and dO have equal physical strides.
            valid = fx.Int32(row) < seqlen_q_i32
            row = valid.select(fx.Int32(row), fx.Int32(0))
            addr = (
                fx.Int64(z_i32) * stride_do_batch
                + fx.Int64(head_q) * stride_do_head
                + fx.Int64(row) * stride_do_seq
            )
            for j, carried in range(
                fx.Index(0),
                fx.Index(direct_width),
                1,
                init=[fx.as_ir_value(fx.Float32(0.0))],
            ):
                o = elem_dtype(
                    _pointer_load(
                        elem_type, fmha.split_ptr(delta_ptr, addr, j, elem_type)
                    )
                )
                do = elem_dtype(
                    _pointer_load(elem_type, fmha.split_ptr(do_ptr, addr, j, elem_type))
                )
                res = yield [
                    fx.as_ir_value(
                        fx.Float32(carried[0]) + o.to(fx.Float32) * do.to(fx.Float32)
                    )
                ]
            return valid.select(fx.Float32(res), fx.Float32(0.0))

        def store_chunk(cols, write, write_elem, row, col, val):
            """One `acc_elems`-column dK / dV chunk (8 on WMMA, 4 on MFMA16). Padded: a chunk wholly inside the extent is one vector store (16 B, 8 B on MFMA16) and a chunk that straddles it
            stores only its live elements, so the region past the extent (NaN-poisoned by the caller) is never written.
            """
            if const_expr(not PADDED_HEAD):
                write(row, col, val)
                return
            with cmn._if_then(
                _scf.IfOp(fx.as_ir_value(cols.valid(col + fx.Index(ACC - 1))))
            ):
                write(row, col, val)
            straddle = cols.valid(col) & (
                fx.Int64(col + fx.Index(ACC - 1)) >= fx.Int64(cols._bound())
            )
            with cmn._if_then(_scf.IfOp(fx.as_ir_value(straddle))):
                for j in range_constexpr(ACC):
                    with cmn._if_then(
                        _scf.IfOp(fx.as_ir_value(cols.valid(col + fx.Index(j))))
                    ):
                        write_elem(row, col + fx.Index(j), Vec(val)[j])

        def load_global_f32(base_ptr, off64):
            return _pointer_load(
                f32_ty,
                buffer_ops.get_element_ptr(base_ptr, fx.Int64(off64), elem_type=f32_ty),
            )

        # ---- Team decomposition ----
        #   group_of_wave: the 16 KV rows (team) this wave belongs to;  slot = 2 * shard + role inside the team.
        group_of_wave = wave_id // fx.Index(TEAM_WAVES)
        _slot = wave_id % fx.Index(TEAM_WAVES)
        role = (
            fx.Int32(_slot % fx.Index(2)) if const_expr(SPLIT_HEAD_DIM) else fx.Int32(0)
        )
        _role0 = role == fx.Int32(0)
        kv_row_in_tile = group_of_wave * fx.Index(ROWS_PER_WAVE) + lane16
        kv_row_abs = start_k + kv_row_in_tile
        kv_row_abs_i32 = (
            start_k_i32
            + fx.Int32(group_of_wave) * fx.Int32(ROWS_PER_WAVE)
            + fx.Int32(lane16)
        )
        if const_expr(SPLIT_HEAD_DIM):
            _pds_team = fx.Int32(group_of_wave) * fx.Int32(PDS_TEAM_F32) + fx.Int32(
                lane
            )
            _pds_mine = _pds_team + fx.Int32(_slot) * fx.Int32(PDS_SLOT_F32)
            _pds_theirs = _pds_team + (fx.Int32(1) - role) * fx.Int32(PDS_SLOT_F32)
            _rm_base_off = fx.Index(role) * fx.Index(DORM_BASE - QRM_BASE)
            _tr_base_off = fx.Index(role) * fx.Index(DOTR_BASE - QTR_BASE)
            # First K step this wave's shard covers.
            _shard_k0 = fx.Int32(_slot // fx.Index(2)) * fx.Int32(D_STEPS_SHARD)

        # ---- K and V: register-resident packs, one 16-row KV tile per team ----
        _addr_kw_k = dict(
            seqlen_k=seqlen_k_v, seq_last=k_seq_last, hoist=False, clamp=True
        )
        kv_rows = fmha.MaskedAxis(seqlen_k_v)
        k_ap = fmha.Aperture(qk_cols, rows=kv_rows)
        v_ap = fmha.Aperture(vo_cols, rows=kv_rows)
        q_ap = fmha.Aperture(qk_cols, vec_width=VEC_WIDTH)
        do_ap = fmha.Aperture(vo_cols, vec_width=VEC_WIDTH)
        _kv_in, _kv_safe = k_ap.rows.gate(kv_row_abs, kv_row_in_tile)

        if const_expr(BIAS):
            # Bias column of this lane's kv row, clamped into the sequence (a column past it is dead).
            _bias_col = fx.Index(
                (kv_row_abs_i32 < seqlen_k_i32).select(kv_row_abs_i32, _k_last_i32)
            )
            _bias_pitch = fx.Index(stride_b_seq_q)
            if const_expr(BIAS_F32):
                _bias_ty = f32_ty
            else:
                _bias_ty = elem_type

            def load_bias(base64, q_row_i32, q_ok):
                """The bias entry (natural units; the bias type, widened to f32 by the caller) of absolute q row `q_row_i32` at this lane's kv
                column; a row past the sequence is clamped to the last (dead)."""
                _qc = fx.Index(q_ok.select(q_row_i32, _q_last_i32))
                return _pointer_load(
                    _bias_ty,
                    fmha.split_ptr(
                        bias_ptr, base64, _qc * _bias_pitch + _bias_col, _bias_ty
                    ),
                )

        def _read_pack(ap, fetch, k_origin):
            """The resident B operand of one K step: `OPW` contiguous head-dim values of this lane's KV row."""
            c0 = lay.op_origin(k_origin, klane, ABI)
            return _cat(cmn.read_operand_parts(ap, fetch, _kv_safe, c0, _kv_in, ABI))

        if const_expr(KV_ROLE):
            # The in-loop reload gates its kv row with an AND against this dword mask (one VGPR) instead of a per-element select, whose predicates
            # the compiler would keep in scalar registers for the whole loop.
            _kv_keep = _kv_in.select(fx.Int32(-1), fx.Int32(0))

            def _read_pack_reload(ap, fetch, k_origin):
                """`_read_pack` for the in-loop reload: the row gate is a dword AND."""
                c0 = lay.op_origin(k_origin, klane, ABI)
                _w = lay.read_width(ABI)
                _keep = Vec.from_elements([_kv_keep] * (_w // 2), fx.Int32)
                parts = []
                for i in range_constexpr(lay.read_count(ABI)):
                    _c = c0 + fx.Index(_w * i)
                    _raw = ap.cols.discard(
                        fetch(_kv_safe, ap.cols.safe(_c), _w), _c, _w
                    )
                    parts.append(
                        (Vec(_raw).bitcast(fx.Int32) & _keep)
                        .bitcast(elem_dtype)
                        .ir_value()
                    )
                return _cat(parts)

        if const_expr(SPLIT_HEAD_DIM):
            # Role 0 holds K, role 1 holds V, selected once on plain values (the dynamic-branch trap of `fmha_common`).
            _my_addr = fx.Int64(fx.ptrtoint(K)) if _role0 else fx.Int64(fx.ptrtoint(V))
            my_ptr = _llvm.IntToPtrOp(
                ir.Type.parse("!llvm.ptr<1>"), fx.as_ir_value(_my_addr)
            ).result
            _my_st = tuple(_a if _role0 else _b for _a, _b in zip(k_st, v_st))
            _my_origin = _k_origin if _role0 else _v_origin
            my_tbase, my_toff, _ = fmha.make_addr_pair(
                _my_st, head_k, _my_origin, **_addr_kw_k
            )
            my_tile_base = my_tbase(_k_start_addr)
            # The role's own head-dim bound: the K role runs to hdim_qk, the V role to hdim_vo.
            if const_expr(PADDED_HEAD):
                my_cols = fmha.MaskedAxis(
                    fx.Index(_role0.select(fx.Int32(hdim_qk), fx.Int32(hdim_vo))),
                    elem_dtype=elem_dtype,
                )
            else:
                my_cols = fmha.MaskedAxis(
                    fx.Index(hdim_qk), active=False, elem_dtype=elem_dtype
                )
            my_ap = fmha.Aperture(my_cols, rows=kv_rows)

            def fetch_my(row, col, n=VEC_WIDTH):
                return load_global_f16xN(my_ptr, my_tile_base, my_toff(row, col), n)

            if const_expr(not KV_ROLE):
                packs = []
                for ks in range_constexpr(D_STEPS_SHARD):
                    if const_expr(CONTRACTION_SHARDS > 1):
                        _kc = fx.Index((_shard_k0 + fx.Int32(ks)) * fx.Int32(WMMA_K))
                    else:
                        _kc = fx.Index(ks * WMMA_K)
                    packs.append(_read_pack(my_ap, fetch_my, _kc))

            # The output side of the role: dK for role 0, dV for role 1.
            _out_addr = (
                fx.Int64(fx.ptrtoint(DK)) if _role0 else fx.Int64(fx.ptrtoint(DV))
            )
            out_ptr = _llvm.IntToPtrOp(
                ir.Type.parse("!llvm.ptr<1>"), fx.as_ir_value(_out_addr)
            ).result
            _out_st = tuple(_a if _role0 else _b for _a, _b in zip(dk_st, dv_st))
            _out_origin = _dk_origin if _role0 else _dv_origin
            out_tbase, out_toff, _ = fmha.make_addr_pair(
                _out_st, head_k, _out_origin, **_addr_kw_k
            )
        else:
            # A one-gradient build reads the other operand's pack inside the loop, from the head of each query head.
            if const_expr(KV_ROLE != "dv"):
                k_tbase, k_toff, _ = fmha.make_addr_pair(
                    k_st, head_k, _k_origin, **_addr_kw_k
                )
            if const_expr(not KV_ROLE):
                v_tbase, v_toff, _ = fmha.make_addr_pair(
                    v_st, head_k, _v_origin, **_addr_kw_k
                )
            if const_expr(KV_ROLE != "dv"):
                k_tile_base = k_tbase(_k_start_addr)
            if const_expr(not KV_ROLE):
                v_tile_base = v_tbase(_k_start_addr)

            def fetch_k(row, col, n=VEC_WIDTH):
                return load_global_f16xN(k_ptr, k_tile_base, k_toff(row, col), n)

            def fetch_v(row, col, n=VEC_WIDTH):
                return load_global_f16xN(v_ptr, v_tile_base, v_toff(row, col), n)

            if const_expr(KV_ROLE != "dv"):
                k_packs = [
                    _read_pack(k_ap, fetch_k, fx.Index(ks * WMMA_K))
                    for ks in range_constexpr(D_STEPS)
                ]
            if const_expr(not KV_ROLE):
                v_packs = [
                    _read_pack(v_ap, fetch_v, fx.Index(ks * WMMA_K))
                    for ks in range_constexpr(DV_STEPS)
                ]

        # ---- Staging geometry: one cooperative load per tensor, row-major and (written from registers) transposed ----
        q_row_in_batch = tid // QRM_TPR
        q_col_base = (tid % QRM_TPR) * VEC_WIDTH
        do_row_in_batch = tid // DORM_TPR
        do_col_base = (tid % DORM_TPR) * VEC_WIDTH

        def _stage(
            lds_qdo, ap, fetch, row, col, rm_base, rm_stride, tr_base, tr_stride
        ):
            """One thread's 8 elements at (row, col) of the Q (dO) block into LDS: row-major, and transposed when the tile exists. Columns
            past the aperture's runtime extent are zeroed (a padded head)."""
            vec = ap.read_vec(fetch, row, col)
            fmha.lds_store_vx(lds_qdo, vec, rm_base + row * rm_stride + col, VEC_WIDTH)
            if const_expr(KEEP_TR_TILES):
                for j in range_constexpr(VEC_WIDTH):
                    fx.ptr_store(
                        Vec(vec)[j],
                        lds_qdo
                        + fx.Int32(tr_base + (col + fx.Index(j)) * tr_stride + row),
                    )

        def _lds_vec(lds_qdo, idx, n):
            """`n` contiguous 16-bit elements from LDS element index `idx`, in 8-byte pieces (rows are 8-byte aligned only)."""
            return _cat(
                [
                    fx.ptr_load(
                        lds_qdo + fx.Int32(idx + fx.Index(4 * i)), result_type=v4_ty
                    )
                    for i in range_constexpr(n // 4)
                ]
            )

        def _tr_operand(lds_qdo, rm_base, rm_stride, tr_base, tr_stride, d_col, q0):
            """A operand contracted over q: Q^T / dO^T row `d_col` (head dim), K values q0 ... from the transposed tile or, derived,
            strided out of the row-major tile."""
            if const_expr(KEEP_TR_TILES):
                return _lds_vec(
                    lds_qdo,
                    lay.lds_rowmajor_operand(tr_base, tr_stride, d_col, q0, klane, ABI),
                    OPW,
                )
            if const_expr(TRANSPOSE_LOAD):
                row = (
                    fx.Int32(q0)
                    + fx.Int32(klane) * fx.Int32(8)
                    + fx.Int32(lane) % fx.Int32(8)
                )
                col = (
                    fx.Int32(d_col)
                    - fx.Int32(lane16)
                    + (fx.Int32(lane16) // fx.Int32(8)) * fx.Int32(8)
                )
                addr = _arith.AddIOp(
                    fx.as_ir_value(fx.ptrtoint(lds_qdo)),
                    fx.as_ir_value(
                        (fx.Int32(rm_base) + row * fx.Int32(rm_stride) + col)
                        * fx.Int32(2)
                    ),
                ).result
                ptr = _llvm.IntToPtrOp(_llvm.PointerType.get(3), addr).result
                return rocdl.ds_load_tr16_b128(Vec.make_type(8, elem_dtype), ptr)
            offs = lay.lds_transposed_operand(rm_base, rm_stride, d_col, q0, klane, ABI)
            return Vec.from_elements(
                [fx.ptr_load(lds_qdo + fx.Int32(o)) for o in offs], elem_dtype
            )

        def _pack(vals):
            """f32 values to one 16-bit WMMA / MFMA operand; bf16 by truncation (`fmha.bf16_trunc_pack_v8`) or, with the `rne` knob, round to nearest even."""
            if const_expr(dtype_str == "bf16"):
                return _cat(
                    [
                        Vec(_part)
                        for _part in cmn.bf16_pack_parts(vals, elem_dtype, RNE, ABI)
                    ]
                )
            return Vec.from_elements(
                [fx.Float32(v).to(elem_dtype) for v in vals], elem_dtype
            )

        def _rounding_residual(vals, hi):
            # Preserve the sign when rounding overshoots. The primary half
            # already carries exceptional values; do not add inf - inf.
            packed = Vec(hi)
            return _pack(
                [
                    _bf16_finite(packed[i]).select(
                        fx.Float32(vals[i]) - fx.BFloat16(packed[i]).to(fx.Float32),
                        fx.Float32(0.0),
                    )
                    for i in range_constexpr(OPW)
                ]
            )

        # ---- Visited Q blocks: the whole sequence (plain), or the Q blocks the mask lets reach this KV tile (causal), times the GQA group ----
        if const_expr(CAUSAL):
            # The per-sequence bounds define key visibility as i - wl <= c <= i + wr.
            _wl, _wr = resolve_window(
                window_left, window_right, seqlen_q_i32, seqlen_k_i32, rt_flags
            )
            # Columns per row (one unsigned compare of `c - (i - wl)` against it, as `rdna_layout_gfx11.kv_window`); <= 0: no row sees a key.
            _span_w = _wl + _wr + fx.Int32(1)
            # Q rows that see some key of this tile: [q_lo, q_hi) from the union of the band over the tile's live kv columns.
            _kv_end = fmha.common_utils.smin(
                start_k_i32 + fx.Int32(BLOCK_N), seqlen_k_i32
            )
            _q_lo = fmha.common_utils.smax(start_k_i32 - _wr, fx.Int32(0))
            _q_hi = fmha.common_utils.smin(_kv_end + _wl, seqlen_q_i32)
            _first_blk = _q_lo // fx.Int32(Q_TOKENS)
            _any_live = _alive & (_span_w > fx.Int32(0)) & (_q_hi > _q_lo)
            _n_blocks_i32 = _any_live.select(
                (_q_hi + fx.Int32(Q_TOKENS - 1)) // fx.Int32(Q_TOKENS) - _first_blk,
                fx.Int32(0),
            )
            _kv_wl = kv_row_abs_i32 + _wl
        else:
            _n_blocks_i32 = (
                (seqlen_q_i32 + fx.Int32(BLOCK_M - 1)) // fx.Int32(BLOCK_M)
                if _alive
                else fx.Int32(0)
            )
        _nb_safe_i32 = fmha.common_utils.smax(_n_blocks_i32, fx.Int32(1))
        if const_expr(pack_query_heads):
            _total_i32 = _n_blocks_i32
        else:
            _total_i32 = group_i32 * _n_blocks_i32

        if const_expr(DROPOUT):
            # Plane stride from the launch maxima (the gfx950 / gfx1201 contract), never the sequence's own lengths.
            _ph_seed = fmha.philox_seed_value(philox_seed_ptr)
            _ph_off = fmha.philox_offset_base(philox_offset1, philox_offset2)
            _ph_stride = PHILOX.grid_plane(
                _ph_off, fx.Int32(0), max_seqlen_q, max_seqlen_k
            )[1]
            # One aligned quartet shares a counter for each query row. Its
            # lane-local word index also selects the two rows this lane draws.
            _ph_slot = fx.Int32(lane16) & fx.Int32(3)
            _ph_quad = fx.Int32(lane) & fx.Int32(28)
            _ph_bit_upper = _ph_slot + fx.Int32(4)

        # ---- Dump preamble: header words, written by the thread whose id is the word index ----
        if const_expr(DUMP):
            _dump_wg = (
                (fx.Int32(gpu.block_idx.x) == fx.Int32(0))
                & (fx.Int32(gpu.block_idx.y) == fx.Int32(0))
                & (z_i32 == fx.Int32(0))
            )
            _tid_i32 = fx.Int32(tid)
            _hdr = fx.Int32(0)
            for _wi in range_constexpr(len(_DUMP_HEADER_WORDS)):
                _hdr = (_tid_i32 == fx.Int32(_DUMP_HEADER_WORDS[_wi][0])).select(
                    fx.Int32(_DUMP_HEADER_WORDS[_wi][1]), _hdr
                )
            _hdr = (_tid_i32 == fx.Int32(5)).select(_total_i32, _hdr)
            if _dump_wg & (_tid_i32 < fx.Int32(_DUMP_HEADER_F32)):
                _pointer_store(
                    fx.as_ir_value(_hdr),
                    buffer_ops.get_element_ptr(
                        dump_ptr, fx.Int64(_tid_i32), elem_type=i32_ty
                    ),
                )

        def _dump_store8(off, vals):
            """Eight f32 (element r of this lane) at f32 index `off`."""
            for _r in range_constexpr(ACC):
                _pointer_store(
                    fx.as_ir_value(fx.Float32(vals[_r])),
                    buffer_ops.get_element_ptr(
                        dump_ptr, fx.Int64(off + fx.Int32(_r)), elem_type=f32_ty
                    ),
                )

        def accumulate_tile(
            _bi_i32,
            _iter_args,
            head_q,
            _it_i32,
            _rowq_base,
            q_addr,
            do_addr,
            masked,
            packs,
            k_packs,
            v_packs,
            slot=None,
            prefetched=False,
        ):
            lds_qdo = lds_root
            if const_expr(slot is not None):
                lds_qdo = lds_root + slot * fx.Int32(LDS_TOTAL)
            _lds_byte_base = fx.as_ir_value(fx.ptrtoint(lds_qdo))
            accs = [_iter_args[i] for i in range_constexpr(N_ACC)]
            if const_expr(DROPOUT):
                _ph_plane = fx.Int32(z_i32) * fx.Int32(num_head_q) + fx.Int32(head_q)
                _ph_base = cmn.philox_plane_base(
                    _ph_off, _ph_plane, max_seqlen_q, _ph_stride, rt_flags
                )
            _q_row_start_i32 = _bi_i32 * fx.Int32(Q_TOKENS)
            if const_expr(pack_query_heads):

                def _fetch_q(row, col):
                    token = fx.Index(
                        fmha.common_utils.smin(
                            _q_row_start_i32
                            + fx.Int32(row) // fx.Int32(HEADS_PER_TOKEN),
                            _q_last_i32,
                        )
                    )
                    offset = (head_q + row % fx.Index(HEADS_PER_TOKEN)) * q_st[
                        1
                    ] + token * q_st[2]
                    return load_global_f16xN(q_ptr, _q_origin + offset, col)

                def _fetch_do(row, col):
                    token = fx.Index(
                        fmha.common_utils.smin(
                            _q_row_start_i32
                            + fx.Int32(row) // fx.Int32(HEADS_PER_TOKEN),
                            _q_last_i32,
                        )
                    )
                    offset = (head_q + row % fx.Index(HEADS_PER_TOKEN)) * do_st[
                        1
                    ] + token * do_st[2]
                    return load_global_f16xN(do_ptr, _do_origin + offset, col)

            else:
                _q_row_start = fx.Index(_q_row_start_i32)
                if const_expr(not causal_intervals):
                    addr_kw = dict(
                        seqlen_k=seqlen_q_v,
                        seq_last=q_seq_last,
                        hoist=False,
                        clamp=True,
                    )
                    _, _, q_addr = fmha.make_addr_pair(
                        q_st, head_q, _q_origin, **addr_kw
                    )
                    _, _, do_addr = fmha.make_addr_pair(
                        do_st, head_q, _do_origin, **addr_kw
                    )
                _fetch_q = fmha.reader(
                    q_addr, lambda b, o: load_global_f16xN(q_ptr, b, o)
                )(_q_row_start)
                _fetch_do = fmha.reader(
                    do_addr, lambda b, o: load_global_f16xN(do_ptr, b, o)
                )(_q_row_start)

            # VRAM -> LDS. Rows past seqlen_q are clamped by the address closure (a duplicate of a real row); the P mask below
            # keeps them out of the answer.
            def stage_cooperative():
                for _b in range_constexpr(QRM_BATCHES):
                    _qrow = q_row_in_batch + fx.Index(_b * QRM_RPB)
                    if const_expr(QRM_GUARD):
                        _when(
                            _qrow < fx.Index(BLOCK_M),
                            lambda: _stage(
                                lds_qdo,
                                q_ap,
                                _fetch_q,
                                _qrow,
                                q_col_base,
                                QRM_BASE,
                                QRM_STRIDE,
                                QTR_BASE,
                                QTR_STRIDE,
                            ),
                        )
                    else:
                        _stage(
                            lds_qdo,
                            q_ap,
                            _fetch_q,
                            _qrow,
                            q_col_base,
                            QRM_BASE,
                            QRM_STRIDE,
                            QTR_BASE,
                            QTR_STRIDE,
                        )
                for _b in range_constexpr(DORM_BATCHES):
                    _dorow = do_row_in_batch + fx.Index(_b * DORM_RPB)
                    if const_expr(DORM_GUARD):
                        _when(
                            _dorow < fx.Index(BLOCK_M),
                            lambda: _stage(
                                lds_qdo,
                                do_ap,
                                _fetch_do,
                                _dorow,
                                do_col_base,
                                DORM_BASE,
                                DORM_STRIDE,
                                DOTR_BASE,
                                DOTR_STRIDE,
                            ),
                        )
                    else:
                        _stage(
                            lds_qdo,
                            do_ap,
                            _fetch_do,
                            _dorow,
                            do_col_base,
                            DORM_BASE,
                            DORM_STRIDE,
                            DOTR_BASE,
                            DOTR_STRIDE,
                        )

            if const_expr(ring_tdm):
                if not prefetched:
                    stage_cooperative()
            elif const_expr(tdm_transport):
                q_slab = fx.Int64(fx.ptrtoint(Q)) + (
                    fx.Int64(_q_origin) + fx.Int64(head_q) * stride_q_head
                ) * fx.Int64(2)
                do_slab = fx.Int64(fx.ptrtoint(DO)) + (
                    fx.Int64(_do_origin) + fx.Int64(head_q) * stride_do_head
                ) * fx.Int64(2)
                use_tdm = (
                    (q_slab % fx.Int64(16) == fx.Int64(0))
                    & (do_slab % fx.Int64(16) == fx.Int64(0))
                    & (stride_q_seq % fx.Int64(8) == fx.Int64(0))
                    & (stride_do_seq % fx.Int64(8) == fx.Int64(0))
                    & (stride_q_seq >= fx.Int64(BLOCK_DMODEL))
                    & (stride_do_seq >= fx.Int64(BLOCK_DMODEL_V))
                    & (stride_q_seq < fx.Int64(1 << 30))
                    & (stride_do_seq < fx.Int64(1 << 30))
                    & (_q_row_start_i32 + fx.Int32(BLOCK_M) <= seqlen_q_i32)
                )
                if use_tdm:
                    transport_ptr = fx.PointerType.get(
                        elem_ty=elem_dtype.ir_type,
                        address_space=fx.AddressSpace.Global,
                        alignment=16,
                    )
                    ctx = ProducerCtx(
                        producer_warp=fx.Int32(wave_id),
                        num_producer_warps=NUM_WAVES,
                        lane_idx=fx.Int32(lane),
                    )
                    for slab, stride, offset, pitch in (
                        (q_slab, stride_q_seq, QRM_BASE, QRM_STRIDE),
                        (do_slab, stride_do_seq, DORM_BASE, DORM_STRIDE),
                    ):
                        desc = _tdm_band_descriptor(
                            bases=[
                                fx.Int32(fx.ptrtoint(lds_qdo)) + fx.Int32(offset * 2)
                            ],
                            n_block=BLOCK_M,
                            hdim=BLOCK_DMODEL,
                            padded_row_bytes=pitch * 2,
                            pad_elems=pitch - BLOCK_DMODEL,
                            ptr_x=fx.inttoptr(transport_ptr, slab),
                            stride_seq=stride,
                            stride_head=fx.Int64(0),
                            head=fx.Int32(0),
                            row0=fx.Int64(_q_row_start_i32),
                            valid=fx.Int32(BLOCK_M),
                            ctx=ctx,
                            elem_dtype=elem_dtype,
                        )
                        desc.async_load()
                    tdm_ops.tensor_wait(0)
                else:
                    stage_cooperative()
            else:
                stage_cooperative()

            if const_expr(BIAS):
                # (batch, q head) base of the bias plane; the group loop moves the head. A bias is dense: ragged graphs with a bias decline.
                _bias_base = fx.Index(z_i32) * fx.Index(
                    stride_b_batch
                ) + head_q * fx.Index(stride_b_head)

            # LSE' (premultiplied by log2 e; natural for a bias object) and Delta of this Q block, once per iteration for every wave.
            if const_expr(not (causal_intervals or pack_query_heads)):
                _rowq_base = fmha.stats_ws_base(z_i32, head_q, num_head_q, max_seqlen_q)
            for _rb in range_constexpr(_ROWQ_BATCHES):
                _r = fx.Int32(tid) + fx.Int32(_rb * BLOCK_SIZE)
                if _r < fx.Int32(BLOCK_M):
                    if const_expr(pack_query_heads):
                        _rr = _q_row_start_i32 + _r // fx.Int32(HEADS_PER_TOKEN)
                        stats_base = fmha.stats_ws_base(
                            z_i32,
                            head_q + fx.Index(_r % fx.Int32(HEADS_PER_TOKEN)),
                            num_head_q,
                            max_seqlen_q,
                        )
                    else:
                        _rr = _q_row_start_i32 + _r
                        stats_base = _rowq_base
                    if const_expr(masked):
                        _ok = _rr < seqlen_q_i32
                        _o = stats_base + fx.Index(
                            fx.Index(_rr) if _ok else fx.Index(0)
                        )
                    else:
                        _o = stats_base + fx.Index(_rr)
                    if const_expr(direct_width):
                        lse = fx.Float32(load_global_f32(l_ptr, _o))
                        # Preserve the empty-row sentinel outside of the
                        # finite-only contraction arithmetic.
                        empty = (
                            lse.bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)
                        ) == fx.Int32(0x7F800000)
                        lse = empty.select(
                            fx.Float32(float("inf")),
                            fastmath_e.mul(lse, fx.Float32(_LOG2E)),
                        )
                    if const_expr(BIAS):
                        fmha.lds_f32_store(
                            _lds_byte_base,
                            ROWQ_BYTE0,
                            _r,
                            fx.Float32(load_global_f32(l_ptr, _o)),
                        )
                    else:
                        fmha.lds_f32_store(
                            _lds_byte_base,
                            ROWQ_BYTE0,
                            _r,
                            (
                                lse
                                if const_expr(direct_width)
                                else fastmath.mul(
                                    fx.Float32(load_global_f32(l_ptr, _o)),
                                    fx.Float32(_LOG2E),
                                )
                            ),
                        )
                    fmha.lds_f32_store(
                        _lds_byte_base,
                        ROWQ_BYTE0,
                        _r + fx.Int32(BLOCK_M),
                        (
                            direct_delta(_rr)
                            if const_expr(direct_width)
                            else load_global_f32(delta_ptr, _o)
                        ),
                    )
            gpu.barrier()

            if const_expr(DUMP):
                # The executed position of this iteration is `_it`; the slot is its label (0, 1, last when n_iter >= 3), -1 if none.
                _dslot = (_it_i32 == fx.Int32(0)).select(
                    fx.Int32(0),
                    (_it_i32 == fx.Int32(1)).select(
                        fx.Int32(1),
                        (_it_i32 == _total_i32 - fx.Int32(1)).select(
                            fx.Int32(2), fx.Int32(-1)
                        ),
                    ),
                )
                _dump_on = _dump_wg & (_dslot >= fx.Int32(0))
                _dump_base = fx.Int32(_DUMP_HEADER_F32) + _dslot * fx.Int32(
                    DUMP_SLOT_F32
                )
                if _dump_on & (_tid_i32 == fx.Int32(8) + _dslot):
                    _pointer_store(
                        fx.as_ir_value(_bi_i32),
                        buffer_ops.get_element_ptr(
                            dump_ptr, fx.Int64(fx.Int32(8) + _dslot), elem_type=i32_ty
                        ),
                    )
                _dump_s_tile = fx.Int32(group_of_wave) * fx.Int32(
                    N_STR * _DUMP_TILE_F32
                ) + fx.Int32(lane) * fx.Int32(ACC)
                _dump_s_writer = _dump_on & (fx.Int32(_slot) == fx.Int32(0))

            if const_expr(KV_ROLE):
                # The resident operand of the other head count follows the query head: dK-only re-reads V from head `head_q / (Hq / Hv)`, dV-only
                # re-reads K from head `head_q / (Hq / Hk)`; the resident operand of the own head count is read again from the grid head.
                _head_other = fx.Index(fx.Int32(head_q) // _other_group_i32)
                if const_expr(SPLIT_HEAD_DIM):
                    if const_expr(KV_ROLE == "dk"):
                        _head_mine = fx.Index(
                            _role0.select(fx.Int32(head_k), fx.Int32(_head_other))
                        )
                    else:
                        _head_mine = fx.Index(
                            _role0.select(fx.Int32(_head_other), fx.Int32(head_k))
                        )
                    _it_tbase, _it_toff, _ = fmha.make_addr_pair(
                        _my_st, _head_mine, _my_origin, **_addr_kw_k
                    )
                    _it_tile_base = _it_tbase(_k_start_addr)
                    packs = []
                    for ks in range_constexpr(D_STEPS_SHARD):
                        if const_expr(CONTRACTION_SHARDS > 1):
                            _kc = fx.Index(
                                (_shard_k0 + fx.Int32(ks)) * fx.Int32(WMMA_K)
                            )
                        else:
                            _kc = fx.Index(ks * WMMA_K)
                        packs.append(
                            _read_pack_reload(
                                my_ap,
                                lambda row, col, n=VEC_WIDTH: load_global_f16xN(
                                    my_ptr, _it_tile_base, _it_toff(row, col), n
                                ),
                                _kc,
                            )
                        )
                elif const_expr(KV_ROLE == "dk"):
                    _it_tbase, _it_toff, _ = fmha.make_addr_pair(
                        v_st, _head_other, _v_origin, **_addr_kw_k
                    )
                    _it_tile_base = _it_tbase(_k_start_addr)
                    v_packs = [
                        _read_pack_reload(
                            v_ap,
                            lambda row, col, n=VEC_WIDTH: load_global_f16xN(
                                v_ptr, _it_tile_base, _it_toff(row, col), n
                            ),
                            fx.Index(ks * WMMA_K),
                        )
                        for ks in range_constexpr(DV_STEPS)
                    ]
                else:
                    _it_tbase, _it_toff, _ = fmha.make_addr_pair(
                        k_st, _head_other, _k_origin, **_addr_kw_k
                    )
                    _it_tile_base = _it_tbase(_k_start_addr)
                    k_packs = [
                        _read_pack_reload(
                            k_ap,
                            lambda row, col, n=VEC_WIDTH: load_global_f16xN(
                                k_ptr, _it_tile_base, _it_toff(row, col), n
                            ),
                            fx.Index(ks * WMMA_K),
                        )
                        for ks in range_constexpr(D_STEPS)
                    ]

            if const_expr(score_relay):
                # Publish both score fragments into disjoint LDS buffers before
                # exchanging S and dP; the consumer still processes one fragment at a time.
                _mine_all = []
                for qsub in range_constexpr(Q_SUBTILES):
                    _qs = qsub * WMMA_M
                    _mine = fx.as_ir_value(c_zero_v8f32)

                    def score_operand(ks):
                        if const_expr(CONTRACTION_SHARDS > 1):
                            _kc = fx.Index(
                                (_shard_k0 + fx.Int32(ks)) * fx.Int32(WMMA_K)
                            )
                        else:
                            _kc = fx.Index(ks * WMMA_K)
                        _a_op = _lds_vec(
                            lds_qdo,
                            lay.lds_rowmajor_operand(
                                QRM_BASE,
                                QRM_STRIDE,
                                fx.Index(_qs) + lane16,
                                _kc,
                                klane,
                                ABI,
                            )
                            + _rm_base_off,
                            OPW,
                        )
                        return _a_op

                    for pair in range_constexpr(D_STEPS_SHARD // 2):
                        lo = pair * 2
                        _mine = Vec(
                            wmma_k16(
                                elem_dtype,
                                score_operand(lo),
                                packs[lo],
                                _mine,
                                a_hi=score_operand(lo + 1),
                                b_hi=packs[lo + 1],
                            )
                        )
                    _mine_all.append(_mine)
                    _buf = (qsub % LY.pds_bufs) * PDS_BUF_F32
                    for _si in range_constexpr(ACC):
                        fmha.lds_f32_store(
                            _lds_byte_base,
                            PDS_BYTE0,
                            _pds_mine + fx.Int32(_buf + _si * WARP_SIZE),
                            fx.Float32(Vec(_mine)[_si]),
                        )
                gpu.barrier()

            for qsub in range_constexpr(Q_SUBTILES):
                _qs = qsub * WMMA_M

                # ==== GEMM1 (and dP): partial or full S [q][kv] = Q . K^T ====
                if const_expr(SPLIT_HEAD_DIM):
                    # One GEMM per wave: role 0 makes S, role 1 makes dP, over its shard's columns.
                    if const_expr(score_relay):
                        _mine = _mine_all[qsub]
                        _buf = (qsub % LY.pds_bufs) * PDS_BUF_F32
                    else:
                        _mine = fx.as_ir_value(c_zero_v8f32)

                        def operand(ks):
                            if const_expr(CONTRACTION_SHARDS > 1):
                                _kc = fx.Index(
                                    (_shard_k0 + fx.Int32(ks)) * fx.Int32(WMMA_K)
                                )
                            else:
                                _kc = fx.Index(ks * WMMA_K)
                            return _lds_vec(
                                lds_qdo,
                                lay.lds_rowmajor_operand(
                                    QRM_BASE,
                                    QRM_STRIDE,
                                    fx.Index(_qs) + lane16,
                                    _kc,
                                    klane,
                                    ABI,
                                )
                                + _rm_base_off,
                                OPW,
                            )

                        if const_expr(pack_query_heads):
                            for pair in range_constexpr(D_STEPS_SHARD // 2):
                                lo = pair * 2
                                _mine = Vec(
                                    wmma_k16(
                                        elem_dtype,
                                        operand(lo),
                                        packs[lo],
                                        _mine,
                                        a_hi=operand(lo + 1),
                                        b_hi=packs[lo + 1],
                                    )
                                )
                        else:
                            for ks in range_constexpr(D_STEPS_SHARD):
                                _mine = wmma_acc(operand(ks), packs[ks], _mine)
                        _buf = (qsub % LY.pds_bufs) * PDS_BUF_F32
                        for _si in range_constexpr(ACC):
                            fmha.lds_f32_store(
                                _lds_byte_base,
                                PDS_BYTE0,
                                _pds_mine + fx.Int32(_buf + _si * WARP_SIZE),
                                fx.Float32(Vec(_mine)[_si]),
                            )
                        gpu.barrier()
                    if const_expr(CONTRACTION_SHARDS == 1):
                        # Relay: write mine, read the partner's; both waves then hold S and dP.
                        _other = [
                            fmha.lds_f32_load(
                                _lds_byte_base,
                                PDS_BYTE0,
                                _pds_theirs + fx.Int32(_buf + _si * WARP_SIZE),
                            )
                            for _si in range_constexpr(ACC)
                        ]
                        _s_vals = []
                        _dp_vals = []
                        for _si in range_constexpr(ACC):
                            _mv = fx.Float32(Vec(_mine)[_si])
                            _ov = fx.Float32(_other[_si])
                            _s_vals.append(_role0.select(_mv, _ov))
                            _dp_vals.append(_role0.select(_ov, _mv))
                    else:
                        # Reduce: slot = 2 * shard + role, so the even slots sum to S and the odd ones to dP.
                        _s_vals = []
                        _dp_vals = []
                        for _si in range_constexpr(ACC):
                            _s_sum = None
                            _dp_sum = None
                            for _c_sh in range_constexpr(CONTRACTION_SHARDS):
                                _sv_c = fmha.lds_f32_load(
                                    _lds_byte_base,
                                    PDS_BYTE0,
                                    _pds_team
                                    + fx.Int32(
                                        _buf
                                        + (2 * _c_sh) * PDS_SLOT_F32
                                        + _si * WARP_SIZE
                                    ),
                                )
                                _dv_c = fmha.lds_f32_load(
                                    _lds_byte_base,
                                    PDS_BYTE0,
                                    _pds_team
                                    + fx.Int32(
                                        _buf
                                        + (2 * _c_sh + 1) * PDS_SLOT_F32
                                        + _si * WARP_SIZE
                                    ),
                                )
                                _s_sum = (
                                    _sv_c if _c_sh == 0 else fastmath.add(_s_sum, _sv_c)
                                )
                                _dp_sum = (
                                    _dv_c
                                    if _c_sh == 0
                                    else fastmath.add(_dp_sum, _dv_c)
                                )
                            _s_vals.append(_s_sum)
                            _dp_vals.append(_dp_sum)
                else:

                    def score_fragment(base, stride, step):
                        return _lds_vec(
                            lds_qdo,
                            lay.lds_rowmajor_operand(
                                base,
                                stride,
                                fx.Index(_qs) + lane16,
                                fx.Index(step * WMMA_K),
                                klane,
                                ABI,
                            ),
                            OPW,
                        )

                    def score(base, stride, resident, steps):
                        acc = fx.as_ir_value(c_zero_v8f32)
                        if const_expr(native_k32):
                            for pair in range_constexpr(steps // 2):
                                lo = pair * 2
                                acc = Vec(
                                    wmma_k16(
                                        elem_dtype,
                                        score_fragment(base, stride, lo),
                                        resident[lo],
                                        acc,
                                        a_hi=score_fragment(base, stride, lo + 1),
                                        b_hi=resident[lo + 1],
                                    )
                                )
                        else:
                            for step in range_constexpr(steps):
                                acc = wmma_acc(
                                    score_fragment(base, stride, step),
                                    resident[step],
                                    acc,
                                )
                        return [fx.Float32(Vec(acc)[i]) for i in range_constexpr(ACC)]

                    _s_vals = score(QRM_BASE, QRM_STRIDE, k_packs, D_STEPS)
                    if const_expr(not NO_DK):
                        _dp_vals = score(DORM_BASE, DORM_STRIDE, v_packs, DV_STEPS)

                # ==== P and dS: element r of a lane is q row `acc_row(r)` of this sub-tile at kv column `lane16` ====
                if const_expr(masked):
                    _kv_dead = kv_row_abs_i32 >= seqlen_k_i32
                if const_expr(BIAS):
                    # All eight loads first, then the converts.
                    _bias_raw = [
                        load_bias(
                            _bias_base,
                            _q_row_start_i32
                            + fx.Int32(_qs)
                            + fx.Int32(lay.acc_row(_si, klane, ABI)),
                            (
                                _q_row_start_i32
                                + fx.Int32(_qs)
                                + fx.Int32(lay.acc_row(_si, klane, ABI))
                            )
                            < seqlen_q_i32,
                        )
                        for _si in range_constexpr(ACC)
                    ]
                    if const_expr(BIAS_F32):
                        _bias_nat = [fx.Float32(_b) for _b in _bias_raw]
                    else:
                        _bias_nat = [
                            fx.Float32(elem_dtype(_b).to(fx.Float32))
                            for _b in _bias_raw
                        ]
                if const_expr(DROPOUT):
                    # Compute two keep nibbles in each lane and exchange the
                    # packed results. Even inactive KV lanes produce draws.
                    _keep_bits = fx.Int32(0)
                    for _half in range_constexpr(2):
                        _producer_q = (
                            _q_row_start_i32
                            + fx.Int32(_qs)
                            + fx.Int32(
                                lay.acc_row(_ph_slot + fx.Int32(4 * _half), klane, ABI)
                            )
                        )
                        _poff = PHILOX.grid_offset(
                            _ph_base, _ph_stride, _producer_q, kv_row_abs_i32
                        )
                        _words = keep_mask(PHILOX.u32(_ph_seed, _poff), idropout_p)
                        for _word in range_constexpr(4):
                            _keep_bits = _keep_bits | _words[_word].select(
                                fx.Int32(1 << (4 * _half + _word)), fx.Int32(0)
                            )
                    _keep_rows = [
                        fx.Int32(
                            rocdl.ds_bpermute(
                                fx.Int32.ir_type,
                                fx.as_ir_value((_ph_quad + fx.Int32(_r)) * fx.Int32(4)),
                                fx.as_ir_value(_keep_bits),
                            )
                        )
                        for _r in range_constexpr(4)
                    ]
                _p_vals = []
                _ds_vals = []
                _pdrop_vals = []
                _dpd_vals = []
                _s_dump = []
                for _si in range_constexpr(ACC):
                    _lrow = fx.Int32(_qs) + fx.Int32(lay.acc_row(_si, klane, ABI))
                    if const_expr(pack_query_heads):
                        _q_row_i32 = _q_row_start_i32 + _lrow // fx.Int32(
                            HEADS_PER_TOKEN
                        )
                    else:
                        _q_row_i32 = _q_row_start_i32 + _lrow
                    if const_expr(masked):
                        _q_ok = _q_row_i32 < seqlen_q_i32
                    _lse2 = fx.Float32(
                        fmha.lds_f32_load(_lds_byte_base, ROWQ_BYTE0, _lrow)
                    )
                    if const_expr(direct_width):
                        _empty = _lse2.bitcast(fx.Int32) == fx.Int32(0x7F800000)
                        _lse2 = _empty.select(fx.Float32(0.0), _lse2)
                    _di = fx.Float32(
                        fmha.lds_f32_load(
                            _lds_byte_base, ROWQ_BYTE0, _lrow + fx.Int32(BLOCK_M)
                        )
                    )
                    # p = exp2(sm_scale log2e S - lse log2e), or exp2((sm_scale S + bias - lse) log2e) for a bias object (`_lse2` is then the natural lse);
                    # a row no key reaches carries lse = +inf, which makes p exactly 0.
                    if const_expr(BIAS):
                        _e = fastmath_e.mul(
                            fastmath_e.sub(
                                fastmath_e.add(
                                    fastmath_e.mul(fx.Float32(_s_vals[_si]), sm_scale),
                                    _bias_nat[_si],
                                ),
                                _lse2,
                            ),
                            fx.Float32(_LOG2E),
                        )
                    else:
                        _e = fastmath.sub(
                            fastmath.mul(fx.Float32(_s_vals[_si]), sm_log2e), _lse2
                        )
                    _p = fx.Float32(rocdl.exp2(f32_ty, fx.as_ir_value(_e)))
                    if const_expr(direct_width):
                        _p = _empty.select(fx.Float32(0.0), _p)
                    if const_expr(masked):
                        _dead = _kv_dead | (_q_ok == fx.Boolean(False))
                        if const_expr(CAUSAL):
                            _rel = _kv_wl - _q_row_i32
                            _dead = _dead | (_rel < fx.Int32(0)) | (_rel >= _span_w)
                        _p = _dead.select(fx.Float32(0.0), _p)
                    _p_vals.append(_p)
                    if const_expr(DROPOUT):
                        _bit = _ph_slot if const_expr(_si < 4) else _ph_bit_upper
                        _keep = (
                            (_keep_rows[_si % 4] >> _bit) & fx.Int32(1)
                        ) != fx.Int32(0)
                        # dV takes the dropped, rescaled P; dS keeps the undropped P and a dropped, rescaled dP.
                        _pdrop_vals.append(
                            _keep.select(
                                fastmath.mul(_p, dropout_scale), fx.Float32(0.0)
                            )
                        )
                        if const_expr(not NO_DK):
                            _dpv = _keep.select(
                                fastmath.mul(fx.Float32(_dp_vals[_si]), dropout_scale),
                                fx.Float32(0.0),
                            )
                    else:
                        _pdrop_vals.append(_p)
                        if const_expr(not NO_DK):
                            _dpv = fx.Float32(_dp_vals[_si])
                    if const_expr(not NO_DK):
                        _dpd_vals.append(_dpv)
                        _ds = fastmath.mul(_p, fastmath.sub(_dpv, _di))
                        if const_expr(CAUSAL and masked):
                            _ds = _dead.select(fx.Float32(0.0), _ds)
                        _ds_vals.append(_ds)
                    if const_expr(CAUSAL and masked):
                        _s_dump.append(
                            _dead.select(
                                fx.Float32(float("-inf")),
                                fastmath.mul(fx.Float32(_s_vals[_si]), sm_scale),
                            )
                        )
                    if const_expr(BIAS):
                        _s_dump.append(
                            _dead.select(
                                fx.Float32(float("-inf")),
                                fastmath_e.add(
                                    fastmath_e.mul(fx.Float32(_s_vals[_si]), sm_scale),
                                    _bias_nat[_si],
                                ),
                            )
                        )

                if const_expr(DUMP):
                    # S-type tiles of this iteration's sub-tile: written by the slot-0 wave of each team. S = scale * S_acc.
                    if _dump_s_writer:
                        _dtile = (
                            _dump_base + _dump_s_tile + fx.Int32(qsub * _DUMP_TILE_F32)
                        )
                        if const_expr(CAUSAL or BIAS):
                            _dump_store8(_dtile + fx.Int32(DUMP_OFF_S), _s_dump)
                        else:
                            _dump_store8(
                                _dtile + fx.Int32(DUMP_OFF_S),
                                [
                                    fastmath.mul(fx.Float32(_s_vals[_i]), sm_scale)
                                    for _i in range_constexpr(ACC)
                                ],
                            )
                        _dump_store8(_dtile + fx.Int32(DUMP_OFF_P), _p_vals)
                        _dump_store8(_dtile + fx.Int32(DUMP_OFF_DP), _dpd_vals)
                        _dump_store8(_dtile + fx.Int32(DUMP_OFF_DS), _ds_vals)

                _q0 = fx.Index(_qs)

                if const_expr(SPLIT_HEAD_DIM):
                    # The wave's own role: dS (dK) or P (dV) as the B operand, Q^T or dO^T as the A operand, its shard's columns.
                    _vals = lay.acc_to_operand(
                        [
                            _role0.select(_ds_vals[_r], _pdrop_vals[_r])
                            for _r in range_constexpr(ACC)
                        ],
                        _exchange,
                        klane_is_zero,
                        ABI,
                    )
                    _b_pack = _pack(_vals)
                    if const_expr(paired_score_relay):
                        if const_expr(qsub == 0):
                            _b_first = _b_pack
                        else:
                            for dc in range_constexpr(D_STEPS_SHARD):
                                col = fx.Index(dc * WMMA_N) + lane16
                                if const_expr(CONTRACTION_SHARDS > 1):
                                    col = col + fx.Index(_shard_k0) * fx.Index(WMMA_N)
                                base = QRM_BASE + _rm_base_off
                                a0 = _tr_operand(
                                    lds_qdo,
                                    base,
                                    QRM_STRIDE,
                                    0,
                                    QTR_STRIDE,
                                    col,
                                    fx.Index(0),
                                )
                                a1 = _tr_operand(
                                    lds_qdo, base, QRM_STRIDE, 0, QTR_STRIDE, col, _q0
                                )
                                accs[dc] = Vec(
                                    wmma_k16(
                                        elem_dtype,
                                        a0,
                                        _b_first,
                                        accs[dc],
                                        a_hi=a1,
                                        b_hi=_b_pack,
                                    )
                                )
                    else:
                        if const_expr(COMPENSATE_BF16):
                            _b_residual = _rounding_residual(_vals, _b_pack)
                        _rm_b = QRM_BASE + _rm_base_off
                        if const_expr(KEEP_TR_TILES):
                            _tr_b = QTR_BASE + _tr_base_off
                        else:
                            _tr_b = 0
                        for dc in range_constexpr(D_STEPS_SHARD):
                            if const_expr(CONTRACTION_SHARDS > 1):
                                _gd = fx.Index(
                                    (fx.Int32(dc) + _shard_k0) * fx.Int32(WMMA_N)
                                )
                            else:
                                _gd = fx.Index(dc * WMMA_N)
                            _a = _tr_operand(
                                lds_qdo,
                                _rm_b,
                                QRM_STRIDE,
                                _tr_b,
                                QTR_STRIDE,
                                _gd + lane16,
                                _q0,
                            )
                            if const_expr(COMPENSATE_BF16):
                                accs[dc] = wmma_compensated(
                                    _a, _b_pack, _b_residual, accs[dc]
                                )
                            else:
                                accs[dc] = wmma_acc(_a, _b_pack, accs[dc])
                elif const_expr(paired_tdm):
                    # Round P/dS once, then use both adjacent Q16 subtiles in one K32.
                    _p_pack = _pack(
                        lay.acc_to_operand(_pdrop_vals, _exchange, klane_is_zero, ABI)
                    )
                    _ds_pack = _pack(
                        lay.acc_to_operand(_ds_vals, _exchange, klane_is_zero, ABI)
                    )
                    if const_expr(qsub % 2 == 0):
                        _p_first = _p_pack
                        _ds_first = _ds_pack
                    else:
                        for dc in range_constexpr(DV_STEPS):
                            col = fx.Index(dc * WMMA_N) + lane16
                            a0 = _tr_operand(
                                lds_qdo,
                                DORM_BASE,
                                DORM_STRIDE,
                                DOTR_BASE,
                                DOTR_STRIDE,
                                col,
                                _q0 - fx.Index(WMMA_M),
                            )
                            a1 = _tr_operand(
                                lds_qdo,
                                DORM_BASE,
                                DORM_STRIDE,
                                DOTR_BASE,
                                DOTR_STRIDE,
                                col,
                                _q0,
                            )
                            accs[DV_ACC0 + dc] = Vec(
                                wmma_k16(
                                    elem_dtype,
                                    a0,
                                    _p_first,
                                    accs[DV_ACC0 + dc],
                                    a_hi=a1,
                                    b_hi=_p_pack,
                                )
                            )
                        for dc in range_constexpr(D_STEPS):
                            col = fx.Index(dc * WMMA_N) + lane16
                            a0 = _tr_operand(
                                lds_qdo,
                                QRM_BASE,
                                QRM_STRIDE,
                                QTR_BASE,
                                QTR_STRIDE,
                                col,
                                _q0 - fx.Index(WMMA_M),
                            )
                            a1 = _tr_operand(
                                lds_qdo,
                                QRM_BASE,
                                QRM_STRIDE,
                                QTR_BASE,
                                QTR_STRIDE,
                                col,
                                _q0,
                            )
                            accs[dc] = Vec(
                                wmma_k16(
                                    elem_dtype,
                                    a0,
                                    _ds_first,
                                    accs[dc],
                                    a_hi=a1,
                                    b_hi=_ds_pack,
                                )
                            )
                else:
                    if const_expr(not NO_DV):
                        _p_vals_k = lay.acc_to_operand(
                            _pdrop_vals, _exchange, klane_is_zero, ABI
                        )
                        _p_pack = _pack(_p_vals_k)
                        if const_expr(COMPENSATE_BF16):
                            _p_residual = _rounding_residual(_p_vals_k, _p_pack)
                    if const_expr(not NO_DK):
                        _ds_vals_k = lay.acc_to_operand(
                            _ds_vals, _exchange, klane_is_zero, ABI
                        )
                        _ds_pack = _pack(_ds_vals_k)
                        if const_expr(COMPENSATE_BF16):
                            _ds_residual = _rounding_residual(_ds_vals_k, _ds_pack)
                    # ==== dV^T[d][kv] += dO^T . P ====
                    if const_expr(not NO_DV):
                        for dc in range_constexpr(DV_STEPS):
                            _a = _tr_operand(
                                lds_qdo,
                                DORM_BASE,
                                DORM_STRIDE,
                                DOTR_BASE,
                                DOTR_STRIDE,
                                fx.Index(dc * WMMA_N) + lane16,
                                _q0,
                            )
                            if const_expr(COMPENSATE_BF16):
                                accs[DV_ACC0 + dc] = wmma_compensated(
                                    _a, _p_pack, _p_residual, accs[DV_ACC0 + dc]
                                )
                            else:
                                accs[DV_ACC0 + dc] = wmma_acc(
                                    _a, _p_pack, accs[DV_ACC0 + dc]
                                )
                    # ==== dK^T[d][kv] += Q^T . dS ====
                    if const_expr(not NO_DK):
                        for dc in range_constexpr(D_STEPS):
                            _a = _tr_operand(
                                lds_qdo,
                                QRM_BASE,
                                QRM_STRIDE,
                                QTR_BASE,
                                QTR_STRIDE,
                                fx.Index(dc * WMMA_N) + lane16,
                                _q0,
                            )
                            if const_expr(COMPENSATE_BF16):
                                accs[dc] = wmma_compensated(
                                    _a, _ds_pack, _ds_residual, accs[dc]
                                )
                            else:
                                accs[dc] = wmma_acc(_a, _ds_pack, accs[dc])

            if const_expr(DUMP):
                # Accumulators after this iteration's two accumulating GEMMs: the partial sums over positions 0 ... `_it`.
                _dump_acc_tile = fx.Int32(group_of_wave) * fx.Int32(
                    N_DK * _DUMP_TILE_F32
                ) + fx.Int32(lane) * fx.Int32(ACC)
                if const_expr(SPLIT_HEAD_DIM):
                    _acc_off = _role0.select(
                        fx.Int32(DUMP_OFF_DKACC), fx.Int32(DUMP_OFF_DVACC)
                    )
                if _dump_on:
                    if const_expr(SPLIT_HEAD_DIM):
                        for dc in range_constexpr(D_STEPS_SHARD):
                            if const_expr(CONTRACTION_SHARDS > 1):
                                _dd = _shard_k0 + fx.Int32(dc)
                            else:
                                _dd = fx.Int32(dc)
                            _dump_store8(
                                _dump_base
                                + _acc_off
                                + _dump_acc_tile
                                + _dd * fx.Int32(_DUMP_TILE_F32),
                                [Vec(accs[dc])[_i] for _i in range_constexpr(ACC)],
                            )
                    else:
                        for dc in range_constexpr(DV_STEPS):
                            _dump_store8(
                                _dump_base
                                + fx.Int32(DUMP_OFF_DVACC)
                                + _dump_acc_tile
                                + fx.Int32(dc * _DUMP_TILE_F32),
                                [
                                    Vec(accs[D_STEPS + dc])[_i]
                                    for _i in range_constexpr(ACC)
                                ],
                            )
                        for dc in range_constexpr(D_STEPS):
                            _dump_store8(
                                _dump_base
                                + fx.Int32(DUMP_OFF_DKACC)
                                + _dump_acc_tile
                                + fx.Int32(dc * _DUMP_TILE_F32),
                                [Vec(accs[dc])[_i] for _i in range_constexpr(ACC)],
                            )

            # Every wave must finish reading this Q/dO window before the next iteration overwrites it.
            gpu.barrier()
            return accs

        # Unused operand families are specialized out. Single-gradient builds
        # reload the other head's operands in accumulate_tile.
        if const_expr(SPLIT_HEAD_DIM):
            k_packs = v_packs = None
            if const_expr(KV_ROLE):
                packs = None
        else:
            packs = None
            if const_expr(KV_ROLE == "dv"):
                k_packs = None
            if const_expr(KV_ROLE):
                v_packs = None

        init_args = [fx.as_ir_value(c_zero_v8f32) for _ in range_constexpr(N_ACC)]
        loop_results = init_args
        if const_expr(causal_intervals):
            # Top-left no-window causality: start the mask-free run at the
            # first full Q tile whose smallest row sees the entire KV tile.
            # A partial KV tile needs the mask even for full Q tiles.
            last = _first_blk + _n_blocks_i32
            first_full = (
                start_k_i32 + fx.Int32(BLOCK_N - 1 + BLOCK_M - 1)
            ) // fx.Int32(BLOCK_M)
            full_end = fmha.common_utils.smin(last, seqlen_q_i32 // fx.Int32(BLOCK_M))
            full_begin = fmha.common_utils.smin(first_full, full_end)
            full_begin = fmha.common_utils.smax(_first_blk, full_begin)
            full_end = (start_k_i32 + fx.Int32(BLOCK_N) <= seqlen_k_i32).select(
                fmha.common_utils.smax(full_begin, full_end), full_begin
            )
            for group, group_acc in range(fx.Int32(0), group_i32, init=loop_results):
                head_q = fx.Index(fx.Int32(head_k) * group_i32 + fx.Int32(group))
                rowq_base = fmha.stats_ws_base(z_i32, head_q, num_head_q, max_seqlen_q)
                carries = group_acc
                runs = (
                    (_first_blk, full_begin, True),
                    (full_begin, full_end, False),
                    (full_end, last, True),
                )
                for run in range_constexpr(len(runs)):
                    begin, end, masked = runs[run]
                    addr_kw = dict(
                        seqlen_k=seqlen_q_v,
                        seq_last=q_seq_last,
                        hoist=False,
                        clamp=masked,
                    )
                    _, _, q_addr = fmha.make_addr_pair(
                        q_st, head_q, _q_origin, **addr_kw
                    )
                    _, _, do_addr = fmha.make_addr_pair(
                        do_st, head_q, _do_origin, **addr_kw
                    )
                    for block, acc in range(begin, end, init=carries):
                        carries = yield accumulate_tile(
                            fx.Int32(block),
                            acc,
                            head_q,
                            None,
                            rowq_base,
                            q_addr,
                            do_addr,
                            masked,
                            packs,
                            k_packs,
                            v_packs,
                        )
                loop_results = yield carries
        else:
            task_begin, task_end = fx.Int32(0), _total_i32
            if const_expr(split_kv):
                begin = split_id * _total_i32 // fx.Int32(split_count)
                end = (split_id + fx.Int32(1)) * _total_i32 // fx.Int32(split_count)
                if const_expr(prefix_keys):
                    task_begin = prefix_owner.select(begin, fx.Int32(0))
                    task_end = prefix_owner.select(end, _total_i32)
                else:
                    task_begin, task_end = begin, end
            if const_expr(ring_tdm):
                first = _first_blk if const_expr(CAUSAL) else fx.Int32(0)
                q_slab = fx.Int64(fx.ptrtoint(Q)) + fx.Int64(_q_origin) * fx.Int64(2)
                do_slab = fx.Int64(fx.ptrtoint(DO)) + fx.Int64(_do_origin) * fx.Int64(2)
                prefetched = (
                    (seqlen_q_i32 % fx.Int32(BLOCK_M) == fx.Int32(0))
                    & (stride_q_head % fx.Int64(8) == fx.Int64(0))
                    & (stride_do_head % fx.Int64(8) == fx.Int64(0))
                    & (hdim_qk == fx.Int32(BLOCK_DMODEL))
                    & (hdim_vo == fx.Int32(BLOCK_DMODEL_V))
                    & (q_slab % fx.Int64(16) == fx.Int64(0))
                    & (do_slab % fx.Int64(16) == fx.Int64(0))
                    & (stride_q_seq % fx.Int64(8) == fx.Int64(0))
                    & (stride_do_seq % fx.Int64(8) == fx.Int64(0))
                    & (stride_q_seq >= fx.Int64(BLOCK_DMODEL))
                    & (stride_do_seq >= fx.Int64(BLOCK_DMODEL_V))
                    & (stride_q_seq < fx.Int64(1 << 30))
                    & (stride_do_seq < fx.Int64(1 << 30))
                )
                ptr_ty = fx.PointerType.get(
                    elem_numeric_cls.ir_type, fx.AddressSpace.Global, alignment=16
                )
                copy = ProducerCtx(
                    producer_warp=fx.Int32(wave_id) % fx.Int32(NUM_WAVES // 2),
                    num_producer_warps=NUM_WAVES // 2,
                )

                def issue_query(index, slot):
                    base = fx.Int32(fx.ptrtoint(lds_root)) + slot * fx.Int32(
                        2 * LDS_TOTAL
                    )
                    row0 = fx.Int64(first + index % _nb_safe_i32) * fx.Int64(BLOCK_M)
                    hq = fx.Int64(fx.Int32(head_k) * group_i32 + index // _nb_safe_i32)

                    def issue_plane(slab, stride, offset, pitch, width):
                        _tdm_band_descriptor(
                            bases=[base + fx.Int32(2 * offset)],
                            n_block=BLOCK_M,
                            hdim=width,
                            padded_row_bytes=2 * pitch,
                            pad_elems=pitch - width,
                            ptr_x=fx.inttoptr(ptr_ty, slab),
                            stride_seq=stride,
                            stride_head=fx.Int64(0),
                            head=fx.Int32(0),
                            row0=row0,
                            valid=fx.Int32(BLOCK_M),
                            ctx=copy,
                            elem_dtype=elem_dtype,
                        ).async_load()

                    if fx.Int32(wave_id) < fx.Int32(NUM_WAVES // 2):
                        issue_plane(
                            q_slab + hq * stride_q_head * fx.Int64(2),
                            stride_q_seq,
                            QRM_BASE,
                            QRM_STRIDE,
                            BLOCK_DMODEL,
                        )
                    else:
                        issue_plane(
                            do_slab + hq * stride_do_head * fx.Int64(2),
                            stride_do_seq,
                            DORM_BASE,
                            DORM_STRIDE,
                            BLOCK_DMODEL_V,
                        )

                if prefetched:
                    if task_end > fx.Int32(0):
                        issue_query(fx.Int32(0), fx.Int32(0))
                    if task_end > fx.Int32(1):
                        issue_query(fx.Int32(1), fx.Int32(1))
            for _it, _iter_args in range(
                fx.Index(task_begin), fx.Index(task_end), 1, init=init_args
            ):
                _it_i32 = fx.Int32(_it)
                if const_expr(pack_query_heads):
                    _bi_i32 = _it_i32 + _first_blk
                    head_q = fx.Index(fx.Int32(head_k) * group_i32)
                else:
                    _g_i32 = _it_i32 // _nb_safe_i32
                    _bi_i32 = _it_i32 - _g_i32 * _nb_safe_i32
                    if const_expr(CAUSAL):
                        _bi_i32 = _bi_i32 + _first_blk
                    head_q = fx.Index(fx.Int32(head_k) * group_i32 + _g_i32)
                if const_expr(ring_tdm):
                    slot = fx.Int32(0)
                    if prefetched:
                        slot = _it_i32 % fx.Int32(3)
                        # Each wave issues one copy per tile. Leave the next tile in flight.
                        if _it_i32 + fx.Int32(1) < task_end:
                            tdm_ops.tensor_wait(1)
                        else:
                            tdm_ops.tensor_wait(0)
                        rocdl.s_wait_dscnt(0)
                        gpu.barrier()
                        if _it_i32 + fx.Int32(2) < task_end:
                            issue_query(
                                _it_i32 + fx.Int32(2),
                                (slot + fx.Int32(2)) % fx.Int32(3),
                            )
                else:
                    slot = None
                    prefetched = False
                loop_results = yield accumulate_tile(
                    _bi_i32,
                    _iter_args,
                    head_q,
                    _it_i32,
                    None,
                    None,
                    None,
                    True,
                    packs,
                    k_packs,
                    v_packs,
                    slot,
                    prefetched,
                )

        if const_expr(N_ACC == 1):
            # A loop with one carried value returns the value itself, not a list (the split's C = hd / 16 shard holds one accumulator).
            loop_results = [loop_results]
        # ---- Epilogue ----
        # dK^T / dV^T have rows = head dim: after one xor-16 trade (WMMA v16) a lane holds 8 contiguous head-dim values of its kv row, one v8 store; v8 holds 8 already, MFMA16 4 (an 8-byte store).
        _row_live = kv_row_abs_i32 < seqlen_k_i32
        if const_expr(SPLIT_HEAD_DIM and KV_ROLE):
            # Both roles run in every team; the one the build does not produce stores nothing.
            if const_expr(KV_ROLE == "dk"):
                _row_live = _row_live & _role0
            else:
                _row_live = _row_live & (role == fx.Int32(1))
        if const_expr(SPLIT_HEAD_DIM):
            out_base = out_tbase(_k_start_addr)
            _scale = _role0.select(fx.Float32(sm_scale), fx.Float32(1.0))

            def write_out(row, col, val):
                store_global_v8f16(out_ptr, out_base, out_toff(row, col), val)

            def write_out_elem(row, col, val):
                store_global_elem(out_ptr, out_base, out_toff(row, col), val)

        else:
            dk_tbase, dk_toff, _ = fmha.make_addr_pair(
                dk_st, head_k, _dk_origin, **_addr_kw_k
            )
            dv_tbase, dv_toff, _ = fmha.make_addr_pair(
                dv_st, head_k, _dv_origin, **_addr_kw_k
            )
            dk_base = dk_tbase(_k_start_addr)
            dv_base = dv_tbase(_k_start_addr)

            def write_dk(row, col, val):
                store_global_v8f16(dk_ptr, dk_base, dk_toff(row, col), val)

            def write_dv(row, col, val):
                store_global_v8f16(dv_ptr, dv_base, dv_toff(row, col), val)

            def write_dk_elem(row, col, val):
                store_global_elem(dk_ptr, dk_base, dk_toff(row, col), val)

            def write_dv_elem(row, col, val):
                store_global_elem(dv_ptr, dv_base, dv_toff(row, col), val)

        def store_partial():
            plane = (
                fx.Int64(z_i32) * fx.Int64(num_head_k) + fx.Int64(head_k)
            ) * fx.Int64(split_count)
            pitch = (
                fx.Int64(prefix_keys)
                if const_expr(prefix_keys)
                else fx.Int64(max_seqlen_k)
            )
            base = (
                (plane + fx.Int64(split_id)) * pitch + fx.Int64(kv_row_abs_i32)
            ) * fx.Int64(BLOCK_DMODEL)
            for dc in range_constexpr(D_STEPS_SHARD):
                rows = lay.acc_to_rows8(
                    [
                        fx.Float32(Vec(loop_results[dc])[i])
                        for i in range_constexpr(ACC)
                    ],
                    _exchange,
                    klane_is_zero,
                    ABI,
                )
                col = (
                    fx.Int64((fx.Int32(dc) + _shard_k0) * fx.Int32(WMMA_N))
                    if const_expr(CONTRACTION_SHARDS > 1)
                    else fx.Int64(dc * WMMA_N)
                ) + fx.Int64(lay.rows8_origin(klane, ABI))
                if _role0:
                    out = fmha.pointer_to_llvm_ptr(part_k)
                    for i in range_constexpr(ACC):
                        _pointer_store(
                            fx.as_ir_value(
                                (kv_row_abs_i32 < seqlen_k_i32).select(
                                    fx.Float32(rows[i]), fx.Float32(0.0)
                                )
                                if const_expr(write_full_partials)
                                else fx.Float32(rows[i])
                            ),
                            buffer_ops.get_element_ptr(
                                out, base + col + fx.Int64(i), elem_type=f32_ty
                            ),
                        )
                else:
                    out = fmha.pointer_to_llvm_ptr(part_v)
                    for i in range_constexpr(ACC):
                        _pointer_store(
                            fx.as_ir_value(
                                (kv_row_abs_i32 < seqlen_k_i32).select(
                                    fx.Float32(rows[i]), fx.Float32(0.0)
                                )
                                if const_expr(write_full_partials)
                                else fx.Float32(rows[i])
                            ),
                            buffer_ops.get_element_ptr(
                                out, base + col + fx.Int64(i), elem_type=f32_ty
                            ),
                        )

        def store_role():
            for dc in range_constexpr(D_STEPS_SHARD):
                _rows = lay.acc_to_rows8(
                    [
                        fx.Float32(Vec(loop_results[dc])[_i])
                        for _i in range_constexpr(ACC)
                    ],
                    _exchange,
                    klane_is_zero,
                    ABI,
                )
                _t = Vec.from_elements(
                    [fx.Float32(fastmath.mul(v, _scale)).to(elem_dtype) for v in _rows],
                    elem_dtype,
                ).ir_value()
                if const_expr(CONTRACTION_SHARDS > 1):
                    _gc = fx.Index(
                        (fx.Int32(dc) + _shard_k0) * fx.Int32(WMMA_N)
                    ) + lay.rows8_origin(klane, ABI)
                else:
                    _gc = fx.Index(dc * WMMA_N) + lay.rows8_origin(klane, ABI)
                store_chunk(my_cols, write_out, write_out_elem, kv_row_in_tile, _gc, _t)

        if const_expr(write_full_partials):
            # The merge covers the physical capacity, including inactive padded rows.
            if kv_row_abs_i32 < max_seqlen_k:
                store_partial()
        elif _row_live:
            if const_expr(prefix_keys):
                if prefix_owner:
                    store_partial()
                else:
                    store_role()
            elif const_expr(split_kv):
                store_partial()
            elif const_expr(SPLIT_HEAD_DIM):
                store_role()
            else:
                if const_expr(not NO_DK):
                    for dc in range_constexpr(D_STEPS):
                        _rows = lay.acc_to_rows8(
                            [
                                fx.Float32(Vec(loop_results[dc])[_i])
                                for _i in range_constexpr(ACC)
                            ],
                            _exchange,
                            klane_is_zero,
                            ABI,
                        )
                        _t = Vec.from_elements(
                            [
                                fx.Float32(fastmath.mul(v, sm_scale)).to(elem_dtype)
                                for v in _rows
                            ],
                            elem_dtype,
                        ).ir_value()
                        store_chunk(
                            qk_cols,
                            write_dk,
                            write_dk_elem,
                            kv_row_in_tile,
                            fx.Index(dc * WMMA_N) + lay.rows8_origin(klane, ABI),
                            _t,
                        )
                if const_expr(not NO_DV):
                    for dc in range_constexpr(DV_STEPS):
                        _rows = lay.acc_to_rows8(
                            [
                                fx.Float32(Vec(loop_results[DV_ACC0 + dc])[_i])
                                for _i in range_constexpr(ACC)
                            ],
                            _exchange,
                            klane_is_zero,
                            ABI,
                        )
                        _t = Vec.from_elements(
                            [fx.Float32(v).to(elem_dtype) for v in _rows], elem_dtype
                        ).ir_value()
                        store_chunk(
                            vo_cols,
                            write_dv,
                            write_dv_elem,
                            kv_row_in_tile,
                            fx.Index(dc * WMMA_N) + lay.rows8_origin(klane, ABI),
                            _t,
                        )

    # The kernel body is a plain function rewritten by hand, so the production kernel and the dump kernel (one more argument) share
    # it; the two kernels below only spell their parameter lists.
    _body = ASTRewriter.transform(_body)

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def fmha_bwd_dkdv_gfx1250_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        Bias: fx.Pointer,
        DO: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        mul_Q: fx.Int64,
        mul_K: fx.Int64,
        off_V: fx.Pointer,
        mul_V: fx.Int64,
        off_DO: fx.Pointer,
        mul_DO: fx.Int64,
        off_DK: fx.Pointer,
        mul_DK: fx.Int64,
        off_DV: fx.Pointer,
        mul_DV: fx.Int64,
        varlen_bits: fx.Int32,
        num_seqlens: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        philox_seed_ptr: fx.Pointer,
        philox_offset1: fx.Pointer,
        philox_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        num_head_q: fx.Int32,
        num_head_k: fx.Int32,
        hdim_qk: fx.Int32,
        hdim_vo: fx.Int32,
        sm_scale: fx.Float32,
        stride_q_batch: fx.Int64,
        stride_q_head: fx.Int64,
        stride_q_seq: fx.Int64,
        stride_k_batch: fx.Int64,
        stride_k_head: fx.Int64,
        stride_k_seq: fx.Int64,
        stride_v_batch: fx.Int64,
        stride_v_head: fx.Int64,
        stride_v_seq: fx.Int64,
        stride_do_batch: fx.Int64,
        stride_do_head: fx.Int64,
        stride_do_seq: fx.Int64,
        stride_dk_batch: fx.Int64,
        stride_dk_head: fx.Int64,
        stride_dk_seq: fx.Int64,
        stride_dv_batch: fx.Int64,
        stride_dv_head: fx.Int64,
        stride_dv_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        rt_flags: fx.Int32,
    ):
        _body(
            Q,
            K,
            V,
            Bias,
            DO,
            DK,
            DV,
            LSE,
            Delta,
            seqinfo_q0,
            seqinfo_q1,
            seqinfo_k0,
            seqinfo_k1,
            mul_Q,
            mul_K,
            off_V,
            mul_V,
            off_DO,
            mul_DO,
            off_DK,
            mul_DK,
            off_DV,
            mul_DV,
            varlen_bits,
            num_seqlens,
            max_seqlen_q,
            max_seqlen_k,
            window_left,
            window_right,
            philox_seed_ptr,
            philox_offset1,
            philox_offset2,
            idropout_p,
            dropout_scale,
            num_head_q,
            num_head_k,
            hdim_qk,
            hdim_vo,
            sm_scale,
            stride_q_batch,
            stride_q_head,
            stride_q_seq,
            stride_k_batch,
            stride_k_head,
            stride_k_seq,
            stride_v_batch,
            stride_v_head,
            stride_v_seq,
            stride_do_batch,
            stride_do_head,
            stride_do_seq,
            stride_dk_batch,
            stride_dk_head,
            stride_dk_seq,
            stride_dv_batch,
            stride_dv_head,
            stride_dv_seq,
            stride_b_batch,
            stride_b_head,
            stride_b_seq_q,
            rt_flags,
            None,
        )

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def bwd_dkdv_dump_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        Bias: fx.Pointer,
        DO: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        mul_Q: fx.Int64,
        mul_K: fx.Int64,
        off_V: fx.Pointer,
        mul_V: fx.Int64,
        off_DO: fx.Pointer,
        mul_DO: fx.Int64,
        off_DK: fx.Pointer,
        mul_DK: fx.Int64,
        off_DV: fx.Pointer,
        mul_DV: fx.Int64,
        varlen_bits: fx.Int32,
        num_seqlens: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        philox_seed_ptr: fx.Pointer,
        philox_offset1: fx.Pointer,
        philox_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        num_head_q: fx.Int32,
        num_head_k: fx.Int32,
        hdim_qk: fx.Int32,
        hdim_vo: fx.Int32,
        sm_scale: fx.Float32,
        stride_q_batch: fx.Int64,
        stride_q_head: fx.Int64,
        stride_q_seq: fx.Int64,
        stride_k_batch: fx.Int64,
        stride_k_head: fx.Int64,
        stride_k_seq: fx.Int64,
        stride_v_batch: fx.Int64,
        stride_v_head: fx.Int64,
        stride_v_seq: fx.Int64,
        stride_do_batch: fx.Int64,
        stride_do_head: fx.Int64,
        stride_do_seq: fx.Int64,
        stride_dk_batch: fx.Int64,
        stride_dk_head: fx.Int64,
        stride_dk_seq: fx.Int64,
        stride_dv_batch: fx.Int64,
        stride_dv_head: fx.Int64,
        stride_dv_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        rt_flags: fx.Int32,
        dump: fx.Pointer,
    ):
        _body(
            Q,
            K,
            V,
            Bias,
            DO,
            DK,
            DV,
            LSE,
            Delta,
            seqinfo_q0,
            seqinfo_q1,
            seqinfo_k0,
            seqinfo_k1,
            mul_Q,
            mul_K,
            off_V,
            mul_V,
            off_DO,
            mul_DO,
            off_DK,
            mul_DK,
            off_DV,
            mul_DV,
            varlen_bits,
            num_seqlens,
            max_seqlen_q,
            max_seqlen_k,
            window_left,
            window_right,
            philox_seed_ptr,
            philox_offset1,
            philox_offset2,
            idropout_p,
            dropout_scale,
            num_head_q,
            num_head_k,
            hdim_qk,
            hdim_vo,
            sm_scale,
            stride_q_batch,
            stride_q_head,
            stride_q_seq,
            stride_k_batch,
            stride_k_head,
            stride_k_seq,
            stride_v_batch,
            stride_v_head,
            stride_v_seq,
            stride_do_batch,
            stride_do_head,
            stride_do_seq,
            stride_dk_batch,
            stride_dk_head,
            stride_dk_seq,
            stride_dv_batch,
            stride_dv_head,
            stride_dv_seq,
            stride_b_batch,
            stride_b_head,
            stride_b_seq_q,
            rt_flags,
            dump,
        )

    _value_attrs = {"rocdl.waves_per_eu": int(WAVES_PER_EU)} if WAVES_PER_EU else {}

    def _run(launcher, stream, num_kv_tiles, num_head_k_idx, nseq_idx):
        ctx = CompilationContext.get_current()
        flat_wg_attr = ir.StringAttr.get(f"{BLOCK_SIZE},{BLOCK_SIZE}")
        for op in ctx.gpu_module_body.operations:
            if const_expr(getattr(op, "OPERATION_NAME", None) == "gpu.func"):
                op.attributes["rocdl.FLAT_WORK_GROUP_SIZE"] = flat_wg_attr
        passthrough_entries = []
        if const_expr(SCHED_STRATEGY):
            passthrough_entries.append(
                ir.ArrayAttr.get(
                    [
                        ir.StringAttr.get("amdgpu-sched-strategy"),
                        ir.StringAttr.get(SCHED_STRATEGY),
                    ]
                )
            )
        passthrough_entries.append(
            ir.ArrayAttr.get(
                [
                    ir.StringAttr.get("denormal-fp-math-f32"),
                    ir.StringAttr.get("preserve-sign,preserve-sign"),
                ]
            )
        )
        for op in ctx.gpu_module_body.operations:
            if const_expr(getattr(op, "OPERATION_NAME", None) == "gpu.func"):
                op.attributes["passthrough"] = ir.ArrayAttr.get(passthrough_entries)
        launcher.launch(
            grid=(
                (num_head_k_idx, num_kv_tiles, nseq_idx)
                if const_expr(HEAD_FASTEST)
                else (num_kv_tiles, num_head_k_idx, nseq_idx)
            ),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )

    if split_kv:

        @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
        def fmha_bwd_dkdv_c2_gfx1250_kernel(
            Q: fx.Pointer,
            K: fx.Pointer,
            V: fx.Pointer,
            Bias: fx.Pointer,
            DO: fx.Pointer,
            DK: fx.Pointer,
            DV: fx.Pointer,
            LSE: fx.Pointer,
            Delta: fx.Pointer,
            seqinfo_q0: fx.Pointer,
            seqinfo_q1: fx.Pointer,
            seqinfo_k0: fx.Pointer,
            seqinfo_k1: fx.Pointer,
            mul_Q: fx.Int64,
            mul_K: fx.Int64,
            off_V: fx.Pointer,
            mul_V: fx.Int64,
            off_DO: fx.Pointer,
            mul_DO: fx.Int64,
            off_DK: fx.Pointer,
            mul_DK: fx.Int64,
            off_DV: fx.Pointer,
            mul_DV: fx.Int64,
            varlen_bits: fx.Int32,
            num_seqlens: fx.Int32,
            max_seqlen_q: fx.Int32,
            max_seqlen_k: fx.Int32,
            window_left: fx.Int32,
            window_right: fx.Int32,
            philox_seed_ptr: fx.Pointer,
            philox_offset1: fx.Pointer,
            philox_offset2: fx.Int64,
            idropout_p: fx.Int32,
            dropout_scale: fx.Float32,
            num_head_q: fx.Int32,
            num_head_k: fx.Int32,
            hdim_qk: fx.Int32,
            hdim_vo: fx.Int32,
            sm_scale: fx.Float32,
            stride_q_batch: fx.Int64,
            stride_q_head: fx.Int64,
            stride_q_seq: fx.Int64,
            stride_k_batch: fx.Int64,
            stride_k_head: fx.Int64,
            stride_k_seq: fx.Int64,
            stride_v_batch: fx.Int64,
            stride_v_head: fx.Int64,
            stride_v_seq: fx.Int64,
            stride_do_batch: fx.Int64,
            stride_do_head: fx.Int64,
            stride_do_seq: fx.Int64,
            stride_dk_batch: fx.Int64,
            stride_dk_head: fx.Int64,
            stride_dk_seq: fx.Int64,
            stride_dv_batch: fx.Int64,
            stride_dv_head: fx.Int64,
            stride_dv_seq: fx.Int64,
            stride_b_batch: fx.Int64,
            stride_b_head: fx.Int64,
            stride_b_seq_q: fx.Int64,
            rt_flags: fx.Int32,
            part_k: fx.Pointer,
            part_v: fx.Pointer,
        ):
            _body(
                Q,
                K,
                V,
                Bias,
                DO,
                DK,
                DV,
                LSE,
                Delta,
                seqinfo_q0,
                seqinfo_q1,
                seqinfo_k0,
                seqinfo_k1,
                mul_Q,
                mul_K,
                off_V,
                mul_V,
                off_DO,
                mul_DO,
                off_DK,
                mul_DK,
                off_DV,
                mul_DV,
                varlen_bits,
                num_seqlens,
                max_seqlen_q,
                max_seqlen_k,
                window_left,
                window_right,
                philox_seed_ptr,
                philox_offset1,
                philox_offset2,
                idropout_p,
                dropout_scale,
                num_head_q,
                num_head_k,
                hdim_qk,
                hdim_vo,
                sm_scale,
                stride_q_batch,
                stride_q_head,
                stride_q_seq,
                stride_k_batch,
                stride_k_head,
                stride_k_seq,
                stride_v_batch,
                stride_v_head,
                stride_v_seq,
                stride_do_batch,
                stride_do_head,
                stride_do_seq,
                stride_dk_batch,
                stride_dk_head,
                stride_dk_seq,
                stride_dv_batch,
                stride_dv_head,
                stride_dv_seq,
                stride_b_batch,
                stride_b_head,
                stride_b_seq_q,
                rt_flags,
                None,
                None,
                part_k,
                part_v,
            )

        @flyc.jit
        def launch_c2(
            Q: fx.Pointer,
            K: fx.Pointer,
            V: fx.Pointer,
            Bias: fx.Pointer,
            DO: fx.Pointer,
            DK: fx.Pointer,
            DV: fx.Pointer,
            LSE: fx.Pointer,
            Delta: fx.Pointer,
            seqinfo_q0: fx.Pointer,
            seqinfo_q1: fx.Pointer,
            seqinfo_k0: fx.Pointer,
            seqinfo_k1: fx.Pointer,
            mul_Q: fx.Int64,
            mul_K: fx.Int64,
            off_V: fx.Pointer,
            mul_V: fx.Int64,
            off_DO: fx.Pointer,
            mul_DO: fx.Int64,
            off_DK: fx.Pointer,
            mul_DK: fx.Int64,
            off_DV: fx.Pointer,
            mul_DV: fx.Int64,
            varlen_bits: fx.Int32,
            num_seqlens: fx.Int32,
            max_seqlen_q: fx.Int32,
            max_seqlen_k: fx.Int32,
            window_left: fx.Int32,
            window_right: fx.Int32,
            philox_seed_ptr: fx.Pointer,
            philox_offset1: fx.Pointer,
            philox_offset2: fx.Int64,
            idropout_p: fx.Int32,
            dropout_scale: fx.Float32,
            num_head_q: fx.Int32,
            num_head_k: fx.Int32,
            hdim_qk: fx.Int32,
            hdim_vo: fx.Int32,
            sm_scale: fx.Float32,
            stride_q_batch: fx.Int64,
            stride_q_head: fx.Int64,
            stride_q_seq: fx.Int64,
            stride_k_batch: fx.Int64,
            stride_k_head: fx.Int64,
            stride_k_seq: fx.Int64,
            stride_v_batch: fx.Int64,
            stride_v_head: fx.Int64,
            stride_v_seq: fx.Int64,
            stride_do_batch: fx.Int64,
            stride_do_head: fx.Int64,
            stride_do_seq: fx.Int64,
            stride_dk_batch: fx.Int64,
            stride_dk_head: fx.Int64,
            stride_dk_seq: fx.Int64,
            stride_dv_batch: fx.Int64,
            stride_dv_head: fx.Int64,
            stride_dv_seq: fx.Int64,
            stride_b_batch: fx.Int64,
            stride_b_head: fx.Int64,
            stride_b_seq_q: fx.Int64,
            rt_flags: fx.Int32,
            part_k: fx.Pointer,
            part_v: fx.Pointer,
            stream: fx.Stream = fx.Stream(None),
        ):
            kernel = fmha_bwd_dkdv_c2_gfx1250_kernel(
                Q,
                K,
                V,
                Bias,
                DO,
                DK,
                DV,
                LSE,
                Delta,
                seqinfo_q0,
                seqinfo_q1,
                seqinfo_k0,
                seqinfo_k1,
                mul_Q,
                mul_K,
                off_V,
                mul_V,
                off_DO,
                mul_DO,
                off_DK,
                mul_DK,
                off_DV,
                mul_DV,
                varlen_bits,
                num_seqlens,
                max_seqlen_q,
                max_seqlen_k,
                window_left,
                window_right,
                philox_seed_ptr,
                philox_offset1,
                philox_offset2,
                idropout_p,
                dropout_scale,
                num_head_q,
                num_head_k,
                hdim_qk,
                hdim_vo,
                sm_scale,
                stride_q_batch,
                stride_q_head,
                stride_q_seq,
                stride_k_batch,
                stride_k_head,
                stride_k_seq,
                stride_v_batch,
                stride_v_head,
                stride_v_seq,
                stride_do_batch,
                stride_do_head,
                stride_do_seq,
                stride_dk_batch,
                stride_dk_head,
                stride_dk_seq,
                stride_dv_batch,
                stride_dv_head,
                stride_dv_seq,
                stride_b_batch,
                stride_b_head,
                stride_b_seq_q,
                rt_flags,
                part_k,
                part_v,
                value_attrs=_value_attrs,
            )
            tiles = (fx.Index(max_seqlen_k) + BLOCK_N - 1) // BLOCK_N
            if const_expr(prefix_keys):
                _run(
                    kernel,
                    stream,
                    tiles + prefix_keys // BLOCK_N,
                    fx.Index(num_head_k),
                    fx.Index(1),
                )
            else:
                _run(kernel, stream, tiles, fx.Index(num_head_k), fx.Index(split_count))

        return launch_c2

    @flyc.jit
    def launch_fmha_bwd_dkdv_gfx950(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        Bias: fx.Pointer,
        DO: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        batch_size: fx.Int32,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        mul_Q: fx.Int64,
        mul_K: fx.Int64,
        off_V: fx.Pointer,
        mul_V: fx.Int64,
        off_DO: fx.Pointer,
        mul_DO: fx.Int64,
        off_DK: fx.Pointer,
        mul_DK: fx.Int64,
        off_DV: fx.Pointer,
        mul_DV: fx.Int64,
        varlen_bits: fx.Int32,
        num_seqlens: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        philox_seed_ptr: fx.Pointer,
        philox_offset1: fx.Pointer,
        philox_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        num_head_q: fx.Int32,
        num_head_k: fx.Int32,
        hdim_qk: fx.Int32,
        hdim_vo: fx.Int32,
        sm_scale: fx.Float32,
        stride_q_batch: fx.Int64,
        stride_q_head: fx.Int64,
        stride_q_seq: fx.Int64,
        stride_k_batch: fx.Int64,
        stride_k_head: fx.Int64,
        stride_k_seq: fx.Int64,
        stride_v_batch: fx.Int64,
        stride_v_head: fx.Int64,
        stride_v_seq: fx.Int64,
        stride_do_batch: fx.Int64,
        stride_do_head: fx.Int64,
        stride_do_seq: fx.Int64,
        stride_dk_batch: fx.Int64,
        stride_dk_head: fx.Int64,
        stride_dk_seq: fx.Int64,
        stride_dv_batch: fx.Int64,
        stride_dv_head: fx.Int64,
        stride_dv_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        rt_flags: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        nseq_idx = fx.Index(num_seqlens if num_seqlens != fx.Int32(0) else batch_size)
        num_kv_tiles = (fx.Index(max_seqlen_k) + (BLOCK_N - 1)) // BLOCK_N
        _run(
            fmha_bwd_dkdv_gfx1250_kernel(
                Q,
                K,
                V,
                Bias,
                DO,
                DK,
                DV,
                LSE,
                Delta,
                seqinfo_q0,
                seqinfo_q1,
                seqinfo_k0,
                seqinfo_k1,
                mul_Q,
                mul_K,
                off_V,
                mul_V,
                off_DO,
                mul_DO,
                off_DK,
                mul_DK,
                off_DV,
                mul_DV,
                varlen_bits,
                num_seqlens,
                max_seqlen_q,
                max_seqlen_k,
                window_left,
                window_right,
                philox_seed_ptr,
                philox_offset1,
                philox_offset2,
                idropout_p,
                dropout_scale,
                num_head_q,
                num_head_k,
                hdim_qk,
                hdim_vo,
                sm_scale,
                stride_q_batch,
                stride_q_head,
                stride_q_seq,
                stride_k_batch,
                stride_k_head,
                stride_k_seq,
                stride_v_batch,
                stride_v_head,
                stride_v_seq,
                stride_do_batch,
                stride_do_head,
                stride_do_seq,
                stride_dk_batch,
                stride_dk_head,
                stride_dk_seq,
                stride_dv_batch,
                stride_dv_head,
                stride_dv_seq,
                stride_b_batch,
                stride_b_head,
                stride_b_seq_q,
                rt_flags,
                value_attrs=_value_attrs,
            ),
            stream,
            num_kv_tiles,
            fx.Index(num_head_k),
            nseq_idx,
        )

    @flyc.jit
    def launch_fmha_bwd_dkdv_gfx11(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        Bias: fx.Pointer,
        DO: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        batch_size: fx.Int32,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        mul_Q: fx.Int64,
        mul_K: fx.Int64,
        off_V: fx.Pointer,
        mul_V: fx.Int64,
        off_DO: fx.Pointer,
        mul_DO: fx.Int64,
        off_DK: fx.Pointer,
        mul_DK: fx.Int64,
        off_DV: fx.Pointer,
        mul_DV: fx.Int64,
        varlen_bits: fx.Int32,
        num_seqlens: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        philox_seed_ptr: fx.Pointer,
        philox_offset1: fx.Pointer,
        philox_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        num_head_q: fx.Int32,
        num_head_k: fx.Int32,
        hdim_qk: fx.Int32,
        hdim_vo: fx.Int32,
        sm_scale: fx.Float32,
        stride_q_batch: fx.Int64,
        stride_q_head: fx.Int64,
        stride_q_seq: fx.Int64,
        stride_k_batch: fx.Int64,
        stride_k_head: fx.Int64,
        stride_k_seq: fx.Int64,
        stride_v_batch: fx.Int64,
        stride_v_head: fx.Int64,
        stride_v_seq: fx.Int64,
        stride_do_batch: fx.Int64,
        stride_do_head: fx.Int64,
        stride_do_seq: fx.Int64,
        stride_dk_batch: fx.Int64,
        stride_dk_head: fx.Int64,
        stride_dk_seq: fx.Int64,
        stride_dv_batch: fx.Int64,
        stride_dv_head: fx.Int64,
        stride_dv_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        rt_flags: fx.Int32,
        dump: fx.Pointer,
        stream: fx.Stream = fx.Stream(None),
    ):
        nseq_idx = fx.Index(num_seqlens if num_seqlens != fx.Int32(0) else batch_size)
        num_kv_tiles = (fx.Index(max_seqlen_k) + (BLOCK_N - 1)) // BLOCK_N
        _run(
            bwd_dkdv_dump_kernel(
                Q,
                K,
                V,
                Bias,
                DO,
                DK,
                DV,
                LSE,
                Delta,
                seqinfo_q0,
                seqinfo_q1,
                seqinfo_k0,
                seqinfo_k1,
                mul_Q,
                mul_K,
                off_V,
                mul_V,
                off_DO,
                mul_DO,
                off_DK,
                mul_DK,
                off_DV,
                mul_DV,
                varlen_bits,
                num_seqlens,
                max_seqlen_q,
                max_seqlen_k,
                window_left,
                window_right,
                philox_seed_ptr,
                philox_offset1,
                philox_offset2,
                idropout_p,
                dropout_scale,
                num_head_q,
                num_head_k,
                hdim_qk,
                hdim_vo,
                sm_scale,
                stride_q_batch,
                stride_q_head,
                stride_q_seq,
                stride_k_batch,
                stride_k_head,
                stride_k_seq,
                stride_v_batch,
                stride_v_head,
                stride_v_seq,
                stride_do_batch,
                stride_do_head,
                stride_do_seq,
                stride_dk_batch,
                stride_dk_head,
                stride_dk_seq,
                stride_dv_batch,
                stride_dv_head,
                stride_dv_seq,
                stride_b_batch,
                stride_b_head,
                stride_b_seq_q,
                rt_flags,
                dump,
                value_attrs=_value_attrs,
            ),
            stream,
            num_kv_tiles,
            fx.Index(num_head_k),
            nseq_idx,
        )

    if KV_ROLE:

        @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
        def bwd_dkdv_u2_kernel(
            Q: fx.Pointer,
            K: fx.Pointer,
            V: fx.Pointer,
            Bias: fx.Pointer,
            DO: fx.Pointer,
            DK: fx.Pointer,
            DV: fx.Pointer,
            LSE: fx.Pointer,
            Delta: fx.Pointer,
            seqinfo_q0: fx.Pointer,
            seqinfo_q1: fx.Pointer,
            seqinfo_k0: fx.Pointer,
            seqinfo_k1: fx.Pointer,
            mul_Q: fx.Int64,
            mul_K: fx.Int64,
            off_V: fx.Pointer,
            mul_V: fx.Int64,
            off_DO: fx.Pointer,
            mul_DO: fx.Int64,
            off_DK: fx.Pointer,
            mul_DK: fx.Int64,
            off_DV: fx.Pointer,
            mul_DV: fx.Int64,
            varlen_bits: fx.Int32,
            num_seqlens: fx.Int32,
            max_seqlen_q: fx.Int32,
            max_seqlen_k: fx.Int32,
            window_left: fx.Int32,
            window_right: fx.Int32,
            philox_seed_ptr: fx.Pointer,
            philox_offset1: fx.Pointer,
            philox_offset2: fx.Int64,
            idropout_p: fx.Int32,
            dropout_scale: fx.Float32,
            num_head_q: fx.Int32,
            num_head_k: fx.Int32,
            num_head_v: fx.Int32,
            hdim_qk: fx.Int32,
            hdim_vo: fx.Int32,
            sm_scale: fx.Float32,
            stride_q_batch: fx.Int64,
            stride_q_head: fx.Int64,
            stride_q_seq: fx.Int64,
            stride_k_batch: fx.Int64,
            stride_k_head: fx.Int64,
            stride_k_seq: fx.Int64,
            stride_v_batch: fx.Int64,
            stride_v_head: fx.Int64,
            stride_v_seq: fx.Int64,
            stride_do_batch: fx.Int64,
            stride_do_head: fx.Int64,
            stride_do_seq: fx.Int64,
            stride_dk_batch: fx.Int64,
            stride_dk_head: fx.Int64,
            stride_dk_seq: fx.Int64,
            stride_dv_batch: fx.Int64,
            stride_dv_head: fx.Int64,
            stride_dv_seq: fx.Int64,
            stride_b_batch: fx.Int64,
            stride_b_head: fx.Int64,
            stride_b_seq_q: fx.Int64,
            rt_flags: fx.Int32,
        ):
            _body(
                Q,
                K,
                V,
                Bias,
                DO,
                DK,
                DV,
                LSE,
                Delta,
                seqinfo_q0,
                seqinfo_q1,
                seqinfo_k0,
                seqinfo_k1,
                mul_Q,
                mul_K,
                off_V,
                mul_V,
                off_DO,
                mul_DO,
                off_DK,
                mul_DK,
                off_DV,
                mul_DV,
                varlen_bits,
                num_seqlens,
                max_seqlen_q,
                max_seqlen_k,
                window_left,
                window_right,
                philox_seed_ptr,
                philox_offset1,
                philox_offset2,
                idropout_p,
                dropout_scale,
                num_head_q,
                num_head_k,
                hdim_qk,
                hdim_vo,
                sm_scale,
                stride_q_batch,
                stride_q_head,
                stride_q_seq,
                stride_k_batch,
                stride_k_head,
                stride_k_seq,
                stride_v_batch,
                stride_v_head,
                stride_v_seq,
                stride_do_batch,
                stride_do_head,
                stride_do_seq,
                stride_dk_batch,
                stride_dk_head,
                stride_dk_seq,
                stride_dv_batch,
                stride_dv_head,
                stride_dv_seq,
                stride_b_batch,
                stride_b_head,
                stride_b_seq_q,
                rt_flags,
                None,
                num_head_v,
            )

        @flyc.jit
        def launch_fmha_bwd_dkdv_u2_gfx11(
            Q: fx.Pointer,
            K: fx.Pointer,
            V: fx.Pointer,
            Bias: fx.Pointer,
            DO: fx.Pointer,
            DK: fx.Pointer,
            DV: fx.Pointer,
            LSE: fx.Pointer,
            Delta: fx.Pointer,
            batch_size: fx.Int32,
            seqinfo_q0: fx.Pointer,
            seqinfo_q1: fx.Pointer,
            seqinfo_k0: fx.Pointer,
            seqinfo_k1: fx.Pointer,
            mul_Q: fx.Int64,
            mul_K: fx.Int64,
            off_V: fx.Pointer,
            mul_V: fx.Int64,
            off_DO: fx.Pointer,
            mul_DO: fx.Int64,
            off_DK: fx.Pointer,
            mul_DK: fx.Int64,
            off_DV: fx.Pointer,
            mul_DV: fx.Int64,
            varlen_bits: fx.Int32,
            num_seqlens: fx.Int32,
            max_seqlen_q: fx.Int32,
            max_seqlen_k: fx.Int32,
            window_left: fx.Int32,
            window_right: fx.Int32,
            philox_seed_ptr: fx.Pointer,
            philox_offset1: fx.Pointer,
            philox_offset2: fx.Int64,
            idropout_p: fx.Int32,
            dropout_scale: fx.Float32,
            num_head_q: fx.Int32,
            num_head_k: fx.Int32,
            num_head_v: fx.Int32,
            hdim_qk: fx.Int32,
            hdim_vo: fx.Int32,
            sm_scale: fx.Float32,
            stride_q_batch: fx.Int64,
            stride_q_head: fx.Int64,
            stride_q_seq: fx.Int64,
            stride_k_batch: fx.Int64,
            stride_k_head: fx.Int64,
            stride_k_seq: fx.Int64,
            stride_v_batch: fx.Int64,
            stride_v_head: fx.Int64,
            stride_v_seq: fx.Int64,
            stride_do_batch: fx.Int64,
            stride_do_head: fx.Int64,
            stride_do_seq: fx.Int64,
            stride_dk_batch: fx.Int64,
            stride_dk_head: fx.Int64,
            stride_dk_seq: fx.Int64,
            stride_dv_batch: fx.Int64,
            stride_dv_head: fx.Int64,
            stride_dv_seq: fx.Int64,
            stride_b_batch: fx.Int64,
            stride_b_head: fx.Int64,
            stride_b_seq_q: fx.Int64,
            rt_flags: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            nseq_idx = fx.Index(
                num_seqlens if num_seqlens != fx.Int32(0) else batch_size
            )
            num_kv_tiles = (fx.Index(max_seqlen_k) + (BLOCK_N - 1)) // BLOCK_N
            _run(
                bwd_dkdv_u2_kernel(
                    Q,
                    K,
                    V,
                    Bias,
                    DO,
                    DK,
                    DV,
                    LSE,
                    Delta,
                    seqinfo_q0,
                    seqinfo_q1,
                    seqinfo_k0,
                    seqinfo_k1,
                    mul_Q,
                    mul_K,
                    off_V,
                    mul_V,
                    off_DO,
                    mul_DO,
                    off_DK,
                    mul_DK,
                    off_DV,
                    mul_DV,
                    varlen_bits,
                    num_seqlens,
                    max_seqlen_q,
                    max_seqlen_k,
                    window_left,
                    window_right,
                    philox_seed_ptr,
                    philox_offset1,
                    philox_offset2,
                    idropout_p,
                    dropout_scale,
                    num_head_q,
                    num_head_k,
                    num_head_v,
                    hdim_qk,
                    hdim_vo,
                    sm_scale,
                    stride_q_batch,
                    stride_q_head,
                    stride_q_seq,
                    stride_k_batch,
                    stride_k_head,
                    stride_k_seq,
                    stride_v_batch,
                    stride_v_head,
                    stride_v_seq,
                    stride_do_batch,
                    stride_do_head,
                    stride_do_seq,
                    stride_dk_batch,
                    stride_dk_head,
                    stride_dk_seq,
                    stride_dv_batch,
                    stride_dv_head,
                    stride_dv_seq,
                    stride_b_batch,
                    stride_b_head,
                    stride_b_seq_q,
                    rt_flags,
                    value_attrs=_value_attrs,
                ),
                stream,
                num_kv_tiles,
                fx.Index(num_head_v if KV_ROLE == "dv" else num_head_k),
                nseq_idx,
            )

    if KV_ROLE:
        _jit = launch_fmha_bwd_dkdv_u2_gfx11
    elif DUMP:
        _jit = launch_fmha_bwd_dkdv_gfx11
    else:
        _jit = launch_fmha_bwd_dkdv_gfx950

    def _launch(*args, **kwargs):
        return flyc.compile(_jit, *args, **kwargs)

    return _launch
