#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/gfx942_attention_tiled_2d_emit.py -- Python reference emitter for
# the gfx942 narrow-atom tiled-2D unified-attention kernel parity harness.
# Selects one of the sampled configs by argv[1], builds a
# UnifiedAttention2DTiledSpec, emits the kernel via
# build_unified_attention_2d_tiled(spec, arch="gfx942") and prints
# lower_kernel_to_llvm(kernel, arch="gfx942") to stdout so it can be
# byte-compared with the C emitter gfx942_attention_tiled_2d_emit.c.
# prove_parity_binding keeps a copy of _CONFIGS in
# platform/cpp/bindings/attention_tiled_parity_configs.py; update it in step.
from kernels.gfx942.attention_tiled_2d import (
    UnifiedAttention2DTiledSpec,
    build_unified_attention_2d_tiled,
)
from _emit_common import run_emit


_CONFIGS = {
    0: dict(
        head_size=64,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=32,
        dtype="bf16",
        use_sinks=True,
        sliding_window=2048,
        has_softcap=False,
    ),
    1: dict(
        head_size=128,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=32,
        dtype="fp16",
        use_sinks=True,
        sliding_window=0,
        has_softcap=True,
    ),
    2: dict(
        head_size=64,
        block_size=128,
        num_query_heads=16,
        num_kv_heads=4,
        dtype="bf16",
        use_sinks=False,
        sliding_window=4096,
        has_softcap=False,
    ),
    3: dict(
        head_size=128,
        block_size=64,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="fp16",
        use_sinks=True,
        sliding_window=2048,
        has_softcap=True,
    ),
    4: dict(
        head_size=256,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=32,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
    ),
    # cfg5: gfx942 bf16 D128 small-tile double-K (the landed prefill lever).
    # T=32, nw=2, double-K (use_k_single_buffer=False), transposed-x8. Pins the
    # C-twin byte-identity gate for the small-tile geometry (PASS, sha-identical).
    5: dict(
        head_size=128,
        block_size=32,
        num_query_heads=8,
        num_kv_heads=1,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=2,
        block_m_per_warp=32,
        tile_size=32,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_k_single_buffer=False,
    ),
    # cfg6: cfg5 + use_agpr_alloc_zero (the ck83 Fix-A residency lever). Same
    # D128 small-tile double-K geometry; the only delta vs cfg5 is the
    # "amdgpu-agpr-alloc"="0,0" kernel attr (-> VGPR-form MFMA). Pins the
    # C-twin byte-identity gate for the agpr0 wide-x8 path.
    6: dict(
        head_size=128,
        block_size=32,
        num_query_heads=8,
        num_kv_heads=1,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=2,
        block_m_per_warp=32,
        tile_size=32,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_k_single_buffer=False,
        use_agpr_alloc_zero=True,
    ),
    # cfg7: the selector's spec for bf16 D128 decode (B=256, Skv=4096, GQA 32/8,
    # block 16) on a paged cache past the i32 buffer range: i64 K/V addressing
    # with four pages per tile, so the K/V copies take per-page resources.
    7: dict(
        head_size=128,
        block_size=16,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_seqs=256,
        waves_per_eu=2,
        use_register_pv=True,
        tile_size=64,
        use_i64_kv_addr=True,
    ),
    # cfg8-cfg10: other i64 geometries of the per-page K/V loader. cfg8 has four
    # warps and two 32-token pages per tile, cfg9 one 64-token page per tile,
    # cfg10 is cfg7 with K copied by global_load_lds.
    8: dict(
        head_size=128,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_seqs=256,
        num_warps=4,
        waves_per_eu=2,
        use_register_pv=True,
        tile_size=64,
        use_i64_kv_addr=True,
    ),
    9: dict(
        head_size=128,
        block_size=64,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_seqs=256,
        waves_per_eu=2,
        use_register_pv=True,
        tile_size=64,
        use_i64_kv_addr=True,
    ),
    10: dict(
        head_size=128,
        block_size=16,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_seqs=256,
        waves_per_eu=2,
        use_register_pv=True,
        tile_size=64,
        use_i64_kv_addr=True,
        use_global_load_lds_k=True,
    ),
    # --- idx11: head_size=192 MHA prefill selector spec
    11: dict(
        head_size=192,
        block_size=16,
        num_query_heads=96,
        num_kv_heads=96,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_seqs=1,
        num_warps=2,
        waves_per_eu=2,
        use_register_pv=True,
        tile_size=32,
    ),
    # --- idx12: head_size=192 MHA prefill on the wide flash geometry (an explicit spec;
    #     the bf16 causal selector now routes D192 to the lean 4-warp body)
    12: dict(
        head_size=192,
        block_size=16,
        num_query_heads=96,
        num_kv_heads=96,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_seqs=1,
        num_warps=2,
        waves_per_eu=2,
        tile_size=64,
        block_m_per_warp=32,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_k_single_buffer=True,
        kv_cache_policy="all",
    ),
    # cfg13-cfg17: emit_lse=True, one per LSE store site. cfg13 is cfg5 + LSE
    # (transposed-x8, 16 state slots, slot 0 stored). cfg14 is the transposed
    # one-slot state with NQK=6 (VALID_ROWS < BLOCK_M). cfg15 is the
    # non-transposed x8 Acc_lds epilogue (16 slots, lane_col32 == 0). cfg16 and
    # cfg17 are the striped16 epilogue (NQK=6 guard; two atoms per warp + the
    # q-major grid).
    13: dict(
        head_size=128,
        block_size=32,
        num_query_heads=8,
        num_kv_heads=1,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=2,
        block_m_per_warp=32,
        tile_size=32,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_k_single_buffer=False,
        emit_lse=True,
    ),
    14: dict(
        head_size=128,
        block_size=32,
        num_query_heads=12,
        num_kv_heads=2,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=2,
        block_m_per_warp=32,
        tile_size=32,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_transposed_scalar_state=True,
        use_k_single_buffer=False,
        emit_lse=True,
    ),
    15: dict(
        head_size=128,
        block_size=32,
        num_query_heads=12,
        num_kv_heads=2,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=2,
        block_m_per_warp=32,
        tile_size=32,
        use_mfma_32x32x8=True,
        emit_lse=True,
    ),
    16: dict(
        head_size=128,
        block_size=32,
        num_query_heads=12,
        num_kv_heads=2,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        emit_lse=True,
    ),
    17: dict(
        head_size=128,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        block_m_per_warp=32,
        use_q_major_grid=True,
        emit_lse=True,
    ),
    # cfg18: conflict-free V store (cfvst) on the bf16 D64 GQA 32/8 prefill
    # geometry, i32 K/V addressing.
    18: dict(
        head_size=64,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=4,
        block_m_per_warp=32,
        tile_size=64,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_conflict_free_v_store=True,
    ),
    # cfg19: cfg18 with i64 K/V addressing, so the cfvst V loader and the K
    # loader take their I64_KV_ADDR branches (paged caches past 2^31 bytes).
    19: dict(
        head_size=64,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=4,
        block_m_per_warp=32,
        tile_size=64,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_conflict_free_v_store=True,
        use_i64_kv_addr=True,
    ),
    # cfg20: cfg5 with Q read straight from global memory (K stays in K_lds).
    20: {
        "head_size": 128,
        "block_size": 32,
        "num_query_heads": 8,
        "num_kv_heads": 1,
        "dtype": "bf16",
        "use_sinks": False,
        "sliding_window": 0,
        "has_softcap": False,
        "num_warps": 2,
        "block_m_per_warp": 32,
        "tile_size": 32,
        "use_mfma_32x32x8": True,
        "use_transposed_qk_32x32": True,
        "use_k_single_buffer": False,
        "use_q_direct_global": True,
    },
    # cfg21: cfg5 with K read straight from global memory (the K_lds stub), so Q
    # is read straight from global memory too.
    21: {
        "head_size": 128,
        "block_size": 32,
        "num_query_heads": 8,
        "num_kv_heads": 1,
        "dtype": "bf16",
        "use_sinks": False,
        "sliding_window": 0,
        "has_softcap": False,
        "num_warps": 2,
        "block_m_per_warp": 32,
        "tile_size": 32,
        "use_mfma_32x32x8": True,
        "use_transposed_qk_32x32": True,
        "use_k_single_buffer": False,
        "use_k_hbm_direct": True,
    },
    # cfg22: fp16 D64, four warps, sinks, K read from global memory.
    22: {
        "head_size": 64,
        "block_size": 32,
        "num_query_heads": 32,
        "num_kv_heads": 8,
        "dtype": "fp16",
        "use_sinks": True,
        "sliding_window": 0,
        "has_softcap": False,
        "num_warps": 4,
        "block_m_per_warp": 32,
        "tile_size": 64,
        "use_mfma_32x32x8": True,
        "use_transposed_qk_32x32": True,
        "use_k_hbm_direct": True,
    },
    # cfg23: bf16 D128 single-buffer K with the one-slot transposed softmax state,
    # K read from global memory (a one-slot K_lds stub).
    23: {
        "head_size": 128,
        "block_size": 64,
        "num_query_heads": 32,
        "num_kv_heads": 8,
        "dtype": "bf16",
        "use_sinks": False,
        "sliding_window": 0,
        "has_softcap": False,
        "num_seqs": 1,
        "num_warps": 2,
        "waves_per_eu": 2,
        "tile_size": 64,
        "block_m_per_warp": 32,
        "use_mfma_32x32x8": True,
        "use_transposed_qk_32x32": True,
        "use_transposed_scalar_state": True,
        "use_transposed_mask_once": True,
        "use_k_single_buffer": True,
        "kv_cache_policy": "all",
        "use_k_hbm_direct": True,
    },
}

# --- idx24-29: dropout on P, each an existing config plus dropout.
#   idx24: transposed 32x32x8 (idx5).
#   idx25: transposed 32x32x8 + cfvst (idx18).
#   idx26: transposed 32x32x8 + LSE (idx13).
#   idx27: 16x16 register-PV (idx7); idx28: idx27 with block_m_per_warp=32.
#   idx29: 16x16 P_lds fp16 (idx1).
_CONFIGS[24] = {**_CONFIGS[5], "dropout": True}
_CONFIGS[25] = {**_CONFIGS[18], "dropout": True}
_CONFIGS[26] = {**_CONFIGS[13], "dropout": True}
_CONFIGS[27] = {**_CONFIGS[7], "dropout": True}
_CONFIGS[28] = {**_CONFIGS[7], "block_m_per_warp": 32, "dropout": True}
_CONFIGS[29] = {**_CONFIGS[1], "dropout": True}
#   idx30: 16x16 register-PV D256, GQA 8, tile 32, LSE (idx7 geometry).
_CONFIGS[30] = {
    **_CONFIGS[7],
    "head_size": 256,
    "num_query_heads": 16,
    "num_kv_heads": 2,
    "num_seqs": 1,
    "tile_size": 32,
    "use_i64_kv_addr": False,
    "emit_lse": True,
    "dropout": True,
}

# --- idx31-38: explicit dropout mask, each an existing config plus dropout_mask.
_CONFIGS[31] = {**_CONFIGS[5], "dropout_mask": True}
_CONFIGS[32] = {**_CONFIGS[18], "dropout_mask": True}
_CONFIGS[33] = {**_CONFIGS[7], "dropout_mask": True}
_CONFIGS[34] = {**_CONFIGS[7], "block_m_per_warp": 32, "dropout_mask": True}
_CONFIGS[35] = {**_CONFIGS[30], "dropout": False, "dropout_mask": True}
_CONFIGS[36] = {**_CONFIGS[1], "dropout_mask": True}
_CONFIGS[37] = {**_CONFIGS[3], "dropout_mask": True}
_CONFIGS[38] = {**_CONFIGS[5], "sliding_window": 1024, "dropout_mask": True}


def _kernel(idx: int):
    if idx not in _CONFIGS:
        raise SystemExit(f"unknown config index {idx}")
    spec = UnifiedAttention2DTiledSpec(**_CONFIGS[idx])
    return build_unified_attention_2d_tiled(spec, arch="gfx942")


def _emit_build(kernel, arch=None):
    return kernel


def main() -> int:
    return run_emit(
        _kernel,
        _emit_build,
        usage="usage: gfx942_attention_tiled_2d_emit.py <config_index>\n",
        arch="gfx942",
    )


if __name__ == "__main__":
    raise SystemExit(main())
