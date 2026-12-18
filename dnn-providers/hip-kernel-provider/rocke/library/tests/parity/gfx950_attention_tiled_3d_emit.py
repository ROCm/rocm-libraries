#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/gfx950_attention_tiled_3d_emit.py -- Python reference emitter for
# the gfx950 (CDNA4) WIDE-K tiled split-KV 3D attention kernels parity harness.
#
# Selects one of the sampled configs by argv[1] and emits, in Python execution
# order, BOTH kernels the module exposes:
#   1. the per-segment SEGMENT kernel via
#      build_unified_attention_3d_tiled(spec, arch="gfx950")
#   2. the arch-neutral REDUCE kernel via
#      build_unified_attention_reduce_tiled(reduce_spec, arch="gfx950")
# whose UnifiedAttentionReduceTiledSpec is derived from the same config
# (head_size / num_query_heads / num_kv_heads / dtype / num_segments).
#
# Each kernel is lowered with _native_lower(kernel, arch="gfx950") and
# the two .ll texts are concatenated (segment first, then reduce) to stdout so
# they can be byte-compared with the C emitter gfx950_attention_tiled_3d_emit.c.
# prove_parity_binding keeps a copy of _CONFIGS (reduce_emit_lse for the
# reduce-only _REDUCE_LSE configs, emit_lse where the segment writes LSE too) in
# platform/cpp/bindings/attention_tiled_parity_configs.py;
# update it in step.
import sys

from kernels.gfx950.attention_tiled_3d import (
    UnifiedAttention3DTiledSpec,
    UnifiedAttentionReduceTiledSpec,
    build_unified_attention_3d_tiled,
    build_unified_attention_reduce_tiled,
)

try:
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python as _native_lower
except ImportError:  # pragma: no cover - older reference tree
    from rocke import lower_kernel_to_llvm as _native_lower
from rocke.core.ir_serialize import serialize
from _emit_common import hip_case
from rocke.core.verify import verify


_CONFIGS = {
    0: dict(
        head_size=64,
        block_size=16,
        num_query_heads=8,
        num_kv_heads=8,
        dtype="fp16",
        num_segments=8,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
    ),
    1: dict(
        head_size=128,
        block_size=32,
        num_query_heads=16,
        num_kv_heads=16,
        dtype="bf16",
        num_segments=16,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
    ),
    2: dict(
        head_size=256,
        block_size=64,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="fp16",
        num_segments=8,
        use_sinks=False,
        sliding_window=4096,
        has_softcap=False,
        kv_storage_dtype=None,
    ),
    3: dict(
        head_size=128,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=16,
        use_sinks=True,
        sliding_window=0,
        has_softcap=True,
        kv_storage_dtype="fp8e4m3",
    ),
    4: dict(
        head_size=64,
        block_size=16,
        num_query_heads=16,
        num_kv_heads=4,
        dtype="fp16",
        num_segments=8,
        use_sinks=False,
        sliding_window=2048,
        has_softcap=False,
        use_alibi=True,
        use_qq_bias=False,
        kv_storage_dtype=None,
    ),
    5: dict(
        # 64-bit paged-KV addressing (caches > 2 GiB). Decode-shaped MHA.
        head_size=128,
        block_size=16,
        num_query_heads=16,
        num_kv_heads=16,
        dtype="fp16",
        num_segments=16,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        use_i64_kv_addr=True,
    ),
    6: dict(
        # All-decode grid (seq_idx = block_id_x, no search). Decode-shaped GQA.
        head_size=128,
        block_size=16,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="fp16",
        num_segments=16,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        use_decode_grid=True,
    ),
    7: dict(
        # All-decode grid at NQK=16 (BLOCK_Q=1) with fp8 KV and sinks.
        head_size=128,
        block_size=32,
        num_query_heads=16,
        num_kv_heads=1,
        dtype="bf16",
        num_segments=32,
        use_sinks=True,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype="fp8e4m3",
        use_decode_grid=True,
    ),
    8: dict(
        # Multi-page KV tile T=32 over 16-token pages (page-id loader), decode grid.
        head_size=128,
        block_size=16,
        num_query_heads=128,
        num_kv_heads=8,
        dtype="fp16",
        num_segments=8,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        tile_size_override=32,
        use_decode_grid=True,
    ),
    9: dict(
        # Multi-page T=64 over 16-token pages with 64-bit paged-KV addressing.
        head_size=128,
        block_size=16,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=16,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        tile_size_override=64,
        use_i64_kv_addr=True,
    ),
    10: dict(
        # Decode grid with streaming (NT) K/V copies, as dispatched for decode.
        head_size=128,
        block_size=16,
        num_query_heads=64,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=16,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        use_decode_grid=True,
        kv_cache_policy="stream",
    ),
    11: dict(
        # Multi-page T=32 with 64-bit paged-KV addressing and NT K/V copies.
        head_size=128,
        block_size=16,
        num_query_heads=32,
        num_kv_heads=4,
        dtype="fp16",
        num_segments=8,
        use_sinks=True,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        tile_size_override=32,
        use_i64_kv_addr=True,
        use_decode_grid=True,
        kv_cache_policy="stream",
    ),
    12: dict(
        # Single-sequence decode policy: T=64, 64 segments, swizzled K/V LDS.
        head_size=128,
        block_size=16,
        num_query_heads=64,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=64,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        tile_size_override=64,
        use_decode_grid=True,
        kv_cache_policy="stream",
        use_kv_lds_swizzle=True,
    ),
    13: dict(
        # D256 swizzled K/V LDS with 64-bit paged-KV addressing, sinks, softcap.
        head_size=256,
        block_size=16,
        num_query_heads=16,
        num_kv_heads=2,
        dtype="fp16",
        num_segments=16,
        use_sinks=True,
        sliding_window=0,
        has_softcap=True,
        kv_storage_dtype=None,
        use_i64_kv_addr=True,
        use_kv_lds_swizzle=True,
    ),
    14: dict(
        # Batched decode with the wave page-id load (64-page id window).
        head_size=128,
        block_size=16,
        num_query_heads=64,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=8,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        use_decode_grid=True,
        kv_cache_policy="stream",
        use_wave_page_id_load=True,
    ),
    15: dict(
        # 64-token tiles, swizzled K/V LDS, wave page-id load, 64-bit paged-KV
        # addressing and sinks.
        head_size=128,
        block_size=16,
        num_query_heads=32,
        num_kv_heads=4,
        dtype="fp16",
        num_segments=64,
        use_sinks=True,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        tile_size_override=64,
        use_i64_kv_addr=True,
        use_decode_grid=True,
        kv_cache_policy="stream",
        use_kv_lds_swizzle=True,
        use_wave_page_id_load=True,
    ),
    16: dict(
        # num_queries_per_kv=5 does not divide BLOCK_M=16: padded q-block.
        head_size=128,
        block_size=16,
        num_query_heads=40,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=16,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
    ),
    # --- idx17: head_size=192 MHA decode selector spec
    17: dict(
        head_size=192,
        block_size=16,
        num_query_heads=96,
        num_kv_heads=96,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_segments=16,
        num_seqs=1,
        use_decode_grid=True,
        kv_cache_policy="stream",
    ),
    18: dict(
        # Reduce with emit_lse (see _REDUCE_LSE): bf16 D128 GQA.
        head_size=128,
        block_size=16,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=16,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
    ),
    19: dict(
        # Reduce with emit_lse (see _REDUCE_LSE): fp16 D64.
        head_size=64,
        block_size=16,
        num_query_heads=8,
        num_kv_heads=8,
        dtype="fp16",
        num_segments=8,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
    ),
    20: dict(
        # Segment AND reduce with emit_lse (see _REDUCE_LSE): the real catalog
        # pairing, where the segment's own kernel name also gains the trailing
        # "lse". Same fields as config 1.
        head_size=128,
        block_size=32,
        num_query_heads=16,
        num_kv_heads=16,
        dtype="bf16",
        num_segments=16,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        emit_lse=True,
    ),
    29: dict(
        # Additive bias composed with ALiBi, QQ bias and softcap (all on the
        # score before the mask select).
        head_size=128,
        block_size=16,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=8,
        use_sinks=False,
        sliding_window=0,
        has_softcap=True,
        use_alibi=True,
        use_qq_bias=True,
        use_additive_bias=True,
        kv_storage_dtype=None,
    ),
    30: dict(
        # Additive bias on the decode grid with multi-page tiles and sinks.
        head_size=64,
        block_size=32,
        num_query_heads=16,
        num_kv_heads=2,
        dtype="fp16",
        num_segments=16,
        use_sinks=True,
        sliding_window=0,
        has_softcap=False,
        use_additive_bias=True,
        kv_storage_dtype=None,
        tile_size_override=64,
        use_decode_grid=True,
        kv_cache_policy="stream",
    ),
    31: dict(
        # Additive bias with an fp8 K/V cache and a sliding window.
        head_size=128,
        block_size=16,
        num_query_heads=8,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=4,
        use_sinks=False,
        sliding_window=256,
        has_softcap=False,
        use_additive_bias=True,
        kv_storage_dtype="fp8e4m3",
    ),
    # idx32: QQ bias alone, so the bound cmp_ge/cmp_lt order of the QQ mask is
    # pinned without additive bias, ALiBi or softcap riding along.
    32: dict(
        head_size=64,
        block_size=16,
        num_query_heads=16,
        num_kv_heads=4,
        dtype="fp16",
        num_segments=8,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        use_qq_bias=True,
        kv_storage_dtype=None,
    ),
}

_CONFIGS[21] = dict(
    # Two-page tiles from strided (non-paged) K/V into swizzled LDS, with
    # softcap.
    head_size=128,
    block_size=16,
    num_query_heads=32,
    num_kv_heads=4,
    dtype="fp16",
    num_segments=32,
    use_sinks=False,
    sliding_window=0,
    has_softcap=True,
    kv_storage_dtype=None,
    num_seqs=4,
    tile_size_override=32,
    use_decode_grid=True,
    kv_cache_policy="stream",
    use_kv_lds_swizzle=True,
    kv_layout="strided",
)

_CONFIGS[22] = dict(
    # Decode grid with SC0 + NT K/V copies.
    head_size=128,
    block_size=16,
    num_query_heads=64,
    num_kv_heads=8,
    dtype="bf16",
    num_segments=16,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    kv_storage_dtype=None,
    use_decode_grid=True,
    kv_cache_policy="nt",
)

_CONFIGS[23] = dict(
    # Decode grid with globally cached K/V copies.
    head_size=128,
    block_size=16,
    num_query_heads=64,
    num_kv_heads=8,
    dtype="bf16",
    num_segments=16,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    kv_storage_dtype=None,
    use_decode_grid=True,
    kv_cache_policy="global",
)

_CONFIGS[24] = dict(
    # Reduce with the LSE output, decode grid.
    head_size=128,
    block_size=16,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="bf16",
    num_segments=16,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    kv_storage_dtype=None,
    use_decode_grid=True,
)

_CONFIGS[25] = dict(
    # Reduce with the LSE output.
    head_size=64,
    block_size=16,
    num_query_heads=8,
    num_kv_heads=8,
    dtype="fp16",
    num_segments=8,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    kv_storage_dtype=None,
)

_CONFIGS[26] = dict(
    # Top-left causal mask (context_len pinned to 0).
    head_size=128,
    block_size=16,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="bf16",
    num_segments=16,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    kv_storage_dtype=None,
    causal_top_left=True,
)

_CONFIGS[27] = dict(
    # Right bound of 8 keys with a sliding window and sinks.
    head_size=64,
    block_size=16,
    num_query_heads=8,
    num_kv_heads=8,
    dtype="fp16",
    num_segments=8,
    use_sinks=True,
    sliding_window=128,
    has_softcap=False,
    kv_storage_dtype=None,
    right_bound=8,
)

_CONFIGS[28] = dict(
    # Top-left unbounded band, fp8 K/V, decode grid.
    head_size=128,
    block_size=16,
    num_query_heads=64,
    num_kv_heads=8,
    dtype="bf16",
    num_segments=16,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    kv_storage_dtype="fp8e4m3",
    use_decode_grid=True,
    causal_top_left=True,
    right_bound=-1,
)

_CONFIGS[33] = dict(
    # Scalar reduce with the reduce LSE output, D128 over 16 segments.
    head_size=128,
    block_size=16,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="bf16",
    num_segments=16,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    kv_storage_dtype=None,
)

_CONFIGS[34] = dict(
    # Scalar reduce, D256 over 64 segments (pair-chunked accumulators).
    head_size=256,
    block_size=16,
    num_query_heads=16,
    num_kv_heads=2,
    dtype="bf16",
    num_segments=64,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    kv_storage_dtype=None,
)

_CONFIGS[35] = dict(
    # Scalar reduce past one segment per lane: D128 over 128 segments (the
    # factors stay in LDS).
    head_size=128,
    block_size=16,
    num_query_heads=16,
    num_kv_heads=4,
    dtype="fp16",
    num_segments=128,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    kv_storage_dtype=None,
)

_CONFIGS[36] = dict(
    # Scalar reduce, D192 over 64 segments (pair-chunked accumulators and a
    # power-of-two page_segs split).
    head_size=192,
    block_size=16,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="bf16",
    num_segments=64,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    kv_storage_dtype=None,
)

# Configs whose REDUCE kernel is built with emit_lse=True. 18, 19, 24, 25 and 33
# leave the segment unchanged (reduce-only emit_lse); 20's cfg dict also carries
# emit_lse=True into the segment spec, pairing both kernels as production does.
_REDUCE_LSE = frozenset({18, 19, 20, 24, 25, 33})
# Configs whose REDUCE kernel is built with use_scalar_reduce=True.
_REDUCE_SCALAR = frozenset({33, 34, 35, 36})


def _emit(idx: int) -> str:
    if idx not in _CONFIGS:
        raise SystemExit(f"unknown config index {idx}")
    cfg = _CONFIGS[idx]

    seg_spec = UnifiedAttention3DTiledSpec(**cfg)
    seg_kernel = build_unified_attention_3d_tiled(seg_spec, arch="gfx950")
    seg_ll = _native_lower(seg_kernel, arch="gfx950")

    red_spec = UnifiedAttentionReduceTiledSpec(
        head_size=cfg["head_size"],
        num_query_heads=cfg["num_query_heads"],
        num_kv_heads=cfg["num_kv_heads"],
        dtype=cfg["dtype"],
        num_segments=cfg["num_segments"],
        waves_per_eu=cfg.get("waves_per_eu"),
        emit_lse=idx in _REDUCE_LSE,
        use_scalar_reduce=idx in _REDUCE_SCALAR,
    )
    red_kernel = build_unified_attention_reduce_tiled(red_spec, arch="gfx950")
    red_ll = _native_lower(red_kernel, arch="gfx950")

    return seg_ll + red_ll


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("usage: gfx950_attention_tiled_3d_emit.py <config_index>\n")
        return 2
    idx = int(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "ll"
    if mode == "ll":
        sys.stdout.write(_emit(idx))
    elif mode in ("ir", "hip-case"):
        cfg = _CONFIGS[idx] if idx in _CONFIGS else None
        if cfg is None:
            raise SystemExit(f"unknown config index {idx}")
        seg_spec = UnifiedAttention3DTiledSpec(**cfg)
        seg_kernel = build_unified_attention_3d_tiled(seg_spec, arch="gfx950")
        red_spec = UnifiedAttentionReduceTiledSpec(
            head_size=cfg["head_size"],
            num_query_heads=cfg["num_query_heads"],
            num_kv_heads=cfg["num_kv_heads"],
            dtype=cfg["dtype"],
            num_segments=cfg["num_segments"],
            emit_lse=idx in _REDUCE_LSE,
            use_scalar_reduce=idx in _REDUCE_SCALAR,
        )
        red_kernel = build_unified_attention_reduce_tiled(red_spec, arch="gfx950")
        for kernel in (seg_kernel, red_kernel):
            if mode == "ir":
                sys.stdout.write(serialize(kernel))
            else:
                sys.stdout.write(hip_case(kernel, "gfx950"))
    elif mode == "verify":
        cfg = _CONFIGS[idx] if idx in _CONFIGS else None
        if cfg is None:
            raise SystemExit(f"unknown config index {idx}")
        seg_spec = UnifiedAttention3DTiledSpec(**cfg)
        seg_kernel = build_unified_attention_3d_tiled(seg_spec, arch="gfx950")
        red_spec = UnifiedAttentionReduceTiledSpec(
            head_size=cfg["head_size"],
            num_query_heads=cfg["num_query_heads"],
            num_kv_heads=cfg["num_kv_heads"],
            dtype=cfg["dtype"],
            num_segments=cfg["num_segments"],
            emit_lse=idx in _REDUCE_LSE,
            use_scalar_reduce=idx in _REDUCE_SCALAR,
        )
        red_kernel = build_unified_attention_reduce_tiled(red_spec, arch="gfx950")
        sys.stdout.write("".join(str(d) + "\n" for d in verify(seg_kernel)))
        sys.stdout.write("".join(str(d) + "\n" for d in verify(red_kernel)))
    else:
        sys.stderr.write(f"unknown mode {mode}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
