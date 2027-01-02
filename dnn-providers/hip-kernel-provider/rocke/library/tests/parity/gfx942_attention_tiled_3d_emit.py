#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/gfx942_attention_tiled_3d_emit.py -- Python reference emitter for
# the gfx942 narrow-atom tiled split-KV 3D attention kernels parity harness.
#
# Selects one of the sampled configs by argv[1] and emits, in Python execution
# order, BOTH kernels the module exposes:
#   1. the per-segment SEGMENT kernel via
#      build_unified_attention_3d_tiled(spec, arch="gfx942")
#   2. the REDUCE kernel via
#      build_unified_attention_reduce_tiled(reduce_spec, arch="gfx942")
# whose UnifiedAttentionReduceTiledSpec is derived from the same config by
# reduce_spec_for (head_size / num_query_heads / num_kv_heads / dtype /
# num_segments / waves_per_eu), as build_unified_attention_3d_tiled_module does.
#
# Each kernel is lowered with _native_lower(kernel, arch="gfx942") and the two
# .ll texts are concatenated (segment first, then reduce) to stdout so they can
# be byte-compared with the C emitter gfx942_attention_tiled_3d_emit.c.
# prove_parity_binding keeps a copy of _CONFIGS (reduce_emit_lse for the
# reduce-only _REDUCE_LSE configs, emit_lse where the segment writes LSE too) in
# platform/cpp/bindings/attention_tiled_parity_configs.py;
# update it in step.
import dataclasses
import sys

from kernels.gfx942.attention_tiled_3d import (
    UnifiedAttention3DTiledSpec,
    build_unified_attention_3d_tiled,
    build_unified_attention_reduce_tiled,
    reduce_spec_for,
)

try:
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python as _native_lower
except ImportError:  # pragma: no cover - older reference tree
    from rocke import lower_kernel_to_llvm as _native_lower
from rocke.core.ir_serialize import serialize
from _emit_common import MODES, hip_case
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
    6: dict(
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
    7: dict(
        # D256 at block 64 (dispatch tile T=32): fits gfx942's 64 KiB LDS only
        # with one V slot.
        head_size=256,
        block_size=64,
        num_query_heads=16,
        num_kv_heads=2,
        dtype="bf16",
        num_segments=8,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        tile_size_override=32,
    ),
    8: dict(
        # Decode K/V streamed (nt) through the wide loader.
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
        use_wide_kv_load=True,
        use_decode_grid=True,
        kv_cache_policy="stream",
    ),
    9: dict(
        # Decode K/V with SC0 + NT through the 1-DWORD async loader, with sinks.
        head_size=128,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="fp16",
        num_segments=16,
        use_sinks=True,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        use_decode_grid=True,
        kv_cache_policy="nt",
    ),
    10: dict(
        # Decode K/V streamed through the wide loader into swizzled LDS tiles.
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
        use_wide_kv_load=True,
        use_decode_grid=True,
        kv_cache_policy="stream",
        use_kv_lds_swizzle=True,
    ),
    11: dict(
        # Swizzled LDS tiles at head size 64, with sinks and softcap.
        head_size=64,
        block_size=32,
        num_query_heads=16,
        num_kv_heads=4,
        dtype="fp16",
        num_segments=8,
        use_sinks=True,
        sliding_window=0,
        has_softcap=True,
        kv_storage_dtype=None,
        use_wide_kv_load=True,
        use_kv_lds_swizzle=True,
    ),
    12: dict(
        # Decode K/V streamed into swizzled LDS tiles, addressed from the wave's
        # page-id window.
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
        use_wide_kv_load=True,
        use_decode_grid=True,
        kv_cache_policy="stream",
        use_kv_lds_swizzle=True,
        use_wave_page_id_load=True,
    ),
    13: dict(
        # The wave's page-id window without the swizzle, at head size 64 with a
        # sliding window.
        head_size=64,
        block_size=32,
        num_query_heads=16,
        num_kv_heads=4,
        dtype="fp16",
        num_segments=8,
        use_sinks=False,
        sliding_window=64,
        has_softcap=False,
        kv_storage_dtype=None,
        use_wide_kv_load=True,
        use_wave_page_id_load=True,
    ),
    14: dict(
        # Decode K/V streamed by the async copies into swizzled LDS tiles.
        head_size=256,
        block_size=16,
        num_query_heads=64,
        num_kv_heads=64,
        dtype="bf16",
        num_segments=32,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        use_decode_grid=True,
        kv_cache_policy="stream",
        use_kv_lds_swizzle=True,
    ),
    15: dict(
        # Decode K/V streamed by the async copies into swizzled LDS tiles, addressed
        # from the wave's page-id window.
        head_size=256,
        block_size=16,
        num_query_heads=64,
        num_kv_heads=64,
        dtype="bf16",
        num_segments=32,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        use_decode_grid=True,
        kv_cache_policy="stream",
        use_kv_lds_swizzle=True,
        use_wave_page_id_load=True,
    ),
    16: dict(
        # The wave's page-id window with half-page tiles on the wide loader.
        head_size=128,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="fp16",
        num_segments=16,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        tile_size_override=16,
        use_wide_kv_load=True,
        use_wave_page_id_load=True,
    ),
    17: dict(
        # The wave's page-id window with half-page tiles on the async copies.
        head_size=128,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=8,
        use_sinks=True,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        tile_size_override=16,
        use_wave_page_id_load=True,
    ),
    18: dict(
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
    # --- idx19: head_size=192 MHA decode selector spec
    19: dict(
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
    20: dict(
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
    21: dict(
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
    22: dict(
        # Decode GQA with waves_per_eu, which the reduce inherits.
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
        waves_per_eu=2,
    ),
    # idx37: QQ bias alone (no config here enabled it before). The gfx950
    # twin's mask build order fix (bind cmp_ge/cmp_lt before land, since C's
    # argument evaluation order is unspecified) was mirrored into this file's
    # 3D compute without a parity config to pin it -- this is that config.
    37: dict(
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
    # idx38: additive bias on gfx942; both engines reject it (BOTH_REJECTED).
    # The gfx942 Python spec has no use_additive_bias field (TypeError); the C
    # twin rejects it in rocke_unified_attention_3d_tiled_spec_validate.
    38: dict(
        head_size=64,
        block_size=16,
        num_query_heads=16,
        num_kv_heads=4,
        dtype="fp16",
        num_segments=8,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        use_additive_bias=True,
        kv_storage_dtype=None,
    ),
}

# Configs whose REDUCE kernel is built with emit_lse=True (segment unchanged).
_REDUCE_LSE = frozenset({20, 21, 35, 36})

# Configs both engines must reject, with the reason each one pins: run_diff
# requires the regex in both engines' stderr (BOTH_REJECTED alone accepts any
# reason, a typo included).
_EXPECTED_REJECTIONS = {
    38: (
        r"unexpected keyword argument 'use_additive_bias'"
        r"|use_additive_bias is not implemented on gfx942"
    ),
}


def _strided_decode(head_size, block_size, tile, dtype, num_segments, heads=(32, 8)):
    """A strided (non-paged) decode spec as the strided decode candidate selects it:
    one CTA per sequence, streamed K/V, the runtime's auto tile for the block."""
    return dict(
        head_size=head_size,
        block_size=block_size,
        num_query_heads=heads[0],
        num_kv_heads=heads[1],
        dtype=dtype,
        num_segments=num_segments,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        kv_storage_dtype=None,
        num_seqs=4,
        tile_size_override=tile,
        kv_layout="strided",
        use_decode_grid=True,
        kv_cache_policy="stream",
    )


# 23-31: representative strided decode specs spanning the catalog's D x block
# axes (D64/128/256 x block 16/32/64); 32 is 27 with waves_per_eu=2. They
# follow the paged configs (0-22): new keys only, never overwrite one.
_CONFIGS.update(
    {
        23: _strided_decode(64, 16, None, "fp16", 64),
        24: _strided_decode(64, 32, None, "bf16", 16),
        25: _strided_decode(64, 64, None, "fp16", 8),
        26: _strided_decode(128, 16, None, "bf16", 60, heads=(16, 16)),
        27: _strided_decode(128, 32, 16, "fp16", 16),
        28: _strided_decode(128, 64, 32, "bf16", 2),
        29: _strided_decode(256, 16, None, "fp16", 22),
        30: _strided_decode(256, 32, 16, "bf16", 64, heads=(64, 4)),
        31: _strided_decode(256, 64, 32, "fp16", 8),
        32: dict(_strided_decode(128, 32, 16, "fp16", 16), waves_per_eu=2),
    }
)

_CONFIGS[33] = dict(
    # Decode K/V streamed by the async copies from strided (non-paged) K/V.
    head_size=128,
    block_size=16,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="bf16",
    num_segments=16,
    use_sinks=True,
    sliding_window=0,
    has_softcap=False,
    kv_storage_dtype=None,
    num_seqs=4,
    use_decode_grid=True,
    kv_cache_policy="stream",
    kv_layout="strided",
)

_CONFIGS[34] = dict(
    # Decode K/V with globally cached copies through the 1-DWORD async loader.
    head_size=128,
    block_size=32,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="fp16",
    num_segments=16,
    use_sinks=True,
    sliding_window=0,
    has_softcap=False,
    kv_storage_dtype=None,
    use_decode_grid=True,
    kv_cache_policy="global",
)

_CONFIGS[35] = dict(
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

_CONFIGS[36] = dict(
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

# idx39: top-left causal (seqlen_q != seqlen_k): context_len = 0, so the causal
# limit, KV-loop bound, sliding window and ALiBi + qq_bias offsets follow it.
_CONFIGS[39] = dict(
    head_size=128,
    block_size=16,
    num_query_heads=16,
    num_kv_heads=4,
    dtype="bf16",
    num_segments=8,
    use_sinks=False,
    sliding_window=1024,
    has_softcap=False,
    use_alibi=True,
    use_qq_bias=True,
    kv_storage_dtype=None,
    causal_top_left=True,
)


# idx40-48: the right bound of the band (right_bound: -1 unbounded "rbu", R > 0 an
# R-key lookahead "rb<R>") and the windows it enables, bottom-right and top-left.
# idx40: idx0 + unbounded right (rbu).
_CONFIGS[40] = dict(_CONFIGS[0], right_bound=-1)
# idx41: idx1 + 16-key lookahead (rb16).
_CONFIGS[41] = dict(_CONFIGS[1], right_bound=16)
# idx42: idx3 + softcap, top-left rb16.
_CONFIGS[42] = dict(_CONFIGS[3], right_bound=16, causal_top_left=True)
# idx43: idx2 + SW 4096 + rbu: non-causal window.
_CONFIGS[43] = dict(_CONFIGS[2], right_bound=-1)
# idx44: idx13 + SW 64 + rb16: two-sided window (wkv, wpid).
_CONFIGS[44] = dict(_CONFIGS[13], right_bound=16)
# idx45: idx2 + SW 4096 on the top-left diagonal: left-only window.
_CONFIGS[45] = dict(_CONFIGS[2], causal_top_left=True)
# idx46: idx5 + decode grid, top-left rbu.
_CONFIGS[46] = dict(_CONFIGS[5], right_bound=-1, causal_top_left=True)
# idx47: idx23 + strided-KV decode, rb8.
_CONFIGS[47] = dict(_CONFIGS[23], right_bound=8)
# idx48: idx18 + top-left two-sided window.
_CONFIGS[48] = dict(
    _CONFIGS[18], right_bound=16, sliding_window=256, causal_top_left=True
)


def _kernels(idx: int):
    if idx not in _CONFIGS:
        raise SystemExit(f"unknown config index {idx}")
    cfg = _CONFIGS[idx]
    spec = UnifiedAttention3DTiledSpec(**cfg)
    seg_kernel = build_unified_attention_3d_tiled(spec, arch="gfx942")
    red_spec = reduce_spec_for(spec)
    if idx in _REDUCE_LSE:
        red_spec = dataclasses.replace(red_spec, emit_lse=True)
    red_kernel = build_unified_attention_reduce_tiled(red_spec, arch="gfx942")
    return seg_kernel, red_kernel


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("usage: gfx942_attention_tiled_3d_emit.py <config_index>\n")
        return 2
    idx = int(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "ll"
    if mode not in MODES:
        sys.stderr.write(f"unknown mode {mode}\n")
        return 2
    for kernel in _kernels(idx):
        if mode == "ll":
            sys.stdout.write(_native_lower(kernel, arch="gfx942"))
        elif mode == "ir":
            sys.stdout.write(serialize(kernel))
        elif mode == "hip-case":
            sys.stdout.write(hip_case(kernel, "gfx942"))
        else:
            sys.stdout.write("".join(str(d) + "\n" for d in verify(kernel)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
