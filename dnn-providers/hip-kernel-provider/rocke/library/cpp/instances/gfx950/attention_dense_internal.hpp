// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#ifndef ROCKE_GFX950_DENSE_BUILD_INTERNAL_HPP
#define ROCKE_GFX950_DENSE_BUILD_INTERNAL_HPP

#include "../common/attention_dense_common.hpp"
#include "rocke/instance_gfx950_attention_dense.h"

namespace rocke_dense_gfx950
{
using rocke_dense_common::Builder;
using rocke_dense_common::Decoded;
using rocke_dense_common::DecodeRuntime;
using rocke_dense_common::emit_o_store;
using rocke_dense_common::emit_segment_store;
using rocke_dense_common::FastDivPair;
using rocke_dense_common::log2e;
using rocke_dense_common::paged_kv_row;
using rocke_dense_common::paged_seq_setup;
using rocke_dense_common::paged_wave_row_base;
using rocke_dense_common::pointer_param;
using rocke_dense_common::segment_params;
using rocke_dense_common::segment_tile_range;
using rocke_dense_common::Type;
using rocke_dense_common::V;
using Spec = rocke_gfx950_attention_dense_spec_t;

// Both builders size their score/P arrays from block_n and their O/Q arrays
// from head_size. Check the raw dimensions before deriving any loop bounds.
inline constexpr int max_block_n = 256, max_head_size = 128;
const Spec& checked_native_tile(Builder* b, const Spec& spec);

// LDS-DMA widths of the K / V feeds, in dwords, from the attention capability
// table: the default path issues the narrowest gfx950 width, the wide_lds_dma
// path the widest. The lane addressing is written for (1, 4); any other table
// entry is refused, as the Python module refuses it at import.
struct LdsDmaDwords
{
    int narrow, wide;
};
LdsDmaDwords lds_dma_dwords(Builder* b);

// _reads_dense_strides: whether the body addresses Q, K, V and O through its 12
// stride kernargs. Every body declares them; the others keep packed addressing.
bool reads_dense_strides(const Spec& s);
// _dense_row_offset: slab-relative element offset of row qb * block_m + 32 * wave
// + lane_row; the query tile start goes through a scalar register.
V dense_row_offset(Builder* b, V token_stride, V lane_row, V qb, int block_m, V wave);
// _dense_kv_lane_offsets and _dense_kv_lane_offsets_wide: the per-lane K and V
// element offsets of a workgroup's first DMA issue, computed once per workgroup.
struct KvLaneOffsets
{
    V k, v;
};
KvLaneOffsets dense_kv_lane_offsets(Builder* b,
                                    V k_token_stride,
                                    V v_token_stride,
                                    V lane,
                                    V wave,
                                    int rows_per_wave,
                                    int rows_per_instr,
                                    int head_size);
KvLaneOffsets
    dense_kv_lane_offsets_wide(Builder* b, V k_token_stride, V v_token_stride, V lane, V wave_s);

inline Decoded decode_grid(Builder* b, const Spec& s, const DecodeRuntime& rt, V bx, V by, V bz)
{
    return rocke_dense_common::decode_grid(b, s.base, s.right_bound != 0, rt, bx, by, bz);
}
inline Decoded decode_persistent(Builder* b, const Spec& s, const DecodeRuntime& rt, V wi)
{
    return rocke_dense_common::decode_persistent(b, s.base, s.right_bound != 0, rt, wi);
}
inline V decode_hkv(Builder* b, const Spec& s, const DecodeRuntime& rt, V hq)
{
    return rocke_dense_common::decode_hkv(b, s.base, rt, hq);
}

// gfx950-specific LSE output sequence in kernels/gfx950/attention_dense.py.
void dense_lse_output(Builder* b,
                      V dst,
                      V index,
                      V m,
                      V l,
                      V row_exists,
                      V row_has_key,
                      V lane_half,
                      V sinks,
                      V head,
                      Type dtype);
// Called only after concrete admission, on a builder initialized to the spec name.
void build_grid(Builder* b, const Spec& s);
void build_persistent(Builder* b, const Spec& s);
} // namespace rocke_dense_gfx950
#endif
