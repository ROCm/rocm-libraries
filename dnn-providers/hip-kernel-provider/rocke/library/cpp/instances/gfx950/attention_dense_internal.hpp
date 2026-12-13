// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#ifndef ROCKE_GFX950_DENSE_BUILD_INTERNAL_HPP
#define ROCKE_GFX950_DENSE_BUILD_INTERNAL_HPP

#include "rocke/instance_gfx950_attention_dense.h"
#include <array>
#include <span>
#include <tuple>
#include <utility>

namespace rocke_dense_gfx950
{
using V = rocke_value_t*;
using Builder = rocke_ir_builder_t;
using Spec = rocke_gfx950_attention_dense_spec_t;
using Type = const rocke_type_t*;
inline constexpr double log2e = 1.4426950408889634;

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

// _DmaLanePosition: where one lane's elements sit within the K/V rows of one
// LDS-DMA issue. Lane l copies elements_per_lane elements starting at column
// (l % lanes_per_row) * elements_per_lane of the issue's row
// (l / lanes_per_row) * row_step. The quotient (lane_row; nullptr when the issue
// covers one row) and remainder (lane_bucket) are emitted once; row() and column()
// emit their scaling multiply on every call, so each loader keeps its op order.
struct DmaLanePosition
{
    Builder* const b;
    const V lane_row, lane_bucket;
    const int elements_per_lane, row_step;

    // The lane's row, relative to the issue's first row.
    V row() const;
    // The lane's first column (elements).
    V column() const;
};
// _narrow_dma_lane_position: a narrow-DMA issue of rows_per_instr adjacent rows.
DmaLanePosition narrow_dma_lane_position(Builder* b, V lane, int head_size, int rows_per_instr);
// _wide_dma_lane_position: a wide-DMA issue over one 8-row slab line.
DmaLanePosition wide_dma_lane_position(Builder* b, V lane);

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

inline V pointer_param(Builder* b, const char* name, Type type, bool writing, int align)
{
    rocke_param_opts_t opts{};
    opts.noalias = opts.noalias_set = true;
    if(writing)
        opts.writeonly = opts.writeonly_set = true;
    else
        opts.readonly = opts.readonly_set = true;
    opts.align_set = true;
    opts.align = align;
    return rocke_b_param(b, name, rocke_ptr_type(b, type, "global"), &opts);
}

// A braced tuple evaluates builder operands from left to right, like Python.
// Nested ordinary function arguments have unspecified evaluation order in C++.
#define DENSE_OP(op, ...) std::apply(rocke_b_##op, std::tuple{b __VA_OPT__(, ) __VA_ARGS__})

// Unset extents are emitted as fresh constants at each use, as in DecodeShape.
struct FastDivPair
{
    V magic = nullptr, shift = nullptr;
};
struct DecodeRuntime
{
    V batch = nullptr, seqlen_q = nullptr, seqlen_kv = nullptr;
    V num_query_heads = nullptr, num_kv_heads = nullptr, gqa = nullptr;
    V nqb = nullptr, w = nullptr;
    FastDivPair batch_div, heads_div, gqa_div, nqb_div;
};
struct Decoded
{
    V qb, hq, bt, hkv;
};
Decoded decode_grid(Builder* b, const Spec& s, const DecodeRuntime& rt, V bx, V by, V bz);
Decoded decode_persistent(Builder* b, const Spec& s, const DecodeRuntime& rt, V wi);
V decode_hkv(Builder* b, const Spec& s, const DecodeRuntime& rt, V hq);

// Shared output sequences in kernels/gfx950/attention_dense.py.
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
void emit_o_store(Builder* b,
                  V o,
                  V q_row_byte,
                  V d_half,
                  std::span<const V> o_acc,
                  V rcp_l,
                  Type dtype,
                  int width,
                  V row_has_key);
std::array<V, 3> segment_params(Builder* b);
std::pair<V, V> segment_tile_range(Builder* b, V seg, V lo, V hi, int segments);
void emit_segment_store(Builder* b,
                        const std::array<V, 3>& params,
                        V token,
                        V head,
                        V num_heads,
                        V seg,
                        int segments,
                        int head_size,
                        std::span<const V> o_acc,
                        V m,
                        V denom,
                        V lane_h);

// Called only after concrete admission, on a builder initialized to the spec name.
void build_grid(Builder* b, const Spec& s);
void build_persistent(Builder* b, const Spec& s);
} // namespace rocke_dense_gfx950
#endif
