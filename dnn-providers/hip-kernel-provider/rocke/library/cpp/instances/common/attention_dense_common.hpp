// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#ifndef ROCKE_LIBRARY_DENSE_COMMON_HPP
#define ROCKE_LIBRARY_DENSE_COMMON_HPP

#include "rocke/instance_attention_dense_spec.h"
#include "rocke/ir.h"
#include <array>
#include <functional>
#include <span>
#include <tuple>
#include <utility>

namespace rocke_dense_common
{
using V = rocke_value_t*;
using Builder = rocke_ir_builder_t;
using Type = const rocke_type_t*;

// Implemented kernel-family capacity, not device limits. Both arch builders size
// score/P arrays from block_n and O/Q arrays from head_size; check raw dimensions
// before deriving any loop bounds.
inline constexpr int max_block_n = 256, max_head_size = 128;
// Refuses (sticky ROCKE_ERR_VALUE on b) a tile past the maxima above; the message
// names `arch`.
void check_native_tile(Builder* b, const char* arch, const rocke_attention_dense_spec_t& base);

// LDS-DMA widths of the K / V feeds, in dwords, from the attention capability
// table: `narrow` is the narrowest width of `arch`, `wide` the widest. Each arch
// validates the widths its lane addressing is written for.
struct LdsDmaDwords
{
    int narrow, wide;
};
LdsDmaDwords lds_dma_dwords(Builder* b, const char* arch);
inline constexpr double log2e = 1.4426950408889634;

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
    V num_kv_blocks = nullptr; // paged K/V only
    V nqb = nullptr, w = nullptr;
    FastDivPair batch_div, heads_div, gqa_div, nqb_div;
};
struct Decoded
{
    V qb, hq, bt, hkv;
};

Decoded decode_grid(Builder* b,
                    const rocke_attention_dense_spec_t& base,
                    bool lookahead,
                    const DecodeRuntime& rt,
                    V bx,
                    V by,
                    V bz);
Decoded decode_persistent(Builder* b,
                          const rocke_attention_dense_spec_t& base,
                          bool lookahead,
                          const DecodeRuntime& rt,
                          V wi);
V decode_hkv(Builder* b, const rocke_attention_dense_spec_t& base, const DecodeRuntime& rt, V hq);
void declare_runtime_kernargs(Builder* b,
                              const char* const* names,
                              size_t count,
                              int head_size,
                              DecodeRuntime& rt,
                              V& stride_q_p,
                              V& stride_k_p);

// Arch-neutral output and KV-segment helpers mirroring kernels/common/*.py and
// _emit_o_store (identical across gfx942 and gfx950).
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

// Paged K/V helpers (kernels/common/_attention_dense_paged.py), one per Python
// helper with its name.
int64_t page_bytes_of(int block_size, int num_kv_heads, int head_size, int kv_elem_bytes);
int64_t paged_page_bytes(const rocke_attention_dense_spec_t& base, int kv_elem_bytes);
struct PagedSeq
{
    V seq_base, n_pages, kv_len;
};
PagedSeq paged_seq_setup(Builder* b, V bt, V kv_lens, V bt_stride, int block_size);
V paged_wave_block_id(
    Builder* b, V block_tables, V seq_base, V n_pages, V wave_key0, int block_size);
V paged_wave_row_base(
    Builder* b, V block_tables, V seq_base, V n_pages, V wave_key0, int block_size);
V paged_page_bytes_ir(Builder* b, int block_size, V kv_row_bytes);
// page_bounds of paged_kv_rsrcs: both null on the i32 (whole-cache resource) form.
struct PageBounds
{
    V num_kv_blocks = nullptr, page_bytes = nullptr;
};
struct PagedKvRsrcs
{
    V k_rsrc, v_rsrc;
    PageBounds page_bounds;
};
PagedKvRsrcs paged_kv_rsrcs(Builder* b, V k, V v, V num_kv_blocks, V page_bytes, bool use_i64);
V paged_page_rsrc(Builder* b, V base_ptr, V block_id, V num_kv_blocks, V page_bytes);
V paged_wave_page_rsrc(Builder* b,
                       V base_ptr,
                       V block_tables,
                       V seq_base,
                       V n_pages,
                       V wave_key0,
                       int block_size,
                       const PageBounds& bounds);
V paged_in_page_row(Builder* b, V key, int block_size);
V paged_kv_row(Builder* b, V row_base, V key, int block_size);
// paged_wave_view's (rsrc, row_of): row_of emits the key's row at each call, a
// cache row (row_base set) or a row within the page's own resource (i64).
struct PagedWaveView
{
    V rsrc, row_base;
    int block_size;
    V row_of(Builder* b, V key) const;
};
PagedWaveView paged_wave_view(Builder* b,
                              V src,
                              V rsrc,
                              V block_tables,
                              V seq_base,
                              V n_pages,
                              V wave_key0,
                              int block_size,
                              const PageBounds& bounds);
V paged_ceil_tiles(Builder* b, V kv_len, int block_n);
V paged_kv_tail_tile(Builder* b, V tile, V kv_len, int block_n);

// Shared fp8 KV sync-dequant tile loader mirroring
// library/kernels/common/_attention_fp8_kv_load.py::issue_fp8_kv_dequant_tile_load.
// kv_row_stride is invoked once per chunk to preserve runtime-shape cache-key
// invariance and byte-identical emission order.
struct Fp8KvLoadArgs
{
    V ptr = nullptr;
    V lds = nullptr;
    V buf_val = nullptr;
    V tile_key0 = nullptr;
    V scale = nullptr;
    V kv_base = nullptr;
    std::function<V()> kv_row_stride;
    V seqlen_kv = nullptr;
    V tid = nullptr;
    int threads = 0;
    int block_n = 0;
    int head_size = 0;
    Type kv_dtype = nullptr;
    Type dtype = nullptr;
    int packed_group = 1;
};
void issue_fp8_kv_dequant_tile_load(Builder* b, const Fp8KvLoadArgs& args);
} // namespace rocke_dense_common
#endif
