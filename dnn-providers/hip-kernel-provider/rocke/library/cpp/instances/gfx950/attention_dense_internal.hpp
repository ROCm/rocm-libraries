// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#ifndef ROCKE_GFX950_DENSE_BUILD_INTERNAL_HPP
#define ROCKE_GFX950_DENSE_BUILD_INTERNAL_HPP

#include "rocke/instance_attention_dense_strides.h"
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
// _dense_kv_lane_voffsets_in_wave: the per-lane K and V voffsets (bytes) of a
// scalar_dma_offset DMA issue, within the rows its rebased descriptor starts at.
KvLaneOffsets dense_kv_lane_voffsets_in_wave(
    Builder* b, V k_token_stride, V v_token_stride, V lane, int rows_per_instr, int head_size);
// _rebased_dma_rsrc: the descriptor of one scalar_dma_offset DMA, base_ptr moved by
// soff_bytes (a plain offset) and bounded by the bytes left past it.
V rebased_dma_rsrc(Builder* b, V base_ptr, V num_records, V soff_bytes);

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

// _rebased_dmas: the DMA issues of one scalar_dma_offset K/V tile load. Issue i of
// n_issue reads the wave-uniform bytes from first_byte + i * issue_bytes of base_ptr
// (the K or V tensor, or its slab) into LDS at lds_destination_of_issue(i), through a
// descriptor rebased to them and bounded by the num_records left past them
// (rebased_dma_rsrc). Each lane's voffset is lane_voffset; the soffset stays 0.
struct RebasedDmas
{
    V base_ptr, num_records, first_byte, issue_bytes, lane_voffset, zero_soffset;
    int dwords;
};
template <class LdsDestinationOfIssue>
void rebased_dmas(Builder* b,
                  int n_issue,
                  LdsDestinationOfIssue&& lds_destination_of_issue,
                  const RebasedDmas& dmas)
{
    for(int i = 0; i < n_issue; ++i)
    {
        V lds_destination = lds_destination_of_issue(i);
        V soff_bytes = i == 0 ? dmas.first_byte
                              : DENSE_OP(add,
                                         dmas.first_byte,
                                         DENSE_OP(mul, DENSE_OP(const_i32, i), dmas.issue_bytes));
        DENSE_OP(async_buffer_load_lds_addr,
                 rebased_dma_rsrc(b, dmas.base_ptr, dmas.num_records, soff_bytes),
                 lds_destination,
                 dmas.lane_voffset,
                 dmas.zero_soffset,
                 dmas.dwords,
                 0);
    }
}

// _strided_rebased_dmas: rebased_dmas over a strided K/V slab. Issue i reads the rows
// from first_row + i * rows_per_issue, token_stride elements apart, bounded by the
// slab bytes left past them.
struct StridedRebase
{
    V slab, slab_bytes, token_stride, first_row;
    int rows_per_issue;
};
template <class LdsDestinationOfIssue>
void strided_rebased_dmas(Builder* b,
                          int n_issue,
                          LdsDestinationOfIssue&& lds_destination_of_issue,
                          const StridedRebase& rebase,
                          V lane_voffset,
                          V zero_soffset,
                          int dwords)
{
    V row_bytes = DENSE_OP(mul, rebase.token_stride, DENSE_OP(const_i32, ROCKE_DENSE_ELEM_BYTES));
    V issue_bytes = rebase.rows_per_issue == 1
                        ? row_bytes
                        : DENSE_OP(mul, row_bytes, DENSE_OP(const_i32, rebase.rows_per_issue));
    rebased_dmas(b,
                 n_issue,
                 lds_destination_of_issue,
                 {.base_ptr = rebase.slab,
                  .num_records = rebase.slab_bytes,
                  .first_byte = DENSE_OP(mul, rebase.first_row, row_bytes),
                  .issue_bytes = issue_bytes,
                  .lane_voffset = lane_voffset,
                  .zero_soffset = zero_soffset,
                  .dwords = dwords});
}

// _lds_group_destination: lds_destination_of_issue of rebased_dmas when issue i fills
// the LDS group first_group + i (group_bytes each) of the buffer at buf_off.
inline auto lds_group_destination(Builder* b, V lds_base, V buf_off, V first_group, int group_bytes)
{
    return [=](int i) {
        V group = DENSE_OP(add, first_group, DENSE_OP(const_i32, i));
        return DENSE_OP(smem_ptr_add,
                        lds_base,
                        DENSE_OP(add,
                                 buf_off,
                                 DENSE_OP(zext,
                                          DENSE_OP(mul, group, DENSE_OP(const_i32, group_bytes)),
                                          rocke_i64())));
    };
}

// Paged K/V helpers (kernels/common/_attention_dense_paged.py), one per Python
// helper with its name.
int64_t page_bytes_of(int block_size, int num_kv_heads, int head_size, int kv_elem_bytes);
int64_t paged_page_bytes(const Spec& spec);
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
