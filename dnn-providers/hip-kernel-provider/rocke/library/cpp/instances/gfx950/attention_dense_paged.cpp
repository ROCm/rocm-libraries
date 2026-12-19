// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Port of kernels/common/_attention_dense_paged.py (the kernel-side helpers).
#include "attention_dense_internal.hpp"
#include <bit>

namespace rocke_dense_gfx950
{
int64_t page_bytes_of(int block_size, int num_kv_heads, int head_size, int kv_elem_bytes)
{
    return int64_t(block_size) * num_kv_heads * head_size * kv_elem_bytes;
}

int64_t paged_page_bytes(const Spec& spec)
{
    return page_bytes_of(spec.base.block_size,
                         spec.base.num_kv_heads,
                         spec.base.head_size,
                         rocke_gfx950_attention_dense_kv_elem_bytes(&spec));
}

PagedSeq paged_seq_setup(Builder* b, V bt, V kv_lens, V bt_stride, int block_size)
{
    V seq_base = DENSE_OP(mul, bt, bt_stride);
    V kv_len = DENSE_OP(global_load_i32, kv_lens, bt, 4);
    V rounded = DENSE_OP(add, kv_len, DENSE_OP(const_i32, block_size - 1));
    V n_pages = DENSE_OP(div, rounded, DENSE_OP(const_i32, block_size));
    return {seq_base, n_pages, kv_len};
}

V paged_wave_block_id(
    Builder* b, V block_tables, V seq_base, V n_pages, V wave_key0, int block_size)
{
    const int shift = std::bit_width(static_cast<unsigned>(block_size)) - 1;
    V page = DENSE_OP(lshr, wave_key0, DENSE_OP(const_i32, shift));
    return DENSE_OP(masked_global_load,
                    block_tables,
                    DENSE_OP(add, seq_base, page),
                    DENSE_OP(cmp_lt, page, n_pages),
                    DENSE_OP(const_i32, 0),
                    rocke_i32(),
                    4);
}

V paged_wave_row_base(
    Builder* b, V block_tables, V seq_base, V n_pages, V wave_key0, int block_size)
{
    V block_id = paged_wave_block_id(b, block_tables, seq_base, n_pages, wave_key0, block_size);
    return DENSE_OP(mul, block_id, DENSE_OP(const_i32, block_size));
}

V paged_page_bytes_ir(Builder* b, int block_size, V kv_row_bytes)
{
    return DENSE_OP(mul, kv_row_bytes, DENSE_OP(const_i32, block_size));
}

PagedKvRsrcs paged_kv_rsrcs(Builder* b, V k, V v, V num_kv_blocks, V page_bytes, bool use_i64)
{
    if(use_i64)
        return {nullptr, nullptr, {num_kv_blocks, page_bytes}};
    V cache_bytes = DENSE_OP(mul, num_kv_blocks, page_bytes);
    V k_rsrc = DENSE_OP(buffer_rsrc, k, cache_bytes);
    V v_rsrc = DENSE_OP(buffer_rsrc, v, cache_bytes);
    return {k_rsrc, v_rsrc, {}};
}

V paged_page_rsrc(Builder* b, V base_ptr, V block_id, V num_kv_blocks, V page_bytes)
{
    // Nothing else bounds a 64-bit page base: a corrupt id (negative ones too, by
    // the unsigned compare) reads the last real page instead of faulting.
    block_id = DENSE_OP(readfirstlane, block_id);
    block_id = DENSE_OP(select,
                        DENSE_OP(cmp_ult, block_id, num_kv_blocks),
                        block_id,
                        DENSE_OP(sub, num_kv_blocks, DENSE_OP(const_i32, 1)));
    V page_base = DENSE_OP(
        mul, DENSE_OP(zext, block_id, rocke_i64()), DENSE_OP(zext, page_bytes, rocke_i64()));
    return DENSE_OP(buffer_rsrc, DENSE_OP(global_ptr_add, base_ptr, page_base), page_bytes);
}

V paged_wave_page_rsrc(Builder* b,
                       V base_ptr,
                       V block_tables,
                       V seq_base,
                       V n_pages,
                       V wave_key0,
                       int block_size,
                       const PageBounds& bounds)
{
    V block_id = paged_wave_block_id(b, block_tables, seq_base, n_pages, wave_key0, block_size);
    return paged_page_rsrc(b, base_ptr, block_id, bounds.num_kv_blocks, bounds.page_bytes);
}

V paged_in_page_row(Builder* b, V key, int block_size)
{
    return DENSE_OP(land, key, DENSE_OP(const_i32, block_size - 1));
}

V paged_kv_row(Builder* b, V row_base, V key, int block_size)
{
    return DENSE_OP(add, row_base, paged_in_page_row(b, key, block_size));
}

V PagedWaveView::row_of(Builder* b, V key) const
{
    return row_base ? paged_kv_row(b, row_base, key, block_size)
                    : paged_in_page_row(b, key, block_size);
}

PagedWaveView paged_wave_view(Builder* b,
                              V src,
                              V rsrc,
                              V block_tables,
                              V seq_base,
                              V n_pages,
                              V wave_key0,
                              int block_size,
                              const PageBounds& bounds)
{
    if(bounds.page_bytes)
    {
        V page_rsrc = paged_wave_page_rsrc(
            b, src, block_tables, seq_base, n_pages, wave_key0, block_size, bounds);
        return {page_rsrc, nullptr, block_size};
    }
    V row_base = paged_wave_row_base(b, block_tables, seq_base, n_pages, wave_key0, block_size);
    return {rsrc, row_base, block_size};
}

V paged_ceil_tiles(Builder* b, V kv_len, int block_n)
{
    return DENSE_OP(
        div, DENSE_OP(add, kv_len, DENSE_OP(const_i32, block_n - 1)), DENSE_OP(const_i32, block_n));
}

V paged_kv_tail_tile(Builder* b, V tile, V kv_len, int block_n)
{
    V full = DENSE_OP(div, kv_len, DENSE_OP(const_i32, block_n));
    return DENSE_OP(select, DENSE_OP(cmp_lt, tile, full), tile, full);
}
} // namespace rocke_dense_gfx950
