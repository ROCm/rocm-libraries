// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "attention_dense_common.hpp"

#include <bit>

namespace rocke_dense_common
{
// Port of the addressing helpers in kernels/common/_attention_dense_paged.py.
std::pair<V, V> paged_seq_setup(Builder* b, V bt, V kv_lens, V bt_stride, int block_size)
{
    V seq_base = rocke_b_mul(b, bt, bt_stride);
    V kv_len = rocke_b_global_load_i32(b, kv_lens, bt, 4);
    V rounded = DENSE_OP(add, kv_len, rocke_b_const_i32(b, block_size - 1));
    return {seq_base, DENSE_OP(div, rounded, rocke_b_const_i32(b, block_size))};
}

V paged_wave_row_base(
    Builder* b, V block_tables, V seq_base, V n_pages, V wave_key0, int block_size)
{
    const int shift = std::bit_width(static_cast<unsigned>(block_size)) - 1;
    V page = DENSE_OP(lshr, wave_key0, rocke_b_const_i32(b, shift));
    V block = DENSE_OP(masked_global_load,
                       block_tables,
                       DENSE_OP(add, seq_base, page),
                       DENSE_OP(cmp_lt, page, n_pages),
                       rocke_b_const_i32(b, 0),
                       rocke_i32(),
                       4);
    return DENSE_OP(mul, block, rocke_b_const_i32(b, block_size));
}

V paged_kv_row(Builder* b, V row_base, V key, int block_size)
{
    return DENSE_OP(add, row_base, DENSE_OP(land, key, rocke_b_const_i32(b, block_size - 1)));
}
} // namespace rocke_dense_common
