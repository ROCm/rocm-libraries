// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "attention_dense_common.hpp"

#include "rocke/helper_rocke.helpers.attention.h"
#include "rocke/ir_internal.h"

namespace rocke_dense_common
{
void issue_fp8_kv_dequant_tile_load(Builder* b, const Fp8KvLoadArgs& a)
{
    int chunks = 0;
    char err[ROCKE_ERR_MSG_CAP];
    if(!rocke_attention_dense_fp8_kv_chunks_per_thread(
           a.block_n, a.head_size, a.threads, &chunks, err, sizeof(err)))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", err);
        return;
    }
    auto c = [&](int64_t i) { return rocke_b_const_i32(b, i); };
    constexpr int kChunk = ROCKE_ATTENTION_DENSE_FP8_KV_CHUNK_ELEMS;
    for(int it = 0; it < chunks; ++it)
    {
        V e0 = DENSE_OP(
            mul, DENSE_OP(add, c(static_cast<int64_t>(it) * a.threads), a.tid), c(kChunk));
        V key = DENSE_OP(div, e0, c(a.head_size));
        V d0 = DENSE_OP(mod, e0, c(a.head_size));
        // Keys past seqlen_kv clamp to row 0 (always inside the same (batch, kv_head)
        // slice) so unbounded global loads stay safe under gfx950 over-prefetch too.
        V kv_row = rocke_b_add(b, a.tile_key0, key);
        kv_row = DENSE_OP(select, DENSE_OP(cmp_lt, kv_row, a.seqlen_kv), kv_row, c(0));
        V addr
            = DENSE_OP(add, DENSE_OP(add, a.kv_base, DENSE_OP(mul, kv_row, a.kv_row_stride())), d0);
        V raw = rocke_b_global_load_vN(b, a.ptr, addr, a.kv_dtype, kChunk, 0);
        V deq = rocke_dequant_fp8x8_to_dtype(b, raw, a.scale, a.dtype);
        V row = key, col = d0;
        if(a.packed_group > 1)
        {
            row = DENSE_OP(div, key, c(a.packed_group));
            col = DENSE_OP(
                add, DENSE_OP(mul, DENSE_OP(mod, key, c(a.packed_group)), c(a.head_size)), d0);
        }
        V idx[] = {a.buf_val, row, col};
        rocke_b_smem_store_vN(b, a.lds, idx, 3, deq, kChunk);
    }
}
} // namespace rocke_dense_common
