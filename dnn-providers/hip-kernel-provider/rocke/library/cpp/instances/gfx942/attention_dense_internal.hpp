// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#ifndef ROCKE_GFX942_DENSE_BUILD_INTERNAL_HPP
#define ROCKE_GFX942_DENSE_BUILD_INTERNAL_HPP

#include "../common/attention_dense_common.hpp"
#include "rocke/instance_gfx942_attention_dense.h"

namespace rocke_dense_gfx942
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
using Spec = rocke_gfx942_attention_dense_spec_t;

inline constexpr int max_block_n = 256, max_head_size = 128;
const Spec& checked_native_tile(Builder* b, const Spec& spec);
int lds_dma_dwords(Builder* b);

inline Decoded decode_grid(Builder* b, const Spec& s, const DecodeRuntime& rt, V bx, V by, V bz)
{
    return rocke_dense_common::decode_grid(b, s.base, false, rt, bx, by, bz);
}
inline Decoded decode_persistent(Builder* b, const Spec& s, const DecodeRuntime& rt, V wi)
{
    return rocke_dense_common::decode_persistent(b, s.base, false, rt, wi);
}
inline V decode_hkv(Builder* b, const Spec& s, const DecodeRuntime& rt, V hq)
{
    return rocke_dense_common::decode_hkv(b, s.base, rt, hq);
}

// Called only after concrete admission, on a builder initialized to the spec name.
void build_single_buffer(Builder* b, const Spec& s);
} // namespace rocke_dense_gfx942
#endif
