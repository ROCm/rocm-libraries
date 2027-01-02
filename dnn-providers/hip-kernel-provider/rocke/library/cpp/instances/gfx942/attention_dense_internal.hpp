// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#ifndef ROCKE_GFX942_DENSE_BUILD_INTERNAL_HPP
#define ROCKE_GFX942_DENSE_BUILD_INTERNAL_HPP

#include "../common/attention_dense_common.hpp"
#include "rocke/instance_gfx942_attention_dense.h"

namespace rocke_dense_gfx942
{
using Spec = rocke_gfx942_attention_dense_spec_t;
inline constexpr const char* arch_name = "gfx942";
#include "../common/attention_dense_arch_imports.hpp"

// The single-dword lane width this body's addressing is written for.
int lds_dma_dwords(Builder* b);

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

// Called only after concrete admission, on a builder initialized to the spec name.
void build_single_buffer(Builder* b, const Spec& s);
} // namespace rocke_dense_gfx942
#endif
