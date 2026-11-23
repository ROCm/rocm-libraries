// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace hip_kernel_provider::gfx1250_sdpa_engine::splitkv
{
inline constexpr int HEAD_DIM = 128;

struct Stride
{
    int64_t b, h, s;
#if defined(__HIPCC__)
    __device__
#endif
    int64_t offset(int bi, int hi, int si) const
    {
        return bi * b + hi * h + si * s;
    }
};

struct Forward
{
    Stride q, k, v, o, stats;
    int batch, heads, kv_heads, sq, sk, splits;
    float scale;
};

struct Buffers
{
    const uint16_t* q;
    const uint16_t* k;
    const uint16_t* v;
    uint16_t* o;
    float* stats;
    float* ws;
};

hipError_t launchForward(bool bf16, const Forward& shape, const Buffers& buffers, hipStream_t stream);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::splitkv
