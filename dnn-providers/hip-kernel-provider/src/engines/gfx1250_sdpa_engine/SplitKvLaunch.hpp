// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace hip_kernel_provider::gfx1250_sdpa_engine::splitkv
{
inline constexpr int HEAD_DIM = 128;
inline constexpr int QUERY_TILE = 16;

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
    int dim = HEAD_DIM;
    int left = -1, right = -1; // dense inclusive diagonal distances
    bool bottom_right = false;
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

struct Page
{
    int tokens, count, width;
    int64_t batch_stride, entry_stride;
};

struct PagedForward
{
    Forward base;
    Page k_page, v_page;
    int64_t q_length_stride, kv_length_stride;
    int left, right; // inclusive distances from the diagonal (-1 = unbounded)
    bool bottom_right;
};

struct PagedBuffers
{
    Buffers base;
    const int32_t* k_table;
    const int32_t* v_table;
    const int32_t* q_length;
    const int32_t* kv_length;
};

hipError_t launchPagedForward(bool bf16,
                              const PagedForward& shape,
                              const PagedBuffers& buffers,
                              hipStream_t stream);
hipError_t launchForward(bool bf16, const Forward& shape, const Buffers& buffers, hipStream_t stream);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::splitkv
