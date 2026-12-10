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
        int64_t
        offset(int bi, int hi, int si) const
    {
        return bi * b + hi * h + si * s;
    }
};

struct Forward
{
    Stride q, k, v, o, stats;
    int batch, heads, kvHeads, sq, sk, splits;
    float scale;
    int dim = HEAD_DIM;
    int left = -1, right = -1; // dense inclusive diagonal distances
    bool bottomRight = false;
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
    int64_t batchStride, entryStride;
};

struct PagedForward
{
    Forward base;
    Page kPage, vPage;
    int64_t qLengthStride, kvLengthStride;
    int left, right; // inclusive distances from the diagonal (-1 = unbounded)
    bool bottomRight;
};

struct PagedBuffers
{
    Buffers base;
    const int32_t* kTable;
    const int32_t* vTable;
    const int32_t* qLength;
    const int32_t* kvLength;
};

hipError_t resolveKernels(bool bf16, bool paged, const Forward& shape);
hipError_t launchPagedForward(bool bf16,
                              const PagedForward& shape,
                              const PagedBuffers& buffers,
                              hipStream_t stream);
hipError_t
    launchForward(bool bf16, const Forward& shape, const Buffers& buffers, hipStream_t stream);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::splitkv
