// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_backward
{
enum Role : unsigned
{
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    DQ,
    DK,
    DV,
    BIAS,
    DBIAS,
    MASK,
    COUNT
};

struct View
{
    // BHSD (or BHQK for score operands); missing leading dimensions are one
    // with zero stride. A ragged offset replaces batch * stride[0].
    std::array<int64_t, 4> stride{};
    int64_t offsetStride = 0;
    int64_t offsetMultiplier = 1;
    bool offset64 = false;
};

struct Problem
{
    std::array<View, COUNT> views{};
    int batch = 0, heads = 0, keyHeads = 0, valueHeads = 0;
    int sq = 0, sk = 0, dqk = 0, dv = 0;
    int64_t left = -1, right = -1;
    bool bottomRight = false, alibi = false;
    // Broadcast extents of the actual bias-gradient tensor.
    int dbiasBatch = 0, dbiasHeads = 0, dbiasQueries = 0, dbiasKeys = 0;
    int64_t qLengthStride = 0, kvLengthStride = 0;
    float scale = 1.0F, dropoutScale = 1.0F, dropoutScaleInv = 1.0F;
    float dropoutProbability = 0.0F;
    uint64_t seed = 0, offset = 0;
    bool seed32 = false, offset32 = false;
};

struct Buffers
{
    std::array<float*, COUNT> data{};
    std::array<const void*, COUNT> offsets{};
    const int32_t* qLengths = nullptr;
    const int32_t* kvLengths = nullptr;
    const void* seed = nullptr;
    const void* offset = nullptr;
    const float* scale = nullptr;
    const float* dropoutScale = nullptr;
    const float* dropoutScaleInv = nullptr;
    float* rowDelta = nullptr;
    // Optional B*H*Sq row sums for a fully broadcast scalar dBias.
    float* biasPartials = nullptr;
};

hipError_t resolveKernels();
hipError_t launch(const Problem& problem, const Buffers& buffers, hipStream_t stream);

} // namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_backward
