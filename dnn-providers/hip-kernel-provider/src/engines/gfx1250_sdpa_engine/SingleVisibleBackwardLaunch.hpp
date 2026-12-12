// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <hip/hip_runtime_api.h>

namespace hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward
{
constexpr int DQK = 576;
constexpr int DV_WIDTH = 512;
constexpr int MAX_QUERY_HEADS = 128;

inline constexpr int PADDED_WIDTH = 128;

enum Role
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
    Q_LENGTH,
    KV_LENGTH,
    COUNT
};
inline constexpr auto DENSE_COUNT = static_cast<int>(Q_LENGTH);

// All attention operands are packed BSHD with one query row.
struct Geometry
{
    int batch;
    int heads;
    int keys;
    float scale;
    bool paddedMha;
};

struct Buffers
{
    std::array<void*, COUNT> data; // BF16 attention operands, FP32 LSE, and optional INT32 lengths.
};

hipError_t resolveKernels(const Geometry& g);
hipError_t launch(hipStream_t stream, const Geometry& g, Buffers buffers);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward
