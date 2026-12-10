// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace hip_kernel_provider::gfx1250_sdpa_engine::short_mha_backward
{
inline constexpr int SEQUENCE = 16;
inline constexpr int HEAD_DIM = 64;
inline constexpr int THREADS = 32;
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
    COUNT
};
struct Buffers
{
    std::array<void*, COUNT> data{};
};

// Only B1/H4,8,16,32, packed BF16 BSHD data and contiguous BHSD FP32 LSE.
// One launch: z=0 owns dQ, z=1 owns dK/dV; there are no partials or workspace.
hipError_t resolveKernels(int heads);
hipError_t launch(hipStream_t stream, int heads, float scale, Buffers buffers);
hipError_t resolveKvOwnedKernels();
hipError_t launchKvOwned(hipStream_t stream,
                         int seq,
                         int heads,
                         float scale,
                         Buffers buffers,
                         float* partials,
                         float* delta);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::short_mha_backward
