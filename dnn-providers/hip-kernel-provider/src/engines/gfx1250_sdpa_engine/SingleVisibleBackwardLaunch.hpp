// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <hip/hip_runtime_api.h>

namespace hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward
{
constexpr int DQK = 576;
constexpr int DV_WIDTH = 512;
constexpr int MAX_QUERY_HEADS = 128;

enum Role { Q, K, V, O, DO, LSE, DQ, DK, DV, COUNT };

// All views are packed BSHD, with one query row and one shared K/V head.
struct Geometry
{
    int batch;
    int heads;
    int keys;
    float scale;
};

struct Buffers
{
    void* data[COUNT]; // BF16 except for FP32 LSE
};

hipError_t resolveKernels();
hipError_t launch(hipStream_t stream, const Geometry& g, Buffers buffers);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward
