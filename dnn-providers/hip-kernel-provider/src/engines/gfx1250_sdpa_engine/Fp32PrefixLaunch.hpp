// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_prefix
{
struct Stride
{
    int64_t h, s;
};

struct Shape
{
    Stride q, k, v, o, lse;
    int h, hk, sq, sk;
    float scale;
};

struct Buffers
{
    const float *q, *k, *v;
    float *o, *lse, *ws;
};

uint64_t workspaceBytes(const Shape& shape);
hipError_t launch(const Shape& shape, const Buffers& buffers, uint64_t bytes, hipStream_t stream);

// Opt-in, zero-workspace schedule for the exact packed BSHD D128/H8/Hk2/Q384/K768
// top-left causal cohort. Unsupported shapes return UINT64_MAX.
uint64_t onlineWorkspaceBytes(const Shape& shape);
hipError_t launchOnline(const Shape& shape,
                        const Buffers& buffers,
                        uint64_t bytes,
                        hipStream_t stream);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_prefix
