// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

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
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_prefix
