// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>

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
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::short_mha_backward
