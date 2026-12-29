// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>

namespace hip_kernel_provider::kernel_ingestor_engine
{
struct BwdPitchCopyArgs
{
    std::array<const uint16_t*, 5> source;
    std::array<uint16_t*, 5> destination;
    std::array<int32_t, 5> rows;
};
} // namespace hip_kernel_provider::kernel_ingestor_engine
