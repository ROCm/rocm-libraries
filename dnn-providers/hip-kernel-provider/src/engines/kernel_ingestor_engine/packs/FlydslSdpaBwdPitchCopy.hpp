// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace hip_kernel_provider::kernel_ingestor_engine
{
struct BwdPitchCopyArgs
{
    std::array<const uint16_t*, 5> source;
    std::array<uint16_t*, 5> destination;
    std::array<int32_t, 5> rows;
};

// Width and pitch are measured in halfwords, including for FP32 data.
hipError_t
    launchBwdPitchCopy(int width, hipStream_t stream, const BwdPitchCopyArgs& args, bool pack);
} // namespace hip_kernel_provider::kernel_ingestor_engine
