// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace hip_kernel_provider::kernel_ingestor_engine
{
struct BwdPitchCopyArgs
{
    const uint16_t* source[5];
    uint16_t* destination[5];
    int32_t rows[5];
};

// Width and pitch are measured in halfwords, including for FP32 data.
hipError_t
    launchBwdPitchCopy(int width, hipStream_t stream, const BwdPitchCopyArgs& args, bool pack);
} // namespace hip_kernel_provider::kernel_ingestor_engine
