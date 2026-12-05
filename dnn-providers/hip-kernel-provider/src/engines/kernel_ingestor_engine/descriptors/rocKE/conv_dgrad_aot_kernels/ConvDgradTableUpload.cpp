// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ConvDgradTableUploadContract.hpp"
#include <hip/hip_runtime.h>

using namespace hkp_conv_dgrad_table_upload;

// One workgroup of BLOCK_THREADS writes @p words words of @p chunk to @p destination. The
// block size is the contract's constant rather than blockDim, which would read the
// implicit arguments and grow the argument block past 4 KiB.
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvDgradTableUpload(int32_t* __restrict__ destination, int32_t words, Chunk chunk)
{
    for(int32_t index = static_cast<int32_t>(threadIdx.x); index < words; index += BLOCK_THREADS)
    {
        destination[index] = chunk.words[index];
    }
}
