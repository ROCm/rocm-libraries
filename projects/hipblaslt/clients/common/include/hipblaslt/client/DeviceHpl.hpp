// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime_api.h>
#include <hip/library_types.h>

namespace hipblaslt::client
{
    // The HostNumerics HPL recipe visits dense matrices in column-major order.
    // Each rotation block receives the same sequence of logical elements.
    hipError_t generateDenseHplInput(void*       destination,
                                     hipDataType type,
                                     size_t      elements,
                                     int32_t     blocks,
                                     uint64_t    seed,
                                     hipStream_t stream);
} // namespace hipblaslt::client
