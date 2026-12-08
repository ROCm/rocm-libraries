// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <cstdint>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>

namespace hip_kernel_provider
{

/// Size in bytes of one element of a floating-point tensor the norm kernels support (FLOAT,
/// HALF or BFLOAT16).
constexpr int64_t dataTypeBytes(hipdnn_flatbuffers_sdk::data_objects::DataType dataType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return dataType == DataType::HALF || dataType == DataType::BFLOAT16 ? 2 : 4;
}

/// Elements per vectorized access of a normalization row: the widest power of two that fits a
/// 16-byte access of @p elementBytes elements and divides the row, so every row starts aligned
/// and has no tail. Only contiguous rows (@p stride 1) are vectorized. A 16-byte access is the
/// widest global load the hardware issues in one instruction; narrower accesses leave memory
/// bandwidth unused.
constexpr int64_t rowVectorSize(int64_t innerSize, int64_t stride, int64_t elementBytes)
{
    constexpr int64_t ACCESS_BYTES = 16;
    if(stride != 1)
    {
        return 1;
    }
    int64_t vec = std::max<int64_t>(ACCESS_BYTES / elementBytes, 1);
    while(vec > 1 && innerSize % vec != 0)
    {
        vec /= 2;
    }
    return vec;
}

} // namespace hip_kernel_provider
