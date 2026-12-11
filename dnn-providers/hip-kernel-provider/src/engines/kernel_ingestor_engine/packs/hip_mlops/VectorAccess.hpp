// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>

namespace hip_kernel_provider
{

/// Size in bytes of one element of a floating-point tensor the norm kernels support (FLOAT,
/// HALF or BFLOAT16). Throws for any other type, rather than silently sizing it as FLOAT, so a
/// caller in another op fails fast instead of mis-sizing a vectorized access.
constexpr int64_t dataTypeBytes(hipdnn_flatbuffers_sdk::data_objects::DataType dataType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(dataType)
    {
    case DataType::HALF:
    case DataType::BFLOAT16:
        return 2;
    case DataType::FLOAT:
        return 4;
    default:
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            std::string("Unsupported data type: ")
                + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(dataType));
    }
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

/// The workgroup for a kernel that reduces one normalized row per workgroup: the row length
/// rounded up to a power of two, divided by @p elementsPerThread (each thread then covers a few
/// elements), clamped to [64, 1024]. A fixed 1024-thread workgroup leaves most threads idle on
/// short rows. The tree reductions in the kernels need a power of two. Shared by layernorm and
/// rmsnorm's forward launch sizing.
constexpr int64_t rowLocalSize(int64_t innerSize, int64_t elementsPerThread = 4)
{
    constexpr int64_t MIN_SIZE = 64;
    constexpr int64_t MAX_SIZE = 1024;
    int64_t size = 1;
    while(size < innerSize)
    {
        size *= 2;
    }
    size /= elementsPerThread;
    return std::clamp(size, MIN_SIZE, MAX_SIZE);
}

/// The block of a forward kernel that reduces one normalized row per workgroup: x threads walk
/// along a row, y rows share the block.
///
/// With a stride (channels-last), neighbouring rows are neighbours in memory. When a workgroup
/// of @p localSize threads can hold every row of one outer index (stride <= localSize) and a
/// row is short (about 4 elements per thread), the block is 2D: y is the stride position and
/// one block handles one outer index. Threads that differ in y then read adjacent addresses,
/// so the loads coalesce, and the block is no longer mostly idle. Otherwise one block handles
/// one row: x = @p localSize and y = 1. In a 2D block each thread covers about 4 elements of its
/// row, as in rowLocalSize(): x is the row length rounded up to a power of two, over 4. A wider x
/// would leave most of a short row's threads idle.
struct RowBlockShape
{
    int64_t x;
    int64_t y;
};

constexpr RowBlockShape rowBlockShape(int64_t innerSize, int64_t stride, int64_t localSize)
{
    constexpr int64_t ELEMENTS_PER_THREAD = 4;
    if(stride > 1 && stride <= localSize)
    {
        int64_t rowThreads = 1;
        while(rowThreads * 2 * stride <= localSize)
        {
            rowThreads *= 2;
        }
        if(innerSize <= rowThreads * ELEMENTS_PER_THREAD)
        {
            int64_t size = 1;
            while(size < innerSize)
            {
                size *= 2;
            }
            return {std::max<int64_t>(size / ELEMENTS_PER_THREAD, 1), stride};
        }
    }
    return {localSize, 1};
}

/// The default workgroup of a forward launch that reduces one normalized row per workgroup: the
/// full 1024-thread budget when that lets the strided rows of one outer index share a 2D block
/// (rowBlockShape()), else the workgroup sized to the row (rowLocalSize()). A budget sized to the
/// row alone would keep a short strided row 1D whenever the stride exceeds it. A thread covers at
/// least 4 elements, or one vectorized access (rowVectorSize() of @p elementBytes elements) when
/// that is wider. Shared by layernorm (defaultLayernormFwdConfig()) and rmsnorm
/// (defaultRMSnormFwdConfig()).
constexpr int64_t defaultFwdLocalSize(int64_t innerSize, int64_t stride, int64_t elementBytes)
{
    constexpr int64_t MAX_SIZE = 1024;
    constexpr int64_t MIN_ELEMENTS_PER_THREAD = 4;
    return rowBlockShape(innerSize, stride, MAX_SIZE).y > 1
               ? MAX_SIZE
               : rowLocalSize(innerSize,
                              std::max(MIN_ELEMENTS_PER_THREAD,
                                       rowVectorSize(innerSize, stride, elementBytes)));
}

} // namespace hip_kernel_provider
