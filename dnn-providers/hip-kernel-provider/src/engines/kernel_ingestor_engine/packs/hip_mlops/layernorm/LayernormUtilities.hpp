// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>

#include "../VectorAccess.hpp"
#include "compilation/KernelCompileOptions.hpp"

namespace hip_kernel_provider::layernorm
{

enum class Direction
{
    FORWARD,
    BACKWARD
};

/// One launch of a layernorm kernel: the entry point of the compiled source, its block
/// (blockSize by blockSizeY threads) and its 1D grid.
struct LayernormLaunch
{
    const char* entryPoint;
    unsigned int blockSize;
    unsigned int gridSize;
    unsigned int blockSizeY = 1;
};

/// What a layernorm plan compiles and launches: the compile options that bake the graph into
/// the source, and its launches in order, all entry points of one program. Built by
/// buildLayernormFwdKernel()/buildLayernormBwdKernel(), which the kernel ingestor's HipMlops
/// packs call.
struct LayernormKernelBuild
{
    compilation::KernelCompileOptions options;
    std::vector<LayernormLaunch> launches;
};

/// Whether @p localSize is a workgroup the layernorm kernels can run: their tree reductions
/// halve it down to one lane, so a power of two, of at most 1024 threads.
inline bool isLocalSizeSupported(int64_t localSize)
{
    return localSize >= 1 && localSize <= 1024 && (localSize & (localSize - 1)) == 0;
}

/// The workgroup for a kernel that reduces one normalized row per workgroup: the row length
/// rounded up to a power of two, divided by @p elementsPerThread (each thread then covers a few
/// elements), clamped to [64, 1024]. A fixed 1024-thread workgroup leaves most threads idle on
/// short rows. The tree reductions in the kernels need a power of two.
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

/// The block of the layernorm forward kernel: x threads walk along a row, y rows share the
/// block.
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

/// The default workgroup of the layernorm forward: the full 1024-thread budget when that lets
/// the strided rows of one outer index share a 2D block (rowBlockShape()), else the workgroup
/// sized to the row (rowLocalSize()). A budget sized to the row alone would keep a short strided
/// row 1D whenever the stride exceeds it. A thread covers at least 4 elements, or one vectorized
/// access (rowVectorSize() of @p elementBytes elements) when that is wider.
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

/// The performance choice of the layernorm forward launch: the thread budget of the workgroup
/// that normalizes each row, or each outer index's rows when they share a 2D block
/// (HIP_PLUGIN_LAYERNORM_LOCAL_SIZE; see rowBlockShape()). The default is
/// defaultLayernormFwdConfig().
struct LayernormFwdConfig
{
    int64_t localSize = 1024;
};

inline bool operator==(const LayernormFwdConfig& lhs, const LayernormFwdConfig& rhs)
{
    return lhs.localSize == rhs.localSize;
}

inline bool operator!=(const LayernormFwdConfig& lhs, const LayernormFwdConfig& rhs)
{
    return !(lhs == rhs);
}

/// The performance choice of the layernorm backward launches: whether the scale/bias
/// reduction splits across workgroups (LayernormBwdScaleBiasParallel then
/// LayernormBwdScaleBiasReduceSum) or runs in one pass (LayernormBwdScaleBias), and the
/// workgroup every launch takes (HIP_PLUGIN_LAYERNORM_LOCAL_SIZE; the default is
/// rowLocalSize()). The parallel size derives from the problem and the device, sized for
/// LayernormBwdParams::MAX_PARALLEL_LOCAL_SIZE whatever the local size, so the partial sums and
/// the workspace do not depend on it.
struct LayernormBwdConfig
{
    bool parallel = false;
    int64_t localSize = 1024;
};

inline bool operator==(const LayernormBwdConfig& lhs, const LayernormBwdConfig& rhs)
{
    return lhs.parallel == rhs.parallel && lhs.localSize == rhs.localSize;
}

inline bool operator!=(const LayernormBwdConfig& lhs, const LayernormBwdConfig& rhs)
{
    return !(lhs == rhs);
}

class ProblemDescription
{
public:
    ProblemDescription(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* ioAttr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* affineAttr,
        std::optional<const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*> statAttr,
        Direction direction);

    Direction direction() const
    {
        return _direction;
    }
    size_t normalizedDim() const
    {
        return _normalizedDim;
    }
    int64_t outerSize() const
    {
        return _outerSize;
    }
    int64_t innerSize() const
    {
        return _innerSize;
    }
    int64_t stride() const
    {
        return _stride;
    }
    /// Size in bytes of one element of the input tensor.
    int64_t elementBytes() const
    {
        return _elementBytes;
    }

private:
    Direction _direction;
    size_t _normalizedDim;
    int64_t _elementBytes;
    int64_t _outerSize{1};
    int64_t _innerSize{1};
    int64_t _stride{1};
};

size_t getMinNormalizedDimFromAffine(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* ioAttr,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* affineAttr);

size_t getMinNormalizedDimFromAffine(
    int64_t ioTensorId,
    int64_t affineTensorId,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap);

size_t getMaxNormalizedDimFromAffine(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* ioAttr,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* affineAttr);

size_t getMaxNormalizedDimFromAffine(
    int64_t ioTensorId,
    int64_t affineTensorId,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap);

size_t getMinNormalizedDimFromStat(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* ioAttr,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* statAttr);

size_t getMinNormalizedDimFromStat(
    int64_t ioTensorId,
    int64_t statTensorId,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap);

size_t getMaxNormalizedDimFromStat(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* ioAttr,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* statAttr);

size_t getMaxNormalizedDimFromStat(
    int64_t ioTensorId,
    int64_t statTensorId,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap);

size_t guessNormalizedDim(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* ioAttr,
    std::optional<const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*> affineAttr,
    std::optional<const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*> statAttr);

} // namespace hip_kernel_provider::layernorm
