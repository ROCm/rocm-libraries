// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <omp.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <utility>
#include <vector>

#include <roc/hostnumerics/tensor.hpp>

#include "layout_analysis.hpp"
#include "tensor_storage.hpp"

namespace roc::hostnumerics::detail {
// Returns [first, pastLast) of `partition` when [0, count) is split into
// `partitionCount` contiguous ranges whose sizes differ by at most one.
inline std::pair<size_t, size_t> evenlyPartitionedRange(size_t count, size_t partitionCount,
                                                        size_t partition) noexcept {
    assert(partition < partitionCount);
    const size_t elementsPerPartition = count / partitionCount;
    const size_t remainder = count % partitionCount;
    const size_t first = partition * elementsPerPartition + std::min(partition, remainder);
    return {first, first + elementsPerPartition + static_cast<size_t>(partition < remainder)};
}

inline bool hasProvablyIndependentElements(const Tensor& destination) {
    if (scalarTypeInfo(destination.type()).storageBits % 8 != 0) return false;
    return detail::hasProvablyDistinctElementOffsets(destination.layout());
}

inline bool storageOverlaps(const Tensor& left, const Tensor& right) {
    return detail::byteRangesOverlap(left.rawEncodedBackingStorage(),
                                     right.rawEncodedBackingStorage());
}

inline size_t saturatedProduct(size_t left, size_t right) {
    if (left != 0 && right > std::numeric_limits<size_t>::max() / left)
        return std::numeric_limits<size_t>::max();
    return left * right;
}

// Returns enough threads to give each at least `minimumWorkItemsPerThread`
// items, or one inside an existing parallel region. Unless OMP_NUM_THREADS is
// set, at most 8 threads are used.
inline int operationThreadCount(size_t workItemCount, size_t minimumWorkItemsPerThread) {
    constexpr int defaultMaximumThreadCount = 8;
    if (workItemCount == 0 || omp_in_parallel()) return 1;

    const int runtimeMaximum = std::max(1, omp_get_max_threads());
    const char* configuredThreadCount = std::getenv("OMP_NUM_THREADS");
    const int maximum = configuredThreadCount != nullptr && configuredThreadCount[0] != '\0'
                            ? runtimeMaximum
                            : std::min(runtimeMaximum, defaultMaximumThreadCount);
    const size_t usefulThreadCount = std::max(
        size_t{1}, workItemCount / minimumWorkItemsPerThread +
                       static_cast<size_t>(workItemCount % minimumWorkItemsPerThread != 0));
    return static_cast<int>(std::min(usefulThreadCount, static_cast<size_t>(maximum)));
}

// The parallel helpers below call `function` for every index even after one
// call throws, then rethrow the first exception on the calling thread. Calls
// may allocate or report HostNumerics terminal errors, and an exception cannot
// leave an OpenMP parallel region.
template <typename Function>
void forEachParallelIndex(size_t count, size_t workItemCount, bool canParallelize,
                          size_t minimumWorkItemsPerThread, Function&& function) {
    const int threadCount = std::min<int>(
        canParallelize ? operationThreadCount(workItemCount, minimumWorkItemsPerThread) : 1,
        static_cast<int>(std::min(count, static_cast<size_t>(std::numeric_limits<int>::max()))));
    if (threadCount > 1 && count <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max())) {
        std::exception_ptr error;
#pragma omp parallel for schedule(static) num_threads(threadCount)
        for (ptrdiff_t index = 0; index < static_cast<ptrdiff_t>(count); ++index) {
            try {
                function(static_cast<size_t>(index));
            } catch (...) {
#pragma omp critical(hostnumerics_parallel_error)
                {
                    if (!error) error = std::current_exception();
                }
            }
        }
        if (error) std::rethrow_exception(error);
        return;
    }
    for (size_t index = 0; index < count; ++index) function(index);
}

template <typename Value, typename Transform, typename Reduction>
Value transformReduceParallelIndices(size_t count, size_t workItemCount, bool canParallelize,
                                     size_t minimumWorkItemsPerThread, Value initial,
                                     Transform&& transform, Reduction&& reduction) {
    if (count == 0) return initial;
    const int threadCount = std::min<int>(
        canParallelize ? operationThreadCount(workItemCount, minimumWorkItemsPerThread) : 1,
        static_cast<int>(std::min(count, static_cast<size_t>(std::numeric_limits<int>::max()))));
    if (threadCount > 1 && count <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max())) {
        std::vector<Value> partials(static_cast<size_t>(threadCount), initial);
        std::exception_ptr error;
#pragma omp parallel num_threads(threadCount)
        {
            const size_t thread = static_cast<size_t>(omp_get_thread_num());
            Value partial = initial;
#pragma omp for schedule(static)
            for (ptrdiff_t index = 0; index < static_cast<ptrdiff_t>(count); ++index) {
                try {
                    partial = reduction(partial, transform(static_cast<size_t>(index)));
                } catch (...) {
#pragma omp critical(hostnumerics_parallel_error)
                    {
                        if (!error) error = std::current_exception();
                    }
                }
            }
            partials[thread] = partial;
        }
        if (error) std::rethrow_exception(error);
        for (const Value& partial : partials) initial = reduction(initial, partial);
        return initial;
    }
    for (size_t index = 0; index < count; ++index) initial = reduction(initial, transform(index));
    return initial;
}
}  // namespace roc::hostnumerics::detail
