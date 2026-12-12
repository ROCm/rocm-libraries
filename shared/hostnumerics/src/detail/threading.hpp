// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <omp.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <limits>

namespace roc::hostnumerics::detail {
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
}  // namespace roc::hostnumerics::detail
