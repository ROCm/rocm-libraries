// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_runtime_api.h>
#include <chrono>
#include <optional>
#include <thread>

namespace miopen::conv {

// Both events have been recorded on the same stream. Never synchronize a pending kernel.
inline std::optional<float> WaitForNaiveWarmup(hipEvent_t start,
                                               hipEvent_t stop,
                                               std::chrono::steady_clock::time_point deadline,
                                               float budget_ms)
{
    while(std::chrono::steady_clock::now() < deadline)
    {
        if(hipEventQuery(stop) == hipSuccess)
        {
            float elapsed = 0.0f;
            (void)hipEventElapsedTime(&elapsed, start, stop);
            return elapsed;
        }
        std::this_thread::yield();
    }

    // A yield can deschedule the host past the deadline even for a fast kernel. Give an
    // already completed warmup credit only if its device time fits the original budget.
    float elapsed = 0.0f;
    if(hipEventQuery(stop) == hipSuccess &&
       hipEventElapsedTime(&elapsed, start, stop) == hipSuccess && elapsed > 0.0f &&
       elapsed <= budget_ms)
        return elapsed;

    return std::nullopt;
}

} // namespace miopen::conv
