// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// harness::deviceHealthy(): is the device still usable in this process?
// Synchronizes, clears the sticky error, then round-trips a known pattern through a small
// allocation. Returns false on any HIP error or on a mismatch, and never throws, so a probe that
// loops over configs can stop at the first fault instead of reporting later configs as evidence.

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace harness
{

inline bool deviceHealthy() noexcept
{
    if(hipDeviceSynchronize() != hipSuccess)
    {
        // Drain the sticky error so the caller's own reporting is not confused by it.
        (void)hipGetLastError();
        return false;
    }
    if(hipGetLastError() != hipSuccess)
    {
        return false;
    }

    constexpr size_t count = 8;
    uint32_t host[count];
    for(size_t i = 0; i < count; ++i)
    {
        host[i] = static_cast<uint32_t>(0xA5A50000u + i);
    }

    void* device = nullptr;
    if(hipMalloc(&device, sizeof(host)) != hipSuccess || device == nullptr)
    {
        (void)hipGetLastError();
        return false;
    }

    uint32_t back[count] = {};
    bool ok = hipMemcpy(device, host, sizeof(host), hipMemcpyHostToDevice) == hipSuccess
              && hipMemcpy(back, device, sizeof(host), hipMemcpyDeviceToHost) == hipSuccess;
    for(size_t i = 0; ok && i < count; ++i)
    {
        ok = back[i] == host[i];
    }

    ok = (hipFree(device) == hipSuccess) && ok;
    (void)hipGetLastError();
    return ok;
}

} // namespace harness
