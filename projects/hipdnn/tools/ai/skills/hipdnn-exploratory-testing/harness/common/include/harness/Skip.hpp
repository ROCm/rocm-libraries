// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// HARNESS_SKIP_IF_NO_DEVICE(): skip the current test when no HIP device is visible.
// `run-tests.sh` exports HARNESS_REQUIRE_DEVICE=1 on a device arch, which turns the skip into a
// failure so a device run that lost its GPU cannot pass silently.

#include <hip/hip_runtime_api.h>

#include <gtest/gtest.h>

#include <cstdlib>

namespace harness
{

inline int visibleDeviceCount()
{
    int n = 0;
    if(hipGetDeviceCount(&n) != hipSuccess)
    {
        return 0;
    }
    return n;
}

inline bool requireDevice()
{
    const char* v = std::getenv("HARNESS_REQUIRE_DEVICE");
    return v != nullptr && v[0] == '1';
}

} // namespace harness

#define HARNESS_SKIP_IF_NO_DEVICE()                                             \
    do                                                                          \
    {                                                                           \
        if(::harness::visibleDeviceCount() == 0)                                \
        {                                                                       \
            if(::harness::requireDevice())                                      \
            {                                                                   \
                FAIL() << "no HIP device visible but HARNESS_REQUIRE_DEVICE=1"; \
            }                                                                   \
            GTEST_SKIP() << "no HIP device visible";                            \
        }                                                                       \
    } while(0)
