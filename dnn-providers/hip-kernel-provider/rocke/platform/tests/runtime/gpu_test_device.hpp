// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * gpu_test_device.hpp -- the device gate of the native GPU tests.
 *
 * A native GPU test runs on HIP device 0 when that is one of the
 * architectures the test names. Anywhere else it ends with exit code 77,
 * which its CTest entry declares as SKIP_RETURN_CODE
 * (tests/cmake/RuntimeTests.cmake): such a host reports the test skipped,
 * neither passed nor failed.
 */
#ifndef ROCKE_TESTS_RUNTIME_GPU_TEST_DEVICE_HPP
#define ROCKE_TESTS_RUNTIME_GPU_TEST_DEVICE_HPP

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <string>

#include <hip/hip_runtime_api.h>

#include "rocke/arch_target.h"

namespace rocke_test
{

inline constexpr int skip_exit_code = 77;

struct GpuDevice
{
    std::string target_id; // as HIP reports it, e.g. "gfx950:sramecc+:xnack-"
    std::string arch; // its base architecture, e.g. "gfx950"
};

[[noreturn]] inline void skip(const std::string& why, bool required)
{
    if(required)
        throw std::runtime_error(why);
    std::printf("SKIP: %s\n", why.c_str());
    std::exit(skip_exit_code);
}

// Device 0 when its architecture is one of `arches`; skips the test otherwise.
inline GpuDevice gpu_device_or_skip(std::initializer_list<const char*> arches,
                                    bool required = false)
{
    int count = 0;
    if(hipInit(0) != hipSuccess || hipGetDeviceCount(&count) != hipSuccess || count < 1)
        skip("no HIP device", required);
    hipDeviceProp_t properties;
    if(hipGetDeviceProperties(&properties, 0) != hipSuccess)
        throw std::runtime_error("hipGetDeviceProperties failed for device 0");
    GpuDevice device;
    device.target_id = properties.gcnArchName;
    char arch[64] = {0};
    rocke_base_arch_from_target_id(device.target_id.c_str(), arch, sizeof arch);
    device.arch = arch;
    std::string wanted;
    for(const char* candidate : arches)
    {
        if(device.arch == candidate)
            return device;
        wanted += wanted.empty() ? "" : " or ";
        wanted += candidate;
    }
    skip("needs a " + wanted + " device, found " + device.target_id, required);
}

} // namespace rocke_test

#endif // ROCKE_TESTS_RUNTIME_GPU_TEST_DEVICE_HPP
