// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <string>

#include <gtest/gtest.h>

#include <hip/hip_runtime_api.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include "engines/jitkc/adapter/JitkcKernelCode.hpp"

/**
 * @file TestJitkcPrerequisites.cpp
 * @brief The prerequisites of the provider's jitkc tests, each run on its own as a CTest
 *        fixture setup (hkp_jitkc_prerequisite_worker, hkp_jitkc_prerequisite_gpu;
 *        cmake/HkpJitkc.cmake). The jitkc test entries require them, so a missing prerequisite
 *        is one failing test that names it, and the tests that need it report as not run.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

TEST(TestJitkcPrerequisites, WorkerCompilesBesideThePlugin)
{
    const std::string unavailable = jitkcWorkerUnavailableReason();
    EXPECT_TRUE(unavailable.empty())
        << "missing jitkc-worker (JITKC_WORKER_PATH="
        << hipdnn_data_sdk::utilities::getEnv("JITKC_WORKER_PATH") << "): " << unavailable
        << "; the provider's jitkc tests cannot run properly";
}

TEST(TestJitkcPrerequisites, AGpuIsUsable)
{
    int count = 0;
    const hipError_t status = hipGetDeviceCount(&count);
    EXPECT_TRUE(status == hipSuccess && count > 0)
        << "no usable GPU (hipGetDeviceCount: " << hipGetErrorString(status) << ", " << count
        << " device(s)); the provider's jitkc device tests cannot run properly";
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif
