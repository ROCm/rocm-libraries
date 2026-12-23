// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

// We need access to the internal allocate_with_host_fallback function
namespace miopen {
extern void* allocate_with_host_fallback(std::size_t sz,
                                         hipError_t (*device_malloc)(void**, std::size_t));
} // namespace miopen

namespace {

// A device allocation HIP itself refuses, so that it leaves HIP's last error behind.
hipError_t RefusedDeviceMalloc(void** ptr, std::size_t) { return hipMalloc(ptr, SIZE_MAX); }

struct GPU_DefaultAllocator_FP32 : public ::testing::TestWithParam<int>
{
    void TearDown() override
    {
        if(ptr != nullptr)
            EXPECT_EQ(hipHostFree(ptr), hipSuccess);
    }

    static constexpr std::size_t size = 42;
    void* ptr                         = nullptr;
};

} // namespace

TEST_P(GPU_DefaultAllocator_FP32, HostFallbackLeavesNoHipError)
{
    ASSERT_EQ(hipGetLastError(), hipSuccess);

    ptr = miopen::allocate_with_host_fallback(size, RefusedDeviceMalloc);

    EXPECT_NE(ptr, nullptr);
    EXPECT_EQ(hipGetLastError(), hipSuccess);
}

TEST_P(GPU_DefaultAllocator_FP32, HostFallbackKeepsPendingHipError)
{
    void* refused = nullptr;
    ASSERT_NE(hipMalloc(&refused, SIZE_MAX), hipSuccess);
    const auto pending = hipPeekAtLastError();
    ASSERT_NE(pending, hipSuccess);

    auto fail_without_hip_call = [](void**, std::size_t) { return hipErrorOutOfMemory; };
    ptr                        = miopen::allocate_with_host_fallback(size, fail_without_hip_call);

    EXPECT_NE(ptr, nullptr);
    EXPECT_EQ(hipGetLastError(), pending);
}

INSTANTIATE_TEST_SUITE_P(Quick, GPU_DefaultAllocator_FP32, testing::Values(0));
