// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "TestWorkarounds.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaObjectTestSupport.hpp"

#if WORKAROUND_ISSUE_17394
namespace
{

using hip_kernel_provider::kernel_ingestor_engine::testing::EndGuardedAllocation;
using hip_kernel_provider::kernel_ingestor_engine::testing::endGuardedAllocationsAreGuarded;
using hip_kernel_provider::kernel_ingestor_engine::testing::detail::RetiredVmmAddressRegistry;
using hip_kernel_provider::kernel_ingestor_engine::testing::detail::RetiredVmmRange;

TEST(TestEndGuardedAllocation, DefersAddressFreeUntilReleaseAll)
{
    RetiredVmmAddressRegistry registry;
    int firstToken = 0;
    int secondToken = 0;

    registry.retire(&firstToken, 16384);
    registry.retire(&secondToken, 12288);
    EXPECT_EQ(registry.pendingCount(), 2U);

    std::vector<RetiredVmmRange> freed;
    const auto recordFree = [&freed](void* base, size_t size) -> hipError_t {
        freed.push_back(RetiredVmmRange{base, size});
        return hipSuccess;
    };

    registry.releaseAll(recordFree);
    EXPECT_EQ(registry.pendingCount(), 0U);
    ASSERT_EQ(freed.size(), 2U);
    EXPECT_EQ(freed[0].base, &firstToken);
    EXPECT_EQ(freed[0].size, 16384U);
    EXPECT_EQ(freed[1].base, &secondToken);
    EXPECT_EQ(freed[1].size, 12288U);

    registry.releaseAll(recordFree);
    EXPECT_EQ(freed.size(), 2U);
}

TEST(TestEndGuardedAllocation, IgnoresNullAndZeroSizedRanges)
{
    RetiredVmmAddressRegistry registry;
    int token = 0;

    registry.retire(nullptr, 4096);
    registry.retire(&token, 0);
    EXPECT_EQ(registry.pendingCount(), 0U);
}

TEST(TestGpuEndGuardedAllocation, DoesNotReuseVirtualAddressesAcrossSequentialAllocations)
{
    SKIP_IF_NO_DEVICES();
    if(!endGuardedAllocationsAreGuarded())
    {
        GTEST_SKIP() << "no device virtual memory management";
    }

    uintptr_t firstAddress = 0;
    {
        const EndGuardedAllocation first(12288);
        ASSERT_TRUE(first.guarded());
        firstAddress = reinterpret_cast<uintptr_t>(first.get());
    }
    const EndGuardedAllocation second(12288);
    ASSERT_TRUE(second.guarded());
    EXPECT_NE(reinterpret_cast<uintptr_t>(second.get()), firstAddress);
}

} // namespace
#endif // WORKAROUND_ISSUE_17394

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
