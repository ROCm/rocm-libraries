// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "handle/Handle.hpp"
#include <gtest/gtest.h>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <memory>
#include <mutex>
#include <utility>

namespace hipdnn_backend
{

TEST(TestHandle, DefaultStreamIsNull)
{
    const hipdnnHandle handle;
    EXPECT_EQ(handle.getStream(), nullptr) << "Default stream should be nullptr.";
}

TEST(TestHandle, ActiveHandleReservationReleasesOnUnwindMoveAndExplicitRelease)
{
    ASSERT_FALSE(hipdnnHandle::hasActiveHandles());

    {
        hipdnnHandle::ActiveHandleReservation first;
        EXPECT_TRUE(first.isEngaged());
        EXPECT_TRUE(hipdnnHandle::hasActiveHandles());

        // Reservation does not hold lifecycleMutex() across plugin loading.
        std::unique_lock<std::mutex> probeLock(hipdnnHandle::lifecycleMutex(), std::try_to_lock);
        EXPECT_TRUE(probeLock.owns_lock());
        probeLock.unlock();

        const hipdnnHandle::ActiveHandleReservation moved(std::move(first));
        EXPECT_TRUE(moved.isEngaged());
        EXPECT_TRUE(hipdnnHandle::hasActiveHandles());
    }

    EXPECT_FALSE(hipdnnHandle::hasActiveHandles());

    hipdnnHandle::ActiveHandleReservation explicitRes;
    EXPECT_TRUE(hipdnnHandle::hasActiveHandles());
    explicitRes.release();
    EXPECT_FALSE(explicitRes.isEngaged());
    EXPECT_FALSE(hipdnnHandle::hasActiveHandles());
}

TEST(TestHandle, AdoptedReservationStaysActiveUntilHandleDestroys)
{
    ASSERT_FALSE(hipdnnHandle::hasActiveHandles());

    auto handle = std::make_unique<hipdnnHandle>();
    EXPECT_FALSE(hipdnnHandle::hasActiveHandles());

    {
        hipdnnHandle::ActiveHandleReservation reservation;
        EXPECT_TRUE(hipdnnHandle::hasActiveHandles());
        handle->adoptActiveReservation(std::move(reservation));
    }

    // Outlives the local reservation scope; adopting a redundant reservation releases the spare.
    EXPECT_TRUE(hipdnnHandle::hasActiveHandles());
    {
        hipdnnHandle::ActiveHandleReservation redundant;
        handle->adoptActiveReservation(std::move(redundant));
    }
    EXPECT_TRUE(hipdnnHandle::hasActiveHandles());

    handle.reset();
    EXPECT_FALSE(hipdnnHandle::hasActiveHandles());
}

TEST(TestGpuHandle, SetAndGetStream)
{
    SKIP_IF_NO_DEVICES();

    hipdnnHandle handle;

    hipStream_t stream;
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess) << "Failed to create HIP stream.";

    handle.setStream(stream);

    EXPECT_EQ(handle.getStream(), stream) << "Stream was not set correctly.";

    ASSERT_EQ(hipStreamDestroy(stream), hipSuccess) << "Failed to destroy HIP stream.";
}

TEST(TestGpuHandle, SetStreamToNull)
{
    SKIP_IF_NO_DEVICES();

    hipdnnHandle handle;

    hipStream_t stream;
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess) << "Failed to create HIP stream.";

    handle.setStream(stream);
    EXPECT_EQ(handle.getStream(), stream) << "Stream was not set correctly.";

    handle.setStream(nullptr);
    EXPECT_EQ(handle.getStream(), nullptr) << "Stream should be nullptr after being reset.";

    ASSERT_EQ(hipStreamDestroy(stream), hipSuccess) << "Failed to destroy HIP stream.";
}

}
