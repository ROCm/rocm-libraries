// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <hip/hip_runtime_api.h>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/HandleDeviceResolver.hpp"

/**
 * @file TestHandleDeviceResolver.cpp
 * @brief HandleDeviceResolver's device-id resolution and its device-properties cache.
 *
 * A process-lifetime static (see KernelIngestorEngine.cpp's deviceResolver()), so a
 * stale cache entry is a process-lifetime bug, not one scoped to one engine.
 */
namespace
{

using hip_kernel_provider::kernel_ingestor_engine::HandleDeviceResolver;

/// Answers every query, so a test can grow the cache past a rehash without real devices.
class FakeQueryResolver : public HandleDeviceResolver
{
public:
    /// warpSize is set from the id so a caller can tell entries apart.
    hipError_t queryDeviceProperties(hipDeviceProp_t* properties,
                                     hipdnn_plugin_sdk::ingestor::DeviceId deviceId) const override
    {
        *properties = hipDeviceProp_t{};
        properties->warpSize = static_cast<int>(deviceId);
        properties->multiProcessorCount = 38;
        properties->sharedMemPerBlock = 65536;
        properties->clockRate = 2100000;
        properties->l2CacheSize = 4194304;
        properties->regsPerBlock = 32768;
        return hipSuccess;
    }

    int queryXcdCount(hipdnn_plugin_sdk::ingestor::DeviceId /*deviceId*/) const override
    {
        return 8;
    }

    int queryPhysicalCuCount(hipdnn_plugin_sdk::ingestor::DeviceId /*deviceId*/) const override
    {
        return 304;
    }
};

/// Fails every property query, to drive the refusal path.
class FailingQueryResolver : public HandleDeviceResolver
{
public:
    hipError_t
        queryDeviceProperties(hipDeviceProp_t* /*properties*/,
                              hipdnn_plugin_sdk::ingestor::DeviceId /*deviceId*/) const override
    {
        return hipErrorInvalidDevice;
    }
};

/// Distinguishes a concrete stream's owner from the caller's changing current device.
class ChangingCurrentDeviceResolver : public HandleDeviceResolver
{
public:
    static constexpr int STREAM_DEVICE = 7;
    int currentDevice = 3;

    hipError_t queryStreamDevice(hipStream_t /*stream*/, int* deviceId) const override
    {
        *deviceId = STREAM_DEVICE;
        return hipSuccess;
    }

    hipError_t queryCurrentDevice(int* deviceId) const override
    {
        *deviceId = currentDevice;
        return hipSuccess;
    }
};

/// Answers the fallthrough with an ordinal no single-device machine reports.
class UnwrittenStreamDeviceResolver : public HandleDeviceResolver
{
public:
    static constexpr int FALLTHROUGH_DEVICE = 3;

    hipError_t queryStreamDevice(hipStream_t /*stream*/, int* /*deviceId*/) const override
    {
        return hipSuccess;
    }

    hipError_t queryCurrentDevice(int* deviceId) const override
    {
        *deviceId = FALLTHROUGH_DEVICE;
        return hipSuccess;
    }
};

/// Reports success from the stream query alongside an ordinal no device can have.
class NegativeStreamDeviceResolver : public HandleDeviceResolver
{
public:
    static constexpr int BOGUS_DEVICE = -42;

    hipError_t queryStreamDevice(hipStream_t /*stream*/, int* deviceId) const override
    {
        *deviceId = BOGUS_DEVICE;
        return hipSuccess;
    }
};

/// What deviceId() must fall through to once a stream ordinal is rejected.
hipdnn_plugin_sdk::ingestor::DeviceId currentDeviceOrNone()
{
    int currentDevice = -1;
    if(hipGetDevice(&currentDevice) != hipSuccess)
    {
        return hipdnn_plugin_sdk::ingestor::NO_DEVICE;
    }
    return currentDevice;
}

/// A stream the overridden seam never dereferences; only its non-null-ness is read.
/// Backed by a real object rather than a literal address so the cast stays pointer-to-pointer.
hipStream_t unusedStream()
{
    static int s_placeholder = 0;
    return reinterpret_cast<hipStream_t>(&s_placeholder);
}

// deviceId()

TEST(TestHandleDeviceResolver, ResolvesTheCurrentDeviceForANullStream)
{
    SKIP_IF_NO_DEVICES();

    const HandleDeviceResolver resolver;
    Handle handle;
    handle.setStream(nullptr);

    int currentDevice = -1;
    ASSERT_EQ(hipGetDevice(&currentDevice), hipSuccess);

    EXPECT_EQ(resolver.deviceId(handle), currentDevice);
}

TEST(TestHandleDeviceResolver, ResolvesDefaultStreamsFromTheLiveCurrentDevice)
{
    ChangingCurrentDeviceResolver resolver;
    Handle handle;
    const std::array<hipStream_t, 3> defaultStreams
        = {nullptr, hipStreamLegacy, hipStreamPerThread};

    for(const auto stream : defaultStreams)
    {
        SCOPED_TRACE(stream);
        handle.setStream(stream);

        resolver.currentDevice = 3;
        EXPECT_EQ(resolver.deviceId(handle), 3);

        resolver.currentDevice = 5;
        EXPECT_EQ(resolver.deviceId(handle), 5);
    }
}

TEST(TestHandleDeviceResolver, KeepsTheConcreteStreamOwnerAcrossCurrentDeviceChanges)
{
    ChangingCurrentDeviceResolver resolver;
    Handle handle;
    handle.setStream(unusedStream());

    EXPECT_EQ(resolver.deviceId(handle), ChangingCurrentDeviceResolver::STREAM_DEVICE);

    resolver.currentDevice = 5;
    EXPECT_EQ(resolver.deviceId(handle), ChangingCurrentDeviceResolver::STREAM_DEVICE);
}

TEST(TestHandleDeviceResolver, ResolvesTheStreamsOwnDeviceWhenItDiffersFromCurrent)
{
    SKIP_IF_NO_DEVICES();

    // Resolves via hipStreamGetDevice, not whichever device is current on this thread.
    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);

    int streamDevice = -1;
    ASSERT_EQ(hipStreamGetDevice(stream, &streamDevice), hipSuccess);

    const HandleDeviceResolver resolver;
    Handle handle;
    handle.setStream(stream);

    EXPECT_EQ(resolver.deviceId(handle), streamDevice);

    static_cast<void>(hipStreamDestroy(stream));
}

TEST(TestHandleDeviceResolver, FallsThroughToTheCurrentDeviceWhenTheStreamCannotBeResolved)
{
    SKIP_IF_NO_DEVICES();

    // A stream hipStreamGetDevice cannot resolve falls through like a null stream.
    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
    ASSERT_EQ(hipStreamDestroy(stream), hipSuccess);

    int currentDevice = -1;
    ASSERT_EQ(hipGetDevice(&currentDevice), hipSuccess);

    const HandleDeviceResolver resolver;
    Handle handle;
    handle.setStream(stream);

    EXPECT_EQ(resolver.deviceId(handle), currentDevice);

    static_cast<void>(hipGetLastError());
    static_cast<void>(hipExtGetLastError());
}

TEST(TestHandleDeviceResolver, RejectsAStreamOrdinalTheRuntimeNeverWrote)
{
    // hipSuccess with the out-parameter untouched must not read as device 0: the seed has
    // to be out of range so the guard rejects it and the fallthrough ordinal comes back.
    const UnwrittenStreamDeviceResolver resolver;
    Handle handle;
    handle.setStream(unusedStream());

    EXPECT_EQ(resolver.deviceId(handle), UnwrittenStreamDeviceResolver::FALLTHROUGH_DEVICE);
}

TEST(TestHandleDeviceResolver, RejectsANegativeStreamOrdinalReportedAsSuccess)
{
    // A negative ordinal is never a device, whatever status came back with it.
    const NegativeStreamDeviceResolver resolver;
    Handle handle;
    handle.setStream(unusedStream());

    EXPECT_NE(resolver.deviceId(handle), NegativeStreamDeviceResolver::BOGUS_DEVICE);
    EXPECT_EQ(resolver.deviceId(handle), currentDeviceOrNone());

    static_cast<void>(hipGetLastError());
    static_cast<void>(hipExtGetLastError());
}

// deviceProperties(): cache hit vs miss, and the growth-safety invariant

TEST(TestHandleDeviceResolver, CachesDevicePropertiesAcrossCalls)
{
    SKIP_IF_NO_DEVICES();

    const HandleDeviceResolver resolver;

    // A hit returns the same address: the reference is stable for the resolver's lifetime.
    const auto& first = resolver.deviceProperties(0);
    const auto& second = resolver.deviceProperties(0);

    EXPECT_EQ(&first, &second);
    EXPECT_EQ(first.warpSize, second.warpSize);
}

TEST(TestHandleDeviceResolver, ReferencesStayValidAcrossCacheGrowth)
{
    // std::unordered_map keeps node handles stable across rehash. Uses FakeQueryResolver
    // since deviceProperties() does not cache failed queries.
    const FakeQueryResolver resolver;

    const auto& firstInserted = resolver.deviceProperties(1000);

    for(int deviceId = 1001; deviceId < 1064; ++deviceId)
    {
        static_cast<void>(resolver.deviceProperties(deviceId));
    }

    const auto& sameEntryAfterGrowth = resolver.deviceProperties(1000);
    EXPECT_EQ(&firstInserted, &sameEntryAfterGrowth);
    EXPECT_EQ(sameEntryAfterGrowth.warpSize, 1000);
}

TEST(TestHandleDeviceResolver, RefusesAndDoesNotCacheAFailedPropertyQuery)
{
    // Not cached: this cache is never invalidated, so a false answer would persist.
    const FailingQueryResolver resolver;

    EXPECT_THROW(static_cast<void>(resolver.deviceProperties(7)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_THROW(static_cast<void>(resolver.deviceProperties(7)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestHandleDeviceResolver, ConcurrentDevicePropertyLookupsAreSafe)
{
    // Mutex-guarded; many threads on a small id set maximize a race's chance to corrupt
    // the map. FakeQueryResolver encodes the device id in warpSize so a torn or
    // cross-wired entry is observable.
    const FakeQueryResolver resolver;
    std::atomic<int> mismatches{0};

    std::vector<std::thread> threads;
    threads.reserve(8);
    for(int t = 0; t < 8; ++t)
    {
        threads.emplace_back([&resolver, &mismatches, t]() {
            const auto deviceId = (t % 4) + 2000;
            for(int i = 0; i < 200; ++i)
            {
                if(resolver.deviceProperties(deviceId).warpSize != deviceId)
                {
                    mismatches.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for(auto& thread : threads)
    {
        thread.join();
    }

    EXPECT_EQ(mismatches.load(std::memory_order_relaxed), 0)
        << "a concurrent lookup returned another device's properties";

    static_cast<void>(hipGetLastError());
    static_cast<void>(hipExtGetLastError());
}

TEST(TestHandleDeviceResolver, ResolvesRuntimeComputeCacheAndPartitionProperties)
{
    const FakeQueryResolver resolver;
    const auto& resolved = resolver.deviceProperties(42);
    EXPECT_EQ(resolved.warpSize, 42);
    EXPECT_EQ(resolved.multiProcessorCount, 38);
    EXPECT_EQ(resolved.sharedMemPerBlock, 65536U);
    EXPECT_EQ(resolved.clockRate, 2100000);
    EXPECT_EQ(resolved.l2CacheSize, 4194304);
    EXPECT_EQ(resolved.regsPerBlock, 32768);
    EXPECT_EQ(resolved.xcdCount, 8);
    EXPECT_EQ(resolved.physicalMultiProcessorCount, 304);
}

TEST(TestHandleDeviceResolver, ClampsNonPositiveSupplementalCountsAndForwardsDeviceId)
{
    class NegativeCountResolver : public FakeQueryResolver
    {
    public:
        int queryXcdCount(hipdnn_plugin_sdk::ingestor::DeviceId deviceId) const override
        {
            lastXcdDeviceId = deviceId;
            return deviceId == 10 ? 0 : -5;
        }

        int queryPhysicalCuCount(hipdnn_plugin_sdk::ingestor::DeviceId deviceId) const override
        {
            lastCuDeviceId = deviceId;
            return deviceId == 10 ? -1 : 0;
        }

        mutable hipdnn_plugin_sdk::ingestor::DeviceId lastXcdDeviceId = -1;
        mutable hipdnn_plugin_sdk::ingestor::DeviceId lastCuDeviceId = -1;
    };

    const NegativeCountResolver resolver;
    const auto& zeroAndNegative = resolver.deviceProperties(10);
    EXPECT_EQ(resolver.lastXcdDeviceId, 10);
    EXPECT_EQ(resolver.lastCuDeviceId, 10);
    EXPECT_EQ(zeroAndNegative.xcdCount, 0);
    EXPECT_EQ(zeroAndNegative.physicalMultiProcessorCount, 0);

    const auto& negativeAndZero = resolver.deviceProperties(11);
    EXPECT_EQ(resolver.lastXcdDeviceId, 11);
    EXPECT_EQ(resolver.lastCuDeviceId, 11);
    EXPECT_EQ(negativeAndZero.xcdCount, 0);
    EXPECT_EQ(negativeAndZero.physicalMultiProcessorCount, 0);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
