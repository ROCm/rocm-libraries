// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
#include <hipdnn_plugin_sdk/heuristics/HipEngineFeatures.hpp>
#endif
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <array>
#include <memory>
#include <type_traits>

namespace
{

void destroyStream(hipStream_t stream)
{
    EXPECT_EQ(hipSuccess, hipStreamDestroy(stream));
}

class TestGpuDeviceQuery : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        ASSERT_EQ(hipSuccess, hipGetDeviceCount(&_deviceCount));
        ASSERT_EQ(hipSuccess, hipGetDevice(&_originalDevice));
    }

    ~TestGpuDeviceQuery() override
    {
        // The owned stream is created on the original device. Restore that device even
        // when a fatal assertion or exception interrupts a cross-device query.
        if(_originalDevice >= 0)
        {
            EXPECT_EQ(hipSuccess, hipSetDevice(_originalDevice));
        }
        _stream.reset();
    }

    int _deviceCount = 0;
    int _originalDevice = -1;
    std::unique_ptr<std::remove_pointer_t<hipStream_t>, decltype(&destroyStream)> _stream{
        nullptr, destroyStream};
};

TEST_F(TestGpuDeviceQuery, DefaultStreamsFollowLiveCurrentDevice)
{
    const std::array<hipStream_t, 3> streams{nullptr, hipStreamLegacy, hipStreamPerThread};

    // Visit every visible device and return to the original one, querying each token
    // after every switch so no token can retain a previously resolved ordinal.
    for(int step = 0; step <= _deviceCount; ++step)
    {
        const int currentDevice = (_originalDevice + step) % _deviceCount;
        ASSERT_EQ(hipSuccess, hipSetDevice(currentDevice));
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipSuccess, hipGetDeviceProperties(&properties, currentDevice));

        for(const auto stream : streams)
        {
            SCOPED_TRACE(::testing::Message()
                         << "device " << currentDevice << ", stream " << stream);
            EXPECT_TRUE(hipdnn_plugin_sdk::isDefaultStream(stream));
            hipDevice_t deviceId = -1;
            ASSERT_EQ(hipSuccess, hipdnn_plugin_sdk::getDeviceFromStream(stream, &deviceId));
            EXPECT_EQ(currentDevice, deviceId);
            EXPECT_EQ(hipdnn_plugin_sdk::getDeviceArch(stream), properties.gcnArchName);
        }
    }
}

TEST_F(TestGpuDeviceQuery, ConcreteStreamKeepsOwningDevice)
{
    if(_deviceCount < 2)
    {
        GTEST_SKIP() << "Concrete stream ownership requires at least two devices";
    }

    hipStream_t stream = nullptr;
    const hipError_t status = hipStreamCreate(&stream);
    _stream.reset(stream);
    ASSERT_EQ(hipSuccess, status);

    const int otherDevice = (_originalDevice + 1) % _deviceCount;
    ASSERT_EQ(hipSuccess, hipSetDevice(otherDevice));
    EXPECT_FALSE(hipdnn_plugin_sdk::isDefaultStream(_stream.get()));
    hipDevice_t deviceId = -1;
    ASSERT_EQ(hipSuccess, hipdnn_plugin_sdk::getDeviceFromStream(_stream.get(), &deviceId));
    EXPECT_EQ(_originalDevice, deviceId);

    int currentDevice = -1;
    ASSERT_EQ(hipSuccess, hipGetDevice(&currentDevice));
    EXPECT_EQ(otherDevice, currentDevice);
}

bool hasHipDevice()
{
    int count = 0;
    const bool ok = hipGetDeviceCount(&count) == hipSuccess && count > 0;
    static_cast<void>(hipGetLastError());
    static_cast<void>(hipExtGetLastError());
    return ok;
}

void expectNoStaleHipError(bool hasDevice)
{
    const hipError_t lastError = hipGetLastError();
    const hipError_t extLastError = hipExtGetLastError();
    if(hasDevice)
    {
        EXPECT_EQ(lastError, hipSuccess);
        EXPECT_EQ(extLastError, hipSuccess);
    }
    else
    {
        EXPECT_TRUE(lastError == hipSuccess || lastError == hipErrorNoDevice)
            << "unexpected hipGetLastError(): " << lastError;
        EXPECT_TRUE(extLastError == hipSuccess || extLastError == hipErrorNoDevice)
            << "unexpected hipExtGetLastError(): " << extLastError;
    }
}

TEST(TestDeviceQueryHost, QueryDeviceXcdCountReturnsZeroAndClearsLastErrorOnInvalidDevice)
{
    const bool hasDevice = hasHipDevice();
    EXPECT_EQ(hipdnn_plugin_sdk::queryDeviceXcdCount(-1), 0);
    expectNoStaleHipError(hasDevice);
}

TEST(TestDeviceQueryHost, QueryDevicePhysicalCuCountReturnsZeroAndClearsLastErrorOnInvalidDevice)
{
    const bool hasDevice = hasHipDevice();
    EXPECT_EQ(hipdnn_plugin_sdk::queryDevicePhysicalCuCount(-1), 0);
    expectNoStaleHipError(hasDevice);
}

TEST(TestDeviceQueryHost, QueryPredictionDeviceThrowsOnInvalidDevice)
{
    const bool hasDevice = hasHipDevice();
    try
    {
        static_cast<void>(hipdnn_plugin_sdk::queryPredictionDevice(-1));
        FAIL() << "Expected HipdnnPluginException for invalid device ordinal";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
    }
    expectNoStaleHipError(hasDevice);
}

TEST_F(TestGpuDeviceQuery, QueryPredictionDeviceMatchesDirectHipQueries)
{
    static_cast<void>(hipGetLastError());
    static_cast<void>(hipExtGetLastError());
    for(int step = 0; step < _deviceCount; ++step)
    {
        const int currentDevice = (_originalDevice + step) % _deviceCount;
        hipDeviceProp_t expected{};
        ASSERT_EQ(hipSuccess, hipGetDeviceProperties(&expected, currentDevice));
        int expectedXcd = 0;
#if defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 7
        int rawXcd = 0;
        if(hipDeviceGetAttribute(&rawXcd, hipDeviceAttributeNumberOfXccs, currentDevice)
               == hipSuccess
           && rawXcd > 0)
        {
            expectedXcd = rawXcd;
        }
        else
        {
            static_cast<void>(hipGetLastError());
            static_cast<void>(hipExtGetLastError());
        }
#endif

        int expectedPhysicalCu = 0;
#if defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
        int rawPhysicalCu = 0;
        if(hipDeviceGetAttribute(
               &rawPhysicalCu, hipDeviceAttributePhysicalMultiProcessorCount, currentDevice)
               == hipSuccess
           && rawPhysicalCu > 0)
        {
            expectedPhysicalCu = rawPhysicalCu;
        }
        else
        {
            static_cast<void>(hipGetLastError());
            static_cast<void>(hipExtGetLastError());
        }
#endif

        const auto resolved = hipdnn_plugin_sdk::queryPredictionDevice(currentDevice);
        EXPECT_EQ(resolved.properties.pciDomainID, expected.pciDomainID);
        EXPECT_EQ(resolved.properties.pciBusID, expected.pciBusID);
        EXPECT_EQ(resolved.properties.pciDeviceID, expected.pciDeviceID);
        EXPECT_STREQ(resolved.properties.gcnArchName, expected.gcnArchName);
        EXPECT_EQ(resolved.properties.clockRate, expected.clockRate);
        EXPECT_EQ(resolved.properties.l2CacheSize, expected.l2CacheSize);
        EXPECT_EQ(resolved.properties.regsPerBlock, expected.regsPerBlock);
        EXPECT_EQ(resolved.xcdCount, expectedXcd);
        EXPECT_EQ(resolved.physicalMultiProcessorCount, expectedPhysicalCu);
        EXPECT_EQ(hipdnn_plugin_sdk::queryDeviceXcdCount(currentDevice), expectedXcd);
        EXPECT_EQ(hipdnn_plugin_sdk::queryDevicePhysicalCuCount(currentDevice), expectedPhysicalCu);
        EXPECT_EQ(hipGetLastError(), hipSuccess);
        EXPECT_EQ(hipExtGetLastError(), hipSuccess);
    }
}

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
/// Every default stream token resolves to the current device, as in getDeviceArch(); passing
/// a token to hipStreamGetDevice() would fail or report the wrong device.
TEST_F(TestGpuDeviceQuery, PredictionDeviceResolvesEveryDefaultTokenToTheLiveDevice)
{
    const std::array<hipStream_t, 3> streams{nullptr, hipStreamLegacy, hipStreamPerThread};

    for(int step = 0; step <= _deviceCount; ++step)
    {
        const int currentDevice = (_originalDevice + step) % _deviceCount;
        ASSERT_EQ(hipSuccess, hipSetDevice(currentDevice));
        const auto expected = hipdnn_plugin_sdk::queryPredictionDevice(currentDevice);

        for(const auto stream : streams)
        {
            SCOPED_TRACE(::testing::Message()
                         << "device " << currentDevice << ", stream " << stream);
            const auto& resolved
                = hipdnn_plugin_sdk::heuristics::predictionDeviceProperties(stream);
            const hipDeviceProp_t& compat = hipdnn_plugin_sdk::heuristics::predictionDevice(stream);
            EXPECT_EQ(&compat, &resolved.properties);
            // Compare PCI location: boards of one arch share a gcnArchName.
            EXPECT_EQ(resolved.properties.pciDomainID, expected.properties.pciDomainID);
            EXPECT_EQ(resolved.properties.pciBusID, expected.properties.pciBusID);
            EXPECT_EQ(resolved.properties.pciDeviceID, expected.properties.pciDeviceID);
            EXPECT_STREQ(resolved.properties.gcnArchName, expected.properties.gcnArchName);
            EXPECT_EQ(resolved.properties.clockRate, expected.properties.clockRate);
            EXPECT_EQ(resolved.properties.l2CacheSize, expected.properties.l2CacheSize);
            EXPECT_EQ(resolved.properties.regsPerBlock, expected.properties.regsPerBlock);
            EXPECT_EQ(resolved.xcdCount, expected.xcdCount);
            EXPECT_EQ(resolved.physicalMultiProcessorCount, expected.physicalMultiProcessorCount);
        }
    }
}
#endif

} // namespace
