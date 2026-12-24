// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestDeviceIdentity.cpp
 * @brief A row's device is the kind of GPU that measured it, not the GPU.
 */

#include <hipdnn_bench/DeviceIdentity.hpp>

#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>

namespace
{

hipDeviceProp_t mi300x(unsigned char board)
{
    hipDeviceProp_t properties{};
    std::snprintf(
        properties.gcnArchName, sizeof(properties.gcnArchName), "%s", "gfx942:sramecc+:xnack-");
    std::snprintf(properties.name, sizeof(properties.name), "%s", "AMD Instinct MI300X");
    properties.warpSize = 64;
    properties.multiProcessorCount = 38;
    properties.totalGlobalMem = 206158430208;
    properties.memoryBusWidth = 8192;
    properties.memoryClockRate = 2600000;
    properties.sharedMemPerBlock = 65536;
    properties.clockRate = 2100000;
    properties.l2CacheSize = 4194304;
    properties.regsPerBlock = 32768;
    properties.pciBusID = board;
    std::memset(properties.uuid.bytes, board, sizeof(properties.uuid.bytes));
    return properties;
}

} // namespace

namespace hipdnn_bench
{

TEST(TestDeviceIdentity, TwoCardsOfOneKindAreOneDevice)
{
    EXPECT_EQ(deviceKindId(devicePropertiesFrom(mi300x(1), 8, 304)),
              deviceKindId(devicePropertiesFrom(mi300x(2), 8, 304)));
}

TEST(TestDeviceIdentity, AnotherKindOfCardIsAnotherDevice)
{
    auto mi325x = mi300x(1);
    mi325x.totalGlobalMem = 274877906944;
    mi325x.memoryClockRate = 2933000;
    EXPECT_NE(deviceKindId(devicePropertiesFrom(mi300x(1), 8, 304)),
              deviceKindId(devicePropertiesFrom(mi325x, 8, 304)));
}

TEST(TestDeviceIdentity, TheIdIsTheKeyTheCatalogPageReports)
{
    const auto properties = devicePropertiesFrom(mi300x(1), 8, 304);
    EXPECT_EQ(deviceKindId(properties),
              std::to_string(hipdnn_plugin_sdk::ingestor::DeviceKey{properties}.hash()));
}

// A structured binding names every member, so this stops compiling when DeviceProperties
// gains a field: copy it in devicePropertiesFrom(), then extend this binding.
TEST(TestDeviceIdentity, EveryKeyedPropertyIsCopiedFromHip)
{
    const auto copied = devicePropertiesFrom(mi300x(1), 8, 304);
    const auto& [gcnArchName,
                 warpSize,
                 multiProcessorCount,
                 totalGlobalMem,
                 memoryBusWidth,
                 memoryClockRate,
                 sharedMemPerBlock,
                 clockRate,
                 l2CacheSize,
                 regsPerBlock,
                 xcdCount,
                 physicalMultiProcessorCount]
        = copied;
    EXPECT_EQ(gcnArchName, "gfx942:sramecc+:xnack-");
    EXPECT_EQ(warpSize, 64);
    EXPECT_EQ(multiProcessorCount, 38);
    EXPECT_EQ(totalGlobalMem, 206158430208U);
    EXPECT_EQ(memoryBusWidth, 8192);
    EXPECT_EQ(memoryClockRate, 2600000);
    EXPECT_EQ(sharedMemPerBlock, 65536U);
    EXPECT_EQ(clockRate, 2100000);
    EXPECT_EQ(l2CacheSize, 4194304);
    EXPECT_EQ(regsPerBlock, 32768);
    EXPECT_EQ(xcdCount, 8);
    EXPECT_EQ(physicalMultiProcessorCount, 304);
}

TEST(TestDeviceIdentity, DevicePropertiesForDeviceFallsBackToZeroOnInvalidDevice)
{
    int deviceCount = 0;
    const bool hasDevice = hipGetDeviceCount(&deviceCount) == hipSuccess && deviceCount > 0;
    static_cast<void>(hipGetLastError());
    static_cast<void>(hipExtGetLastError());

    const auto resolved = devicePropertiesForDevice(-1, mi300x(1));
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
    EXPECT_EQ(resolved.gcnArchName, "gfx942:sramecc+:xnack-");
    EXPECT_EQ(resolved.multiProcessorCount, 38);
    EXPECT_EQ(resolved.clockRate, 2100000);
    EXPECT_EQ(resolved.l2CacheSize, 4194304);
    EXPECT_EQ(resolved.regsPerBlock, 32768);
    EXPECT_EQ(resolved.xcdCount, 0);
    EXPECT_EQ(resolved.physicalMultiProcessorCount, 0);
}

TEST(TestDeviceIdentity, DevicePropertiesForDeviceMatchesLiveHipDeviceAttributes)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount <= 0)
    {
        static_cast<void>(hipGetLastError());
        static_cast<void>(hipExtGetLastError());
        GTEST_SKIP() << "No HIP devices available";
    }
    int currentDevice = 0;
    ASSERT_EQ(hipGetDevice(&currentDevice), hipSuccess);
    hipDeviceProp_t liveProps{};
    ASSERT_EQ(hipGetDeviceProperties(&liveProps, currentDevice), hipSuccess);
    static_cast<void>(hipGetLastError());
    static_cast<void>(hipExtGetLastError());

    int expectedXcd = 0;
#if defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 7
    int rawXcd = 0;
    if(hipDeviceGetAttribute(&rawXcd, hipDeviceAttributeNumberOfXccs, currentDevice) == hipSuccess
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

    const auto resolved = devicePropertiesForDevice(currentDevice, liveProps);
    EXPECT_EQ(resolved.gcnArchName, liveProps.gcnArchName);
    EXPECT_EQ(resolved.clockRate, liveProps.clockRate);
    EXPECT_EQ(resolved.l2CacheSize, liveProps.l2CacheSize);
    EXPECT_EQ(resolved.regsPerBlock, liveProps.regsPerBlock);
    EXPECT_EQ(resolved.xcdCount, expectedXcd);
    EXPECT_EQ(resolved.physicalMultiProcessorCount, expectedPhysicalCu);
    EXPECT_EQ(hipGetLastError(), hipSuccess);
    EXPECT_EQ(hipExtGetLastError(), hipSuccess);
}

TEST(TestDeviceIdentity, DeviceKindIdAndColumnsDistinguishSupplementalAttributes)
{
    const auto spx = devicePropertiesFrom(mi300x(1), 8, 304);
    const auto cpx = devicePropertiesFrom(mi300x(1), 1, 304);
    const auto otherPhysical = devicePropertiesFrom(mi300x(1), 8, 228);
    EXPECT_NE(deviceKindId(spx), deviceKindId(cpx));
    EXPECT_NE(deviceKindId(spx), deviceKindId(otherPhysical));

    const auto columns = deviceColumns(spx);
    const auto columnValue = [&](const std::string& name) -> std::string {
        for(const auto& [colName, value] : columns)
        {
            if(colName == name)
            {
                return value;
            }
        }
        return "";
    };
    EXPECT_EQ(columnValue("device.cu_count"), "38");
    EXPECT_EQ(columnValue("device.clock_rate"), "2100000");
    EXPECT_EQ(columnValue("device.l2_cache_size"), "4194304");
    EXPECT_EQ(columnValue("device.regs_per_block"), "32768");
    EXPECT_EQ(columnValue("device.xcd_count"), "8");
    EXPECT_EQ(columnValue("device.physical_cu_count"), "304");
}

} // namespace hipdnn_bench
