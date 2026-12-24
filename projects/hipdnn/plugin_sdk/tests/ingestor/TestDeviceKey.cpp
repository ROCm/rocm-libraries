// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <map>
#include <set>
#include <string>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/ingestor/DeviceKey.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>

namespace hipdnn_plugin_sdk::ingestor::testing
{
namespace
{

DeviceProperties propertiesFor(std::string arch, int warpSize = 64, int computeUnits = 304)
{
    DeviceProperties properties;
    properties.gcnArchName = std::move(arch);
    properties.warpSize = warpSize;
    properties.multiProcessorCount = computeUnits;
    return properties;
}

// THE FIELD-SET PIN. A structured binding must name every member of the aggregate, so
// this stops compiling the moment DeviceProperties grows a field -- which is the point.
// A new field is not hashed until DeviceKey::fold() emits it, and nothing else in the
// build would notice. If this fails to compile: add the field to fold(), add a
// discriminates-on test below, then extend this binding.
TEST(TestIngestorDeviceKey, TheHashedFieldSetIsPinnedAtCompileTime)
{
    const auto properties = propertiesFor("gfx942");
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
        = properties;

    EXPECT_EQ(gcnArchName, "gfx942");
    EXPECT_EQ(warpSize, 64);
    EXPECT_EQ(multiProcessorCount, 304);
    EXPECT_EQ(totalGlobalMem, 0U);
    EXPECT_EQ(memoryBusWidth, 0);
    EXPECT_EQ(memoryClockRate, 0);
    EXPECT_EQ(sharedMemPerBlock, 0U);
    EXPECT_EQ(clockRate, 0);
    EXPECT_EQ(l2CacheSize, 0);
    EXPECT_EQ(regsPerBlock, 0);
    EXPECT_EQ(xcdCount, 0);
    EXPECT_EQ(physicalMultiProcessorCount, 0);
}

TEST(TestIngestorDeviceKey, TwoBoardsOfOneArchSharingCuCountStillGetDifferentKeys)
{
    // Same arch and CU count, different memory: a shared key would serve one board's
    // measured ranking to the other.
    auto slower = propertiesFor("gfx942");
    slower.totalGlobalMem = 192ULL * 1024 * 1024 * 1024;
    slower.memoryBusWidth = 8192;
    slower.memoryClockRate = 2600000;

    auto faster = propertiesFor("gfx942");
    faster.totalGlobalMem = 256ULL * 1024 * 1024 * 1024;
    faster.memoryBusWidth = 8192;
    faster.memoryClockRate = 3000000;

    ASSERT_EQ(slower.multiProcessorCount, faster.multiProcessorCount)
        << "the fixture must model the collision it is testing";
    EXPECT_NE(DeviceKey{slower}, DeviceKey{faster});
    EXPECT_NE(DeviceKey{slower}.hash(), DeviceKey{faster}.hash());
}

TEST(TestIngestorDeviceKey, LdsSizeDiscriminates)
{
    auto lessSharedMemory = propertiesFor("gfx942");
    lessSharedMemory.sharedMemPerBlock = std::size_t{64} * 1024;
    auto moreSharedMemory = propertiesFor("gfx942");
    moreSharedMemory.sharedMemPerBlock = std::size_t{160} * 1024;

    EXPECT_NE(DeviceKey{lessSharedMemory}, DeviceKey{moreSharedMemory});
}

TEST(TestIngestorDeviceKey, ComputeCacheAndPartitionFieldsDiscriminate)
{
    const auto baseline = propertiesFor("gfx942");

    auto fasterClock = baseline;
    fasterClock.clockRate = 2100000;
    EXPECT_NE(DeviceKey{baseline}, DeviceKey{fasterClock});
    EXPECT_NE(DeviceKey{baseline}.hash(), DeviceKey{fasterClock}.hash());

    auto largerL2 = baseline;
    largerL2.l2CacheSize = 4 * 1024 * 1024;
    EXPECT_NE(DeviceKey{baseline}, DeviceKey{largerL2});
    EXPECT_NE(DeviceKey{baseline}.hash(), DeviceKey{largerL2}.hash());

    auto moreRegs = baseline;
    moreRegs.regsPerBlock = 65536;
    EXPECT_NE(DeviceKey{baseline}, DeviceKey{moreRegs});
    EXPECT_NE(DeviceKey{baseline}.hash(), DeviceKey{moreRegs}.hash());

    auto partitioned = baseline;
    partitioned.xcdCount = 8;
    EXPECT_NE(DeviceKey{baseline}, DeviceKey{partitioned});
    EXPECT_NE(DeviceKey{baseline}.hash(), DeviceKey{partitioned}.hash());

    auto wgpMode = baseline;
    wgpMode.physicalMultiProcessorCount = 608;
    EXPECT_NE(DeviceKey{baseline}, DeviceKey{wgpMode});
    EXPECT_NE(DeviceKey{baseline}.hash(), DeviceKey{wgpMode}.hash());
}

TEST(TestIngestorDeviceKey, IdenticalPropertiesCompareEqual)
{
    EXPECT_EQ(DeviceKey{propertiesFor("gfx942")}, DeviceKey{propertiesFor("gfx942")});
}

// Why the key folds the whole struct rather than the arch string: two parts reporting
// the same arch can differ in compute units, and a kernel timed on one is not necessarily
// the winner on the other.
TEST(TestIngestorDeviceKey, DevicesDifferingOnlyInComputeUnitsCompareUnequal)
{
    // Not named "small": that is a macro once <windows.h> is in the translation unit
    // (rpcndr.h defines it as char), and this file is one include away from pulling it in.
    const auto fewerUnits = propertiesFor("gfx942", 64, 228);
    const auto moreUnits = propertiesFor("gfx942", 64, 304);

    EXPECT_NE(DeviceKey{fewerUnits}, DeviceKey{moreUnits});
}

TEST(TestIngestorDeviceKey, DevicesDifferingOnlyInWarpSizeCompareUnequal)
{
    EXPECT_NE(DeviceKey{propertiesFor("gfx942", 32)}, DeviceKey{propertiesFor("gfx942", 64)});
}

TEST(TestIngestorDeviceKey, ADifferentArchComparesUnequal)
{
    EXPECT_NE(DeviceKey{propertiesFor("gfx942")}, DeviceKey{propertiesFor("gfx950")});
}

// gcnArchName is raw and suffixed; the cache key compares it exactly, unlike the
// pack-level arch gate, which PREFIX-matches: a measurement taken with one feature set
// is not claimed to hold for another.
TEST(TestIngestorDeviceKey, ASuffixedArchIsNotTheSameKeyAsItsBaseIdentifier)
{
    EXPECT_NE(DeviceKey{propertiesFor("gfx942")},
              DeviceKey{propertiesFor("gfx942:sramecc+:xnack-")});
}

// Length precedes the arch characters in the fold, so a shorter name with a larger
// warpSize cannot serialize to the same bytes as a longer name with a smaller one.
TEST(TestIngestorDeviceKey, FieldBoundariesDoNotBleedIntoOneAnother)
{
    EXPECT_NE(DeviceKey{propertiesFor("gfx9", 42)}, DeviceKey{propertiesFor("gfx942", 0)});
}

TEST(TestIngestorDeviceKey, AnUnresolvedDeviceStillKeysDistinctlyFromAResolvedOne)
{
    const DeviceProperties unresolved;

    EXPECT_NE(DeviceKey{unresolved}, DeviceKey{propertiesFor("gfx942")});
}

TEST(TestIngestorDeviceKey, StdHashAgreesWithTheKeysOwnHash)
{
    const DeviceKey key{propertiesFor("gfx942")};

    EXPECT_EQ(std::hash<DeviceKey>{}(key), static_cast<size_t>(key.hash()));
}

/// The hash narrows; the fields decide. Each case forces the fold to agree and varies
/// exactly one field, so a comparison that dropped that field would serve a ranking
/// measured on one device for another. Varying the arch alone would not catch that:
/// `gcnArchName` is the field a regressed comparison is likeliest to keep.
class TestIngestorDeviceKeyCollision : public ::testing::TestWithParam<DeviceProperties>
{
protected:
    struct CollidingKey : DeviceKey
    {
        using DeviceKey::DeviceKey;

        // Force the narrowing half to agree, leaving only the field comparison.
        static CollidingKey with(DeviceProperties properties, uint64_t forcedHash)
        {
            CollidingKey key{std::move(properties)};
            key.forceHash(forcedHash);
            return key;
        }
    };
};

TEST_P(TestIngestorDeviceKeyCollision, EqualHashesWithADifferingFieldStillCompareUnequal)
{
    const auto baseline = CollidingKey::with(propertiesFor("gfx942"), 0xABCD);
    const auto variant = CollidingKey::with(GetParam(), 0xABCD);

    ASSERT_EQ(baseline.hash(), variant.hash()) << "the collision must actually be forced";
    EXPECT_NE(static_cast<const DeviceKey&>(baseline), static_cast<const DeviceKey&>(variant))
        << "a hash collision with differing properties must resolve to a miss";
}

INSTANTIATE_TEST_SUITE_P(,
                         TestIngestorDeviceKeyCollision,
                         ::testing::Values(
                             propertiesFor("gfx950"),
                             propertiesFor("gfx942", /*warpSize=*/32),
                             propertiesFor("gfx942", 64, /*computeUnits=*/228),
                             [] {
                                 auto p = propertiesFor("gfx942");
                                 p.clockRate = 2100000;
                                 return p;
                             }(),
                             [] {
                                 auto p = propertiesFor("gfx942");
                                 p.l2CacheSize = 4194304;
                                 return p;
                             }(),
                             [] {
                                 auto p = propertiesFor("gfx942");
                                 p.regsPerBlock = 32768;
                                 return p;
                             }(),
                             [] {
                                 auto p = propertiesFor("gfx942");
                                 p.xcdCount = 8;
                                 return p;
                             }(),
                             [] {
                                 auto p = propertiesFor("gfx942");
                                 p.physicalMultiProcessorCount = 304;
                                 return p;
                             }()),
                         [](const ::testing::TestParamInfo<DeviceProperties>& info) {
                             switch(info.index)
                             {
                             case 0:
                                 return "ByArch";
                             case 1:
                                 return "ByWarpSize";
                             case 2:
                                 return "ByComputeUnits";
                             case 3:
                                 return "ByClockRate";
                             case 4:
                                 return "ByL2CacheSize";
                             case 5:
                                 return "ByRegsPerBlock";
                             case 6:
                                 return "ByXcdCount";
                             default:
                                 return "ByPhysicalCuCount";
                             }
                         });

// ---- the $device.* vocabulary ------------------------------------------------------
//
// FeatureExtractor binds these names at scoring time and the benchmark recorder writes them
// as `device.*` corpus columns; the two must agree name for name.

TEST(TestIngestorDeviceVocabulary, EveryNameIsBoundExactlyOnce)
{
    auto properties = propertiesFor("gfx942", /*warpSize=*/64, /*computeUnits=*/38);
    properties.totalGlobalMem = 192ULL * 1024 * 1024 * 1024;
    properties.memoryBusWidth = 8192;
    properties.memoryClockRate = 2600000;
    properties.sharedMemPerBlock = std::size_t{64} * 1024;
    properties.clockRate = 2100000;
    properties.l2CacheSize = 4 * 1024 * 1024;
    properties.regsPerBlock = 32768;
    properties.xcdCount = 8;
    properties.physicalMultiProcessorCount = 304;

    std::set<std::string> names;
    std::map<std::string, int64_t> intValues;
    for(const auto& entry : deviceFeatureValues(properties))
    {
        EXPECT_TRUE(names.insert(entry.first).second)
            << entry.first << " is emitted twice; one of them silently wins";
        if(const auto* asInt = std::get_if<int64_t>(&entry.second))
        {
            intValues.emplace(entry.first, *asInt);
        }
    }

    // Both spellings of the CU count, because signatures exist against each.
    EXPECT_EQ(names.count("cu_count"), 1U);
    EXPECT_EQ(names.count("multi_processor_count"), 1U);
    // The fields that separate boards and partition modes of one arch.
    EXPECT_EQ(names.count("total_global_mem"), 1U);
    EXPECT_EQ(names.count("memory_bus_width"), 1U);
    EXPECT_EQ(names.count("memory_clock_rate"), 1U);
    EXPECT_EQ(names.count("peak_memory_bandwidth"), 1U);
    EXPECT_EQ(names.count("lds_size"), 1U);
    EXPECT_EQ(names.count("clock_rate"), 1U);
    EXPECT_EQ(names.count("l2_cache_size"), 1U);
    EXPECT_EQ(names.count("regs_per_block"), 1U);
    EXPECT_EQ(names.count("xcd_count"), 1U);
    EXPECT_EQ(names.count("physical_cu_count"), 1U);
    EXPECT_EQ(intValues.at("cu_count"), 38);
    EXPECT_EQ(intValues.at("lds_size"), 65536);
    EXPECT_EQ(intValues.at("clock_rate"), 2100000);
    EXPECT_EQ(intValues.at("l2_cache_size"), 4194304);
    EXPECT_EQ(intValues.at("regs_per_block"), 32768);
    EXPECT_EQ(intValues.at("xcd_count"), 8);
    EXPECT_EQ(intValues.at("physical_cu_count"), 304);
    // Never the arch: it selects which UHD runs, so a model splitting on it would be
    // splitting on the thing that chose it (RFC 0019 3.1).
    EXPECT_EQ(names.count("arch"), 0U);
    EXPECT_EQ(names.count("gcn_arch_name"), 0U);
}

TEST(TestIngestorDeviceVocabulary, PeakBandwidthIsDerivedFromClockAndWidth)
{
    auto properties = propertiesFor("gfx942");
    properties.memoryBusWidth = 8192;
    properties.memoryClockRate = 2600000; // kHz

    // 2 (DDR) * 2.6e9 Hz * 1024 bytes.
    EXPECT_DOUBLE_EQ(peakMemoryBandwidth(properties), 2.0 * 2600000.0 * 1000.0 * 1024.0);
}

TEST(TestIngestorDeviceVocabulary, PeakBandwidthIsZeroRatherThanWrongWhenUnresolved)
{
    // hipGetDeviceProperties leaves unknown fields 0; the derived value must stay 0
    // (unknown) whenever an input is.
    auto properties = propertiesFor("gfx942");
    EXPECT_DOUBLE_EQ(peakMemoryBandwidth(properties), 0.0);

    properties.memoryBusWidth = 8192;
    EXPECT_DOUBLE_EQ(peakMemoryBandwidth(properties), 0.0) << "clock still unresolved";
}
} // namespace
} // namespace hipdnn_plugin_sdk::ingestor::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
