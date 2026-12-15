// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>
#include <hipdnn_plugin_sdk/PluginVersionConstants.hpp>
#include <hipdnn_plugin_sdk/cache_api_version.h>
#include <hipdnn_plugin_sdk/engine_api_version.h>
#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
#include <hipdnn_plugin_sdk/heuristics/uhd/Sha256.hpp>
#endif
#include <hipdnn_plugin_sdk/version.h>

#include <gtest/gtest.h>

using namespace hipdnn_data_sdk::utilities;

TEST(TestVersion, ParsedSuccessfully)
{
    EXPECT_NO_THROW(Version(std::string_view{HIPDNN_PLUGIN_SDK_VERSION_STRING}));
}

TEST(TestVersion, PositiveVersion)
{
    Version version;
    ASSERT_NO_THROW(version = Version(std::string_view{HIPDNN_PLUGIN_SDK_VERSION_STRING}));

    EXPECT_GE(version.major, 0);
    EXPECT_GE(version.minor, 0);
    EXPECT_GE(version.patch, 0);
}

TEST(TestVersion, OverrideExecuteMinApiVersionParses)
{
    EXPECT_NO_THROW(Version{hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION});
    const Version v{hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION};
    EXPECT_EQ(v.major, 1);
    EXPECT_EQ(v.minor, 1);
    EXPECT_EQ(v.patch, 0);
}

TEST(TestVersion, BaselineVersionLessThanOverrideExecuteMinApiVersion)
{
    const Version baseline{hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE};
    const Version overrideMin{hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION};
    EXPECT_TRUE(baseline < overrideMin);
}

TEST(TestVersion, RaggedTensorMinApiVersionParses)
{
    EXPECT_NO_THROW(Version{hipdnn_plugin_sdk::K_RAGGED_TENSOR_MIN_API_VERSION});
    const Version v{hipdnn_plugin_sdk::K_RAGGED_TENSOR_MIN_API_VERSION};
    EXPECT_EQ(v.major, 1);
    EXPECT_EQ(v.minor, 3);
    EXPECT_EQ(v.patch, 0);
}

TEST(TestVersion, OverrideExecuteMinApiVersionLessThanRaggedTensorMinApiVersion)
{
    const Version overrideMin{hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION};
    const Version raggedMin{hipdnn_plugin_sdk::K_RAGGED_TENSOR_MIN_API_VERSION};
    EXPECT_TRUE(overrideMin < raggedMin);
}

TEST(TestVersion, TensorAlignmentMinApiVersionParses)
{
    EXPECT_NO_THROW(Version{hipdnn_plugin_sdk::K_TENSOR_ATTRIBUTE_ALIGNMENT_MIN_VERSION});
    const Version v{hipdnn_plugin_sdk::K_TENSOR_ATTRIBUTE_ALIGNMENT_MIN_VERSION};
    EXPECT_EQ(v.major, 1);
    EXPECT_EQ(v.minor, 3);
    EXPECT_EQ(v.patch, 0);
}

TEST(TestVersion, TensorAlignmentMinApiVersionEqualsRaggedTensorMinApiVersion)
{
    const Version alignmentMin{hipdnn_plugin_sdk::K_TENSOR_ATTRIBUTE_ALIGNMENT_MIN_VERSION};
    const Version raggedMin{hipdnn_plugin_sdk::K_RAGGED_TENSOR_MIN_API_VERSION};
    EXPECT_TRUE(alignmentMin == raggedMin);
}

TEST(TestVersion, OverrideExecuteMinApiVersionLessThanTensorAlignmentMinApiVersion)
{
    const Version overrideMin{hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION};
    const Version alignmentMin{hipdnn_plugin_sdk::K_TENSOR_ATTRIBUTE_ALIGNMENT_MIN_VERSION};
    EXPECT_TRUE(overrideMin < alignmentMin);
}

TEST(TestVersion, RaggedOffsetMultiplierMinApiVersionParses)
{
    EXPECT_NO_THROW(Version{hipdnn_plugin_sdk::K_RAGGED_OFFSET_MULTIPLIER_MIN_VERSION});
    const Version v{hipdnn_plugin_sdk::K_RAGGED_OFFSET_MULTIPLIER_MIN_VERSION};
    EXPECT_EQ(v.major, 1);
    EXPECT_EQ(v.minor, 4);
    EXPECT_EQ(v.patch, 0);
}

TEST(TestVersion, RaggedOffsetMultiplierMinApiVersionIsBelowMaxSupported)
{
    const Version multiplierMin{hipdnn_plugin_sdk::K_RAGGED_OFFSET_MULTIPLIER_MIN_VERSION};
    const Version maxSupported{hipdnn_plugin_sdk::K_MAX_SUPPORTED_API_VERSION};
    EXPECT_TRUE(multiplierMin < maxSupported);
}

TEST(TestVersion, CuSeqLenMinApiVersionParses)
{
    EXPECT_NO_THROW(Version{hipdnn_plugin_sdk::K_CU_SEQ_LEN_MIN_API_VERSION});
    const Version v{hipdnn_plugin_sdk::K_CU_SEQ_LEN_MIN_API_VERSION};
    EXPECT_EQ(v.major, 1);
    EXPECT_EQ(v.minor, 6);
    EXPECT_EQ(v.patch, 0);
}

// 1.5.0 is the UHD prediction entry points release and has no cu_seq_len support, so such
// plugins must still be rejected for a cu_seq_len graph.
TEST(TestVersion, CuSeqLenMinApiVersionIsAboveUhdApiVersion)
{
    const Version uhdApiVersion{std::string_view{"1.5.0"}};
    const Version cuSeqLenMin{hipdnn_plugin_sdk::K_CU_SEQ_LEN_MIN_API_VERSION};
    EXPECT_TRUE(uhdApiVersion < cuSeqLenMin);
}

// HIPDNN_ENGINE_API_VERSION is the newest engine API this SDK implements, so it must reach the
// highest graph-feature floor.
TEST(TestVersion, SdkEngineApiVersionReachesMaxSupportedFloor)
{
    const Version sdkVersion{std::string_view{HIPDNN_ENGINE_API_VERSION}};
    const Version maxSupported{hipdnn_plugin_sdk::K_MAX_SUPPORTED_API_VERSION};
    EXPECT_FALSE(sdkVersion < maxSupported);
}

TEST(TestVersion, MaxSupportedApiVersionIsOneSevenZero)
{
    const Version maxSupported{hipdnn_plugin_sdk::K_MAX_SUPPORTED_API_VERSION};
    const Version expected{1, 7, 0};
    EXPECT_EQ(maxSupported, expected);
}

TEST(TestVersion, CuSeqLenFloorWinsWithoutSdpaBwdExtensions)
{
    const Version cuSeqLenMin{1, 6, 0};
    EXPECT_EQ(hipdnn_plugin_sdk::computeMinimumEnginePluginApiVersion(
                  true, true, true, true, true, true, false),
              cuSeqLenMin);
    EXPECT_EQ(hipdnn_plugin_sdk::computeMinimumEnginePluginApiVersion(
                  false, false, false, false, false, true, false),
              cuSeqLenMin);
}

TEST(TestVersion, NoCuSeqLenLeavesFloorBelowCuSeqLenMinVersion)
{
    const Version cuSeqLenMin{1, 6, 0};
    EXPECT_LT(hipdnn_plugin_sdk::computeMinimumEnginePluginApiVersion(
                  true, true, true, true, true, false, false),
              cuSeqLenMin);
}

TEST(TestVersion, SdpaBwdExtensionsAloneRequireOneSevenZero)
{
    const Version sdpaBwdExtensionsMin{1, 7, 0};
    EXPECT_EQ(hipdnn_plugin_sdk::computeMinimumEnginePluginApiVersion(
                  false, false, false, false, false, false, true),
              sdpaBwdExtensionsMin);
}

TEST(TestVersion, SdpaBwdExtensionsFloorDominatesEveryOtherFeatureFloor)
{
    const Version sdpaBwdExtensionsMin{1, 7, 0};
    EXPECT_EQ(hipdnn_plugin_sdk::computeMinimumEnginePluginApiVersion(
                  true, true, true, true, true, true, true),
              sdpaBwdExtensionsMin);
}

TEST(TestVersion, RaggedTensorMinApiVersionLessThanRaggedOffsetMultiplierMinApiVersion)
{
    const Version raggedMin{hipdnn_plugin_sdk::K_RAGGED_TENSOR_MIN_API_VERSION};
    const Version multiplierMin{hipdnn_plugin_sdk::K_RAGGED_OFFSET_MULTIPLIER_MIN_VERSION};
    EXPECT_TRUE(raggedMin < multiplierMin);
}

// EnginePluginImpl.inl exports hipdnnPluginSetCacheCallbacks, introduced in engine API 1.8.0.
TEST(TestVersion, SdkEngineApiVersionIncludesPluginCacheCallbacks)
{
    const Version sdkVersion{std::string_view{HIPDNN_ENGINE_API_VERSION}};
    const Version cacheCallbacksVersion{1, 8, 0};
    EXPECT_GE(sdkVersion, cacheCallbacksVersion);
}

TEST(TestVersion, CachePluginApiVersionParsesAndMatchesMajorConstant)
{
    const Version cacheApiVersion{std::string_view{HIPDNN_CACHE_API_VERSION}};
    EXPECT_EQ(cacheApiVersion.major, HIPDNN_CACHE_API_VERSION_MAJOR);
    EXPECT_EQ(cacheApiVersion.minor, HIPDNN_CACHE_API_VERSION_MINOR);
    EXPECT_EQ(cacheApiVersion.patch, HIPDNN_CACHE_API_VERSION_PATCH);
}

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
TEST(TestVersion, DeprecatedUhdSha256ForwardsToDataSdkSha256Hex)
{
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const std::string input = "abc";
    const std::string expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    EXPECT_EQ(hipdnn_plugin_sdk::uhd::sha256(input), expected);
    EXPECT_EQ(hipdnn_plugin_sdk::uhd::sha256(reinterpret_cast<const uint8_t*>(input.data()),
                                             input.size()),
              expected);
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
}
#endif
