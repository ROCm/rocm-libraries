// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CacheConfig.hpp"

#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include <gtest/gtest.h>

#include <filesystem>
#include <random>
#include <string>

/// @file TestCacheConfig.cpp
/// @brief RFC 0026 §11.2: the cache's environment controls and their precedence.
namespace hipdnn_backend::cache
{
namespace
{

using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;

TEST(TestCacheConfig, SizesAcceptBinarySuffixes)
{
    EXPECT_EQ(parseCacheSize("1048576"), 1048576U);
    EXPECT_EQ(parseCacheSize("512K"), 512U << 10U);
    EXPECT_EQ(parseCacheSize("256m"), 256U << 20U);
    EXPECT_EQ(parseCacheSize(" 2GiB "), 2ULL << 30U);
    EXPECT_EQ(parseCacheSize("1T"), 1ULL << 40U);
}

TEST(TestCacheConfig, BadSizesAreIgnored)
{
    EXPECT_FALSE(parseCacheSize("").has_value());
    EXPECT_FALSE(parseCacheSize("0").has_value());
    EXPECT_FALSE(parseCacheSize("-5").has_value());
    EXPECT_FALSE(parseCacheSize("12X").has_value());
    EXPECT_FALSE(parseCacheSize("G").has_value());
    EXPECT_FALSE(parseCacheSize("99999999999999999999").has_value());
    EXPECT_FALSE(parseCacheSize("17179869184T").has_value()) << "overflows when shifted";
}

TEST(TestCacheConfig, NamespaceModesParseAndRejectMalformedItems)
{
    std::vector<std::string> rejected;
    const auto modes
        = parseNamespaceModes("selection=memory; plugins/*/code=local;bad;x=never;=off;", rejected);
    ASSERT_EQ(modes.size(), 2U);
    EXPECT_EQ(modes[0].first, "selection");
    EXPECT_EQ(modes[0].second, NamespaceMode::MEMORY);
    EXPECT_EQ(modes[1].first, "plugins/*/code");
    EXPECT_EQ(modes[1].second, NamespaceMode::LOCAL);
    EXPECT_EQ(rejected.size(), 3U);
}

TEST(TestCacheConfig, WildcardsMatchWholeComponentsAndTheLastPatternWins)
{
    CacheConfig config;
    config.namespaceModes = {{"plugins/*/code", NamespaceMode::MEMORY},
                             {"plugins/hip_kernel/code", NamespaceMode::OFF}};
    EXPECT_EQ(config.modeFor("plugins/other/code"), NamespaceMode::MEMORY);
    EXPECT_EQ(config.modeFor("plugins/hip_kernel/code"), NamespaceMode::OFF);
    EXPECT_EQ(config.modeFor("plugins/other/winners"), NamespaceMode::FULL);
    EXPECT_EQ(config.modeFor("plugins/a/b/code"), NamespaceMode::FULL) << "* spans one component";
}

TEST(TestCacheConfig, TheExactEngineCacheSwitchWinsForSelection)
{
    CacheConfig config;
    config.namespaceModes = {{"selection", NamespaceMode::FULL}};
    config.selectionDisabled = true;
    EXPECT_EQ(config.modeFor("selection"), NamespaceMode::OFF);
    EXPECT_EQ(config.modeFor("plugins/x/code"), NamespaceMode::FULL);
}

TEST(TestCacheConfig, TheEnvironmentIsReadOnEveryResolve)
{
    std::random_device device;
    const auto root = std::filesystem::temp_directory_path()
                      / ("hipdnn_config_test_root_" + std::to_string(device()));
    // The runner may export HIPDNN_DISABLE_CACHE; this test controls it.
    const ScopedEnvironmentVariableSetter noDisable("HIPDNN_DISABLE_CACHE", "");
    const ScopedEnvironmentVariableSetter dir("HIPDNN_CACHE_DIR", root.string());
    const ScopedEnvironmentVariableSetter size("HIPDNN_CACHE_MAX_SIZE", "64M");
    const ScopedEnvironmentVariableSetter modes("HIPDNN_CACHE_NAMESPACES", "selection=off");
    const ScopedEnvironmentVariableSetter salt("HIPDNN_CACHE_SALT", "s1");

    auto config = resolveCacheConfig();
    EXPECT_FALSE(config.persistenceDisabled);
    EXPECT_EQ(config.root, root);
    EXPECT_TRUE(config.explicitRoot);
    EXPECT_EQ(config.maxBytes, 64U << 20U);
    EXPECT_EQ(config.modeFor("selection"), NamespaceMode::OFF);
    EXPECT_EQ(config.salt, "s1");

    {
        const ScopedEnvironmentVariableSetter disabled("HIPDNN_DISABLE_CACHE", "1");
        config = resolveCacheConfig();
        EXPECT_TRUE(config.persistenceDisabled);
        EXPECT_TRUE(config.root.empty());
    }
    EXPECT_FALSE(std::filesystem::exists(root)) << "resolving the configuration created the root";
}

} // namespace
} // namespace hipdnn_backend::cache
