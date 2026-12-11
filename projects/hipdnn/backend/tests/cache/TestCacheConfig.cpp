// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CacheConfig.hpp"

#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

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

TEST(TestCacheConfig, L2SourceListsKeepTheirOrderAndSkipEmptyItems)
{
    EXPECT_EQ(parseL2SourceList(" /a ;; postgresql://h/db ;file:///c;"),
              (std::vector<std::string>{"file:///a", "postgresql://h/db", "file:///c"}));
    EXPECT_TRUE(parseL2SourceList("").empty());
    EXPECT_TRUE(parseL2SourceList(" ; ;").empty());
}

TEST(TestCacheConfig, ABarePathIsAFileSource)
{
    EXPECT_EQ(normalizeL2Source("/shared/cache"), "file:///shared/cache");
    EXPECT_EQ(normalizeL2Source("relative/dir"), "file://relative/dir");
    EXPECT_EQ(normalizeL2Source(R"(C:\cache)"), R"(file://C:\cache)");
    // Not a scheme: "://" after a path component.
    EXPECT_EQ(normalizeL2Source("/data/a://b"), "file:///data/a://b");
    EXPECT_EQ(normalizeL2Source("Postgresql://h/db"), "Postgresql://h/db");
    EXPECT_EQ(normalizeL2Source("  "), "");

    EXPECT_EQ(fileSourcePath("file:///shared/cache"), std::filesystem::path("/shared/cache"));
    EXPECT_FALSE(fileSourcePath("postgresql://h/db").has_value());
    EXPECT_FALSE(fileSourcePath("file://").has_value());
}

TEST(TestCacheConfig, TheSiteFileListsOneSourcePerLine)
{
    const std::string text = "# site cache\r\n"
                             "postgresql://cache.example/hipdnn\r\n"
                             "\n"
                             "   # indented comment\n"
                             "  /shared/site-cache  \n"
                             "file:///last";
    EXPECT_EQ(parseL2ConfFile(text),
              (std::vector<std::string>{"postgresql://cache.example/hipdnn",
                                        "file:///shared/site-cache",
                                        "file:///last"}));
}

TEST(TestCacheConfig, InstalledSourcesComeFromTheConfFileAndTheShippedDirectory)
{
    std::random_device device;
    const auto prefix = std::filesystem::temp_directory_path()
                        / ("hipdnn_config_test_prefix_" + std::to_string(device()));
    const std::vector<std::string> arches{"gfx90a"};

    // Nothing installed: no sources, and nothing created.
    auto sources = readInstalledL2Sources(prefix, arches);
    EXPECT_TRUE(sources.site.empty());
    EXPECT_TRUE(sources.shipped.empty());
    EXPECT_FALSE(std::filesystem::exists(prefix));

    std::filesystem::create_directories(prefix / "etc" / "hipdnn");
    std::filesystem::create_directories(prefix / "share" / "hipdnn" / "cache" / "gfx90a");
    {
        std::ofstream conf(prefix / "etc" / "hipdnn" / "cache-l2.conf");
        conf << "/site/one\npostgresql://site/two\n";
    }
    sources = readInstalledL2Sources(prefix, arches);
    EXPECT_EQ(sources.site,
              (std::vector<std::string>{"file:///site/one", "postgresql://site/two"}));
    ASSERT_EQ(sources.shipped.size(), 1U);
    EXPECT_EQ(fileSourcePath(sources.shipped[0]), prefix / "share" / "hipdnn" / "cache" / "gfx90a");

    std::error_code ignored;
    std::filesystem::remove_all(prefix, ignored);
}

TEST(TestCacheConfig, ShippedSourcesAreTheDirectoriesOfTheGivenArches)
{
    std::random_device device;
    const auto prefix = std::filesystem::temp_directory_path()
                        / ("hipdnn_config_test_prefix_" + std::to_string(device()));
    const auto shipped = prefix / "share" / "hipdnn" / "cache";
    std::filesystem::create_directories(shipped / "gfx90a");
    std::filesystem::create_directories(shipped / "gfx942");
    const auto pathsOf = [](const InstalledL2Sources& sources) {
        std::vector<std::filesystem::path> paths;
        for(const auto& url : sources.shipped)
        {
            paths.push_back(fileSourcePath(url).value_or(std::filesystem::path()));
        }
        return paths;
    };

    // Only the directory of each given arch; a feature suffix names the base arch's directory.
    EXPECT_EQ(pathsOf(readInstalledL2Sources(prefix, {"gfx942:sramecc+:xnack-"})),
              (std::vector<std::filesystem::path>{shipped / "gfx942"}));
    EXPECT_EQ(pathsOf(readInstalledL2Sources(prefix, {"gfx90a"})),
              (std::vector<std::filesystem::path>{shipped / "gfx90a"}));

    // Several devices: in device order, each arch once, and an arch with no directory adds
    // nothing.
    EXPECT_EQ(pathsOf(readInstalledL2Sources(
                  prefix, {"gfx942:sramecc+:xnack-", "gfx1100", "gfx90a:xnack+", "gfx942"})),
              (std::vector<std::filesystem::path>{shipped / "gfx942", shipped / "gfx90a"}));

    // No device, or an arch that is not a plain name: no shipped source, not even the root.
    EXPECT_TRUE(readInstalledL2Sources(prefix, {}).shipped.empty());
    EXPECT_TRUE(
        readInstalledL2Sources(prefix, {"", "../gfx942", ".", "gfx942/.."}).shipped.empty());

    std::error_code ignored;
    std::filesystem::remove_all(prefix, ignored);
}

TEST(TestCacheConfig, L2SourcesAndDefaultsComeFromTheEnvironment)
{
    {
        const ScopedEnvironmentVariableSetter l2("HIPDNN_CACHE_L2", "/one;postgresql://h/db");
        const ScopedEnvironmentVariableSetter defaults("HIPDNN_CACHE_L2_DEFAULTS", "0");
        const auto config = resolveCacheConfig();
        EXPECT_EQ(config.l2Sources, (std::vector<std::string>{"file:///one", "postgresql://h/db"}));
        EXPECT_FALSE(config.l2Defaults);
        EXPECT_TRUE(config.l2SiteSources.empty());
        EXPECT_TRUE(config.l2ShippedSources.empty());
    }
    const ScopedEnvironmentVariableSetter l2("HIPDNN_CACHE_L2", "");
    const ScopedEnvironmentVariableSetter defaults("HIPDNN_CACHE_L2_DEFAULTS", "");
    const auto config = resolveCacheConfig();
    EXPECT_TRUE(config.l2Sources.empty());
    EXPECT_TRUE(config.l2Defaults);
}

TEST(TestCacheConfig, WriterModesParseAndAnythingElseIsOff)
{
    EXPECT_EQ(parseL2WriterMode(""), L2WriterMode::OFF);
    EXPECT_EQ(parseL2WriterMode("off"), L2WriterMode::OFF);
    EXPECT_EQ(parseL2WriterMode(" This-Process "), L2WriterMode::THIS_PROCESS);
    EXPECT_EQ(parseL2WriterMode("ALL"), L2WriterMode::ALL);
    EXPECT_FALSE(parseL2WriterMode("rank0").has_value());

    {
        const ScopedEnvironmentVariableSetter writer("HIPDNN_CACHE_L2_WRITER", "this-process");
        EXPECT_EQ(resolveCacheConfig().l2Writer, L2WriterMode::THIS_PROCESS);
    }
    const ScopedEnvironmentVariableSetter writer("HIPDNN_CACHE_L2_WRITER", "sometimes");
    const auto config = resolveCacheConfig();
    EXPECT_EQ(config.l2Writer, L2WriterMode::OFF);
    EXPECT_EQ(config.l2WriterUnrecognized, "sometimes");
}

TEST(TestCacheConfig, RedactsPasswordsAndSecretQueryParameters)
{
    EXPECT_EQ(redactStoreUrl("postgresql://user:s3cr3t@db.example:5432/cache"),
              "postgresql://user:***@db.example:5432/cache");
    EXPECT_EQ(redactStoreUrl("https://s3.example/bucket?X-Amz-Signature=abcdef&foo=bar"),
              "https://s3.example/bucket?X-Amz-Signature=***&foo=bar");
    EXPECT_EQ(redactStoreUrl("redis://cache.example/0?token=xyz123"),
              "redis://cache.example/0?token=***");
}

} // namespace
} // namespace hipdnn_backend::cache
