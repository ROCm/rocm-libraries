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

TEST(TestCacheConfig, PercentagesRunFromZeroToNinetyNine)
{
    EXPECT_EQ(parseCachePercent("0"), 0U);
    EXPECT_EQ(parseCachePercent(" 15 "), 15U);
    EXPECT_EQ(parseCachePercent("15%"), 15U);
    EXPECT_FALSE(parseCachePercent("100").has_value()) << "a full floor would stop every write";
    EXPECT_FALSE(parseCachePercent("-1").has_value());
    EXPECT_FALSE(parseCachePercent("1.5").has_value());
    EXPECT_FALSE(parseCachePercent("%").has_value());
    EXPECT_FALSE(parseCachePercent("").has_value());
}

TEST(TestCacheConfig, EveryLimitIsReadFromTheEnvironment)
{
    const ScopedEnvironmentVariableSetter l0Size("HIPDNN_CACHE_L0_MAX_SIZE", "0");
    const ScopedEnvironmentVariableSetter l0Entries("HIPDNN_CACHE_L0_MAX_ENTRIES", "512");
    const ScopedEnvironmentVariableSetter pinnedSize("HIPDNN_CACHE_MAX_PINNED_SIZE", "32M");
    const ScopedEnvironmentVariableSetter pinnedEntries("HIPDNN_CACHE_MAX_PINNED_ENTRIES", "0");
    const ScopedEnvironmentVariableSetter recordSize("HIPDNN_CACHE_MAX_RECORD_ENTRY_SIZE", "2M");
    const ScopedEnvironmentVariableSetter codeSize("HIPDNN_CACHE_MAX_CODE_ENTRY_SIZE", "32M");
    const ScopedEnvironmentVariableSetter freeFloor("HIPDNN_CACHE_MIN_FREE_PERCENT", "5");

    const auto config = resolveCacheConfig();
    EXPECT_EQ(config.l0MaxBytes, 0U) << "zero keeps nothing in L0";
    EXPECT_EQ(config.l0MaxEntries, 512U);
    EXPECT_EQ(config.pinnedMaxBytes, 32U << 20U);
    EXPECT_FALSE(config.pinnedMaxEntries.has_value()) << "zero is ignored outside L0";
    EXPECT_EQ(config.maxRecordEntryBytes, 2U << 20U);
    EXPECT_EQ(config.maxCodeEntryBytes, 32U << 20U);
    EXPECT_EQ(config.minFreePercent, 5U);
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

TEST(TestCacheConfig, ProgrammaticTildeStoreUrlWhitespaceAndEnvOverridePrecedence)
{
    struct ResetProgrammatic
    {
        ~ResetProgrammatic()
        {
            setProgrammaticCacheConfig(ProgrammaticCacheConfig{}, false);
        }
    } const resetGuard;

    std::random_device device;
    const auto fakeHome
        = std::filesystem::temp_directory_path() / ("hipdnn_cfg_home_" + std::to_string(device()));
    const auto progFallback
        = std::filesystem::temp_directory_path() / ("hipdnn_cfg_prog_" + std::to_string(device()));
    const auto wsDir
        = std::filesystem::temp_directory_path() / ("hipdnn_cfg_ws_" + std::to_string(device()));

#if defined(_WIN32)
    const ScopedEnvironmentVariableSetter setHome("USERPROFILE", fakeHome.string());
#else
    const ScopedEnvironmentVariableSetter setHome("HOME", fakeHome.string());
#endif
    const ScopedEnvironmentVariableSetter noDisable("HIPDNN_DISABLE_CACHE", "");
    const ScopedEnvironmentVariableSetter noStoreUrl("HIPDNN_CACHE_STORE_URL", "");
    const ScopedEnvironmentVariableSetter noDir("HIPDNN_CACHE_DIR", "");
    const ScopedEnvironmentVariableSetter noMaxSize("HIPDNN_CACHE_MAX_SIZE", "");
    const ScopedEnvironmentVariableSetter noMaxEntries("HIPDNN_CACHE_MAX_ENTRIES", "");
    const ScopedEnvironmentVariableSetter noModes("HIPDNN_CACHE_NAMESPACES", "");
    const ScopedEnvironmentVariableSetter noExact("HIPDNN_DISABLE_EXACT_ENGINE_CACHE", "");
    const ScopedEnvironmentVariableSetter noSharedL1("HIPDNN_CACHE_SHARED_L1", "");
    const ScopedEnvironmentVariableSetter noSalt("HIPDNN_CACHE_SALT", "");
    const ScopedEnvironmentVariableSetter noL0Size("HIPDNN_CACHE_L0_MAX_SIZE", "");
    const ScopedEnvironmentVariableSetter noL0Entries("HIPDNN_CACHE_L0_MAX_ENTRIES", "");
    const ScopedEnvironmentVariableSetter noPinnedSize("HIPDNN_CACHE_MAX_PINNED_SIZE", "");
    const ScopedEnvironmentVariableSetter noPinnedEntries("HIPDNN_CACHE_MAX_PINNED_ENTRIES", "");
    const ScopedEnvironmentVariableSetter noRecordSize("HIPDNN_CACHE_MAX_RECORD_ENTRY_SIZE", "");
    const ScopedEnvironmentVariableSetter noCodeSize("HIPDNN_CACHE_MAX_CODE_ENTRY_SIZE", "");
    const ScopedEnvironmentVariableSetter noFreeFloor("HIPDNN_CACHE_MIN_FREE_PERCENT", "");

    EXPECT_FALSE(isCacheConfigOverriddenByEnv());

    ProgrammaticCacheConfig prog;
    prog.storeUrl = "~/tilde_cache";
    setProgrammaticCacheConfig(prog, false);
    EXPECT_EQ(resolveCacheConfig().root, fakeHome / "tilde_cache");

    prog.storeUrl = "file://~/tilde_url_cache";
    setProgrammaticCacheConfig(prog, false);
    EXPECT_EQ(resolveCacheConfig().root, fakeHome / "tilde_url_cache");

    prog.storeUrl = "~hipdnn_no_such_user/cache";
    setProgrammaticCacheConfig(prog, false);
    EXPECT_TRUE(resolveCacheConfig().root.empty());

    // Unexpandable HIPDNN_CACHE_DIR must disable persistence rather than falling back to prog.
    prog.storeUrl = progFallback.u8string();
    setProgrammaticCacheConfig(prog, false);
    {
        const ScopedEnvironmentVariableSetter badDir("HIPDNN_CACHE_DIR",
                                                     "~hipdnn_no_such_user/cache");
        EXPECT_TRUE(isCacheConfigOverriddenByEnv());
        EXPECT_TRUE(resolveCacheConfig().root.empty());
    }

    // Surrounding whitespace on HIPDNN_CACHE_STORE_URL is trimmed; whitespace-only is unset.
    {
        const ScopedEnvironmentVariableSetter blankUrl("HIPDNN_CACHE_STORE_URL", "   ");
        EXPECT_FALSE(isCacheConfigOverriddenByEnv());
        EXPECT_EQ(resolveCacheConfig().root, progFallback);
    }
    {
        const ScopedEnvironmentVariableSetter paddedUrl("HIPDNN_CACHE_STORE_URL",
                                                        "  file://" + wsDir.u8string() + "  ");
        EXPECT_TRUE(isCacheConfigOverriddenByEnv());
        EXPECT_EQ(resolveCacheConfig().root, wsDir);
    }

    // Namespace modes, exact-cache disable, shared-L1, and salt each count as env overrides.
    {
        const ScopedEnvironmentVariableSetter modes("HIPDNN_CACHE_NAMESPACES",
                                                    "plugins/*/code=off");
        EXPECT_TRUE(isCacheConfigOverriddenByEnv());
    }
    {
        const ScopedEnvironmentVariableSetter salt("HIPDNN_CACHE_SALT", "tenant_a");
        EXPECT_TRUE(isCacheConfigOverriddenByEnv());
    }
    // So does every size limit, including a zero L0 cap and a zero free-space floor.
    {
        const ScopedEnvironmentVariableSetter l0Size("HIPDNN_CACHE_L0_MAX_SIZE", "0");
        EXPECT_TRUE(isCacheConfigOverriddenByEnv());
    }
    {
        const ScopedEnvironmentVariableSetter freeFloor("HIPDNN_CACHE_MIN_FREE_PERCENT", "0");
        EXPECT_TRUE(isCacheConfigOverriddenByEnv());
    }
    {
        const ScopedEnvironmentVariableSetter pinnedSize("HIPDNN_CACHE_MAX_PINNED_SIZE", "16M");
        EXPECT_TRUE(isCacheConfigOverriddenByEnv());
    }

    // RFC 0026 §11.2: HIPDNN_CACHE_DIR and HIPDNN_CACHE_STORE_URL override programmatic
    // persistenceDisabled = true, falsy HIPDNN_DISABLE_CACHE values ("0", "disabled") leave it
    // untouched, and HIPDNN_DISABLE_CACHE=1 ranks above everything.
    ProgrammaticCacheConfig disabledProg;
    disabledProg.persistenceDisabled = true;
    disabledProg.storeUrl = progFallback.u8string();
    setProgrammaticCacheConfig(disabledProg, false);
    EXPECT_TRUE(resolveCacheConfig().persistenceDisabled);
    EXPECT_FALSE(isCacheConfigOverriddenByEnv());
    {
        const ScopedEnvironmentVariableSetter envDir("HIPDNN_CACHE_DIR", wsDir.u8string());
        const auto cfg = resolveCacheConfig();
        EXPECT_FALSE(cfg.persistenceDisabled);
        EXPECT_EQ(cfg.root, wsDir);
        EXPECT_TRUE(isCacheConfigOverriddenByEnv());
    }
    {
        const auto wsStr = wsDir.u8string();
        const auto localhostUrl = std::string("file://localhost")
                                  + (!wsStr.empty() && wsStr.front() == '/' ? "" : "/") + wsStr;
        const ScopedEnvironmentVariableSetter envUrl("HIPDNN_CACHE_STORE_URL", localhostUrl);
        const auto cfg = resolveCacheConfig();
        EXPECT_FALSE(cfg.persistenceDisabled);
        EXPECT_EQ(cfg.root, wsDir);
        EXPECT_TRUE(isCacheConfigOverriddenByEnv());
    }
    for(const char* falsy : {"0", "disabled"})
    {
        const ScopedEnvironmentVariableSetter envFalsy("HIPDNN_DISABLE_CACHE", falsy);
        const auto cfg = resolveCacheConfig();
        EXPECT_TRUE(cfg.persistenceDisabled) << falsy;
        EXPECT_TRUE(cfg.root.empty()) << falsy;
        EXPECT_FALSE(isCacheConfigOverriddenByEnv()) << falsy;
    }
    {
        const ScopedEnvironmentVariableSetter envDir("HIPDNN_CACHE_DIR", wsDir.u8string());
        const ScopedEnvironmentVariableSetter envKill("HIPDNN_DISABLE_CACHE", "1");
        const auto cfg = resolveCacheConfig();
        EXPECT_TRUE(cfg.persistenceDisabled);
        EXPECT_TRUE(isCacheConfigOverriddenByEnv());
    }

#if !defined(_WIN32)
    // Non-localhost authority in file:// URL is rejected rather than treated as relative.
    bool badAuthority = false;
    const auto remoteFile = parseFileStoreUrl("file://remotehost/tmp/cache", &badAuthority);
    ASSERT_TRUE(remoteFile.has_value());
    EXPECT_TRUE(remoteFile->empty());
    EXPECT_TRUE(badAuthority);
#endif
    setProgrammaticCacheConfig(ProgrammaticCacheConfig{}, false);
}

TEST(TestCacheConfig, RedactStoreUrlPreservesQueryAtSignsAndRedactsComplexSecrets)
{
    EXPECT_EQ(redactStoreUrl("postgresql://db.example.com:5432/hipdnn?user=svc@corp.local"),
              "postgresql://db.example.com:5432/hipdnn?user=svc@corp.local");
    EXPECT_EQ(redactStoreUrl("postgresql://db.example.com:5432?user=svc@corp.local"),
              "postgresql://db.example.com:5432?user=svc@corp.local");
    EXPECT_EQ(redactStoreUrl("postgresql://[::1]:5432?user=svc@corp.local"),
              "postgresql://[::1]:5432?user=svc@corp.local");
    EXPECT_EQ(redactStoreUrl("postgresql://alice:secret@db.example.com?user=svc@corp.local"),
              "postgresql://alice:***@db.example.com?user=svc@corp.local");
    EXPECT_EQ(redactStoreUrl("postgresql://alice:p@ssword@db.example.com:5432/hipdnn"),
              "postgresql://alice:***@db.example.com:5432/hipdnn");
    EXPECT_EQ(redactStoreUrl("postgresql://alice:top%3F%23%2Fsecret@db.example.com:5432/hipdnn"),
              "postgresql://alice:***@db.example.com:5432/hipdnn");
    EXPECT_EQ(
        redactStoreUrl("postgresql://db.example.com/hipdnn?password=\"ab\\\"cd\"&sslmode=require"),
        "postgresql://db.example.com/hipdnn?password=***&sslmode=require");
    EXPECT_EQ(redactStoreUrl("postgresql://db.example.com/hipdnn?token='xy\\'zw'"),
              "postgresql://db.example.com/hipdnn?token=***");
}

TEST(TestCacheConfig, RedactStoreUrlDecodesOnlySecretParameterNames)
{
    EXPECT_EQ(redactStoreUrl("postgresql://alice:p%40ss@[::1]:5432/db?pass%77ord=secret"
                             "&user=svc@corp.local;ACCESS%5fTOKEN=abc%26def%3Dghi"
                             "&X%2DAMZ%2dSiGnaTure=xyz&sslmode=require#section"),
              "postgresql://alice:***@[::1]:5432/db?pass%77ord=***"
              "&user=svc@corp.local;ACCESS%5fTOKEN=***"
              "&X%2DAMZ%2dSiGnaTure=***&sslmode=require#section");
    EXPECT_EQ(redactStoreUrl("s://host?%50%41%53%53%57%44=p&%54OK%45N=t;api%5Fkey=k"
                             "&s%65cret=s&Signat%75re=sig&ToKeN=again#part"),
              "s://host?%50%41%53%53%57%44=***&%54OK%45N=***;api%5Fkey=***"
              "&s%65cret=***&Signat%75re=***&ToKeN=***#part");
    const std::string safe = "s://host/path?mytoken=public&%75ser=a%26b%3Dc&token%5Ftype=bearer"
                             "&bad%2=kept&%zz=kept#svc@corp.local";
    EXPECT_EQ(redactStoreUrl(safe), safe);
}

TEST(TestCacheConfig, RedactStoreUrlHidesEntireSecretValues)
{
    EXPECT_EQ(redactStoreUrl("s://host?password=one two;three%26four&user=alice"
                             "&TOKEN='a\\'b&c;d#e'tail=more&sslmode=require"),
              "s://host?password=***&user=alice&TOKEN=***&sslmode=require");
    EXPECT_EQ(redactStoreUrl("s://host?%61pi_key=\"head\\\"&body\" suffix;mode=ro&secret=&n=2"),
              "s://host?%61pi_key=***;mode=ro&secret=***&n=2");
    EXPECT_EQ(redactStoreUrl("s://host?user=svc&token='unterminated&still=private"),
              "s://host?user=svc&token=***");
    EXPECT_EQ(redactStoreUrl("s://host?pass%77ord=don't&token='a&b'&user=svc@corp.local"),
              "s://host?pass%77ord=***&token=***&user=svc@corp.local");
    EXPECT_EQ(redactStoreUrl("host=db PASS%57ORD = 'two words' user=svc token = YWJjZA== mode=ro"),
              "host=db PASS%57ORD=*** user=svc token=*** mode=ro");
}

} // namespace
} // namespace hipdnn_backend::cache
