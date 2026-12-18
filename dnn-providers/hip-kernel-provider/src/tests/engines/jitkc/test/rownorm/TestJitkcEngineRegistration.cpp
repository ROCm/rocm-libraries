// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>

#include "TestDescriptorRoot.hpp"
#include "core/ApplicabilityManager.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/JitkcEnginePacks.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"

/**
 * @file TestJitkcEngineRegistration.cpp
 * @brief The generic jitkc engine registration, proven with the test-only engine test:rownorm
 *        (hkp_engine.cmake beside this file): its pack reaches the pack table, its order rule
 *        runs before the provider's own rules, its symbols register, and the catalog its
 *        hkp_jitkc_engine() call declared is packed with descriptors naming those symbols.
 *
 * Every name is spelled as a literal here, so editing the pack cannot make these pass.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

constexpr std::string_view ENGINE = "test:rownorm";
constexpr std::string_view DISPATCH = "test.rownorm.dispatch";

const JitkcEnginePack* findTestPack()
{
    const auto& packs = jitkcEnginePacks();
    const auto it = std::find_if(packs.begin(), packs.end(), [](const JitkcEnginePack& p) {
        return p.pack.label == ENGINE;
    });
    return it == packs.end() ? nullptr : &*it;
}

TEST(TestJitkcEngineRegistration, TheTestEnginesPackIsInThePackTable)
{
    const auto* pack = findTestPack();
    ASSERT_NE(pack, nullptr) << "no jitkc pack labelled " << ENGINE;
    EXPECT_EQ(pack->dispatchSymbols, std::vector<std::string_view>{DISPATCH});
    ASSERT_NE(pack->pack.registerSymbols, nullptr);
    EXPECT_NE(pack->pack.resetModuleCache, nullptr);

    const auto& table = ingestorPacks();
    const auto rows = std::count_if(
        table.begin(), table.end(), [](const IngestorPack& p) { return p.label == ENGINE; });
    EXPECT_EQ(rows, 1);
    // The jitkc packs follow the provider's own rows, in pack-name order.
    const auto& packs = jitkcEnginePacks();
    ASSERT_GE(table.size(), packs.size());
    for(size_t i = 0; i < packs.size(); ++i)
    {
        EXPECT_EQ(table[table.size() - packs.size() + i].label, packs[i].pack.label);
    }
    EXPECT_TRUE(std::is_sorted(
        packs.begin(), packs.end(), [](const JitkcEnginePack& a, const JitkcEnginePack& b) {
            return a.pack.label < b.pack.label;
        }));
}

TEST(TestJitkcEngineRegistration, ItsOrderRuleRunsBeforeTheProvidersRules)
{
    const auto& rules = engineOrderRules();
    const auto rule = std::find_if(rules.begin(), rules.end(), [](const EngineOrderRule& r) {
        return r.preferred == "hipkernel:RmsNormFwd" && r.other == ENGINE;
    });
    ASSERT_NE(rule, rules.end()) << "the test engine's order rule is not applied";
    const auto table = std::find_if(rules.begin(), rules.end(), [](const EngineOrderRule& r) {
        return r.preferred == ENGINE_ORDER_RULES.front().preferred
               && r.other == ENGINE_ORDER_RULES.front().other;
    });
    ASSERT_NE(table, rules.end());
    EXPECT_LT(rule, table);
    EXPECT_EQ(static_cast<size_t>(rules.end() - table), ENGINE_ORDER_RULES.size());

    const auto id
        = [](std::string_view name) { return hipdnn_data_sdk::utilities::engineNameToId(name); };
    std::vector<int64_t> ids{0x41, id(ENGINE), 0x42, id("hipkernel:RmsNormFwd")};
    core::applyEngineOrderRules(ids);
    EXPECT_EQ(ids, (std::vector<int64_t>{0x41, id("hipkernel:RmsNormFwd"), id(ENGINE), 0x42}));
}

TEST(TestJitkcEngineRegistration, ItsSymbolsRegister)
{
    registerNativeIngestorSymbols();
    EXPECT_NE(
        hipdnn_plugin_sdk::ingestor::DispatchRegistry<Handle>::tryResolve(std::string(DISPATCH)),
        nullptr);
}

// The engine test definitions hkp_jitkc_engine_test_definitions() derives from the
// registration: the directory of this engine's hkp_engine.cmake and the engine tree root.
TEST(TestJitkcEngineRegistration, ItsEngineTestDefinitionsNameItsDirectory)
{
#if !defined(HKP_JITKC_ENGINE_DIR_ROWNORM) || !defined(HKP_JITKC_ENGINES_DIR)
    GTEST_FAIL() << "HKP_JITKC_ENGINE_DIR_ROWNORM or HKP_JITKC_ENGINES_DIR is not defined";
#else
    const std::filesystem::path dir = HKP_JITKC_ENGINE_DIR_ROWNORM;
    EXPECT_EQ(dir.filename(), "rownorm");
    EXPECT_EQ(dir.parent_path().filename(), "test");
    const std::filesystem::path root = HKP_JITKC_ENGINES_DIR;
    EXPECT_EQ(root.filename(), "jitkc");
    EXPECT_EQ(root.parent_path().filename(), "engines");
#endif
}

#ifdef HIPKERNELPROVIDER_JITKC_FIXTURES_RELDIR
// The catalog hkp_jitkc_engine() declared, packed into the jitkc_fixtures test root for every
// arch the fixture compiled for: its engine and dispatch descriptors name the pack's engine and
// dispatch symbol, so the descriptors and the host code agree.
TEST(TestJitkcEngineRegistration, ItsPackedDescriptorsNameThePacksSymbols)
{
#ifndef HKP_JITKC_AOT_ARCHS_ROWNORM
    GTEST_FAIL() << "HKP_JITKC_AOT_ARCHS_ROWNORM is not defined beside the fixture root";
#else
    const std::string archs = HKP_JITKC_AOT_ARCHS_ROWNORM;
    ASSERT_FALSE(archs.empty()) << "the fixture root is packed, but rownorm compiled for no arch";
    const auto root = testing::descriptorSetRoot(HIPKERNELPROVIDER_JITKC_FIXTURES_RELDIR);
    size_t start = 0;
    while(start <= archs.size())
    {
        const size_t comma = std::min(archs.find(',', start), archs.size());
        const std::string arch = archs.substr(start, comma - start);
        start = comma + 1;
        SCOPED_TRACE(arch);
        std::filesystem::path ued;
        std::filesystem::path udd;
        for(const auto& entry : std::filesystem::recursive_directory_iterator(root / arch))
        {
            if(entry.path().filename() == "rownorm.ued.json")
            {
                ued = entry.path();
            }
            else if(entry.path().filename() == "rownorm.udd.json")
            {
                udd = entry.path();
            }
        }
        ASSERT_FALSE(ued.empty()) << "no packed rownorm.ued.json under " << (root / arch);
        ASSERT_FALSE(udd.empty()) << "no packed rownorm.udd.json under " << (root / arch);
        EXPECT_EQ(nlohmann::json::parse(std::ifstream(ued)).at("name").get<std::string>(), ENGINE);
        EXPECT_EQ(
            nlohmann::json::parse(std::ifstream(udd)).at("dispatch_symbol").get<std::string>(),
            DISPATCH);
    }
#endif
}
#endif // HIPKERNELPROVIDER_JITKC_FIXTURES_RELDIR

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
