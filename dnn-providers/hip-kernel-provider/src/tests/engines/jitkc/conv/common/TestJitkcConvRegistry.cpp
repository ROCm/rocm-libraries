// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"

/**
 * @file TestJitkcConvRegistry.cpp
 * @brief The jitkc convolution registry, driven by whatever engines this build registers: each
 *        is listed once under a `jitkc:conv_` name, the provider applies its order rules, every
 *        engine ranks after each engine its spec names and ahead of its direction's coverage
 *        floor. Engine-specific order checks live in each engine's own test file.
 */
namespace
{

namespace engines = hip_kernel_provider::kernel_ingestor_engine;
namespace jitkc_conv = hip_kernel_provider::kernel_ingestor_engine::jitkc_conv;

int64_t idOf(std::string_view engine)
{
    return hipdnn_data_sdk::utilities::engineNameToId(engine);
}

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

/// Every registered engine and every engine a spec names, in a list where each engine that must
/// come first is listed after the one it must precede, with bystanders between.
std::vector<int64_t> everyEngineInTheWrongOrder()
{
    std::vector<int64_t> ids;
    const auto add = [&ids](int64_t id) {
        if(std::find(ids.begin(), ids.end(), id) == ids.end())
        {
            ids.push_back(id);
        }
    };
    for(const auto& entry : jitkc_conv::engines())
    {
        if(entry.coverageFloor)
        {
            add(idOf(entry.engine));
        }
    }
    add(0x41);
    for(const auto& entry : jitkc_conv::engines())
    {
        add(idOf(entry.engine));
    }
    add(0x42);
    for(const auto& entry : jitkc_conv::engines())
    {
        for(const auto other : entry.orderAfter)
        {
            add(idOf(other));
        }
    }
    return ids;
}

TEST(TestJitkcConvRegistry, ListsEachEngineOnceUnderAJitkcConvName)
{
    ASSERT_FALSE(jitkc_conv::engines().empty());
    std::set<std::string_view> names;
    for(const auto& entry : jitkc_conv::engines())
    {
        EXPECT_EQ(entry.engine.substr(0, 11), "jitkc:conv_") << entry.engine;
        EXPECT_TRUE(names.insert(entry.engine).second) << entry.engine << " is listed twice";
        EXPECT_NE(entry.registerSymbols, nullptr) << entry.engine;
    }
}

// The registry's rules reach the provider through the jitkc:conv pack (common/JitkcConvPack.cpp):
// engineOrderRules() applies the jitkc packs' rules, in pack-label order, before its own table, and
// jitkc:conv's label sorts first, so they are its first rules, in the registry's order, and the
// table's rules are its last.
TEST(TestJitkcConvRegistry, TheProviderAppliesTheRegistrysRulesBeforeItsOwn)
{
    const auto& all = engines::engineOrderRules();
    const auto& own = engines::ENGINE_ORDER_RULES;
    const auto& conv = jitkc_conv::engineOrderRules();
    ASSERT_GE(all.size(), own.size() + conv.size());
    for(size_t i = 0; i < conv.size(); ++i)
    {
        EXPECT_EQ(all.at(i).preferred, conv.at(i).preferred) << i;
        EXPECT_EQ(all.at(i).other, conv.at(i).other) << i;
        EXPECT_EQ(all.at(i).appliesTo, conv.at(i).appliesTo) << i;
    }
    const size_t first = all.size() - own.size();
    for(size_t i = 0; i < own.size(); ++i)
    {
        EXPECT_EQ(all.at(first + i).preferred, own.at(i).preferred) << i;
        EXPECT_EQ(all.at(first + i).other, own.at(i).other) << i;
    }
}

TEST(TestJitkcConvRegistry, EveryEngineRanksAfterTheEnginesItsSpecNames)
{
    auto ids = everyEngineInTheWrongOrder();
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    for(const auto& entry : jitkc_conv::engines())
    {
        for(const auto other : entry.orderAfter)
        {
            EXPECT_LT(position(ids, idOf(other)), position(ids, idOf(entry.engine)))
                << other << " before " << entry.engine;
        }
    }
}

TEST(TestJitkcConvRegistry, EveryEngineRanksAheadOfTheCoverageFloorOfItsDirection)
{
    auto ids = everyEngineInTheWrongOrder();
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    for(const auto& floor : jitkc_conv::engines())
    {
        if(!floor.coverageFloor)
        {
            continue;
        }
        for(const auto& entry : jitkc_conv::engines())
        {
            if(!entry.coverageFloor && entry.direction == floor.direction)
            {
                EXPECT_LT(position(ids, idOf(entry.engine)), position(ids, idOf(floor.engine)))
                    << entry.engine << " before " << floor.engine;
            }
        }
    }
}

// The naive engines are named as literals: each is registered, and each is its direction's floor.
TEST(TestJitkcConvRegistry, TheNaiveEnginesAreTheFloorOfTheirDirections)
{
    const std::set<std::string_view> naive{
        "jitkc:conv_naive_fwd", "jitkc:conv_naive_bwd", "jitkc:conv_naive_wrw"};
    std::set<std::string_view> found;
    for(const auto& entry : jitkc_conv::engines())
    {
        if(naive.count(entry.engine) != 0)
        {
            EXPECT_TRUE(entry.coverageFloor) << entry.engine;
            found.insert(entry.engine);
        }
    }
    EXPECT_EQ(found, naive);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
