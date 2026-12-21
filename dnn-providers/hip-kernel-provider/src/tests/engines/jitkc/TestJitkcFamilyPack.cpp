// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/adapter/JitkcEnginePacks.hpp"
#include "engines/jitkc/adapter/JitkcFamilyPack.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"

/**
 * @file TestJitkcFamilyPack.cpp
 * @brief jitkcFamilyPack() (JitkcFamilyPack.hpp) on synthetic engines, which no build ships: its
 *        engines' dispatch symbols concatenate in order, an engine that fails to register is
 *        rolled back alone while its siblings stay registered, an engine without a score symbol
 *        is such a failure, and a shared reset runs once. Also every generated pack row against
 *        the label rule hkp_jitkc_pack() applies (cmake/HkpJitkc.cmake).
 *
 * Every name is spelled as a literal here, so editing the helper cannot make these pass.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using hipdnn_plugin_sdk::ingestor::BoundTokens;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::ScoreRegistry;
using hipdnn_plugin_sdk::ingestor::SymbolScope;

constexpr std::string_view SIBLING_SYMBOL = "test.family.sibling.symbol";
constexpr std::string_view SIBLING_SCORE = "test.family.sibling.score";
constexpr std::string_view FAILING_SYMBOL = "test.family.failing.symbol";
constexpr std::string_view FAILING_SCORE = "test.family.failing.score";
constexpr std::string_view UNSCORED_SYMBOL = "test.family.unscored.symbol";

int g_resets = 0;
void familyReset()
{
    ++g_resets;
}

double familyScore(const MatchContext& /*context*/,
                   const BoundTokens& /*bound*/,
                   const KernelDefinition& /*kernel*/)
{
    return 0.0;
}

JitkcEngineDescription sibling()
{
    return {
        "test:family_sibling",
        [](SymbolScope<Handle>& scope) { scope.add(std::string(SIBLING_SYMBOL), &familyScore); },
        &familyReset,
        {"test.family.sibling.dispatch"},
        SIBLING_SCORE,
        nullptr};
}

/// Registers one symbol, then throws: the symbol and its score must be rolled back.
JitkcEngineDescription failing()
{
    return {"test:family_failing",
            [](SymbolScope<Handle>& scope) {
                scope.add(std::string(FAILING_SYMBOL), &familyScore);
                throw std::runtime_error("injected");
            },
            &familyReset,
            {"test.family.failing.dispatch"},
            FAILING_SCORE,
            nullptr};
}

/// Names no score symbol, which the pack refuses before registering anything of it.
JitkcEngineDescription unscored()
{
    return {
        "test:family_unscored",
        [](SymbolScope<Handle>& scope) { scope.add(std::string(UNSCORED_SYMBOL), &familyScore); },
        nullptr,
        {"test.family.unscored.dispatch"},
        {},
        nullptr};
}

/// Drops whatever a case registered, so cases stay independent.
void unregisterAll()
{
    for(const auto symbol :
        {SIBLING_SYMBOL, SIBLING_SCORE, FAILING_SYMBOL, FAILING_SCORE, UNSCORED_SYMBOL})
    {
        if(ScoreRegistry::tryResolve(std::string(symbol)) != nullptr)
        {
            ScoreRegistry::unregisterSymbol(std::string(symbol));
        }
    }
}

TEST(TestJitkcFamilyPack, ItsDispatchSymbolsConcatenateInOrder)
{
    const auto pack = jitkcFamilyPack<&failing, &sibling, &unscored>("test:family");
    EXPECT_EQ(pack.pack.label, "test:family");
    EXPECT_EQ(pack.dispatchSymbols,
              (std::vector<std::string_view>{"test.family.failing.dispatch",
                                             "test.family.sibling.dispatch",
                                             "test.family.unscored.dispatch"}));
    ASSERT_NE(pack.pack.registerSymbols, nullptr);
}

TEST(TestJitkcFamilyPack, AFailingEngineLeavesItsSiblingsRegistered)
{
    unregisterAll();
    const auto pack = jitkcFamilyPack<&failing, &sibling>("test:family");
    {
        SymbolScope<Handle> scope;
        EXPECT_NO_THROW(pack.pack.registerSymbols(scope));
        scope.commit();
    }
    EXPECT_EQ(ScoreRegistry::tryResolve(std::string(FAILING_SYMBOL)), nullptr);
    EXPECT_EQ(ScoreRegistry::tryResolve(std::string(FAILING_SCORE)), nullptr);
    EXPECT_NE(ScoreRegistry::tryResolve(std::string(SIBLING_SYMBOL)), nullptr);
    // The pack registers the jitKC instance ranking under the sibling's score symbol.
    EXPECT_EQ(ScoreRegistry::tryResolve(std::string(SIBLING_SCORE)),
              &detail::jitkcInstanceScore<&sibling>);
    unregisterAll();
}

TEST(TestJitkcFamilyPack, AnEngineWithoutAScoreSymbolIsExcludedAlone)
{
    unregisterAll();
    const auto pack = jitkcFamilyPack<&unscored, &sibling>("test:family");
    {
        SymbolScope<Handle> scope;
        EXPECT_NO_THROW(pack.pack.registerSymbols(scope));
        scope.commit();
    }
    EXPECT_EQ(ScoreRegistry::tryResolve(std::string(UNSCORED_SYMBOL)), nullptr);
    EXPECT_NE(ScoreRegistry::tryResolve(std::string(SIBLING_SYMBOL)), nullptr);
    EXPECT_NE(ScoreRegistry::tryResolve(std::string(SIBLING_SCORE)), nullptr);
    unregisterAll();
}

TEST(TestJitkcFamilyPack, ASharedResetRunsOnceAndNoResetIsNull)
{
    const auto pack = jitkcFamilyPack<&failing, &sibling, &unscored>("test:family");
    ASSERT_NE(pack.pack.resetModuleCache, nullptr);
    g_resets = 0;
    pack.pack.resetModuleCache();
    EXPECT_EQ(g_resets, 1);

    EXPECT_EQ(jitkcFamilyPack<&unscored>("test:family").pack.resetModuleCache, nullptr);
}

// The label rule, restated from the pack names CMake generated: jitkc:<pack lower-cased>. Each
// pack carries the label hkp_jitkc_pack() derived, the packs are in label order, and they are the
// last rows of the provider's pack table, in that order.
TEST(TestJitkcFamilyPack, EveryPacksLabelFollowsTheRule)
{
    std::vector<std::string> names;
    std::vector<std::string_view> labels;
#define HKP_JITKC_ENGINE_PACK(pack, label) \
    names.emplace_back(#pack);             \
    labels.emplace_back(label);
#include "JitkcEnginePacks.inc"
#undef HKP_JITKC_ENGINE_PACK

    const auto& packs = jitkcEnginePacks();
    ASSERT_EQ(packs.size(), names.size());
    for(size_t i = 0; i < names.size(); ++i)
    {
        std::string expected = "jitkc:" + names[i];
        std::transform(expected.begin(), expected.end(), expected.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        EXPECT_EQ(labels[i], expected) << names[i];
        EXPECT_EQ(packs[i].pack.label, expected) << names[i];
    }
    EXPECT_TRUE(std::is_sorted(
        packs.begin(), packs.end(), [](const JitkcEnginePack& a, const JitkcEnginePack& b) {
            return a.pack.label < b.pack.label;
        }));

    const auto& table = ingestorPacks();
    ASSERT_GE(table.size(), packs.size());
    for(size_t i = 0; i < packs.size(); ++i)
    {
        EXPECT_EQ(table[table.size() - packs.size() + i].label, packs[i].pack.label);
    }
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
