// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "core/Container.hpp"
#include "core/GraphSchema.hpp"
#include "core/Handle.hpp"
#include "engines/asm_sdpa_engine/AsmSdpaEngine.hpp"
#include <hip_kernel_provider_common/HipDeviceUtils.hpp>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/EngineOrdering.hpp>
#include <hipdnn_plugin_sdk/EnginePluginTypeTraits.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/SdpaGraphMutators.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
#include <atomic>
#include <set>
#include <thread>

#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/PointwiseTestGraphs.hpp"
#ifdef HIPDNN_ENGINE_FLYDSL
#include "tests/engines/kernel_ingestor_engine/packs/FlydslNormDeviceTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"
#endif
#endif

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::core;

/// The SDK detects getEngineName by callability, so a member it cannot call reads as
/// absent: the entry point reports NOT_APPLICABLE and every engine renders as a
/// hexadecimal ID. Nothing at runtime tells that apart from a provider that never named
/// its engines, so the compiler is the only place to enforce the distinction.
static_assert(hipdnn_plugin_sdk::HasGetEngineName<Container>::value,
              "Container::getEngineName must match the signature the plugin SDK calls");

/// The same holds for getEngineRevisions: a signature the SDK cannot call reads as absent and
/// every engine silently takes the plugin's build ID as its revision.
static_assert(std::is_same_v<decltype(&Container::getEngineRevisions),
                             hipdnnPluginStatus_t (*)(int64_t, const char**, const char**)>,
              "Container::getEngineRevisions must match the signature the plugin SDK calls");

#ifdef HKP_HIP_MLOPS_SHIPPED
/// The HIP MLOps operations on the ingestor: one engine per primary operation, each under its
/// own name and id. Offered when this build's production root ships the HipMlops bundles
/// (HKP_HIP_MLOPS_SHIPPED, tests/CMakeLists.txt). Literals, as the ingestor names below are.
constexpr std::array<const char*, 9> HIP_MLOPS_INGESTOR_ENGINE_NAMES = {
    "hipkernel:ResampleFwd",
    "hipkernel:ResampleBwd",
    "hipkernel:LayernormFwd",
    "hipkernel:LayernormBwd",
    "hipkernel:RmsNormFwd",
    "hipkernel:RmsNormBwd",
    "hipkernel:BatchnormInference",
    "hipkernel:BatchnormTraining",
    "hipkernel:BatchnormBackward",
};
#endif

/// Engines this build configuration exposes: every compiled-in native engine, plus every
/// shipped descriptor set. Spelled out here rather than read from the provider inventory,
/// so an engine that disappears from that inventory fails these tests.
///
/// Containment, not equality: the catalog is descriptor-driven, so a build that stages
/// additional descriptor sets legitimately exposes more engines. These names are a floor.
///
/// The ingestor names are literals where the others are shared constants, and must stay
/// that way. The others are declared in C++ and read here from the same constant as
/// production, so a rename moves both sides together and goes undetected. These are
/// declared in descriptor JSON, so restating them here is an independent check.
static std::vector<std::string> expectedEngineNames()
{
    std::vector<std::string> names;
#ifdef HIPDNN_ENGINE_ASM_SDPA
    names.emplace_back(hipdnn_data_sdk::utilities::ASM_SDPA_ENGINE_NAME);
#endif
#ifdef HIPDNN_ENGINE_HIP_FLASH2
    names.emplace_back(hipdnn_data_sdk::utilities::HIP_FLASH2_ENGINE_NAME);
#endif
#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
    names.emplace_back("hipkernel:ConvFwd");
    names.emplace_back("hipkernel:Pointwise");
#endif
#ifdef HKP_HIP_MLOPS_SHIPPED
    names.insert(names.end(),
                 HIP_MLOPS_INGESTOR_ENGINE_NAMES.begin(),
                 HIP_MLOPS_INGESTOR_ENGINE_NAMES.end());
#endif
    return names;
}

/// Upper bound for the fixed-size buffers below. Raise it when a configuration exposes
/// more engines than this. FlyDSL alone adds one engine per kernel family, and the HIP MLOps
/// operations on the ingestor nine.
constexpr uint32_t MAX_EXPECTED_ENGINES = 48;

TEST(TestContainer, ConstructsSuccessfully)
{
    const Container container;
}

TEST(TestContainer, CopyEngineIdsAdvertisesEveryExpectedEngine)
{
    std::array<int64_t, MAX_EXPECTED_ENGINES> engineIds = {};
    uint32_t numEngines = 0;
    const auto totalEngines
        = Container::copyEngineIds(engineIds.data(), MAX_EXPECTED_ENGINES, numEngines);

    ASSERT_LE(totalEngines, MAX_EXPECTED_ENGINES) << "raise MAX_EXPECTED_ENGINES";
    EXPECT_EQ(numEngines, totalEngines);

    const auto expectedNames = expectedEngineNames();
    EXPECT_GE(totalEngines, static_cast<uint32_t>(expectedNames.size()));

    const auto last = engineIds.begin() + static_cast<std::ptrdiff_t>(numEngines);
    for(const auto& name : expectedNames)
    {
        const auto engineId = hipdnn_data_sdk::utilities::engineNameToId(name);
        EXPECT_NE(std::find(engineIds.begin(), last, engineId), last)
            << "engine '" << name << "' is not advertised";
    }
}

TEST(TestContainer, CopyEngineIdsReportsTheSameCountWithAndWithoutABuffer)
{
    uint32_t countedEngines = 0;
    const auto totalFromCount = Container::copyEngineIds(nullptr, 0, countedEngines);

    std::array<int64_t, MAX_EXPECTED_ENGINES> engineIds = {};
    uint32_t copiedEngines = 0;
    const auto totalFromCopy
        = Container::copyEngineIds(engineIds.data(), MAX_EXPECTED_ENGINES, copiedEngines);

    EXPECT_EQ(countedEngines, totalFromCount);
    EXPECT_EQ(totalFromCopy, totalFromCount);
    EXPECT_EQ(copiedEngines, std::min(totalFromCount, MAX_EXPECTED_ENGINES));
}

// HIP_MLOPS_ENGINE's name and id stay registered (EngineNames.hpp; ids are never reused), but
// the hand-written engine was removed (ALMIOPEN-3078) and no engine is offered under its id.
TEST(TestContainer, OffersNoEngineUnderTheRetiredHipMlopsEngineId)
{
    std::array<int64_t, MAX_EXPECTED_ENGINES> engineIds = {};
    uint32_t numEngines = 0;
    const auto totalEngines
        = Container::copyEngineIds(engineIds.data(), MAX_EXPECTED_ENGINES, numEngines);
    ASSERT_LE(totalEngines, MAX_EXPECTED_ENGINES) << "raise MAX_EXPECTED_ENGINES";

    const auto last = engineIds.begin() + static_cast<std::ptrdiff_t>(numEngines);
    EXPECT_EQ(std::find(engineIds.begin(), last, hipdnn_data_sdk::utilities::HIP_MLOPS_ENGINE_ID),
              last)
        << "an engine is advertised under the retired HIP_MLOPS_ENGINE id";

    const char* advertised = nullptr;
    EXPECT_EQ(
        Container::getEngineName(hipdnn_data_sdk::utilities::HIP_MLOPS_ENGINE_ID, &advertised),
        HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
}

// The HIP MLOps operations are served by the ingestor's engines, each offered under its own
// name and id.
TEST(TestContainer, OffersEachHipMlopsEngineUnderItsOwnId)
{
#ifndef HKP_HIP_MLOPS_SHIPPED
    GTEST_SKIP() << "this build's production descriptor root ships no HipMlops bundle, so no "
                    "HIP MLOps engine is offered";
#else
    std::array<int64_t, MAX_EXPECTED_ENGINES> engineIds = {};
    uint32_t numEngines = 0;
    const auto totalEngines
        = Container::copyEngineIds(engineIds.data(), MAX_EXPECTED_ENGINES, numEngines);
    ASSERT_LE(totalEngines, MAX_EXPECTED_ENGINES) << "raise MAX_EXPECTED_ENGINES";

    const auto last = engineIds.begin() + static_cast<std::ptrdiff_t>(numEngines);
    for(const auto* name : HIP_MLOPS_INGESTOR_ENGINE_NAMES)
    {
        const auto engineId = hipdnn_data_sdk::utilities::engineNameToId(name);
        EXPECT_NE(std::find(engineIds.begin(), last, engineId), last)
            << "engine '" << name << "' is not advertised";

        const char* advertised = nullptr;
        ASSERT_EQ(Container::getEngineName(engineId, &advertised), HIPDNN_PLUGIN_STATUS_SUCCESS)
            << name;
        EXPECT_EQ(std::string(advertised), name);
    }
#endif
}

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
TEST(TestContainer, ExposesAnEngineForEveryDiscoveredDescriptorSet)
{
    using namespace hip_kernel_provider::kernel_ingestor_engine;

    // Named rather than just counted: neither a count nor an emptiness check can tell
    // a missing engine (e.g. a pack table dropped from a static-archive link) from a
    // renamed one.
    //
    // Containment, not equality: the catalog is descriptor-driven, so a build that stages
    // additional descriptor sets into the descriptor tree — an integration fixture, say —
    // legitimately discovers more than the two shipped sets. Requiring an exact set would
    // make every such build fail here, which tests the staging rather than the engines.
    const auto& sets = discoverDescriptorSets();

    std::vector<std::string> names;
    names.reserve(sets.size());
    for(const auto& set : sets)
    {
        names.push_back(set.engine.name);
    }
    std::sort(names.begin(), names.end());
    // Literals for the reason expectedEngineNames() records: a constant shared with
    // the production table would make a rename propagate here and this never fail.
    for(const auto* expected : {"hipkernel:ConvFwd", "hipkernel:Pointwise"})
    {
        EXPECT_NE(std::find(names.begin(), names.end(), expected), names.end())
            << "shipped descriptor set '" << expected << "' was not discovered";
    }

    Container container;
    const auto allEngineIds = container.getEngineManager().getAllEngineIds();

    for(const auto& set : sets)
    {
        const auto engineId = hipdnn_data_sdk::utilities::engineNameToId(set.engine.name);
        EXPECT_NE(std::find(allEngineIds.begin(), allEngineIds.end(), engineId), allEngineIds.end())
            << "no engine for descriptor set '" << set.engine.name << "'";
    }
}

TEST(TestContainer, AContainerRebuiltFromTheRetainedSetsExposesEveryIngestorEngine)
{
    using namespace hip_kernel_provider::kernel_ingestor_engine;

    const auto& sets = discoverDescriptorSets();
    ASSERT_FALSE(sets.empty());

    const auto expectEveryIngestorEngine = [&sets](Container& container, const char* which) {
        const auto engineIds = container.getEngineManager().getAllEngineIds();
        for(const auto& set : sets)
        {
            const auto engineId = hipdnn_data_sdk::utilities::engineNameToId(set.engine.name);
            EXPECT_NE(std::find(engineIds.begin(), engineIds.end(), engineId), engineIds.end())
                << which << " Container has no engine for descriptor set '" << set.engine.name
                << "'";
        }
    };

    // `earlier` takes whatever state managers are still in their slots, discovery's or a
    // rediscovery's, so these two are on the rebuild path whatever ran before.
    {
        const Container earlier;
    }
    Container afterDestroyed;
    expectEveryIngestorEngine(afterDestroyed, "the after-destroyed");
    Container whileAlive;
    expectEveryIngestorEngine(whileAlive, "the while-alive");
}

TEST(TestContainer, EachDiscoveredSetsSharedStateIsItsOwnAndIsHandedOutUnchanged)
{
    using namespace hip_kernel_provider::kernel_ingestor_engine;

    const auto& sets = discoverDescriptorSets();
    ASSERT_FALSE(sets.empty());

    // The schema ids are what a state exposes of the set it was built from (one per kernel
    // slot of a slotted engine), so a slot serving another set's state shows up only
    // between sets whose schemas differ.
    const auto schemaIdsOfSet = [](const hipdnn_plugin_sdk::ingestor::DescriptorSet& set) {
        std::vector<hipdnn_plugin_sdk::ingestor::DescriptorId> ids;
        if(set.slots.empty())
        {
            ids.push_back(set.schema.id);
        }
        for(const auto& slot : set.slots)
        {
            ids.push_back(slot.schema.id);
        }
        return ids;
    };
    std::set<std::vector<hipdnn_plugin_sdk::ingestor::DescriptorId>> schemaIds;
    for(const auto& set : sets)
    {
        schemaIds.insert(schemaIdsOfSet(set));
    }
    ASSERT_GE(schemaIds.size(), 2U)
        << "every discovered set shares one metadata schema, so a mispaired slot is invisible";

    for(const auto& set : sets)
    {
        const auto state = discoveredSharedState(set.engine.id);
        ASSERT_NE(state.get(), nullptr)
            << "no shared state for descriptor set '" << set.engine.name << "'";
        std::vector<hipdnn_plugin_sdk::ingestor::DescriptorId> stateIds;
        stateIds.reserve(state->slots().size());
        for(const auto& slot : state->slots())
        {
            stateIds.push_back(slot.schema.id);
        }
        EXPECT_EQ(stateIds, schemaIdsOfSet(set))
            << "the id of '" << set.engine.name << "' serves the state of another set";
        // Shared, not rebuilt or handed out once: a second lookup is the same object.
        EXPECT_EQ(discoveredSharedState(set.engine.id).get(), state.get())
            << "'" << set.engine.name << "' built a second state";
    }

    EXPECT_EQ(discoveredSharedState(hipdnn_plugin_sdk::ingestor::DescriptorId{}).get(), nullptr)
        << "an id no discovered set has must have no state";
}

TEST(TestContainer, ConcurrentLookupsOfOneDiscoveredSharedStateAllSeeTheSameState)
{
    using namespace hip_kernel_provider::kernel_ingestor_engine;

    const auto& sets = discoverDescriptorSets();
    ASSERT_FALSE(sets.empty());
    const auto& engineId = sets.front().engine.id;
    const auto expected = discoveredSharedState(engineId);
    ASSERT_NE(expected.get(), nullptr);

    constexpr size_t THREAD_COUNT = 8;
    std::atomic<bool> start{false};
    std::atomic<size_t> matching{0};
    std::vector<std::thread> threads;
    threads.reserve(THREAD_COUNT);
    for(size_t threadIndex = 0; threadIndex < THREAD_COUNT; ++threadIndex)
    {
        threads.emplace_back([&start, &matching, &engineId, &expected] {
            while(!start.load())
            {
                std::this_thread::yield();
            }
            if(discoveredSharedState(engineId) == expected)
            {
                ++matching;
            }
        });
    }
    start.store(true);
    for(auto& thread : threads)
    {
        thread.join();
    }

    EXPECT_EQ(matching.load(), THREAD_COUNT);
}

TEST(TestContainer, EveryContainerSharesTheDiscoveredStateAndReleasesItOnDestruction)
{
    using namespace hip_kernel_provider::kernel_ingestor_engine;

    const auto& sets = discoverDescriptorSets();
    ASSERT_FALSE(sets.empty());

    // use_count, read through a held copy, counts the engines serving each state: one
    // more per live Container proves each Container shares it rather than building its
    // own, and the count falling back proves a destroyed Container lets go.
    std::vector<
        std::shared_ptr<const hipdnn_plugin_sdk::ingestor::KernelIngestorSharedState<Handle>>>
        states;
    std::vector<long> baseline;
    for(const auto& set : sets)
    {
        states.push_back(discoveredSharedState(set.engine.id));
        ASSERT_NE(states.back().get(), nullptr);
        baseline.push_back(states.back().use_count());
    }

    {
        const Container first;
        const Container second;
        for(size_t index = 0; index < sets.size(); ++index)
        {
            EXPECT_EQ(states[index].use_count(), baseline[index] + 2)
                << "two Containers do not both serve the shared state of '"
                << sets[index].engine.name << "'";
        }
    }

    for(size_t index = 0; index < sets.size(); ++index)
    {
        EXPECT_EQ(states[index].use_count(), baseline[index])
            << "a destroyed Container still holds the shared state of '" << sets[index].engine.name
            << "'";
    }
}

TEST(TestContainer, RediscoveryReplacesTheSharedStateWithoutInvalidatingALiveContainer)
{
    using namespace hip_kernel_provider::kernel_ingestor_engine;

    const auto& sets = discoverDescriptorSets();
    ASSERT_FALSE(sets.empty());
    const auto& engineId = sets.front().engine.id;
    const auto engineIdValue = hipdnn_data_sdk::utilities::engineNameToId(sets.front().engine.name);

    const auto before = discoveredSharedState(engineId);
    ASSERT_NE(before.get(), nullptr);

    Container alive;
    ASSERT_NO_THROW(rediscoverSharedStatesForTesting());

    const auto after = discoveredSharedState(engineId);
    ASSERT_NE(after.get(), nullptr);
    EXPECT_NE(after.get(), before.get()) << "the reset hook did not rebuild the shared state";
    EXPECT_EQ(after->slots().front().schema.id, before->slots().front().schema.id);

    // The live Container's engine still holds what it was built over; the next Container
    // serves the rebuilt state.
    const auto engineIds = alive.getEngineManager().getAllEngineIds();
    EXPECT_NE(std::find(engineIds.begin(), engineIds.end(), engineIdValue), engineIds.end());
    const long afterBaseline = after.use_count();
    {
        const Container next;
        EXPECT_EQ(after.use_count(), afterBaseline + 1);
    }
}

TEST(TestContainer, GetEngineNameReturnsTheDeclaredNameForEveryIngestorEngine)
{
    using namespace hip_kernel_provider::kernel_ingestor_engine;

    const auto& sets = discoverDescriptorSets();
    ASSERT_FALSE(sets.empty());

    for(const auto& set : sets)
    {
        const auto engineId = hipdnn_data_sdk::utilities::engineNameToId(set.engine.name);

        const char* name = nullptr;
        EXPECT_EQ(Container::getEngineName(engineId, &name), HIPDNN_PLUGIN_STATUS_SUCCESS)
            << "no name for descriptor set '" << set.engine.name << "'";
        ASSERT_NE(name, nullptr);
        EXPECT_EQ(std::string(name), set.engine.name);

        // What hipDNN checks before it admits the engine: a name that does not hash back
        // to the ID it was reported for drops the engine at load time.
        EXPECT_EQ(hipdnn_data_sdk::utilities::engineNameToId(name), engineId);
    }
}
#endif

TEST(TestContainer, GetEngineNameNamesEveryAdvertisedEngine)
{
    // Read from the same table copyEngineIds reports from, so no build configuration
    // leaves an advertised engine unasserted.
    std::array<int64_t, MAX_EXPECTED_ENGINES> engineIds = {};
    uint32_t numEngines = 0;
    Container::copyEngineIds(engineIds.data(), MAX_EXPECTED_ENGINES, numEngines);
    ASSERT_GT(numEngines, 0U);

    for(uint32_t i = 0; i < numEngines; ++i)
    {
        const char* name = nullptr;
        EXPECT_EQ(Container::getEngineName(engineIds[i], &name), HIPDNN_PLUGIN_STATUS_SUCCESS)
            << "no name for advertised engine id " << engineIds[i];
        ASSERT_NE(name, nullptr);
        EXPECT_FALSE(std::string(name).empty());
        EXPECT_EQ(hipdnn_data_sdk::utilities::engineNameToId(name), engineIds[i]);
    }
}

TEST(TestContainer, GetEngineNameDeclinesAnUnknownEngineId)
{
    // Hashed from a name no descriptor set or registered engine carries, so the ID is
    // unknown by construction rather than by picking a literal no engine happens to use.
    const auto unknownEngineId
        = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:NoSuchEngine");

    const char* name = nullptr;
    EXPECT_EQ(Container::getEngineName(unknownEngineId, &name),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
}

TEST(TestContainer, GetEngineNameRejectsANullNameArgument)
{
    EXPECT_EQ(Container::getEngineName(hipdnn_data_sdk::utilities::HIP_MLOPS_ENGINE_ID, nullptr),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
}

TEST(TestContainer, GetEngineRevisionsReportsBothOrNeitherForEveryAdvertisedEngine)
{
    // Read from the same table copyEngineIds reports from, so no build configuration
    // leaves an advertised engine unasserted.
    std::array<int64_t, MAX_EXPECTED_ENGINES> engineIds = {};
    uint32_t numEngines = 0;
    Container::copyEngineIds(engineIds.data(), MAX_EXPECTED_ENGINES, numEngines);
    ASSERT_GT(numEngines, 0U);

    for(uint32_t i = 0; i < numEngines; ++i)
    {
        const char* name = nullptr;
        ASSERT_EQ(Container::getEngineName(engineIds[i], &name), HIPDNN_PLUGIN_STATUS_SUCCESS);
        SCOPED_TRACE(name);

        const char* selector = nullptr;
        const char* codegen = nullptr;
        const auto status = Container::getEngineRevisions(engineIds[i], &selector, &codegen);
        std::cout << "[ revision ] " << name << " "
                  << (status == HIPDNN_PLUGIN_STATUS_SUCCESS ? selector : "(build ID)") << "\n";
        if(status == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE)
        {
            continue;
        }
        ASSERT_EQ(status, HIPDNN_PLUGIN_STATUS_SUCCESS);
        ASSERT_NE(selector, nullptr);
        ASSERT_NE(codegen, nullptr);
        EXPECT_FALSE(std::string_view(selector).empty());
        EXPECT_FALSE(std::string_view(codegen).empty());

        // Valid for the library's lifetime: a second call hands back the same storage.
        const char* selectorAgain = nullptr;
        const char* codegenAgain = nullptr;
        ASSERT_EQ(Container::getEngineRevisions(engineIds[i], &selectorAgain, &codegenAgain),
                  HIPDNN_PLUGIN_STATUS_SUCCESS);
        EXPECT_EQ(selectorAgain, selector);
        EXPECT_EQ(codegenAgain, codegen);
    }
}

TEST(TestContainer, GetEngineRevisionsDeclinesAnUnknownEngineId)
{
    const auto unknownEngineId
        = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:NoSuchEngine");

    const char* selector = nullptr;
    const char* codegen = nullptr;
    EXPECT_EQ(Container::getEngineRevisions(unknownEngineId, &selector, &codegen),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
}

TEST(TestContainer, GetEngineRevisionsRejectsANullOutputArgument)
{
    // An advertised engine, so the null check is what answers rather than the lookup.
    std::array<int64_t, MAX_EXPECTED_ENGINES> engineIds = {};
    uint32_t numEngines = 0;
    Container::copyEngineIds(engineIds.data(), MAX_EXPECTED_ENGINES, numEngines);
    ASSERT_GT(numEngines, 0U);

    const char* revision = nullptr;
    EXPECT_EQ(Container::getEngineRevisions(engineIds[0], nullptr, &revision),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_EQ(Container::getEngineRevisions(engineIds[0], &revision, nullptr),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_EQ(Container::getEngineRevisions(engineIds[0], nullptr, nullptr),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
}

#ifdef HIPDNN_ENGINE_ASM_SDPA
TEST(TestContainer, GetEngineRevisionsReportsTheAsmEnginesBuildTimeDigests)
{
    const char* selector = nullptr;
    const char* codegen = nullptr;
    ASSERT_EQ(Container::getEngineRevisions(
                  hipdnn_data_sdk::utilities::ASM_SDPA_ENGINE_ID, &selector, &codegen),
              HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_STREQ(selector, asm_sdpa_engine::AsmSdpaEngine::selectorRevision());
    EXPECT_STREQ(codegen, asm_sdpa_engine::AsmSdpaEngine::codegenRevision());
}
#endif

#ifdef HIPDNN_ENGINE_HIP_FLASH2
TEST(TestContainer, GetEngineRevisionsLeavesTheHipFlash2EngineToThePluginBuildId)
{
    // Its kernels are compiled into the plugin, so only the plugin's build ID covers them.
    const char* selector = nullptr;
    const char* codegen = nullptr;
    EXPECT_EQ(Container::getEngineRevisions(
                  hipdnn_data_sdk::utilities::HIP_FLASH2_ENGINE_ID, &selector, &codegen),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
}
#endif

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
/// True when some launch of @p set, in a pack or a slot's pack, is compiled when its plan is
/// built rather than shipped as a code object.
static bool compilesAtPlanBuild(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set)
{
    namespace ingestor = hipdnn_plugin_sdk::ingestor;
    const auto isShipped = [](const ingestor::KernelSource& source) {
        return source.kind != ingestor::KernelSourceKind::EMBEDDED_SOURCE;
    };
    std::vector<const std::vector<ingestor::KernelDescriptorPack>*> groups{&set.packs};
    for(const auto& slot : set.slots)
    {
        groups.push_back(&slot.packs);
    }
    for(const auto* packs : groups)
    {
        for(const auto& pack : *packs)
        {
            for(const auto& kernel : pack.kernels)
            {
                if(!ingestor::allLaunchSources(kernel, isShipped))
                {
                    return true;
                }
            }
        }
    }
    return false;
}

TEST(TestContainer, GetEngineRevisionsReportsEachIngestorEnginesDescriptorRevisions)
{
    using namespace hip_kernel_provider::kernel_ingestor_engine;

    const auto& sets = discoverDescriptorSets();
    ASSERT_FALSE(sets.empty());

    for(const auto& set : sets)
    {
        SCOPED_TRACE(set.engine.name);
        const auto engineId = hipdnn_data_sdk::utilities::engineNameToId(set.engine.name);

        const char* selector = nullptr;
        const char* codegen = nullptr;
        const auto status = Container::getEngineRevisions(engineId, &selector, &codegen);
        if(compilesAtPlanBuild(set))
        {
            // Neither descriptor revision sees the source or the runtime compiler.
            EXPECT_EQ(status, HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
            continue;
        }
        if(status != HIPDNN_PLUGIN_STATUS_SUCCESS)
        {
            EXPECT_EQ(status, HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
            EXPECT_FALSE(engineRevisions(set).has_value());
            continue;
        }
        const auto expected = engineRevisions(set);
        ASSERT_TRUE(expected.has_value());
        EXPECT_EQ(std::string(selector), expected->selector);
        EXPECT_EQ(std::string(codegen), expected->codegen);
    }
}

TEST(TestContainer, GetEngineRevisionsReportsThePackedConvFwdSetsDescriptorRevisions)
{
    // The shared ConvFwd set ships its kernels packed, every one recorded by its digest, so
    // its engine must report its own revisions rather than fall back to the build ID.
    const auto& sets = kernel_ingestor_engine::discoverDescriptorSets();
    const auto set = std::find_if(sets.begin(), sets.end(), [](const auto& candidate) {
        return candidate.engine.name == "hipkernel:ConvFwd";
    });
    ASSERT_NE(set, sets.end());

    const char* selector = nullptr;
    const char* codegen = nullptr;
    ASSERT_EQ(
        Container::getEngineRevisions(
            hipdnn_data_sdk::utilities::engineNameToId("hipkernel:ConvFwd"), &selector, &codegen),
        HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_EQ(std::string(selector), hipdnn_plugin_sdk::ingestor::engineSelectorRevision(*set));
    EXPECT_EQ(std::string(codegen), hipdnn_plugin_sdk::ingestor::engineCodegenRevision(*set));
}
#endif

#ifdef HKP_HIP_MLOPS_SHIPPED
TEST(TestContainer, GetEngineRevisionsLeavesEachJitCompiledHipMlopsEngineToThePluginBuildId)
{
    // Their kernels are embedded_source, compiled at plan-build time by the runtime compiler.
    for(const char* engineName : HIP_MLOPS_INGESTOR_ENGINE_NAMES)
    {
        const char* selector = nullptr;
        const char* codegen = nullptr;
        EXPECT_EQ(Container::getEngineRevisions(
                      hipdnn_data_sdk::utilities::engineNameToId(engineName), &selector, &codegen),
                  HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE)
            << engineName;
    }
}
#endif

// The provider's schema guard's opt-in list (GraphSchema.hpp): the HIP Flash2 engine claims
// graph schema 1.4.0 (it gates ragged tensors, declared alignments and offset multipliers), and
// so do the nine HIP MLOps engines on the ingestor (their UEDs' sdk_version; their graph matches
// gate the same fields), and the ASM SDPA engine and the six FlyDSL SDPA forward engines claim
// 1.6.0 (their forward matchers also gate cu_seq_len). The two FlyDSL SDPA backward engines
// declare 1.7.0 in their UEDs for the backward extensions. The general SDPA backward engine
// claims 1.4.0 (its UED's sdk_version; its matcher reviewed against every field up to it, and a
// backward graph never carries cu_seq_len). The RDNA WMMA prefill engine declares 1.4.0; its
// matcher gates paged K/V, ragged Q / O and their offset multipliers, and every declared
// alignment. The gfx950 rocKE conv dgrad engine
// claims 1.3.0: its graph matcher gates alignment (multiples of 16 bytes) and declines ragged
// tensors. Every other engine stays at or below the 1.2.0 baseline, so ragged, aligned and
// multiplier graphs never reach it. Opting an engine in is an edit here, reviewed with that
// engine's matchers.
TEST(TestContainer, PinsEveryEnginesDeclaredGraphSchema)
{
    const std::map<std::string, std::string> optedIn{
        {"hipkernel:Gfx950ConvDgradAot", "1.3.0"},
        {"hipkernel:Gfx1250ConvDgradAot", "1.3.0"},
        {"hipkernel:AttentionGeneralBwd", "1.4.0"},
        {"hipkernel:Gfx1151WmmaAttention", "1.4.0"},
        {std::string(hipdnn_data_sdk::utilities::ASM_SDPA_ENGINE_NAME), "1.6.0"},
        {"hipkernel:ResampleFwd", "1.4.0"},
        {"hipkernel:ResampleBwd", "1.4.0"},
        {"hipkernel:PRelu", "1.4.0"},
        {"hipkernel:LayernormFwd", "1.4.0"},
        {"hipkernel:LayernormBwd", "1.4.0"},
        {"hipkernel:RmsNormFwd", "1.4.0"},
        {"hipkernel:RmsNormBwd", "1.4.0"},
        {"hipkernel:BatchnormInference", "1.4.0"},
        {"hipkernel:BatchnormTraining", "1.4.0"},
        {"hipkernel:BatchnormBackward", "1.4.0"},
        {std::string(hipdnn_data_sdk::utilities::HIP_FLASH2_ENGINE_NAME), "1.4.0"},
        {"hipkernel:flydsl_sdpa_rdna", "1.6.0"},
        {"hipkernel:flydsl_sdpa_rdna_decode", "1.6.0"},
        {"hipkernel:flydsl_sdpa_aiw", "1.6.0"},
        {"hipkernel:flydsl_sdpa_cdna", "1.6.0"},
        {"hipkernel:flydsl_sdpa_cdna_dualwave", "1.6.0"},
        {"hipkernel:flydsl_sdpa_cdna_decode", "1.6.0"},
        {"hipkernel:flydsl_sdpa_gfx1250", "1.6.0"},
        {"hipkernel:flydsl_sdpa_gfx1250_prefill", "1.6.0"},
        {"hipkernel:flydsl_sdpa_bwd_decode", "1.3.0"},
        {"hipkernel:flydsl_sdpa_bwd_direct", "1.3.0"},
        {"hipkernel:flydsl_sdpa_bwd_selective", "1.3.0"},
        {"hipkernel:gfx1250_sdpa_split_kv", "1.4.0"},
        {"hipkernel:gfx1250_sdpa_grouped_bwd", "1.4.0"},
        {"hipkernel:flydsl_sdpa_bwd_merged", "1.7.0"},
        {"hipkernel:flydsl_sdpa_bwd_split", "1.7.0"}};
    Container container;
    const auto& manager = container.getEngineManager();
    const auto baseline = providerBaselineGraphSchema();
    for(const auto engineId : manager.getAllEngineIds())
    {
        const char* name = nullptr;
        ASSERT_EQ(Container::getEngineName(engineId, &name), HIPDNN_PLUGIN_STATUS_SUCCESS);
        const auto declared = manager.maxGraphSchema(engineId);
        std::cout << "[ schema   ] " << name << " " << declared.str() << "\n";
        const auto opted = optedIn.find(name);
        if(opted != optedIn.end())
        {
            EXPECT_EQ(declared.str(), opted->second) << name;
        }
        else
        {
            EXPECT_FALSE(baseline < declared)
                << name << " claims graph schema " << declared.str()
                << " past the provider baseline without being on the opt-in list";
        }
    }
}

TEST(TestContainer, GetEngineManagerReturnsValidReference)
{
    Container container;
    const auto& engineManager = container.getEngineManager();

    (void)engineManager;
}

TEST(TestContainer, GetApplicableEngineIdsSdpaGraph)
{
    SKIP_IF_NO_DEVICES();
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    Handle handle;
    const auto deviceString = hip_kernel_provider_common::getDeviceString(handle.getStream());
    if(deviceString != "gfx90a" && deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }
    Container container;
    auto& engineManager = container.getEngineManager();

    const std::vector<int64_t> dims{4, 8, 256, 128};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(dims);
    auto graph = hipdnn_test_sdk::utilities::createValidSdpaFwdGraph(dims,
                                                                     strides,
                                                                     dims,
                                                                     strides,
                                                                     dims,
                                                                     strides,
                                                                     dims,
                                                                     strides,
                                                                     DataType::BFLOAT16,
                                                                     DataType::FLOAT);
    auto graphBuffer = graph.Release();

    const auto graphWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuffer.data(), graphBuffer.size());

    auto applicableEngines = engineManager.getApplicableEngineIds(handle, graphWrapper);
    // Unused when neither the ASM nor the FlyDSL engines are built.
    [[maybe_unused]] const auto applies = [&applicableEngines](auto engineId) {
        return std::find(applicableEngines.begin(), applicableEngines.end(), engineId)
               != applicableEngines.end();
    };

    // The engines that serve this graph on gfx90a, gfx942 and gfx950, and no others.
    // NOLINTNEXTLINE(misc-const-correctness)
    size_t expected = 0;
#ifdef HIPDNN_ENGINE_ASM_SDPA
    // The assembly kernels are built for gfx942 and gfx950 only.
    if(deviceString != "gfx90a")
    {
        EXPECT_TRUE(applies(asm_sdpa_engine::AsmSdpaEngine::staticId()));
        ++expected;
    }
#endif
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)
    // FlyDSL's CDNA SDPA engines, one per kernel family: each family that ships objects for
    // this device has a bf16 head-dim-128 non-causal one, so it must serve this graph, and a
    // family that ships none must not (the dual-wave kernel ships for gfx950 only).
    for(const auto& [op, engine] : std::array<std::pair<std::string_view, std::string_view>, 3>{{
            {"sdpa_cdna", "hipkernel:flydsl_sdpa_cdna"},
            {"sdpa_cdna_dualwave", "hipkernel:flydsl_sdpa_cdna_dualwave"},
            {"sdpa_cdna_decode", "hipkernel:flydsl_sdpa_cdna_decode"},
        }})
    {
        const bool ships = kernel_ingestor_engine::testing::flydslShipsForThisDevice(op);
        EXPECT_EQ(applies(hipdnn_data_sdk::utilities::engineNameToId(std::string(engine))), ships)
            << engine;
        if(ships)
        {
            ++expected;
        }
    }
#endif
#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
    // The rocKE dense engine of gfx942 and gfx950 serves this head-major (BHSD) graph: the
    // strides are launch arguments, and both catalogs ship bf16 D128 non-causal kernels whose
    // bodies read them. Wherever this install loaded the device's dense catalog the engine must
    // serve the graph; anywhere else it is not counted, and the total says it must not apply.
    {
        std::string_view denseEngine;
        if(deviceString == "gfx942")
        {
            denseEngine = kernel_ingestor_engine::GFX942_ATTENTION_DENSE_ENGINE_NAME;
        }
        else if(deviceString == "gfx950")
        {
            denseEngine = kernel_ingestor_engine::GFX950_ATTENTION_DENSE_ENGINE_NAME;
        }
        if(!denseEngine.empty()
           && kernel_ingestor_engine::testing::findLoadedSet(denseEngine) != nullptr)
        {
            EXPECT_TRUE(
                applies(hipdnn_data_sdk::utilities::engineNameToId(std::string(denseEngine))))
                << denseEngine << " declined a head-major graph its catalog serves";
            ++expected;
        }
    }
#endif
    EXPECT_EQ(applicableEngines.size(), expected);
}

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
TEST(TestContainer, GetApplicableEngineIdsPointwiseAddGraph)
{
    // Applicability is device-resolved: with no device, matchers decline.
    SKIP_IF_NO_DEVICES();

    using namespace hip_kernel_provider::kernel_ingestor_engine;
    using namespace hip_kernel_provider::kernel_ingestor_engine::testing;

    Handle handle;
    Container container;
    auto& engineManager = container.getEngineManager();

    const auto graph = buildPointwiseGraph();
    const auto graphWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graph.GetBufferPointer(), graph.GetSize());

    auto applicableEngines = engineManager.getApplicableEngineIds(handle, graphWrapper);

    EXPECT_NE(std::find(applicableEngines.begin(),
                        applicableEngines.end(),
                        hipdnn_data_sdk::utilities::engineNameToId(POINTWISE_ADD.engineName)),
              applicableEngines.end());
}
#endif

TEST(TestContainer, GetAllEngineIds)
{
    Container container;
    const auto& engineManager = container.getEngineManager();

    auto allEngines = engineManager.getAllEngineIds();

    const auto expectedNames = expectedEngineNames();
    ASSERT_GE(allEngines.size(), expectedNames.size());

    for(const auto& name : expectedNames)
    {
        const auto engineId = hipdnn_data_sdk::utilities::engineNameToId(name);
        EXPECT_NE(std::find(allEngines.begin(), allEngines.end(), engineId), allEngines.end())
            << "engine '" << name << "' is missing from the engine manager";
    }
}

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)
// The provider at engine plugin API 1.6.0 with its schema guard (core/GraphSchema.hpp): a packed
// (THD) SDPA graph, schema 1.4.0 through its ragged offset multipliers, reaches the FlyDSL SDPA
// engines, which opted in, and no other engine claims it.
TEST(TestContainer, RoutesAPackedSdpaGraphOnlyToTheFlydslEngines)
{
    SKIP_IF_NO_DEVICES();
    using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
    SdpaGraphSpec spec;
    setPacked(spec, {128, 37}, {100, 128});
    const auto buffer = buildFlydslSdpaRdnaGraph(spec);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        buffer.GetBufferPointer(), buffer.GetSize());
    ASSERT_EQ(graphSchemaFloor(graph).str(), "1.4.0");
    Handle handle;
    Container container;
    const auto applicable = container.getEngineManager().getApplicableEngineIds(handle, graph);
    bool rdna = false;
    for(const auto engineId : applicable)
    {
        const char* name = nullptr;
        ASSERT_EQ(Container::getEngineName(engineId, &name), HIPDNN_PLUGIN_STATUS_SUCCESS);
        EXPECT_EQ(std::string_view(name).rfind("hipkernel:flydsl_sdpa", 0), 0U)
            << name << " claims a graph past its schema";
        rdna = rdna || std::string_view(name) == FLYDSL_SDPA_RDNA.engineName;
    }
    // The RDNA prefill objects serve packed sequences on every gfx11 device this build ships.
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) == 0
       && findLoadedSet(FLYDSL_SDPA_RDNA.engineName) != nullptr)
    {
        EXPECT_TRUE(rdna) << "the RDNA prefill engine declined a packed graph it serves";
    }
}
#endif

#ifdef HIPDNN_ENGINE_ASM_SDPA
// The schema guard passes the ASM engine the ragged graphs it serves (AITER group mode):
// ragged Q/K/V/O raise the graph's floor to 1.4.0, the schema the engine declares.
TEST(TestContainer, RoutesARaggedSdpaGraphToTheAsmEngine)
{
    SKIP_IF_NO_DEVICES();
    Handle handle;
    const auto deviceString = hip_kernel_provider_common::getDeviceString(handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP() << "the ASM group-mode kernels ship for gfx942 and gfx950 only";
    }
    const std::vector<int64_t> dims{4, 8, 256, 128};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(dims, {3, 1, 2, 0});
    const auto ragged = hipdnn_test_sdk::utilities::sdpa::withRaggedTensors(
        hipdnn_test_sdk::utilities::createValidSdpaFwdGraph(
            dims,
            strides,
            dims,
            strides,
            dims,
            strides,
            dims,
            strides,
            hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
            hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT),
        {"q", "k", "v", "o"});
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper raggedGraph(
        ragged.GetBufferPointer(), ragged.GetSize());
    ASSERT_EQ(graphSchemaFloor(raggedGraph).str(), "1.4.0");

    Container container;
    auto& manager = container.getEngineManager();
    const auto ids = manager.getApplicableEngineIds(handle, raggedGraph);
    EXPECT_NE(std::find(ids.begin(), ids.end(), asm_sdpa_engine::AsmSdpaEngine::staticId()),
              ids.end());
}

// With the default static ordering the ASM engine ranks above every other engine that
// serves SDPA forward (EngineOrdering.hpp), so it runs every graph it accepts. These are
// the forward classes it serves through causal masks, stats and group-mode lengths, several
// of which no other engine serves; each must rank ASM first. An output the kernels cannot
// address must leave ASM out of the list, so the graph falls to another engine or to none.
TEST(TestContainer, RanksTheAsmEngineFirstForTheSdpaForwardGraphsItServes)
{
    SKIP_IF_NO_DEVICES();
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    namespace sdpa = hipdnn_test_sdk::utilities::sdpa;

    Handle handle;
    const auto deviceString = hip_kernel_provider_common::getDeviceString(handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP() << "the ASM forward kernels ship for gfx942 and gfx950 only";
    }

    const std::vector<int64_t> dims{4, 8, 256, 128};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(dims, {3, 1, 2, 0});
    // A bf16 head-dim-128 [B, S, H, D] graph.
    const auto bshdGraph = [&](bool withStats,
                               bool causalMask,
                               bool paddingMask = false,
                               hipdnn_test_sdk::utilities::CuSeqLenSides cuSeqLenSides
                               = hipdnn_test_sdk::utilities::CuSeqLenSides::NONE) {
        return hipdnn_test_sdk::utilities::createValidSdpaFwdGraph(dims,
                                                                   strides,
                                                                   dims,
                                                                   strides,
                                                                   dims,
                                                                   strides,
                                                                   dims,
                                                                   strides,
                                                                   DataType::BFLOAT16,
                                                                   DataType::FLOAT,
                                                                   /*withAttnMask=*/false,
                                                                   /*withScale=*/false,
                                                                   withStats,
                                                                   /*alibiMask=*/false,
                                                                   paddingMask,
                                                                   causalMask,
                                                                   /*overrideShapeEnabled=*/false,
                                                                   DataType::UNSET,
                                                                   cuSeqLenSides);
    };
    const auto mutate
        = [](flatbuffers::FlatBufferBuilder&& builder, const std::function<void(GraphT&)>& change) {
              const auto graph = UnPackGraph(builder.GetBufferPointer());
              change(*graph);
              flatbuffers::FlatBufferBuilder mutated;
              mutated.Finish(CreateGraph(mutated, graph.get()));
              return mutated;
          };
    const auto tensorNamed = [](GraphT& graph, const std::string& name) -> TensorAttributesT& {
        for(const auto& tensor : graph.tensors)
        {
            if(tensor->name == name)
            {
                return *tensor;
            }
        }
        throw std::runtime_error("No tensor named " + name);
    };
    const auto group = [&](flatbuffers::FlatBufferBuilder&& builder) {
        return sdpa::withRaggedTensors(std::move(builder), {"q", "k", "v", "o"});
    };

    struct Case
    {
        std::string name;
        flatbuffers::FlatBufferBuilder graph;
        bool asmServes;
    };
    std::vector<Case> cases;
    // Top-left causal with K and V on the Q/O offset table, so both sides share their lengths.
    cases.push_back({"group top-left causal, one offset table",
                     mutate(group(bshdGraph(false, true)),
                            [&](GraphT& graph) {
                                const auto qoOffsetUid
                                    = tensorNamed(graph, "q").ragged_offset_tensor_uid;
                                tensorNamed(graph, "k").ragged_offset_tensor_uid = qoOffsetUid;
                                tensorNamed(graph, "v").ragged_offset_tensor_uid = qoOffsetUid;
                            }),
                     true});
    // AITER's [H, total_q] LSE, ragged on the Q/O offset table.
    const auto withGroupStats = [&](GraphT& graph) {
        auto& stats = tensorNamed(graph, "stats");
        stats.strides = {dims[2], dims[0] * dims[2], 1, 1};
        stats.ragged_offset_tensor_uid = tensorNamed(graph, "q").ragged_offset_tensor_uid;
        stats.ragged_offset_multiplier = 1;
    };
    cases.push_back({"group stats", mutate(group(bshdGraph(true, false)), withGroupStats), true});
    cases.push_back(
        {"group cu_seq_len with padding_mask",
         group(bshdGraph(false, false, true, hipdnn_test_sdk::utilities::CuSeqLenSides::BOTH)),
         true});
    // The batch-mode causal rows ship for gfx942 only.
    if(deviceString == "gfx942")
    {
        cases.push_back({"batch top-left causal at S_q == S_kv", bshdGraph(false, true), true});
        cases.push_back({"batch causal with stats", bshdGraph(true, true), true});
    }
    // Outputs whose slices overlap: batch mode with the O batch stride equal to its head
    // stride, and group mode with an O head stride of 0.
    cases.push_back({"batch O batch stride equal to its head stride",
                     mutate(bshdGraph(false, false),
                            [&](GraphT& graph) {
                                auto& o = tensorNamed(graph, "o");
                                o.strides[0] = o.strides[1];
                            }),
                     false});
    cases.push_back({"group O head stride 0",
                     mutate(group(bshdGraph(false, false)),
                            [&](GraphT& graph) { tensorNamed(graph, "o").strides[1] = 0; }),
                     false});

    Container container;
    auto& manager = container.getEngineManager();
    const auto asmId = asm_sdpa_engine::AsmSdpaEngine::staticId();
    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.name);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            testCase.graph.GetBufferPointer(), testCase.graph.GetSize());
        auto ids = manager.getApplicableEngineIds(handle, graph);
        hipdnn_data_sdk::utilities::sortEngineIds(ids);
        if(testCase.asmServes)
        {
            ASSERT_FALSE(ids.empty());
            EXPECT_EQ(ids.front(), asmId);
        }
        else
        {
            EXPECT_EQ(std::find(ids.begin(), ids.end(), asmId), ids.end());
        }
    }
}
#endif
