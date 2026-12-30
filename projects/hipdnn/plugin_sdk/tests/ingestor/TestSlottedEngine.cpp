// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <hipdnn_flatbuffers_sdk/data_objects/engine_details_generated.h>
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/GenericEngine.hpp>

#include "KernelIngestorTestFixtures.hpp"

/**
 * @file TestSlottedEngine.cpp
 * @brief GenericEngine over the synthetic three-slot engine (prep / dkdv / dq, RFC 0021): the
 *        slot-program plan's launch order and workspace contract, workspace sizing and limit,
 *        `slot.field` knobs, product enumeration, and predictions.
 */
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hipdnn_plugin_sdk::ingestor::testing;
using namespace hipdnn_plugin_sdk::ingestor::testing::slotted;
using hipdnn_plugin_sdk::HipdnnPluginException;

using Settings = std::vector<std::pair<std::string, int64_t>>;
using Kernels = std::vector<std::vector<SlotKernel>>;

constexpr size_t SHARED_ALIGNED = 1024;

std::string idOf(uint8_t seed)
{
    return toString(testId(seed));
}

std::string composite(uint8_t prep, uint8_t dkdv, uint8_t dq)
{
    return "prep=" + idOf(prep) + "|dkdv=" + idOf(dkdv) + "|dq=" + idOf(dq);
}

/// The config of @p settings, kept alive with its buffer.
class Config
{
public:
    explicit Config(const Settings& settings = {})
        : _wrapper(makeIntKnobsEngineConfig(_builder, settings))
    {
    }

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& get() const
    {
        return _wrapper;
    }

private:
    flatbuffers::FlatBufferBuilder _builder;
    hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper _wrapper;
};

StubContext
    build(SlottedEngineFixture& fixture, const TestGraph& graph, const Settings& settings = {})
{
    const Config config(settings);
    return fixture.planFor(graph, config.get());
}

void executeWith(const StubContext& context, void* workspace)
{
    const StubHandle handle;
    context.plan().execute(handle, nullptr, 0, workspace);
}

/// The status and text of the exception @p action throws.
template <typename Action>
std::pair<hipdnnPluginStatus_t, std::string> failureOf(Action&& action)
{
    try
    {
        action();
    }
    catch(const HipdnnPluginException& error)
    {
        return {error.getStatus(), error.what()};
    }
    return {HIPDNN_PLUGIN_STATUS_SUCCESS, "did not throw"};
}

struct Page
{
    uint64_t total = 0;
    std::vector<std::string> ids;
    std::vector<std::vector<std::string>> knobIds;
    std::string problemFeatures;
};

Page enumerate(SlottedEngineFixture& fixture,
               const TestGraph& graph,
               const Settings& settings,
               uint64_t offset,
               uint64_t limit)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    StubHandle handle;
    const Config config(settings);
    hipdnnPluginConstData_t details{};
    fixture.engine().enumerateCandidates(handle, graph, config.get(), offset, limit, details);
    const auto* page = GetEngineDetails(details.ptr)->candidate_page();
    Page result;
    result.total = page->total_count();
    result.problemFeatures = page->problem_features()->str();
    if(page->candidates() == nullptr)
    {
        return result;
    }
    for(const auto* candidate : *page->candidates())
    {
        result.ids.push_back(candidate->id()->str());
        auto& knobs = result.knobIds.emplace_back();
        for(const auto* setting : *candidate->knob_settings())
        {
            knobs.push_back(setting->knob_id()->str());
        }
    }
    return result;
}

/// The default three-slot engine and the graph it matches. Tests with a custom kernel catalog
/// construct their own SlottedEngineFixture.
class TestSlottedEngineDefault : public ::testing::Test
{
protected:
    SlottedEngineFixture _fixture;
    const TestGraph _graph{makeGraphId(1)};
};

TEST_F(TestSlottedEngineDefault, RunsThePicksInSlotOrderWithTheUnshiftedWorkspaceBase)
{
    const auto context = build(_fixture, _graph);

    std::vector<char> workspace(SHARED_ALIGNED + 16384);
    executeWith(context, workspace.data());

    const auto& launches = _fixture.log().launches;
    ASSERT_EQ(launches.size(), 3U);
    EXPECT_EQ(_fixture.log().slotOrder(), (std::vector<std::string>{"prep", "dkdv", "dq"}));
    EXPECT_EQ(launches[0].kernel, testId(0x11));
    EXPECT_EQ(launches[1].kernel, testId(0x21));
    EXPECT_EQ(launches[2].kernel, testId(0x31));
    for(const auto& launch : launches)
    {
        EXPECT_EQ(launch.workspace, workspace.data()) << launch.slot << " got a shifted base";
        // The offsets come from the graph match's tokens, read when the plan was built.
        EXPECT_EQ(launch.scratchOffset, static_cast<int64_t>(SHARED_ALIGNED));
        EXPECT_EQ(launch.deltaOffset, DELTA_OFFSET);
    }

    // Picks prep_a (0), dkdv_a (4096), dq_a (2048): scratch is reused, not summed.
    const StubHandle handle;
    EXPECT_EQ(context.plan().getWorkspaceSize(handle), SHARED_ALIGNED + 4096);
}

TEST_F(TestSlottedEngineDefault, ASlottedPlanIsNotSaveableThoughEachSlotsPickIsAGenericPlan)
{
    const auto context = build(_fixture, _graph);

    // IPlan::saveablePlan() stays null for a slot program: a provider reaches the program
    // through the plan types, and its picks are, on their own, saveable GenericPlans.
    EXPECT_EQ(context.plan().saveablePlan(), nullptr);
}

TEST_F(TestSlottedEngineDefault,
       TheEnginesMaximumIsTheAlignedSharedRegionPlusTheLargestSurvivingScratch)
{
    const StubHandle handle;

    const Config none;
    EXPECT_EQ(_fixture.engine().getMaxWorkspaceSize(handle, _graph, none.get()),
              SHARED_ALIGNED + 16384);

    // dkdv_b (16384) leaves with the pin; dq_b (12288) is now the largest.
    const Config pinned({{"dkdv.block_m", 64}});
    EXPECT_EQ(_fixture.engine().getMaxWorkspaceSize(handle, _graph, pinned.get()),
              SHARED_ALIGNED + 12288);
}

TEST(TestSlottedEngine, ANullWorkspaceIsRejectedAgainstTheTotalNotTheScratchAlone)
{
    // No kernel needs scratch, so only the shared region makes a workspace necessary.
    const Kernels noScratch{
        {{0x11, "prep_a", 64, 0}}, {{0x21, "dkdv_a", 64, 0}}, {{0x31, "dq_a", 64, 0}}};
    SlottedEngineFixture fixture(noScratch);
    const TestGraph graph(makeGraphId(1));
    const auto context = build(fixture, graph);

    const auto [status, text] = failureOf([&] { executeWith(context, nullptr); });

    EXPECT_EQ(status, HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
    EXPECT_TRUE(fixture.log().launches.empty()) << "no slot may run before the check";
}

TEST(TestSlottedEngine, AnEngineWithNoSharedRegionAndNoScratchRunsWithoutAWorkspace)
{
    const Kernels noScratch{
        {{0x11, "prep_a", 64, 0}}, {{0x21, "dkdv_a", 64, 0}}, {{0x31, "dq_a", 64, 0}}};
    SlottedEngineFixture fixture(noScratch);
    graphMatchConfig().sharedBytes = 0;
    const TestGraph graph(makeGraphId(1));
    const StubHandle handle;
    const auto context = build(fixture, graph);

    EXPECT_EQ(context.plan().getWorkspaceSize(handle), 0U);
    EXPECT_NO_THROW(executeWith(context, nullptr));
    EXPECT_EQ(fixture.log().launches.size(), 3U);
}

TEST(TestSlottedEngine, TheWorkspaceLimitPrunesAKernelWhoseTotalExceedsIt)
{
    // dq's first kernel needs 12288 of scratch; with the 1024 shared region it is over 9000.
    const Kernels kernels{{{0x11, "prep_a", 64, 0}},
                          {{0x21, "dkdv_a", 64, 4096}},
                          {{0x31, "dq_big", 64, 12288}, {0x32, "dq_small", 128, 100}}};
    SlottedEngineFixture fixture(kernels);
    const TestGraph graph(makeGraphId(1));
    const StubHandle handle;
    const Settings limit{{hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME, 9000}};

    const auto context = build(fixture, graph, limit);
    std::vector<char> workspace(9000);
    executeWith(context, workspace.data());

    ASSERT_EQ(fixture.log().launches.size(), 3U);
    EXPECT_EQ(fixture.log().launches[2].kernel, testId(0x32)) << "dq_big is over the limit";
    EXPECT_EQ(context.plan().getWorkspaceSize(handle), SHARED_ALIGNED + 4096);

    const Config config(limit);
    EXPECT_EQ(fixture.engine().getMaxWorkspaceSize(handle, graph, config.get()),
              SHARED_ALIGNED + 4096);
}

/// One kernel per slot; the shared region is 1000 bytes, which is 1024 aligned.
Kernels singleKernels(int64_t dkdvScratch)
{
    return {
        {{0x11, "prep_a", 64, 0}}, {{0x21, "dkdv_a", 64, dkdvScratch}}, {{0x31, "dq_a", 64, 0}}};
}

TEST(TestSlottedEngine, ALimitEqualToTheKernelTotalAcceptsItAndOneByteBelowPrunesIt)
{
    SlottedEngineFixture fixture(singleKernels(4096));
    const TestGraph graph(makeGraphId(1));
    const StubHandle handle;
    constexpr int64_t TOTAL = SHARED_ALIGNED + 4096;

    const auto context
        = build(fixture, graph, {{hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME, TOTAL}});
    EXPECT_EQ(context.plan().getWorkspaceSize(handle), static_cast<size_t>(TOTAL));

    const auto failure = failureOf([&] {
        build(fixture, graph, {{hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME, TOTAL - 1}});
    });
    EXPECT_EQ(failure.first, HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
    EXPECT_NE(failure.second.find("no kernel in slot 'dkdv' within the workspace limit"),
              std::string::npos)
        << failure.second;
}

TEST(TestSlottedEngine, ALimitEqualToTheAlignedSharedRegionAcceptsItAndOneByteBelowDeclines)
{
    SlottedEngineFixture fixture(singleKernels(0));
    const TestGraph graph(makeGraphId(1));
    const StubHandle handle;

    const auto context = build(
        fixture, graph, {{hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME, SHARED_ALIGNED}});
    EXPECT_EQ(context.plan().getWorkspaceSize(handle), SHARED_ALIGNED);

    // The limit is judged against the aligned region: 1000 raw bytes still decline at 1000 and
    // at 1023, naming the shared region rather than a slot.
    for(const int64_t limit : {int64_t{1000}, static_cast<int64_t>(SHARED_ALIGNED) - 1})
    {
        const auto failure = failureOf([&] {
            build(fixture, graph, {{hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME, limit}});
        });
        EXPECT_EQ(failure.first, HIPDNN_PLUGIN_STATUS_INVALID_VALUE) << limit;
        EXPECT_NE(failure.second.find("declines the graph: its shared workspace region of 1000 "
                                      "bytes (1024 aligned) exceeds the workspace limit of "
                                      + std::to_string(limit) + " bytes"),
                  std::string::npos)
            << failure.second;
        const Config config({{hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME, limit}});
        EXPECT_EQ(failureOf([&] {
                      fixture.engine().getMaxWorkspaceSize(handle, graph, config.get());
                  }).first,
                  HIPDNN_PLUGIN_STATUS_INVALID_VALUE)
            << limit;
    }
}

TEST_F(TestSlottedEngineDefault, AdvertisesOneKnobPerSlotFieldWithValuesOverThatSlotsCatalog)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    StubHandle handle;
    hipdnnPluginConstData_t details{};
    _fixture.engine().getDetails(handle, _graph, details);

    std::set<std::string> ids;
    std::vector<int64_t> dkdvValues;
    for(const auto* knob : *GetEngineDetails(details.ptr)->knobs())
    {
        ids.insert(knob->knob_id()->str());
        if(knob->knob_id()->str() == "dkdv.block_m")
        {
            for(const auto value : *knob->constraint_as_IntConstraint()->valid_values())
            {
                dkdvValues.push_back(value);
            }
            EXPECT_EQ(knob->default_value_as_IntValue()->value(), 64);
        }
    }

    EXPECT_EQ(ids,
              (std::set<std::string>{hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME,
                                     "prep.block_m",
                                     "dkdv.block_m",
                                     "dq.block_m"}));
    std::sort(dkdvValues.begin(), dkdvValues.end());
    EXPECT_EQ(dkdvValues, (std::vector<int64_t>{64, 128, 256}));
}

TEST_F(TestSlottedEngineDefault, ASlotKnobFiltersThatSlotOnly)
{
    const auto context = build(_fixture, _graph, {{"dkdv.block_m", 256}, {"dq.block_m", 128}});

    std::vector<char> workspace(SHARED_ALIGNED + 16384);
    executeWith(context, workspace.data());

    ASSERT_EQ(_fixture.log().launches.size(), 3U);
    EXPECT_EQ(_fixture.log().launches[0].kernel, testId(0x11)) << "prep was not pinned";
    EXPECT_EQ(_fixture.log().launches[1].kernel, testId(0x23));
    EXPECT_EQ(_fixture.log().launches[2].kernel, testId(0x32));
}

TEST_F(TestSlottedEngineDefault, APinnedSlotKnobSizesThePlanFromThePinnedKernel)
{
    const StubHandle handle;

    // dkdv.block_m = 256 selects dkdv_c (8192 of scratch); the others keep their first kernels
    // (prep_a 0, dq_a 2048), and scratch is reused, not summed.
    const auto pinned = build(_fixture, _graph, {{"dkdv.block_m", 256}});
    EXPECT_EQ(pinned.plan().getWorkspaceSize(handle), SHARED_ALIGNED + 8192);

    const auto unpinned = build(_fixture, _graph);
    EXPECT_EQ(unpinned.plan().getWorkspaceSize(handle), SHARED_ALIGNED + 4096);
}

TEST_F(TestSlottedEngineDefault, ASettingThatEmptiesASlotIsRejectedByTheSettingsAndByThePlanBuild)
{
    StubHandle handle;
    const Config config({{"dkdv.block_m", 999}});
    StubContext context;

    const auto settingsFailure
        = failureOf([&] { static_cast<void>(_fixture.settingsFor(_graph, config.get())); });

    EXPECT_EQ(settingsFailure.first, HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
    EXPECT_NE(settingsFailure.second.find("dkdv.block_m"), std::string::npos)
        << settingsFailure.second;

    const auto buildFailure = failureOf([&] {
        _fixture.engine().initializeExecutionContext(handle, _graph, config.get(), context);
    });

    EXPECT_EQ(buildFailure.first, HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
    EXPECT_NE(buildFailure.second.find("dkdv.block_m"), std::string::npos) << buildFailure.second;
}

TEST_F(TestSlottedEngineDefault, ABareFieldNameIsNotAKnob)
{
    const auto failure = failureOf([&] { enumerate(_fixture, _graph, {{BLOCK_M, 64}}, 0, 10); });

    EXPECT_EQ(failure.first, HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
    EXPECT_EQ(failure.second, "Unknown or duplicate enumeration knob 'block_m'");
}

TEST_F(TestSlottedEngineDefault, AKernelThatFailsToBuildCostsOnlyItsSlotsPick)
{
    _fixture.log().failingPrepare = {testId(0x21)};

    const auto context = build(_fixture, _graph);
    std::vector<char> workspace(SHARED_ALIGNED + 16384);
    executeWith(context, workspace.data());

    ASSERT_EQ(_fixture.log().launches.size(), 3U);
    EXPECT_EQ(_fixture.log().launches[0].kernel, testId(0x11));
    EXPECT_EQ(_fixture.log().launches[1].kernel, testId(0x22)) << "dkdv falls to its next kernel";
    EXPECT_EQ(_fixture.log().launches[2].kernel, testId(0x31));
}

TEST_F(TestSlottedEngineDefault,
       AKernelWhoseBuildRejectsTheProblemEndsThePlanBuildInsteadOfFallingBack)
{
    // INVALID_VALUE is the caller's problem, not the kernel's: the next kernel is not tried.
    _fixture.log().failingPrepareWithStatus[testId(0x21)] = HIPDNN_PLUGIN_STATUS_INVALID_VALUE;

    const auto failure = failureOf([&] { build(_fixture, _graph); });

    EXPECT_EQ(failure.first, HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
}

TEST_F(TestSlottedEngineDefault, AKernelWhoseBuildFailsWithAnotherStatusCostsOnlyItsSlotsPick)
{
    _fixture.log().failingPrepareWithStatus[testId(0x21)] = HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR;

    const auto context = build(_fixture, _graph);
    std::vector<char> workspace(SHARED_ALIGNED + 16384);
    executeWith(context, workspace.data());

    ASSERT_EQ(_fixture.log().launches.size(), 3U);
    EXPECT_EQ(_fixture.log().launches[1].kernel, testId(0x22)) << "dkdv falls to its next kernel";
}

TEST_F(TestSlottedEngineDefault, ASlotWithNoBuildableKernelFailsThePlanNamingTheSlot)
{
    _fixture.log().failingPrepare = {testId(0x31), testId(0x32)};

    const auto failure = failureOf([&] { build(_fixture, _graph); });

    EXPECT_EQ(failure.first, HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
    EXPECT_NE(failure.second.find("could not build a plan for any of its 2 applicable kernel(s) "
                                  "in slot 'dq'"),
              std::string::npos)
        << failure.second;
}

TEST_F(TestSlottedEngineDefault, DeclinesAGraphTheGraphMatchRefuses)
{
    graphMatchConfig().declines = true;
    StubHandle handle;

    EXPECT_FALSE(_fixture.engine().isApplicable(handle, _graph));
    const auto failure = failureOf([&] { build(_fixture, _graph); });
    EXPECT_EQ(failure.first, HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
    EXPECT_NE(failure.second.find("graph_match declined the graph"), std::string::npos);
}

TEST_F(TestSlottedEngineDefault, EnumerationListsTheProductInSlotOrderWithCompositeIds)
{
    const auto page = enumerate(_fixture, _graph, {}, 0, 100);

    EXPECT_EQ(page.total, 12U);
    ASSERT_EQ(page.ids.size(), 12U);
    EXPECT_EQ(page.ids.front(), composite(0x11, 0x21, 0x31));
    EXPECT_EQ(page.ids[1], composite(0x11, 0x21, 0x32)) << "the last slot varies fastest";
    EXPECT_EQ(page.ids[2], composite(0x11, 0x22, 0x31));
    EXPECT_EQ(page.ids.back(), composite(0x12, 0x23, 0x32));
    EXPECT_EQ(std::set<std::string>(page.ids.begin(), page.ids.end()).size(), 12U);
    for(const auto& knobs : page.knobIds)
    {
        EXPECT_EQ(std::set<std::string>(knobs.begin(), knobs.end()),
                  (std::set<std::string>{"prep.block_m", "dkdv.block_m", "dq.block_m"}));
    }
}

TEST_F(TestSlottedEngineDefault, EnumerationPagesAreStableAndConcatenateToTheWholeProduct)
{
    const auto whole = enumerate(_fixture, _graph, {}, 0, 100).ids;

    std::vector<std::string> paged;
    for(uint64_t offset = 0; offset < 12; offset += 5)
    {
        const auto page = enumerate(_fixture, _graph, {}, offset, 5);
        EXPECT_EQ(page.total, 12U);
        paged.insert(paged.end(), page.ids.begin(), page.ids.end());
    }

    EXPECT_EQ(paged, whole);
    EXPECT_TRUE(enumerate(_fixture, _graph, {}, 12, 5).ids.empty());
    EXPECT_EQ(failureOf([&] { enumerate(_fixture, _graph, {}, 13, 5); }).first,
              HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
}

TEST(TestSlottedEngine, EnumerationOfALargeProductPagesWithoutMaterializingIt)
{
    // 60 x 60 x 60 = 216000 combinations; a page asks for ten near the end.
    Kernels kernels(3);
    static const std::vector<std::string> s_names = [] {
        std::vector<std::string> names;
        names.reserve(180);
        for(int i = 0; i < 180; ++i)
        {
            names.push_back("kernel_" + std::to_string(i));
        }
        return names;
    }();
    for(size_t slot = 0; slot < 3; ++slot)
    {
        for(size_t i = 0; i < 60; ++i)
        {
            const auto index = slot * 60 + i;
            kernels[slot].push_back({static_cast<uint8_t>(index + 1),
                                     s_names[index].c_str(),
                                     static_cast<int64_t>(i),
                                     0});
        }
    }
    SlottedEngineFixture fixture(kernels);
    const TestGraph graph(makeGraphId(1));

    const auto page = enumerate(fixture, graph, {}, 215990, 10);

    EXPECT_EQ(page.total, 216000U);
    ASSERT_EQ(page.ids.size(), 10U);
    EXPECT_EQ(page.ids.back(), composite(60, 120, 180));
    EXPECT_EQ(page.ids.front(), composite(60, 120, 171));
}

TEST_F(TestSlottedEngineDefault, AKnobPinNarrowsOnlyItsSlotsFactorOfTheProduct)
{
    const auto page = enumerate(_fixture, _graph, {{"dkdv.block_m", 128}}, 0, 100);

    EXPECT_EQ(page.total, 4U);
    for(const auto& id : page.ids)
    {
        EXPECT_NE(id.find("dkdv=" + idOf(0x22)), std::string::npos) << id;
    }
}

TEST_F(TestSlottedEngineDefault, ACandidatesKnobSettingsReplayToExactlyThatCandidate)
{
    StubHandle handle;
    hipdnnPluginConstData_t details{};
    const Config none;
    _fixture.engine().enumerateCandidates(handle, _graph, none.get(), 7, 1, details);
    const auto* candidate = hipdnn_flatbuffers_sdk::data_objects::GetEngineDetails(details.ptr)
                                ->candidate_page()
                                ->candidates()
                                ->Get(0);
    Settings pins;
    for(const auto* setting : *candidate->knob_settings())
    {
        pins.emplace_back(setting->knob_id()->str(), setting->value_as_IntValue()->value());
    }
    const auto expected = candidate->id()->str();

    const auto replayed = enumerate(_fixture, _graph, pins, 0, 100);

    EXPECT_EQ(replayed.total, 1U);
    EXPECT_EQ(replayed.ids, (std::vector<std::string>{expected}));
}

TEST(TestSlottedEngine, ADuplicateKnobTupleWithinASlotIsAnErrorNamingTheSlot)
{
    // Two dkdv kernels share block_m = 64, the slot's only knob, and differ in scratch.
    const Kernels kernels{{{0x11, "prep_a", 64, 0}},
                          {{0x21, "dkdv_a", 64, 4096}, {0x22, "dkdv_b", 64, 8192}},
                          {{0x31, "dq_a", 64, 0}}};
    SlottedEngineFixture fixture(kernels);
    const TestGraph graph(makeGraphId(1));

    const auto failure = failureOf([&] { enumerate(fixture, graph, {}, 0, 10); });

    EXPECT_EQ(failure.first, HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
    EXPECT_NE(failure.second.find("slot 'dkdv'"), std::string::npos) << failure.second;
}

TEST_F(TestSlottedEngineDefault, TheWorkspaceTokensStayOutOfTheProblemFeatures)
{
    const auto features
        = nlohmann::json::parse(enumerate(_fixture, _graph, {}, 0, 1).problemFeatures);

    bool sawOrdinaryToken = false;
    for(const auto& [key, value] : features.items())
    {
        EXPECT_EQ(key.find("ws."), std::string::npos) << key;
        sawOrdinaryToken = sawOrdinaryToken || key.find(SEQLEN_TOKEN) != std::string::npos;
    }
    EXPECT_TRUE(sawOrdinaryToken) << "a non-ws graph-match token must remain a feature";
}

TEST_F(TestSlottedEngineDefault, AConfigurationPredictionIsUnavailableWithoutAValidProgramRecord)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    StubHandle handle;
    const Config config;

    const auto prediction = _fixture.engine().getPrediction(
        handle, _graph, config.get(), HIPDNN_ENGINE_PREDICTION_CONFIGURATION, true);

    EXPECT_EQ(prediction.status, PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(prediction.engine_config, nullptr);
    EXPECT_NE(prediction.reason.find("No valid program record exists"), std::string::npos)
        << prediction.reason;
}

TEST(TestSlottedEngine, AMultiLaunchSlotBesideSingleLaunchSlotsIsApplicableAndBuilds)
{
    SlottedEngineFixture fixture(defaultSlotKernels(), {}, {{1, {"decode", "merge"}}});
    const TestGraph graph(makeGraphId(1));
    StubHandle handle;

    EXPECT_TRUE(fixture.engine().isApplicable(handle, graph));
    const auto context = build(fixture, graph);
    std::vector<char> workspace(SHARED_ALIGNED + 16384);
    executeWith(context, workspace.data());

    EXPECT_EQ(fixture.log().slotOrder(), (std::vector<std::string>{"prep", "dkdv", "dq"}));
    EXPECT_EQ(fixture.log().launches[1].kernel, testId(0x21));
}

TEST(TestSlottedEngine, SavedGraphRetainsSerializedBytesOnlyWithSerializationNoteAndNonEmptyGraph)
{
    const auto note
        = static_cast<int32_t>(HIPDNN_BEHAVIOR_NOTE_SUPPORTS_EXECUTION_PLAN_SERIALIZATION);
    const TestGraph graph(makeGraphId(0x41));
    const TestGraphWithoutBytes emptyGraph;

    // Without the opt-in flag (even with the behavior note), savedGraph() stays null.
    {
        SlottedEngineFixture fixture(defaultSlotKernels(), {}, {}, {}, {note}, false);
        const auto context = build(fixture, graph);
        const auto* plan = static_cast<const SlotProgramPlan<StubHandle>*>(&context.plan());
        EXPECT_EQ(plan->savedGraph(), nullptr);
    }

    // With retainGraphForSlotSerialization=true and non-empty graph bytes, savedGraph() retains an
    // exact copy.
    {
        SlottedEngineFixture fixture(defaultSlotKernels(), {}, {}, {}, {note}, true);
        const auto context = build(fixture, graph);
        const auto* plan = static_cast<const SlotProgramPlan<StubHandle>*>(&context.plan());
        ASSERT_NE(plan->savedGraph(), nullptr);
        const auto expected = graph.bytes();
        ASSERT_EQ(plan->savedGraph()->size(), expected.size);
        EXPECT_EQ(std::memcmp(plan->savedGraph()->data(), expected.data, expected.size), 0);
    }

    // With retainGraphForSlotSerialization=true and empty graph bytes, savedGraph() stays null.
    {
        SlottedEngineFixture fixture(defaultSlotKernels(), {}, {}, {}, {note}, true);
        const auto context = build(fixture, emptyGraph);
        const auto* plan = static_cast<const SlotProgramPlan<StubHandle>*>(&context.plan());
        EXPECT_EQ(plan->savedGraph(), nullptr);
    }

    // With retainGraphForSlotSerialization=true and non-null zero-length graph bytes,
    // savedGraph() also stays null.
    {
        class TestGraphWithZeroSizeBytes : public TestGraph
        {
        public:
            hipdnn_flatbuffers_sdk::flatbuffer_utilities::SerializedBlobView bytes() const override
            {
                static constexpr uint8_t SENTINEL = 0;
                return {&SENTINEL, 0};
            }
        };
        const TestGraphWithZeroSizeBytes zeroSizeGraph;
        SlottedEngineFixture fixture(defaultSlotKernels(), {}, {}, {}, {note}, true);
        const auto context = build(fixture, zeroSizeGraph);
        const auto* plan = static_cast<const SlotProgramPlan<StubHandle>*>(&context.plan());
        EXPECT_EQ(plan->savedGraph(), nullptr);
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
