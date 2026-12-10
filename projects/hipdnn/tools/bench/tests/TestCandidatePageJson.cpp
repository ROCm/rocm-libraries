// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestCandidatePageJson.cpp
 * @brief Covers the JSON a catalog enumeration or sweep prints: the graph it names and the
 *        candidates it lists.
 */

#include <gtest/gtest.h>

#include <hipdnn_bench/CandidatePageJson.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/ingestor/SlotProgramBenchmark.hpp>

#include <algorithm>
#include <array>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace hipdnn_bench
{
namespace
{

hipdnn_frontend::EngineCandidatePage twoCandidatePage()
{
    hipdnn_frontend::EngineCandidatePage page;
    page.engineId = 7;
    page.engineName = "hipkernel:Example";
    page.engineDescriptorId = "4e06e981-aaf2-4fe1-836d-09c221009a0c";
    // The engine's structural hash of the graph, as GenericPlanBuilder fills it.
    page.graphId = "4872434071279366875";
    page.deviceId = "device-0";
    page.deviceArch = "gfx942:sramecc+:xnack-";
    page.totalCount = 2;
    hipdnn_frontend::EngineCandidate small;
    small.id = "kernel-64";
    small.variant.knobSettings["block_size"] = int64_t{64};
    hipdnn_frontend::EngineCandidate large;
    large.id = "kernel-256";
    large.variant.knobSettings["block_size"] = int64_t{256};
    page.candidates = {small, large};
    return page;
}

} // namespace

TEST(TestCandidatePageJson, TheGraphIsNamedByTheKeyAndIdGivenNotThePagesOwn)
{
    const auto json = pageJson(twoCandidatePage(), "1729", "6808882c-5c0a-8e85-8817-bfdd64ff94f2");
    EXPECT_EQ(json.at("graph_key"), "1729");
    EXPECT_EQ(json.at("graph_id"), "6808882c-5c0a-8e85-8817-bfdd64ff94f2");
}

namespace
{

/// One tensor in, one out, under @p name and @p id: enough content to key.
std::vector<uint8_t> tinyGraph(const std::string& name, uint8_t id, int64_t width)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    fb::GraphT graph;
    graph.name = name;
    std::array<uint8_t, 16> bytes{};
    bytes[0] = id;
    graph.id = std::make_unique<fb::Uuid>(flatbuffers::span<const uint8_t, 16>(bytes));
    auto tensor = std::make_unique<fb::TensorAttributesT>();
    tensor->uid = 7;
    tensor->dims = {1, width};
    tensor->strides = {width, 1};
    graph.tensors.push_back(std::move(tensor));
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(fb::Graph::Pack(builder, &graph));
    return {builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize()};
}

} // namespace

TEST(TestCandidatePageJson, AGraphsContentKeyIgnoresItsNameAndId)
{
    const auto left = tinyGraph("left", 1, 8);
    const auto right = tinyGraph("right", 2, 8);
    EXPECT_EQ(graphContentKey(left.data(), left.size()),
              graphContentKey(right.data(), right.size()));

    const auto wider = tinyGraph("left", 1, 16);
    EXPECT_NE(graphContentKey(left.data(), left.size()),
              graphContentKey(wider.data(), wider.size()));
}

TEST(TestCandidatePageJson, TheContentKeyIsTheIngestorsGraphContentKeyInDecimal)
{
    // The kernel ingestor names a catalog page by the same value, so one graph has one key.
    const auto graph = tinyGraph("g", 1, 8);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapped(graph.data(),
                                                                             graph.size());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphContentKey key{wrapped};
    EXPECT_EQ(graphContentKey(graph.data(), graph.size()), std::to_string(key.hash()));
}

TEST(TestCandidatePageJson, BytesThatAreNotAGraphHaveNoContentKey)
{
    const std::vector<uint8_t> noise{1, 2, 3, 4};
    EXPECT_THROW(graphContentKey(noise.data(), noise.size()), std::exception);
}

TEST(TestCandidatePageJson, EveryCandidateKeepsItsIdAndKnobTuple)
{
    const auto json = pageJson(twoCandidatePage(), "key", "graph");
    ASSERT_EQ(json.at("candidates").size(), 2U);
    EXPECT_EQ(json.at("candidates")[0].at("id"), "kernel-64");
    EXPECT_EQ(json.at("candidates")[0].at("knob_settings"), nlohmann::json({{"block_size", 64}}));
    EXPECT_EQ(json.at("candidates")[1].at("knob_settings"), nlohmann::json({{"block_size", 256}}));
    EXPECT_EQ(json.at("engine_descriptor_id"), "4e06e981-aaf2-4fe1-836d-09c221009a0c");
    EXPECT_EQ(json.at("total_count"), 2U);
    EXPECT_TRUE(json.at("next_offset").is_null());
}

TEST(TestCandidatePageJson, ThePageCarriesTheFeatureSemanticsRevisionItsPluginReported)
{
    // uhd_gen copies this key onto every catalog row it builds from the page, and reads a
    // missing one as "unrecorded" without failing, so its name and value are pinned here.
    auto page = twoCandidatePage();
    page.featureSemanticsRevision = 2;
    EXPECT_EQ(pageJson(page, "key", "graph").at("feature_semantics_revision"), 2);

    // A plugin that reports none: the key is still written, as null.
    page.featureSemanticsRevision.reset();
    const auto json = pageJson(page, "key", "graph");
    ASSERT_TRUE(json.contains("feature_semantics_revision"));
    EXPECT_TRUE(json.at("feature_semantics_revision").is_null());
}

TEST(TestCandidatePageJson, AKnobTupleOfEveryValueTypeReadsBack)
{
    const std::map<hipdnn_frontend::KnobType_t, hipdnn_frontend::KnobValueVariant> knobs{
        {"block_size", int64_t{128}}, {"scale", 0.5}, {"layout", std::string("nhwc")}};
    EXPECT_EQ(knobJson(knobs),
              nlohmann::json({{"block_size", 128}, {"layout", "nhwc"}, {"scale", 0.5}}));
}

TEST(TestCandidatePageJson, ASweepResultIsTheEntryUhdGenReads)
{
    // uhd_gen's test_generate reads the same staged entry through collect_graph, so a key
    // renamed on either side fails one of the two.
    CandidateOutcome outcome;
    outcome.rank = 0;
    outcome.succeeded = true;
    outcome.iterationsRun = 40;
    outcome.numericallyValid = true;
    outcome.validation = "agrees_with_catalog: 2 of 2 cross-checked candidates that wrote "
                         "their output produced it";
    outcome.minTimeMs = 2.0F;
    outcome.avgTimeMs = 2.75F;
    outcome.robustTimeMs = 2.5F;
    outcome.stddevMs = 0.125F;
    outcome.converged = true;

    const auto samplePath = hipdnn_data_sdk::utilities::getCurrentExecutableDirectory()
                            / HIPDNN_TEST_DATA_RELDIR / HIPDNN_BENCH_CSV_SAMPLE_SUBDIR
                            / "hipdnn_bench_sweep_result.json";
    std::ifstream sample(samplePath);
    ASSERT_TRUE(sample.good()) << samplePath;
    EXPECT_EQ(sweepResultJson("kernel-a",
                              nlohmann::json{{"tile_m", 32}},
                              nlohmann::json{{"kernel.tile_m", 32}},
                              outcome),
              nlohmann::json::parse(sample));
}

TEST(TestCandidatePageJson, AnUntimedSweepResultHasNullTimingsAndItsReason)
{
    CandidateOutcome outcome;
    outcome.succeeded = false;
    outcome.avgTimeMs = 2.75F;
    const auto entry
        = sweepResultJson("kernel-b", nlohmann::json::object(), nlohmann::json::object(), outcome);
    EXPECT_FALSE(entry.at("is_valid").get<bool>());
    EXPECT_TRUE(entry.at("avg_time_ms").is_null());
    EXPECT_EQ(entry.at("skip_reason").get<std::string>().rfind("config_not_applicable", 0), 0U);
}

TEST(TestCandidatePageJson, OnlyASlottedSweepResultCarriesASlotReference)
{
    const CandidateOutcome outcome;
    const auto unslotted
        = sweepResultJson("kernel-c", nlohmann::json::object(), nlohmann::json::object(), outcome);
    EXPECT_FALSE(unslotted.contains("slot_reference"));
    const auto slotted = sweepResultJson(
        "prep=a|dq=b", nlohmann::json::object(), nlohmann::json::object(), outcome, "prep|dq");
    EXPECT_EQ(slotted.at("slot_reference"), "prep|dq");
    EXPECT_EQ(sweepResultJson("prep=a|dq=c",
                              nlohmann::json::object(),
                              nlohmann::json::object(),
                              outcome,
                              std::string())
                  .at("slot_reference"),
              "");
}

namespace
{

// The synthetic 3-slot engine of uhd_gen's tests/fixtures/slotted_sweep.csv: prep has two
// kernels, dkdv three, dq two. Ids are lowercase UUID text, as the runtime prints them.
const std::vector<std::string> PREP{"11111111-0000-4000-8000-000000000001",
                                    "11111111-0000-4000-8000-000000000002"};
const std::vector<std::string> DKDV{"22222222-0000-4000-8000-000000000001",
                                    "22222222-0000-4000-8000-000000000002",
                                    "22222222-0000-4000-8000-000000000003"};
const std::vector<std::string> DQ{"33333333-0000-4000-8000-000000000001",
                                  "33333333-0000-4000-8000-000000000002"};

/// The product, first slot varying slowest, as GenericPlanBuilder enumerates it.
std::vector<std::string> slottedCatalog()
{
    std::vector<std::string> ids;
    for(const auto& prep : PREP)
    {
        for(const auto& dkdv : DKDV)
        {
            for(const auto& dq : DQ)
            {
                std::string id = "prep=";
                id.append(prep).append("|dkdv=").append(dkdv).append("|dq=").append(dq);
                ids.push_back(std::move(id));
            }
        }
    }
    return ids;
}

/// The marks by candidate id, so a test does not depend on catalog order.
std::map<std::string, std::string> marksById(const std::vector<std::string>& ids)
{
    const auto references = slotReferences(ids);
    std::map<std::string, std::string> marks;
    for(size_t index = 0; index < ids.size(); ++index)
    {
        marks[ids[index]] = slotReferenceText(references.marks[index]);
    }
    return marks;
}

} // namespace

TEST(TestCandidatePageJson, ABareKernelIdHasNoSlotsAndAMalformedCompositeThrows)
{
    EXPECT_TRUE(slotKernels(PREP[0]).empty());
    EXPECT_THROW(slotKernels("prep=" + PREP[0] + "|dkdv"), std::runtime_error);
    EXPECT_THROW(slotKernels("prep=" + PREP[0] + "|"), std::runtime_error);
    EXPECT_THROW(slotKernels("=" + PREP[0]), std::runtime_error);
}

TEST(TestCandidatePageJson, TheReferenceProgramBelongsToEverySlotAndAVariedSlotToItself)
{
    const auto ids = slottedCatalog();
    const auto references = slotReferences(ids);
    ASSERT_EQ(references.slots, (std::vector<std::string>{"prep", "dkdv", "dq"}));
    ASSERT_EQ(references.marks.size(), ids.size());

    const auto at = [](size_t prep, size_t dkdv, size_t dq) {
        return "prep=" + PREP[prep] + "|dkdv=" + DKDV[dkdv] + "|dq=" + DQ[dq];
    };
    const auto marks = marksById(ids);
    EXPECT_EQ(ids[references.program], at(0, 0, 0));
    EXPECT_EQ(marks.at(at(0, 0, 0)), "prep|dkdv|dq");
    EXPECT_EQ(marks.at(at(1, 0, 0)), "prep");
    EXPECT_EQ(marks.at(at(0, 1, 0)), "dkdv");
    EXPECT_EQ(marks.at(at(0, 2, 0)), "dkdv");
    EXPECT_EQ(marks.at(at(0, 0, 1)), "dq");
    // Two slots off their picks is no slot's row.
    EXPECT_EQ(marks.at(at(1, 1, 0)), "");
    EXPECT_EQ(marks.at(at(1, 2, 1)), "");
    // 1 + (2-1) + (3-1) + (2-1) rows train a slot; the other 7 of 12 train none.
    const auto trains = [&](const std::string& slot) {
        return std::count_if(marks.begin(), marks.end(), [&](const auto& entry) {
            return ("|" + entry.second + "|").find("|" + slot + "|") != std::string::npos;
        });
    };
    EXPECT_EQ(trains("prep"), 2);
    EXPECT_EQ(trains("dkdv"), 3);
    EXPECT_EQ(trains("dq"), 2);
}

TEST(TestCandidatePageJson, TheReferencePickIsFirstInKernelIdOrderNotCatalogOrder)
{
    auto ids = slottedCatalog();
    const auto forward = marksById(ids);
    std::reverse(ids.begin(), ids.end());
    EXPECT_EQ(marksById(ids), forward);
    EXPECT_EQ(slotReferences(ids).program, ids.size() - 1);
}

TEST(TestCandidatePageJson, AnUnslottedCatalogHasNoSlotReferences)
{
    const auto references = slotReferences({PREP[0], PREP[1]});
    EXPECT_TRUE(references.slots.empty());
    EXPECT_TRUE(references.marks.empty());
    EXPECT_TRUE(slotReferences({}).slots.empty());
    EXPECT_THROW(slotReferences({PREP[0], "prep=" + PREP[0]}), std::runtime_error);
}

TEST(TestCandidatePageJson, ACatalogThatIsNotAProductOfItsSlotsHasNoReferenceProgram)
{
    auto ids = slottedCatalog();
    ids.erase(std::remove(
                  ids.begin(), ids.end(), "prep=" + PREP[0] + "|dkdv=" + DKDV[0] + "|dq=" + DQ[0]),
              ids.end());
    EXPECT_THROW(slotReferences(ids), std::runtime_error);
}

TEST(TestCandidatePageJson, ASlottedPageKeepsTheCompositeIdDottedKnobsAndSlotKernels)
{
    hipdnn_frontend::EngineCandidatePage page = twoCandidatePage();
    page.candidates.clear();
    hipdnn_frontend::EngineCandidate slotted;
    slotted.id = "prep=" + PREP[1] + "|dq=" + DQ[0];
    slotted.variant.knobSettings["prep.tile"] = int64_t{1};
    slotted.variant.knobSettings["dq.tile"] = int64_t{0};
    slotted.kernelFeatures = {{"kernel.prep.tile", 64}, {"kernel.dq.tile", 32}};
    page.candidates.push_back(slotted);
    page.totalCount = 1;

    const auto json = pageJson(page, "key", "graph");
    const auto& candidate = json.at("candidates")[0];
    EXPECT_EQ(candidate.at("id"), slotted.id);
    EXPECT_EQ(candidate.at("knob_settings"), nlohmann::json({{"dq.tile", 0}, {"prep.tile", 1}}));
    EXPECT_EQ(candidate.at("kernel_features").at("kernel.prep.tile"), 64);
    EXPECT_EQ(candidate.at("slot_kernels"),
              nlohmann::json::parse(R"([{"slot":"prep","kernel":")" + PREP[1]
                                    + R"("},{"slot":"dq","kernel":")" + DQ[0] + R"("}])"));
}

namespace
{

/// A slotted catalog page whose candidate N is keyed by knob `tile` = N, with no result yet.
hipdnn_frontend::EngineCandidatePage slottedPage()
{
    hipdnn_frontend::EngineCandidatePage page;
    const auto ids = slottedCatalog();
    for(size_t index = 0; index < ids.size(); ++index)
    {
        hipdnn_frontend::EngineCandidate candidate;
        candidate.id = ids[index];
        candidate.variant.knobSettings["tile"] = static_cast<int64_t>(index);
        page.candidates.push_back(candidate);
    }
    return page;
}

hipdnn_frontend::AutotuneResult resultFor(const hipdnn_frontend::EngineCandidatePage& page,
                                          size_t index,
                                          bool succeeded,
                                          int iterations)
{
    hipdnn_frontend::AutotuneResult result;
    result.knobSettings = {hipdnn_frontend::KnobSetting(
        "tile", std::get<int64_t>(page.candidates[index].variant.knobSettings.at("tile")))};
    result.succeeded = succeeded;
    result.iterationsRun = iterations;
    return result;
}

} // namespace

TEST(TestCandidatePageJson, ASweepIsUsableOnlyWhenItsReferenceProgramTimed)
{
    const auto page = slottedPage();
    const auto references = slotReferences(slottedCatalog());
    const auto other = (references.program + 1) % page.candidates.size();

    EXPECT_TRUE(
        referenceProgramTimed({resultFor(page, references.program, true, 5)}, page, references));
    EXPECT_FALSE(referenceProgramTimed({resultFor(page, other, true, 5)}, page, references));
    EXPECT_FALSE(
        referenceProgramTimed({resultFor(page, references.program, false, 5)}, page, references));
    EXPECT_FALSE(
        referenceProgramTimed({resultFor(page, references.program, true, 0)}, page, references));
}

TEST(TestCandidatePageJson, TheRuntimesCompositeIdSplitsBackIntoItsSlotsAndKernels)
{
    const std::vector<std::string> names{"prep", "dkdv", "dq"};
    const std::vector<std::string> kernels{PREP[1], DKDV[2], DQ[0]};
    std::vector<hipdnn_plugin_sdk::ingestor::DescriptorId> ids;
    ids.reserve(kernels.size());
    for(const auto& kernel : kernels)
    {
        ids.push_back(hipdnn_flatbuffers_sdk::utilities::parseUuid(kernel));
    }
    const auto id = hipdnn_plugin_sdk::ingestor::detail::compositeCandidateId(
        names.size(), [&](size_t slot) { return std::forward_as_tuple(names[slot], ids[slot]); });

    const auto split = slotKernels(id);
    ASSERT_EQ(split.size(), names.size());
    for(size_t slot = 0; slot < names.size(); ++slot)
    {
        EXPECT_EQ(split[slot].slot, names[slot]);
        EXPECT_EQ(split[slot].kernelId, kernels[slot]);
    }
}

TEST(TestCandidatePageJson, EachMeasuredConfigurationFindsItsOwnCatalogPositionsSlotRow)
{
    const auto page = slottedPage();
    const auto ids = slottedCatalog();
    const auto references = slotReferences(ids);
    const auto marks = marksById(ids);

    // Results arrive in any order (here reversed); the marks are per catalog position.
    for(size_t index = ids.size(); index-- > 0;)
    {
        const auto result = resultFor(page, index, true, 5);
        const auto row = measuredCandidate(page, references, toVariantKnobs(result.knobSettings));
        ASSERT_TRUE(row.has_value());
        EXPECT_EQ(row->candidate->id, ids[index]);
        EXPECT_EQ(row->slotReference, marks.at(ids[index]));
        EXPECT_FALSE(
            measuredCandidate(page, {}, toVariantKnobs(result.knobSettings))->slotReference);
    }

    hipdnn_frontend::AutotuneResult unenrolled;
    unenrolled.knobSettings = {hipdnn_frontend::KnobSetting("tile", int64_t{999})};
    EXPECT_FALSE(measuredCandidate(page, references, toVariantKnobs(unenrolled.knobSettings)));
}

TEST(TestCandidatePageJson, ANonDescriptorEnginesIdsAreOpaqueEvenWhenTheyContainAnEquals)
{
    auto page = twoCandidatePage();
    page.engineDescriptorId.clear();
    page.candidates[0].id = "algo=3";
    page.candidates[1].id = "tile=";

    const auto json = pageJson(page, "key", "graph");
    EXPECT_EQ(json.at("candidates")[0].at("id"), "algo=3");
    EXPECT_FALSE(json.at("candidates")[0].contains("slot_kernels"));
    EXPECT_EQ(json.at("candidates")[1].at("id"), "tile=");
    EXPECT_FALSE(json.at("candidates")[1].contains("slot_kernels"));
}

TEST(TestCandidatePageJson, AnUnslottedCandidateCarriesNoSlotKernels)
{
    const auto json = pageJson(twoCandidatePage(), "key", "graph");
    EXPECT_FALSE(json.at("candidates")[0].contains("slot_kernels"));
}

namespace
{

hipdnn_frontend::EngineCandidatePage slottedDescriptorPage()
{
    auto page = slottedPage();
    page.engineDescriptorId = "4e06e981-aaf2-4fe1-836d-09c221009a0c";
    return page;
}

std::map<hipdnn_frontend::KnobType_t, hipdnn_frontend::KnobValueVariant> tileKnob(int64_t tile)
{
    return {{"tile", tile}};
}

} // namespace

TEST(TestCandidatePageJson, OnlyASweepOfADescriptorEngineIsSlotted)
{
    const auto page = slottedDescriptorPage();
    EXPECT_EQ(sweepSlotReferences(true, page).slots,
              (std::vector<std::string>{"prep", "dkdv", "dq"}));
    EXPECT_TRUE(sweepSlotReferences(false, page).slots.empty());

    auto opaque = page;
    opaque.engineDescriptorId.clear();
    EXPECT_TRUE(sweepSlotReferences(true, opaque).slots.empty());
}

TEST(TestCandidatePageJson, ARunWithoutSweepNeedsTheOneCandidatesCompleteTuple)
{
    const auto refusal = std::string("--json timing requires a complete explicit candidate knob "
                                     "tuple (or --sweep for all matched candidates)");

    // A slotted catalog without --sweep, and a tuple that is not its only candidate's.
    EXPECT_EQ(singleRunRefusal(false, slottedDescriptorPage(), tileKnob(0)), refusal);
    EXPECT_EQ(singleRunRefusal(false, slottedDescriptorPage(), {}), refusal);
    EXPECT_FALSE(singleRunRefusal(true, slottedDescriptorPage(), {}));

    auto one = twoCandidatePage();
    one.candidates.resize(1);
    EXPECT_FALSE(singleRunRefusal(false, one, {{"block_size", int64_t{64}}}));
    EXPECT_EQ(singleRunRefusal(false, one, {{"block_size", int64_t{256}}}), refusal);
    EXPECT_EQ(singleRunRefusal(false, one, {}), refusal);

    // Two candidates, the first of which the tuple names.
    EXPECT_EQ(singleRunRefusal(false, twoCandidatePage(), {{"block_size", int64_t{64}}}), refusal);
}

TEST(TestCandidatePageJson, ASlottedSweepFailsNamingItsReferenceProgramWhenItDidNotTime)
{
    const auto page = slottedDescriptorPage();
    const auto references = sweepSlotReferences(true, page);
    const auto& program = page.candidates[references.program];

    const auto failure = referenceProgramFailure(
        {resultFor(page, references.program, false, 5)}, page, references);
    ASSERT_TRUE(failure.has_value());
    EXPECT_EQ(failure->rfind("Slotted sweep failed: the reference program '" + program.id + "'", 0),
              0U);
    EXPECT_NE(failure->find("did not time"), std::string::npos);
    EXPECT_TRUE(referenceProgramFailure({}, page, references));

    EXPECT_FALSE(
        referenceProgramFailure({resultFor(page, references.program, true, 5)}, page, references));
    // An unslotted sweep has no reference program to require.
    EXPECT_FALSE(referenceProgramFailure({}, page, {}));
}

TEST(TestCandidatePageJson, EachSweepResultCarriesItsCatalogPositionsSlotReference)
{
    const auto page = slottedDescriptorPage();
    const auto ids = slottedCatalog();
    const auto references = sweepSlotReferences(true, page);
    const auto marks = marksById(ids);

    CandidateOutcome outcome;
    outcome.succeeded = true;
    outcome.iterationsRun = 5;
    for(size_t index = ids.size(); index-- > 0;)
    {
        const auto knobs = toVariantKnobs(resultFor(page, index, true, 5).knobSettings);
        const auto entry = measuredResultJson(page, references, knobs, outcome);
        ASSERT_TRUE(entry.has_value());
        EXPECT_EQ(entry->at("candidate_id"), ids[index]);
        EXPECT_EQ(entry->at("knob_settings"), knobJson(knobs));
        EXPECT_EQ(entry->at("slot_reference"), marks.at(ids[index]));
        EXPECT_FALSE(measuredResultJson(page, {}, knobs, outcome)->contains("slot_reference"));
    }
    EXPECT_FALSE(measuredResultJson(page, references, tileKnob(999), outcome));
}

TEST(TestCandidatePageJson, ASlottedRowsColumnsAndValuesAgreeInNameAndOrder)
{
    const auto page = slottedDescriptorPage();
    const auto references = sweepSlotReferences(true, page);
    const auto& program = page.candidates[references.program];
    const auto knobs = program.variant.knobSettings;

    EXPECT_EQ(slotColumnNames(references), (std::vector<std::string>{"kernel", "slot_reference"}));
    const auto values = slotColumnValues(page, references, knobs);
    ASSERT_TRUE(values.has_value());
    EXPECT_EQ(*values, (std::vector<std::string>{program.id, "prep|dkdv|dq"}));

    // Both land between the knobs and the outcome, kernel before slot_reference.
    CandidateOutcome outcome;
    outcome.engine = "eng";
    EXPECT_NE(csvHeader({}, {}, {"tile"}, slotColumnNames(references))
                  .find(",kernel.tile,kernel,slot_reference,engine,"),
              std::string::npos);
    EXPECT_NE(csvRow("p", "k", {}, {}, {"7"}, outcome, *values)
                  .find(",7," + program.id + ",prep|dkdv|dq,eng,"),
              std::string::npos);

    // The reference program is every slot's row; a candidate varying one slot is that slot's.
    const auto other = (references.program + 1) % page.candidates.size();
    EXPECT_EQ(
        slotColumnValues(page, references, page.candidates[other].variant.knobSettings)->back(),
        marksById(slottedCatalog()).at(page.candidates[other].id));

    EXPECT_TRUE(slotColumnNames({}).empty());
    EXPECT_TRUE(slotColumnValues(page, {}, knobs)->empty());
    EXPECT_FALSE(slotColumnValues(page, references, tileKnob(999)));
}

} // namespace hipdnn_bench
