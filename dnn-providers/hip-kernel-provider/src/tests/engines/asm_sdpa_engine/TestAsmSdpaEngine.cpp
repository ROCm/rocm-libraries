// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <hip_kernel_provider_common/HipDeviceUtils.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_config_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineConfigWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineDetailsWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_frontend/Types.hpp>
#include <hipdnn_plugin_sdk/BehaviorNote.h>
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/MockGraph.hpp>
#include <hipdnn_test_sdk/utilities/SdpaGraphMutators.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "AsmSdpaSelectorRevisionFixtures.hpp"
#include "core/Context.hpp"
#include "core/Handle.hpp"
#include "core/Settings.hpp"
#include "engines/asm_sdpa_engine/AsmSdpaEngine.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaBwdPlanBuilder.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaFwdPlanBuilder.hpp"
#include "mocks/MockPlanBuilder.hpp"
#include "tests/engines/ShippedL1ModelGate.hpp"
#include "tests/engines/asm_sdpa_engine/AsmSdpaTestSupport.hpp"
#include "version.h"

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
#include "AsmSdpaShippedModels.hpp"
#include "TestDescriptorRoot.hpp"
#include "engines/asm_sdpa_engine/AsmL1Catalog.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"

#include <hipdnn_plugin_sdk/heuristics/EngineFeatures.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/NativeScorerRegistry.hpp>
#include <hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp>
#include <hipdnn_plugin_sdk/ingestor/UhdKernelHeuristic.hpp>
#include <hipdnn_test_sdk/utilities/FileUtilities.hpp>
#include <nlohmann/json.hpp>
#endif

namespace asm_sdpa_engine
{
namespace
{
namespace sdpa = hipdnn_test_sdk::utilities::sdpa;

using hip_kernel_provider::MockPlanBuilder;
using hipdnn_flatbuffers_sdk::data_objects::PredictionKind;
using hipdnn_flatbuffers_sdk::data_objects::PredictionStatus;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineDetailsWrapper;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;

constexpr const char* K_ACC_KNOB = "hipkernel.sdpa.bwd.accumulator_type";

/// An engine configuration for this engine that names @p metric (RFC 0019 §11.4).
flatbuffers::FlatBufferBuilder engineConfigNaming(const char* metric)
{
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfigDirect(
        builder, AsmSdpaEngine::staticId(), nullptr, metric));
    return builder;
}

// An engine config for this engine carrying one accumulator knob setting.
flatbuffers::FlatBufferBuilder createAccumulatorKnobConfig(const std::string& value)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    flatbuffers::FlatBufferBuilder builder;
    const auto knobValue = CreateStringValueDirect(builder, value.c_str());
    const std::vector<flatbuffers::Offset<KnobSetting>> knobSettings{
        CreateKnobSettingDirect(builder, K_ACC_KNOB, KnobValue::StringValue, knobValue.Union())};
    builder.Finish(CreateEngineConfigDirect(builder, AsmSdpaEngine::staticId(), &knobSettings));
    return builder;
}

// The accumulator knob set to an integer instead of a string.
flatbuffers::FlatBufferBuilder createIntAccumulatorKnobConfig()
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    flatbuffers::FlatBufferBuilder builder;
    const auto knobValue = CreateIntValue(builder, 16);
    const std::vector<flatbuffers::Offset<KnobSetting>> knobSettings{
        CreateKnobSettingDirect(builder, K_ACC_KNOB, KnobValue::IntValue, knobValue.Union())};
    builder.Finish(CreateEngineConfigDirect(builder, AsmSdpaEngine::staticId(), &knobSettings));
    return builder;
}

flatbuffers::FlatBufferBuilder createEngineConfigWithoutKnobs()
{
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfig(
        builder, AsmSdpaEngine::staticId()));
    return builder;
}

// An engine config for this engine carrying the global workspace limit, in bytes.
flatbuffers::FlatBufferBuilder createWorkspaceLimitConfig(int64_t limit)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    flatbuffers::FlatBufferBuilder builder;
    const auto knobValue = CreateIntValue(builder, limit);
    const std::vector<flatbuffers::Offset<KnobSetting>> knobSettings{
        CreateKnobSettingDirect(builder,
                                hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME,
                                KnobValue::IntValue,
                                knobValue.Union())};
    builder.Finish(CreateEngineConfigDirect(builder, AsmSdpaEngine::staticId(), &knobSettings));
    return builder;
}

// The status a call throws, or SUCCESS when it returns.
template <typename Call>
hipdnnPluginStatus_t statusOf(Call&& call)
{
    try
    {
        call();
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        return error.getStatus();
    }
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

EngineConfigWrapper wrapConfig(const flatbuffers::FlatBufferBuilder& builder)
{
    return EngineConfigWrapper(builder.GetBufferPointer(), builder.GetSize());
}

// The packed [4, 8, 256, 128] bf16 graphs both builders serve.
flatbuffers::FlatBufferBuilder createSdpaBwdGraph()
{
    return createPackedSdpaBwdGraph({4, 8, 256, 128}, {4, 8, 256, 128});
}

flatbuffers::FlatBufferBuilder createSdpaFwdGraph()
{
    return createPackedSdpaFwdGraph({4, 8, 256, 128}, {4, 8, 256, 128});
}

hipdnn_flatbuffers_sdk::data_objects::KnobT makeStringKnob(const std::string& id)
{
    hipdnn_flatbuffers_sdk::data_objects::KnobT knob;
    knob.knob_id = id;
    hipdnn_flatbuffers_sdk::data_objects::StringValueT defaultValue;
    defaultValue.value = "default";
    knob.default_value.Set(defaultValue);
    return knob;
}

class TestAsmSdpaEngine : public ::testing::Test
{
protected:
    AsmSdpaEngine _engine;
    Handle _handle;

    // Registered in the same order as the provider's engine container.
    void SetUp() override
    {
        _engine.addPlanBuilder(std::make_unique<SdpaFwdPlanBuilder>());
        _engine.addPlanBuilder(std::make_unique<SdpaBwdPlanBuilder>());
    }

    // True when the device runs the backward engine; call after SKIP_IF_NO_DEVICES().
    bool deviceRunsBwd() const
    {
        return bwd_dispatch::isSupportedArch(
            hip_kernel_provider_common::getDeviceString(_handle.getStream()));
    }

    EngineDetailsWrapper details(const GraphWrapper& graph)
    {
        hipdnnPluginConstData_t detailsOut;
        _engine.getDetails(_handle, graph, detailsOut);
        return EngineDetailsWrapper(detailsOut.ptr, detailsOut.size);
    }
};

TEST_F(TestAsmSdpaEngine, GetDetailsReportsGraphCaptureSupport)
{
    // getDetails asks the builders whether they serve the graph, so it needs a real
    // graph; the behavior note does not depend on which builder serves it.
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_THAT(
        details(graph).behaviorNotes(),
        ::testing::Contains(static_cast<int32_t>(HIPDNN_BEHAVIOR_NOTE_SUPPORTS_GRAPH_CAPTURE)));
}

TEST_F(TestAsmSdpaEngine, GetDetailsLeavesNumericalNotesAbsent)
{
    // numericalNotes does not depend on which graph is passed in (or on whether any
    // builder claims it), so a device-free batchnorm graph is enough here too.
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_EQ(details(graph).numericalNotes(), std::nullopt);
}

TEST_F(TestAsmSdpaEngine, IsApplicableReturnsFalseForNonSdpaGraph)
{
    // Create a batchnorm inference graph - this does not use SDPA attributes
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_engine.isApplicable(_handle, graphWrapper));
}

TEST_F(TestAsmSdpaEngine, IsApplicableReturnsTrueForSdpaGraph)
{
    SKIP_IF_NO_DEVICES();

    const auto deviceString = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    const auto builder = createSdpaFwdGraph();
    const GraphWrapper graphWrapper(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(_engine.isApplicable(_handle, graphWrapper));
}

TEST_F(TestAsmSdpaEngine, IsApplicableReturnsTrueForRaggedSdpaGraph)
{
    SKIP_IF_NO_DEVICES();

    const auto deviceString = hip_kernel_provider_common::getDeviceString(_handle.getStream());
    if(deviceString != "gfx942" && deviceString != "gfx950")
    {
        GTEST_SKIP();
    }

    const std::vector<int64_t> dims{4, 8, 256, 128};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(dims, {3, 1, 2, 0});
    const auto builder
        = sdpa::withRaggedTensors(hipdnn_test_sdk::utilities::createValidSdpaFwdGraph(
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

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(_engine.isApplicable(_handle, graphWrapper));
}

/// RFC 0019 §11.2: with no declared model deployed, the engine answers UNAVAILABLE rather
/// than throwing, whether or not a descriptor tree exists.
TEST_F(TestAsmSdpaEngine, ReportsNoEstimateWhenNoDeclaredModelIsDeployed)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(nullptr, 0);

    hipdnn_flatbuffers_sdk::data_objects::EnginePredictionT prediction;
    ASSERT_NO_THROW(prediction = _engine.getPrediction(
                        _handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true));
    EXPECT_EQ(prediction.status,
              hipdnn_flatbuffers_sdk::data_objects::PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(prediction.engine_id, AsmSdpaEngine::staticId());
    EXPECT_EQ(prediction.kind, hipdnn_flatbuffers_sdk::data_objects::PredictionKind::ENGINE);
}

TEST(TestAsmSdpaEngineDeclaration, DeclaredModelIdsAreDistinctWellFormedUuids)
{
    std::set<std::string> seenArch;
    std::set<std::string> seenId;
    EXPECT_FALSE(AsmSdpaEngine::L1_MODEL_IDS.empty());
    for(const auto& [arch, id] : AsmSdpaEngine::L1_MODEL_IDS)
    {
        EXPECT_FALSE(arch.empty());
        EXPECT_NO_THROW(static_cast<void>(hipdnn_flatbuffers_sdk::utilities::parseUuid(id))) << id;
        EXPECT_TRUE(seenArch.insert(std::string(arch)).second) << arch;
        EXPECT_TRUE(seenId.insert(std::string(id)).second) << "two architectures declare " << id;
    }
}

/// A model whose recorded revision mismatches is refused, so the revision must track the
/// forward and backward kernels and selection sources, not the provider release.
TEST(TestAsmSdpaEngineDeclaration, TheSelectorRevisionNamesTheKernelSurfaceAndNotTheRelease)
{
    const std::string revision = AsmSdpaEngine::selectorRevision();
    const std::string prefix = "hip-kernel-provider/asm-sdpa/";
    ASSERT_EQ(revision.rfind(prefix, 0), 0u) << revision;

    // "undetermined" here means the CMake wiring that computes the digest was dropped.
    const std::string digest = revision.substr(prefix.size());
    EXPECT_EQ(digest.size(), 16u) << revision;
    EXPECT_TRUE(std::all_of(digest.begin(), digest.end(), [](unsigned char character) {
        return (character >= '0' && character <= '9') || (character >= 'a' && character <= 'f');
    })) << revision;

    // No provider version component, in any form.
    EXPECT_EQ(revision.find(HIP_KERNEL_PROVIDER_VERSION_STRING), std::string::npos) << revision;
    EXPECT_EQ(revision.find("0.2."), std::string::npos) << revision;
}

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
/// A shipped model that records another revision is refused at load and the engine reports
/// no estimate, silently; one declared for an architecture other than the one it ships for
/// answers devices it was never measured on. This is where either fails the build.
TEST(TestAsmSdpaEngineDeclaration, ShippedL1ModelsRecordTheRevisionThisBuildComputes)
{
    EXPECT_TRUE(hip_kernel_provider::shipped_model_gate::shippedL1ModelsBindThisBuild(
        AsmSdpaEngine::engineName(),
        "dnn-providers/hip-kernel-provider/src/engines/asm_sdpa_engine/"
        "AsmSdpaSelectorRevision.cmake",
        shipped_models::MODELS,
        HKP_SELECTOR_DUMP_DIR,
        AsmSdpaEngine::L1_MODEL_IDS,
        AsmSdpaEngine::selectorRevision()));
}
#endif // HIPDNN_ENABLE_KERNEL_INGESTOR

/// The backend rejects a response whose metric differs from the request, so even a decline
/// must carry the requested metric.
TEST_F(TestAsmSdpaEngine, ConfigurationDeclineCarriesTheRequestedMetric)
{
    const auto graphBuilder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const GraphWrapper graph(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const auto configBuilder = engineConfigNaming("time");
    const EngineConfigWrapper timeConfig(configBuilder.GetBufferPointer(), configBuilder.GetSize());
    const auto inTime = _engine.getPrediction(
        _handle, graph, timeConfig, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, true);
    EXPECT_EQ(inTime.status, PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(inTime.kind, PredictionKind::CONFIGURATION);
    EXPECT_EQ(inTime.metric, "time");

    // A configuration that names nothing asks in the default metric.
    const EngineConfigWrapper unnamed(nullptr, 0);
    EXPECT_EQ(
        _engine.getPrediction(_handle, graph, unnamed, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, true)
            .metric,
        "tflops");
}

/// RFC 0019 §4.4: no metric substitution. Only `tflops` models ship, so `time` stays
/// unanswered even where a `tflops` model is deployed.
TEST_F(TestAsmSdpaEngine, NoModelForTheRequestedMetricIsUnavailableNotSubstituted)
{
    SKIP_IF_NO_DEVICES();

    const auto graphBuilder = createSdpaFwdGraph();
    const GraphWrapper graph(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    const auto configBuilder = engineConfigNaming("time");
    const EngineConfigWrapper config(configBuilder.GetBufferPointer(), configBuilder.GetSize());

    const auto prediction
        = _engine.getPrediction(_handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true);
    EXPECT_EQ(prediction.status, PredictionStatus::UNAVAILABLE) << prediction.reason;
    EXPECT_EQ(prediction.metric, "time");
}

/// An unregistered metric is a bad request, not a missing model, so it throws rather than
/// returning UNAVAILABLE.
TEST_F(TestAsmSdpaEngine, UnregisteredMetricIsABadRequest)
{
    const auto graphBuilder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const GraphWrapper graph(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    const auto configBuilder = engineConfigNaming("bandwidth");
    const EngineConfigWrapper config(configBuilder.GetBufferPointer(), configBuilder.GetSize());

    EXPECT_THROW(static_cast<void>(_engine.getPrediction(
                     _handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

namespace fixtures = selector_revision_fixtures;

constexpr std::string_view SELECTOR_REVISION_PREFIX = "hip-kernel-provider/asm-sdpa/";

/// The digest part of the revision this build reports.
std::string_view builtDigest()
{
    std::string_view revision = AsmSdpaEngine::selectorRevision();
    if(revision.substr(0, SELECTOR_REVISION_PREFIX.size()) != SELECTOR_REVISION_PREFIX)
    {
        return {};
    }
    revision.remove_prefix(SELECTOR_REVISION_PREFIX.size());
    return revision;
}

/// Shipped models record the revision verbatim, so its form is a contract.
TEST(TestAsmSdpaSelectorRevision, IsTheProviderPrefixAndSixteenLowercaseHexDigits)
{
    const std::string_view digest = builtDigest();
    ASSERT_EQ(digest.size(), 16u) << AsmSdpaEngine::selectorRevision();
    for(const char c : digest)
    {
        EXPECT_TRUE((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))
            << AsmSdpaEngine::selectorRevision();
    }
}

/// The fixtures are this engine's tree written with LF and with CRLF; both must report the
/// build's own revision, or Windows and Linux builds refuse each other's models.
TEST(TestAsmSdpaSelectorRevision, CrlfAndLfCheckoutsReportTheBuiltRevision)
{
    EXPECT_EQ(std::string_view(fixtures::REVISION_CRLF), std::string_view(fixtures::REVISION_LF));
    EXPECT_EQ(builtDigest(), std::string_view(fixtures::REVISION_LF));
}

/// Each forward or backward selection input must move the revision; everything else must not.
TEST(TestAsmSdpaSelectorRevision, MovesForEverySelectionInputAndNothingElse)
{
    const std::string_view base(fixtures::REVISION_LF);
    for(const auto& probe : fixtures::PROBES)
    {
        EXPECT_EQ(std::string_view(probe.revision) != base, probe.mustExpire)
            << probe.change << (probe.mustExpire ? " must" : " must not")
            << " change the selector revision";
    }
}

TEST_F(TestAsmSdpaEngine, GetDetailsReportsKnobsOfApplicableBuilderOnly)
{
    auto declining = std::make_unique<::testing::NiceMock<MockPlanBuilder>>();
    ON_CALL(*declining, isApplicable).WillByDefault(::testing::Return(false));
    ON_CALL(*declining, getCustomKnobs)
        .WillByDefault(::testing::Return(
            std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT>{makeStringKnob("declining")}));

    auto serving = std::make_unique<::testing::NiceMock<MockPlanBuilder>>();
    ON_CALL(*serving, isApplicable).WillByDefault(::testing::Return(true));
    ON_CALL(*serving, getCustomKnobs)
        .WillByDefault(::testing::Return(
            std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT>{makeStringKnob("serving")}));

    AsmSdpaEngine engine;
    engine.addPlanBuilder(std::move(declining));
    engine.addPlanBuilder(std::move(serving));

    const hipdnn_test_sdk::utilities::MockGraph graph;
    hipdnnPluginConstData_t detailsOut;
    engine.getDetails(_handle, graph, detailsOut);
    const EngineDetailsWrapper engineDetails(detailsOut.ptr, detailsOut.size);

    ASSERT_EQ(engineDetails.knobCount(), 1u);
    EXPECT_EQ(engineDetails.getKnobByName("serving").knobId(), "serving");
}

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
/// The models describe graphs the builders serve; a graph no builder serves gets no estimate
/// instead of an extrapolated one, before any device or model is consulted.
TEST_F(TestAsmSdpaEngine, GetPredictionDeclinesAGraphNoBuilderServes)
{
    auto declining = std::make_unique<::testing::NiceMock<MockPlanBuilder>>();
    ON_CALL(*declining, isApplicable).WillByDefault(::testing::Return(false));
    AsmSdpaEngine engine;
    engine.addPlanBuilder(std::move(declining));

    const hipdnn_test_sdk::utilities::MockGraph graph;
    const EngineConfigWrapper config(nullptr, 0);
    const auto prediction
        = engine.getPrediction(_handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true);
    EXPECT_EQ(prediction.status, PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(prediction.reason, "ASM SDPA serves no plan for this graph");
}

/// The scorer the crafted L1 models name. Constant, so a bound model answers for any graph.
constexpr const char* CRAFTED_L1_SCORER = "asm_sdpa_test.crafted_l1_scorer";
constexpr double CRAFTED_L1_SCORE = 100.0;

double craftedL1Score(const double* /*features*/, size_t /*count*/)
{
    return CRAFTED_L1_SCORE;
}

/// A new directory under the system temporary directory, removed with the returned object.
hipdnn_test_sdk::utilities::ScopedDirectory scratchDirectory(const std::string& name)
{
    static const std::string s_session
        = std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    static std::atomic<unsigned> s_counter{0};
    auto path = std::filesystem::temp_directory_path()
                / ("asm_sdpa_l1_" + name + "_" + s_session + "_" + std::to_string(s_counter++));
    std::filesystem::remove_all(path);
    return {std::move(path)};
}

void writeText(const std::filesystem::path& path, const std::string& text)
{
    std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary);
    file << text;
    ASSERT_TRUE(file.good()) << path;
}

void writeDocument(const std::filesystem::path& path, const nlohmann::json& document)
{
    writeText(path, document.dump(2));
}

/// A native, feature-less `predict_engine` UHD in `tflops`: it parses and binds from the
/// catalog alone, with no artifact, once CRAFTED_L1_SCORER is registered.
nlohmann::json
    craftedL1(const std::string& id, const std::string& name, const std::string& selectorRevision)
{
    return {{"version", "1.0"},
            {"id", id},
            {"name", name},
            {"adapter", "native"},
            {"native", {{"symbol", CRAFTED_L1_SCORER}}},
            {"objective", "max"},
            {"score", {{"metric", "tflops"}, {"calibrated", true}, {"transform", "identity"}}},
            {"trained_against", {{"selector_revision", selectorRevision}}}};
}

/// @p document as text with `version` and `id` leading and `id` repeated as @p repeatedId
/// after everything else: the prefix read takes the first `id`, a full read refuses the file.
std::string withRepeatedId(nlohmann::json document, const std::string& repeatedId)
{
    const auto version = document.at("version").get<std::string>();
    const auto id = document.at("id").get<std::string>();
    document.erase("version");
    document.erase("id");
    const auto rest = document.dump();
    return R"({"version":")" + version + R"(","id":")" + id + R"(",)"
           + rest.substr(1, rest.size() - 2) + R"(,"id":")" + repeatedId + R"("})";
}

using DeclaredModels
    = std::map<std::string, std::vector<hipdnn_plugin_sdk::ingestor::DescriptorId>>;

/// Resolves @p declared over @p roots both from declaredUhdCatalog() and from the eager
/// loadDescriptorCatalog(), expects the two to agree on every declared id's catalog entry and on
/// the whole resolution, and returns the first.
hipdnn_plugin_sdk::ingestor::DeclaredEnginePredictions
    resolveBothWays(const std::vector<std::filesystem::path>& roots,
                    const DeclaredModels& declared,
                    const std::string& selectorRevision)
{
    namespace ingestor = hipdnn_plugin_sdk::ingestor;
    std::vector<ingestor::DescriptorId> ids;
    for(const auto& [arch, archIds] : declared)
    {
        ids.insert(ids.end(), archIds.begin(), archIds.end());
    }

    const auto narrow = declaredUhdCatalog(roots, ids);
    const auto eager = ingestor::loadDescriptorCatalog(roots);
    for(const auto& [id, entry] : narrow.heuristics)
    {
        EXPECT_NE(std::find(ids.begin(), ids.end(), id), ids.end())
            << "an undeclared UHD was parsed: " << entry.path;
    }
    for(const auto& id : ids)
    {
        SCOPED_TRACE(ingestor::toString(id));
        const auto mine = narrow.heuristics.find(id);
        const auto full = eager.heuristics.find(id);
        EXPECT_EQ(mine != narrow.heuristics.end(), full != eager.heuristics.end());
        if(mine == narrow.heuristics.end() || full == eager.heuristics.end())
        {
            continue;
        }
        EXPECT_EQ(mine->second.conflicted, full->second.conflicted);
        EXPECT_EQ(mine->second.settled, full->second.settled);
        EXPECT_EQ(mine->second.path, full->second.path);
        EXPECT_EQ(mine->second.treeRoot, full->second.treeRoot);
        EXPECT_TRUE(mine->second.descriptor == full->second.descriptor);
    }

    const std::string engineName = AsmSdpaEngine::engineName();
    const auto resolved = ingestor::resolveDeclaredEnginePredictions(
        narrow, engineName, selectorRevision, declared);
    const auto expected
        = ingestor::resolveDeclaredEnginePredictions(eager, engineName, selectorRevision, declared);
    EXPECT_EQ(resolved.byMetric.size(), expected.byMetric.size());
    for(const auto& [metric, byArch] : expected.byMetric)
    {
        const auto mine = resolved.byMetric.find(metric);
        if(mine == resolved.byMetric.end())
        {
            ADD_FAILURE() << "metric '" << metric << "' binds only from the eager catalog";
            continue;
        }
        EXPECT_EQ(mine->second.size(), byArch.size()) << metric;
        for(const auto& [arch, model] : byArch)
        {
            const auto bound = mine->second.find(arch);
            if(bound == mine->second.end())
            {
                ADD_FAILURE() << metric << "/" << arch << " binds only from the eager catalog";
                continue;
            }
            EXPECT_TRUE(bound->second == model) << metric << "/" << arch;
            EXPECT_EQ(bound->second.treeRoot, model.treeRoot) << metric << "/" << arch;
            EXPECT_EQ(bound->second.modelArtifactPath, model.modelArtifactPath)
                << metric << "/" << arch;
        }
    }
    EXPECT_EQ(resolved.refused.size(), expected.refused.size());
    for(const auto& [metric, byArch] : expected.refused)
    {
        const auto mine = resolved.refused.find(metric);
        if(mine == resolved.refused.end())
        {
            ADD_FAILURE() << "metric '" << metric << "' is refused only from the eager catalog";
            continue;
        }
        EXPECT_EQ(mine->second.size(), byArch.size()) << metric;
        for(const auto& [arch, refusal] : byArch)
        {
            const auto refused = mine->second.find(arch);
            if(refused == mine->second.end())
            {
                ADD_FAILURE() << metric << "/" << arch << " is refused only from the eager catalog";
                continue;
            }
            EXPECT_EQ(refused->second.status, refusal.status) << metric << "/" << arch;
            EXPECT_EQ(refused->second.reason, refusal.reason) << metric << "/" << arch;
        }
    }
    // Returned as a fresh resolution: the compared one stays const.
    return ingestor::resolveDeclaredEnginePredictions(
        narrow, engineName, selectorRevision, declared);
}

/// The name of the `tflops` model bound for @p arch, or empty when none is.
std::string boundName(const hipdnn_plugin_sdk::ingestor::DeclaredEnginePredictions& resolved,
                      const std::string& arch)
{
    const auto tflops = resolved.byMetric.find("tflops");
    if(tflops == resolved.byMetric.end() || tflops->second.count(arch) == 0)
    {
        return {};
    }
    return tflops->second.at(arch).name;
}

/// Whether the `tflops` model declared for @p arch was refused.
bool isRefused(const hipdnn_plugin_sdk::ingestor::DeclaredEnginePredictions& resolved,
               const std::string& arch)
{
    const auto tflops = resolved.refused.find("tflops");
    return tflops != resolved.refused.end() && tflops->second.count(arch) != 0;
}

/// ASM-B: the engine reads only its declared UHDs, but they settle, collapse, poison and refuse
/// across roots as in the eager catalog, so what binds is what a whole-tree parse would bind.
/// Each case also pins the outcome, so a fixture both readers mishandle alike cannot pass.
TEST(TestAsmSdpaL1Catalog, ResolvesTheDeclaredModelsAsTheEagerCatalogDoes)
{
    using hipdnn_flatbuffers_sdk::utilities::parseUuid;
    const hipdnn_plugin_sdk::uhd::ScopedNativeScorer scorer(CRAFTED_L1_SCORER, &craftedL1Score);
    const std::string revision = AsmSdpaEngine::selectorRevision();
    const std::string x = "a5a5d001-0000-4000-8000-000000000001";
    const std::string y = "a5a5d001-0000-4000-8000-000000000002";
    const std::string undeclared = "a5a5d001-0000-4000-8000-000000000003";
    const DeclaredModels declared{{"gfx942", {parseUuid(x)}}, {"gfx950", {parseUuid(y)}}};

    {
        SCOPED_TRACE("one model per id; an undeclared and a stale model beside them");
        const auto dir = scratchDirectory("single");
        const auto root = dir.path() / "root0";
        writeDocument(root / "x.uhd.json", craftedL1(x, "x", revision));
        writeDocument(root / "undeclared.uhd.json", craftedL1(undeclared, "undeclared", revision));
        writeDocument(root / "y.uhd.json", craftedL1(y, "y", "another/revision"));
        const auto resolved = resolveBothWays({root}, declared, revision);
        EXPECT_EQ(boundName(resolved, "gfx942"), "x");
        EXPECT_TRUE(isRefused(resolved, "gfx950"));
    }
    {
        SCOPED_TRACE("identical copies in one root collapse");
        const auto dir = scratchDirectory("identical");
        const auto root = dir.path() / "root0";
        writeDocument(root / "gfx942" / "x.uhd.json", craftedL1(x, "x", revision));
        writeDocument(root / "shared" / "x.uhd.json", craftedL1(x, "x", revision));
        const auto resolved = resolveBothWays({root}, declared, revision);
        EXPECT_EQ(boundName(resolved, "gfx942"), "x");
    }
    {
        SCOPED_TRACE("differing copies in one root poison the id; a later root cannot repair it");
        const auto dir = scratchDirectory("poison");
        const auto first = dir.path() / "root0";
        const auto second = dir.path() / "root1";
        writeDocument(first / "a.uhd.json", craftedL1(x, "one", revision));
        writeDocument(first / "b.uhd.json", craftedL1(x, "two", revision));
        writeDocument(second / "c.uhd.json", craftedL1(x, "three", revision));
        const auto resolved = resolveBothWays({first, second}, declared, revision);
        EXPECT_EQ(boundName(resolved, "gfx942"), "");
        EXPECT_FALSE(isRefused(resolved, "gfx942"));
    }
    {
        SCOPED_TRACE("a later root cannot redefine a settled id, but may add one");
        const auto dir = scratchDirectory("override");
        const auto first = dir.path() / "root0";
        const auto second = dir.path() / "root1";
        writeDocument(first / "x.uhd.json", craftedL1(x, "shipped", revision));
        writeDocument(second / "x.uhd.json", craftedL1(x, "drop-in", revision));
        writeDocument(second / "y.uhd.json", craftedL1(y, "added", revision));
        const auto resolved = resolveBothWays({first, second}, declared, revision);
        EXPECT_EQ(boundName(resolved, "gfx942"), "shipped");
        EXPECT_EQ(boundName(resolved, "gfx950"), "added");
    }
    {
        SCOPED_TRACE("a file whose full read disagrees with its leading id is skipped");
        const auto dir = scratchDirectory("dupkey");
        const auto first = dir.path() / "root0";
        const auto second = dir.path() / "root1";
        // Leads with x, repeats `id` as y: neither id may come from this file.
        writeText(first / "x_then_y.uhd.json", withRepeatedId(craftedL1(x, "dup", revision), y));
        // Leads with an undeclared id and repeats `id` as y: never a candidate for y either.
        writeText(first / "undeclared_then_y.uhd.json",
                  withRepeatedId(craftedL1(undeclared, "dup", revision), y));
        writeDocument(second / "x.uhd.json", craftedL1(x, "later", revision));
        const auto resolved = resolveBothWays({first, second}, declared, revision);
        EXPECT_EQ(boundName(resolved, "gfx942"), "later");
        EXPECT_EQ(boundName(resolved, "gfx950"), "");
    }
    {
        SCOPED_TRACE("a file that fails to parse or to pass the version gate leaves the next "
                     "candidate standing");
        const auto dir = scratchDirectory("unparseable");
        const auto first = dir.path() / "root0";
        const auto second = dir.path() / "root1";
        writeText(first / "x.uhd.json",
                  R"({"version":"1.0","id":")" + x + R"(","name": this is not JSON)");
        auto future = craftedL1(y, "future", revision);
        future["version"] = "9.0";
        writeDocument(first / "y.uhd.json", future);
        writeDocument(second / "x.uhd.json", craftedL1(x, "valid", revision));
        writeDocument(second / "y.uhd.json", craftedL1(y, "current", revision));
        const auto resolved = resolveBothWays({first, second}, declared, revision);
        EXPECT_EQ(boundName(resolved, "gfx942"), "valid");
        EXPECT_EQ(boundName(resolved, "gfx950"), "current");
    }
    {
        SCOPED_TRACE("a missing root reads as empty");
        const auto dir = scratchDirectory("missing");
        const auto root = dir.path() / "root0";
        writeDocument(root / "x.uhd.json", craftedL1(x, "x", revision));
        const auto resolved = resolveBothWays({dir.path() / "absent", root}, declared, revision);
        EXPECT_EQ(boundName(resolved, "gfx942"), "x");
    }
}

/// The same agreement over the roots the provider reads and the models this engine declares.
/// It reads every L1 model of the shipped descriptor tree, so it runs from the standard tier up
/// (HIP_KERNEL_PROVIDER_test_categories.yaml).
TEST(TestAsmSdpaShippedL1Catalog, ResolvesTheShippedModelsAsTheEagerCatalogDoes)
{
    DeclaredModels declared;
    for(const auto& [arch, id] : AsmSdpaEngine::L1_MODEL_IDS)
    {
        declared[std::string(arch)].push_back(hipdnn_flatbuffers_sdk::utilities::parseUuid(id));
    }
    const auto resolved = resolveBothWays(
        hip_kernel_provider::kernel_ingestor_engine::descriptorSearchDirectories(),
        declared,
        AsmSdpaEngine::selectorRevision());
    if(resolved.byMetric.empty() && resolved.refused.empty())
    {
        std::cout << "[ NOTE     ] the provider's roots hold no declared ASM SDPA model, so the "
                     "agreement was checked on absent models only\n";
    }
}

/// An MI300X-like device for a host-side estimate on @p arch; the crafted models read no
/// feature, so only the architecture decides which model answers, and the XCD and physical
/// CU counts stay unresolved (0).
hipdnn_plugin_sdk::PredictionDevice hostDevice(const std::string& arch)
{
    hipdnn_plugin_sdk::PredictionDevice device{};
    std::snprintf(
        device.properties.gcnArchName, sizeof(device.properties.gcnArchName), "%s", arch.c_str());
    device.properties.warpSize = 64;
    device.properties.memoryBusWidth = 8192;
    device.properties.multiProcessorCount = 304;
    device.properties.memoryClockRate = 1300000;
    device.properties.sharedMemPerBlock = 65536;
    device.properties.totalGlobalMem = 206141652992;
    return device;
}

/// A root holding a crafted model under the id this engine declares for gfx942, recording
/// this build's selector revision, so it binds.
std::filesystem::path writeDeclaredGfx942Model(const std::filesystem::path& root)
{
    std::string gfx942Id;
    for(const auto& [arch, id] : AsmSdpaEngine::L1_MODEL_IDS)
    {
        if(arch == "gfx942")
        {
            gfx942Id = std::string(id);
        }
    }
    writeDocument(root / "asm_sdpa_engine_tflops.uhd.json",
                  craftedL1(gfx942Id, "crafted gfx942", AsmSdpaEngine::selectorRevision()));
    return root;
}

/// An engine whose one builder serves every graph, reading its L1 models from @p roots.
std::unique_ptr<AsmSdpaEngine> servingEngine(AsmSdpaEngine::DescriptorRoots roots)
{
    auto engine = std::make_unique<AsmSdpaEngine>(std::move(roots));
    auto serving = std::make_unique<::testing::NiceMock<MockPlanBuilder>>();
    ON_CALL(*serving, isApplicable).WillByDefault(::testing::Return(true));
    engine->addPlanBuilder(std::move(serving));
    return engine;
}

/// ASM-B: no L1 model is read at construction, nor by anything but an estimate for a graph a
/// builder serves. The roots query is the engine's only way to a descriptor file, so a query
/// never asked is a UHD never opened.
TEST_F(TestAsmSdpaEngine, OnlyAnEstimateForAServedGraphReadsTheL1Models)
{
    const hipdnn_plugin_sdk::uhd::ScopedNativeScorer scorer(CRAFTED_L1_SCORER, &craftedL1Score);
    const auto dir = scratchDirectory("construction");
    const auto root = writeDeclaredGfx942Model(dir.path() / "root0");
    std::atomic<int> reads{0};
    const auto roots = [&reads, root]() {
        ++reads;
        return std::vector<std::filesystem::path>{root};
    };
    const auto graphBuilder = createSdpaFwdGraph();
    const GraphWrapper graph(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    const EngineConfigWrapper config(nullptr, 0);
    const auto device = hostDevice("gfx942");
    const AsmSdpaEngine::DeviceQuery deviceOf
        = [&device]() -> const hipdnn_plugin_sdk::PredictionDevice& { return device; };

    // A graph no builder serves, and a configuration estimate, decline before any model.
    auto declining = std::make_unique<::testing::NiceMock<MockPlanBuilder>>();
    ON_CALL(*declining, isApplicable).WillByDefault(::testing::Return(false));
    AsmSdpaEngine unserved(roots);
    unserved.addPlanBuilder(std::move(declining));
    EXPECT_FALSE(unserved.isApplicable(_handle, graph));
    EXPECT_EQ(unserved
                  .getPredictionOn(
                      _handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true, deviceOf)
                  .status,
              PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(reads.load(), 0);

    const auto engine = servingEngine(roots);
    EXPECT_EQ(reads.load(), 0) << "construction read the L1 models";
    EXPECT_TRUE(engine->isApplicable(_handle, graph));
    EXPECT_EQ(
        engine
            ->getPredictionOn(
                _handle, graph, config, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, true, deviceOf)
            .status,
        PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(reads.load(), 0);

    const auto estimate = engine->getPredictionOn(
        _handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true, deviceOf);
    EXPECT_EQ(reads.load(), 1);
    ASSERT_EQ(estimate.status, PredictionStatus::AVAILABLE) << estimate.reason;
    EXPECT_DOUBLE_EQ(estimate.value, CRAFTED_L1_SCORE);

    static_cast<void>(engine->getPredictionOn(
        _handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true, deviceOf));
    EXPECT_EQ(reads.load(), 1) << "the models were read again";
}

/// Estimates may arrive on several threads at once (one Container serves every handle); the
/// first of them binds the models exactly once, and every one sees the bound models.
TEST_F(TestAsmSdpaEngine, ConcurrentFirstEstimatesBindTheL1ModelsOnce)
{
    const hipdnn_plugin_sdk::uhd::ScopedNativeScorer scorer(CRAFTED_L1_SCORER, &craftedL1Score);
    const auto dir = scratchDirectory("concurrent");
    const auto root = writeDeclaredGfx942Model(dir.path() / "root0");
    std::atomic<int> reads{0};
    const auto engine = servingEngine([&reads, root]() {
        ++reads;
        // Holds the binding open, so the other threads arrive while it runs.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return std::vector<std::filesystem::path>{root};
    });
    const auto graphBuilder = createSdpaFwdGraph();
    const GraphWrapper graph(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    const EngineConfigWrapper config(nullptr, 0);
    const auto device = hostDevice("gfx942");
    const AsmSdpaEngine::DeviceQuery deviceOf
        = [&device]() -> const hipdnn_plugin_sdk::PredictionDevice& { return device; };

    constexpr size_t THREADS = 8;
    std::vector<hipdnn_flatbuffers_sdk::data_objects::EnginePredictionT> estimates(THREADS);
    std::atomic<bool> start{false};
    std::vector<std::thread> threads;
    threads.reserve(THREADS);
    for(size_t i = 0; i < THREADS; ++i)
    {
        threads.emplace_back([&, i]() {
            while(!start.load())
            {
                std::this_thread::yield();
            }
            estimates[i] = engine->getPredictionOn(
                _handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true, deviceOf);
        });
    }
    start.store(true);
    for(auto& thread : threads)
    {
        thread.join();
    }

    EXPECT_EQ(reads.load(), 1);
    for(size_t i = 0; i < THREADS; ++i)
    {
        SCOPED_TRACE("thread " + std::to_string(i));
        EXPECT_EQ(estimates[i].status, PredictionStatus::AVAILABLE) << estimates[i].reason;
        EXPECT_DOUBLE_EQ(estimates[i].value, CRAFTED_L1_SCORE);
    }
}

/// A read that throws, of any type, or a root that does not exist leaves the engine without
/// an estimate, as an install with no models does, and the read is not repeated per estimate.
TEST_F(TestAsmSdpaEngine, AFailedL1ReadLeavesNoEstimateAndIsNotRetried)
{
    const auto graphBuilder = createSdpaFwdGraph();
    const GraphWrapper graph(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    const EngineConfigWrapper config(nullptr, 0);
    const auto device = hostDevice("gfx942");
    const AsmSdpaEngine::DeviceQuery deviceOf
        = [&device]() -> const hipdnn_plugin_sdk::PredictionDevice& { return device; };
    const auto dir = scratchDirectory("unreadable");

    std::atomic<int> reads{0};
    const std::vector<std::pair<std::string, AsmSdpaEngine::DescriptorRoots>> failures{
        {"std::exception",
         [&reads]() -> std::vector<std::filesystem::path> {
             ++reads;
             throw std::runtime_error("descriptor roots unavailable");
         }},
        {"non-standard exception",
         [&reads]() -> std::vector<std::filesystem::path> {
             ++reads;
             throw 7; // NOLINT(hicpp-exception-baseclass): the non-standard case under test
         }},
        {"missing root",
         [&reads, &dir]() {
             ++reads;
             return std::vector<std::filesystem::path>{dir.path() / "absent"};
         }},
    };
    for(const auto& [name, roots] : failures)
    {
        SCOPED_TRACE(name);
        reads = 0;
        const auto engine = servingEngine(roots);
        for(int call = 0; call < 2; ++call)
        {
            hipdnn_flatbuffers_sdk::data_objects::EnginePredictionT estimate;
            ASSERT_NO_THROW(
                estimate = engine->getPredictionOn(
                    _handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true, deviceOf));
            EXPECT_EQ(estimate.status, PredictionStatus::UNAVAILABLE) << estimate.reason;
        }
        EXPECT_EQ(reads.load(), 1);
    }
}

#ifdef HIPKERNELPROVIDER_ASM_SDPA_DESCRIPTOR_RELDIR
/// A device as the shipped models' training rows recorded it: an MI300X for gfx942, an
/// MI355X for gfx950, in the properties UHD device features read.
hipdnn_plugin_sdk::PredictionDevice trainingDevice(const std::string& arch)
{
    hipdnn_plugin_sdk::PredictionDevice device{};
    std::snprintf(
        device.properties.gcnArchName, sizeof(device.properties.gcnArchName), "%s", arch.c_str());
    device.properties.warpSize = 64;
    device.properties.memoryBusWidth = 8192;
    const bool mi300x = arch == "gfx942";
    device.properties.multiProcessorCount = mi300x ? 304 : 256;
    device.properties.memoryClockRate = mi300x ? 1300000 : 2000000;
    device.properties.sharedMemPerBlock = mi300x ? 65536 : 163840;
    device.properties.totalGlobalMem = mi300x ? 206141652992 : 309220868096;
    device.properties.clockRate = mi300x ? 2100000 : 2200000;
    device.properties.l2CacheSize = 4194304;
    device.properties.regsPerBlock = 65536;
    device.xcdCount = 8;
    device.physicalMultiProcessorCount = device.properties.multiProcessorCount;
    return device;
}

/// Dense bf16 peak in TFLOPS, AMD's published MI300X and MI355X figures. No estimate of an
/// attention graph can exceed it.
double denseBf16PeakTflops(const std::string& arch)
{
    return arch == "gfx942" ? 1307.4 : 2516.6;
}

/// The architectures this install carries production content for: the shard directories
/// (arch_content/hip-kernel-provider/<arch>/) beside asm_sdpa/. TheRock splits the provider's
/// per-arch content into one artifact per GPU family, so a gfx950 job holds gfx950's model
/// and not gfx942's, and a family with no production content (gfx103X, gfx117X) holds no
/// shard and neither model.
std::set<std::string> installedShardArches(const std::filesystem::path& productRoot)
{
    std::set<std::string> arches;
    std::error_code error;
    for(const auto& entry : std::filesystem::directory_iterator(productRoot, error))
    {
        const auto name = entry.path().filename().string();
        if(name.rfind("gfx", 0) == 0 && entry.is_directory(error))
        {
            arches.insert(name);
        }
    }
    return arches;
}

/// Whether this binary runs from the build tree that staged the models, where every declared
/// model is there whatever the packaging state: the provider copies each one itself when
/// production packaging is dormant, and the product pack stages each one when it is active.
/// Only the binary's own directory is compared with the one it was built into; nothing is
/// read from the build tree, so an installed or relocated copy answers false.
bool runsFromItsBuildTree()
{
    std::error_code error;
    return std::filesystem::equivalent(hip_kernel_provider::testing::descriptorSetRoot("."),
                                       HIPKERNELPROVIDER_ASM_SDPA_TEST_BUILD_DIR,
                                       error);
}

/// Every declared model must ship for its architecture, survive the loader and answer:
/// the engine itself gives an AVAILABLE `tflops` estimate for forward and backward graphs in
/// both the token-major (BSHD) and head-major (BHSD) layouts, equal to that architecture's
/// own model's and below the device's peak. Nothing else asks the engine for an estimate on
/// a host, so a model that never binds (an id typo, an unstaged file, a binding or
/// architecture lookup that drifted) would otherwise leave the engine unranked while every
/// test passed. The plan builder is mocked to serve each graph: which graphs the real
/// builders serve depends on the device, and is theirs to test. Outside the build tree a
/// model may be absent only where the install carries no shard for its architecture.
TEST_F(TestAsmSdpaEngine, EachDeclaredModelEstimatesOnItsArchitecture)
{
    namespace ingestor = hipdnn_plugin_sdk::ingestor;
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using hipdnn_test_sdk::utilities::createValidSdpaBwdGraph;
    using hipdnn_test_sdk::utilities::createValidSdpaFwdGraph;

    // [batch, heads, sequence, head_dim] = [4, 8, 1024, 128]; the layout is in the strides.
    const std::vector<int64_t> dims{4, 8, 1024, 128};
    const std::vector<int64_t> bshd{1048576, 128, 1024, 1};
    const std::vector<int64_t> bhsd{1048576, 131072, 128, 1};
    std::vector<std::pair<std::string, flatbuffers::FlatBufferBuilder>> graphs;
    for(const auto& [layout, strides] : {std::pair{"bshd", bshd}, std::pair{"bhsd", bhsd}})
    {
        graphs.emplace_back(
            std::string("forward ") + layout,
            createValidSdpaFwdGraph(
                dims, strides, dims, strides, dims, strides, dims, strides, DataType::BFLOAT16));
        graphs.emplace_back(
            std::string("backward ") + layout,
            createValidSdpaBwdGraph(
                dims, strides, dims, strides, dims, strides, dims, strides, DataType::BFLOAT16));
    }
    const EngineConfigWrapper config(nullptr, 0);
    const auto modelsRoot = hip_kernel_provider::testing::descriptorSetRoot(
        HIPKERNELPROVIDER_ASM_SDPA_DESCRIPTOR_RELDIR);
    const auto shards = installedShardArches(modelsRoot.parent_path());
    const bool buildTree = runsFromItsBuildTree();
    size_t checked = 0;

    for(const auto& [arch, id] : AsmSdpaEngine::L1_MODEL_IDS)
    {
        const std::string archName(arch);
        SCOPED_TRACE(archName);
        const bool required = buildTree || shards.count(archName) != 0;
        if(!required && !std::filesystem::exists(modelsRoot / "predict_engine" / archName))
        {
            std::cout << "[ NOTE     ] this install carries no " << archName
                      << " content (its GPU family is packaged separately or has none), so the "
                      << archName << " ASM SDPA model is not checked here\n";
            continue;
        }
        ++checked;

        // The declared model alone, read the way the engine reads it.
        const auto resolved = ingestor::resolveDeclaredEnginePredictions(
            declaredUhdCatalog(
                hip_kernel_provider::kernel_ingestor_engine::descriptorSearchDirectories(),
                {hipdnn_flatbuffers_sdk::utilities::parseUuid(id)}),
            AsmSdpaEngine::engineName(),
            AsmSdpaEngine::selectorRevision(),
            {{archName, {hipdnn_flatbuffers_sdk::utilities::parseUuid(id)}}});
        for(const auto& [metric, byArch] : resolved.refused)
        {
            for(const auto& [refusedArch, refusal] : byArch)
            {
                ADD_FAILURE() << "the loader refused " << id << " (" << metric << ", "
                              << refusedArch << "): " << refusal.reason;
            }
        }
        const auto tflops = resolved.byMetric.find("tflops");
        ASSERT_TRUE(tflops != resolved.byMetric.end() && tflops->second.count(archName) == 1)
            << "no tflops model " << id << " ships for " << archName;
        hipdnn_plugin_sdk::uhd::EngineModelBinding own;
        own.bind("tflops",
                 archName,
                 ingestor::UhdKernelHeuristic::configFrom(tflops->second.at(archName)));

        auto serving = std::make_unique<::testing::NiceMock<MockPlanBuilder>>();
        ON_CALL(*serving, isApplicable).WillByDefault(::testing::Return(true));
        AsmSdpaEngine engine;
        engine.addPlanBuilder(std::move(serving));
        const auto device = trainingDevice(archName);

        for(const auto& [name, builder] : graphs)
        {
            SCOPED_TRACE(name);
            const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
            const auto estimate = engine.getPredictionOn(
                _handle,
                graph,
                config,
                HIPDNN_ENGINE_PREDICTION_ENGINE,
                true,
                [&device]() -> const hipdnn_plugin_sdk::PredictionDevice& { return device; });
            ASSERT_EQ(estimate.status, PredictionStatus::AVAILABLE) << estimate.reason;
            EXPECT_EQ(estimate.metric, "tflops");

            const auto expected
                = own.predict(AsmSdpaEngine::staticId(),
                              AsmSdpaEngine::engineName(),
                              AsmSdpaEngine::selectorRevision(),
                              "tflops",
                              archName,
                              hipdnn_plugin_sdk::heuristics::engineFeatures(graph, config, device),
                              true);
            ASSERT_EQ(expected.status, PredictionStatus::AVAILABLE) << expected.reason;
            EXPECT_DOUBLE_EQ(estimate.value, expected.value)
                << "the engine did not answer with " << archName << "'s own model";
            EXPECT_TRUE(std::isfinite(estimate.value) && estimate.value > 0.0) << estimate.value;
            EXPECT_LT(estimate.value, denseBf16PeakTflops(archName))
                << "an estimate above the device's dense bf16 peak";
        }
    }
    if(checked == 0)
    {
        GTEST_SKIP() << "this install carries content for neither architecture the ASM SDPA "
                        "models are declared for";
    }
}
#endif // HIPKERNELPROVIDER_ASM_SDPA_DESCRIPTOR_RELDIR
#endif // HIPDNN_ENABLE_KERNEL_INGESTOR

TEST_F(TestAsmSdpaEngine, InitializeExecutionContextBuildsPlanWithConfiguredSettings)
{
    auto builder = std::make_unique<::testing::NiceMock<MockPlanBuilder>>();
    ON_CALL(*builder, isApplicable).WillByDefault(::testing::Return(true));
    ON_CALL(*builder, initializeExecutionSettings)
        .WillByDefault([](const Handle&,
                          const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph&,
                          const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&,
                          Settings& settings) { settings.accumulatorType = AccumulatorType::A16; });
    std::optional<AccumulatorType> accumulatorSeenByBuildPlan;
    ON_CALL(*builder, buildPlan)
        .WillByDefault([&](const Handle&,
                           const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph&,
                           const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&,
                           Context& context) {
            accumulatorSeenByBuildPlan = context.executionSettings().accumulatorType;
        });

    AsmSdpaEngine engine;
    engine.addPlanBuilder(std::move(builder));

    const hipdnn_test_sdk::utilities::MockGraph graph;
    const auto configBuilder = createEngineConfigWithoutKnobs();
    Context context;
    engine.initializeExecutionContext(_handle, graph, wrapConfig(configBuilder), context);

    EXPECT_EQ(accumulatorSeenByBuildPlan, AccumulatorType::A16);
}

/// A plan that needs more workspace than global.workspace_size_limit allows is declined as
/// NOT_APPLICABLE by both entry points, and is never built; a plan at the limit, or with no
/// limit set, is not.
TEST_F(TestAsmSdpaEngine, APlanOverTheWorkspaceLimitIsDeclinedAndNeverBuilt)
{
    constexpr size_t PLAN_BYTES = 1024;
    auto builder = std::make_unique<::testing::NiceMock<MockPlanBuilder>>();
    ON_CALL(*builder, isApplicable).WillByDefault(::testing::Return(true));
    ON_CALL(*builder, getMaxWorkspaceSize).WillByDefault(::testing::Return(PLAN_BYTES));
    int plansBuilt = 0;
    ON_CALL(*builder, buildPlan).WillByDefault([&](auto&&...) { ++plansBuilt; });
    AsmSdpaEngine engine;
    engine.addPlanBuilder(std::move(builder));
    const hipdnn_test_sdk::utilities::MockGraph graph;

    const auto under = createWorkspaceLimitConfig(PLAN_BYTES - 1);
    Context declined;
    EXPECT_EQ(statusOf([&] {
                  static_cast<void>(engine.getMaxWorkspaceSize(_handle, graph, wrapConfig(under)));
              }),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
    EXPECT_EQ(statusOf([&] {
                  engine.initializeExecutionContext(_handle, graph, wrapConfig(under), declined);
              }),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
    EXPECT_EQ(plansBuilt, 0);

    const auto exact = createWorkspaceLimitConfig(PLAN_BYTES);
    EXPECT_EQ(engine.getMaxWorkspaceSize(_handle, graph, wrapConfig(exact)), PLAN_BYTES);
    Context atLimit;
    engine.initializeExecutionContext(_handle, graph, wrapConfig(exact), atLimit);
    EXPECT_EQ(plansBuilt, 1);

    const auto unlimited = createEngineConfigWithoutKnobs();
    EXPECT_EQ(engine.getMaxWorkspaceSize(_handle, graph, wrapConfig(unlimited)), PLAN_BYTES);
}

/// A negative limit is a bad value, not a decline.
TEST_F(TestAsmSdpaEngine, ANegativeWorkspaceLimitIsAnInvalidValue)
{
    auto builder = std::make_unique<::testing::NiceMock<MockPlanBuilder>>();
    ON_CALL(*builder, isApplicable).WillByDefault(::testing::Return(true));
    AsmSdpaEngine engine;
    engine.addPlanBuilder(std::move(builder));
    const hipdnn_test_sdk::utilities::MockGraph graph;

    const auto negative = createWorkspaceLimitConfig(-1);
    EXPECT_EQ(statusOf([&] {
                  static_cast<void>(
                      engine.getMaxWorkspaceSize(_handle, graph, wrapConfig(negative)));
              }),
              HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
}

TEST_F(TestAsmSdpaEngine, GetDetailsAdvertisesAccumulatorKnobForBwdGraph)
{
    SKIP_IF_NO_DEVICES();
    if(!deviceRunsBwd())
    {
        GTEST_SKIP();
    }

    const auto builder = createSdpaBwdGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    const auto engineDetails = details(graph);

    ASSERT_EQ(engineDetails.knobCount(), 1u);
    EXPECT_EQ(engineDetails.getKnobByName(K_ACC_KNOB).knobId(), K_ACC_KNOB);
}

TEST_F(TestAsmSdpaEngine, GetDetailsAdvertisesNoKnobsForFwdGraph)
{
    SKIP_IF_NO_DEVICES();
    if(!deviceRunsBwd())
    {
        GTEST_SKIP();
    }

    const auto builder = createSdpaFwdGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    ASSERT_TRUE(_engine.isApplicable(_handle, graph));

    EXPECT_EQ(details(graph).knobCount(), 0u);
}

TEST_F(TestAsmSdpaEngine, MaxWorkspaceSizeFollowsAccumulatorKnob)
{
    SKIP_IF_NO_DEVICES();
    if(!deviceRunsBwd())
    {
        GTEST_SKIP();
    }

    const auto builder = createSdpaBwdGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    const auto noKnobs = createEngineConfigWithoutKnobs();
    const auto a32 = createAccumulatorKnobConfig("a32");
    const auto a16 = createAccumulatorKnobConfig("a16");

    const size_t defaultSize = _engine.getMaxWorkspaceSize(_handle, graph, wrapConfig(noKnobs));
    const size_t a32Size = _engine.getMaxWorkspaceSize(_handle, graph, wrapConfig(a32));
    const size_t a16Size = _engine.getMaxWorkspaceSize(_handle, graph, wrapConfig(a16));

    // [4, 8, 256, 128] bf16: D buffer 4*8*256*4 = 32768; A32 dq_acc
    // 4*8*256*128*4 = 4194304; the A16 dq_acc (gfx950 only, read by its
    // dq_shuffle post stage) 4*8*256*128*2 = 2097152.
    EXPECT_EQ(a32Size, 32768u + 4194304u);
    EXPECT_EQ(defaultSize, a32Size);
    const bool a16HasDqAcc
        = hip_kernel_provider_common::getDeviceString(_handle.getStream()) == "gfx950";
    EXPECT_EQ(a16Size, a16HasDqAcc ? 32768u + 2097152u : 32768u);
}

TEST_F(TestAsmSdpaEngine, InvalidAccumulatorKnobIsRejected)
{
    SKIP_IF_NO_DEVICES();
    if(!deviceRunsBwd())
    {
        GTEST_SKIP();
    }

    const auto builder = createSdpaBwdGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    for(const auto& configBuilder :
        {createAccumulatorKnobConfig("a64"), createIntAccumulatorKnobConfig()})
    {
        const auto config = wrapConfig(configBuilder);
        EXPECT_THROW(_engine.getMaxWorkspaceSize(_handle, graph, config),
                     hipdnn_plugin_sdk::HipdnnPluginException);
        Context context;
        EXPECT_THROW(_engine.initializeExecutionContext(_handle, graph, config, context),
                     hipdnn_plugin_sdk::HipdnnPluginException);
    }
}

TEST_F(TestAsmSdpaEngine, InitializeExecutionContextThrowsInternalErrorIfNoBuilderApplies)
{
    // A graph no builder accepts must not yield a context that has no plan.
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    Context context;
    const hipdnn_test_sdk::utilities::MockEngineConfig engineConfig;

    try
    {
        _engine.initializeExecutionContext(_handle, graphWrapper, engineConfig, context);
        FAIL() << "a context with no plan must not be created";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
    }
}

TEST_F(TestAsmSdpaEngine, GetMaxWorkspaceSizeThrowsInternalErrorIfNoBuilderApplies)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    const hipdnn_test_sdk::utilities::MockEngineConfig engineConfig;

    try
    {
        static_cast<void>(_engine.getMaxWorkspaceSize(_handle, graphWrapper, engineConfig));
        FAIL() << "a workspace query with no applicable builder must throw";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
    }
}

} // namespace
} // namespace asm_sdpa_engine
