// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineConfigWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineDetailsWrapper.hpp>
#include <hipdnn_plugin_sdk/BehaviorNote.h>
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>
#include <hipdnn_plugin_sdk/NumericalNote.h>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/GenericEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include "KernelIngestorTestFixtures.hpp"

/**
 * @file TestGenericEngine.cpp
 * @brief Unit tests for GenericEngine.hpp: knob validation at construction and
 *        IEngine overrides delegating to the plan builder and state manager.
 */
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hipdnn_plugin_sdk::ingestor::testing;

using StubEngine = GenericEngine<StubHandle, StubSettings, StubContext>;

static_assert(!std::is_move_constructible_v<StubEngine>);
static_assert(!std::is_move_assignable_v<StubEngine>);
static_assert(!std::is_copy_constructible_v<StubEngine>);
static_assert(!std::is_copy_assignable_v<StubEngine>);

TEST(TestIngestorGenericEngine, AcceptsAKnobNamingADeclaredMetadataField)
{
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;

    EXPECT_NO_THROW(
        (StubEngine(makeEngineWithKnobs({BLOCK_SIZE}), makeStubStateManager(), resolver)));
}

TEST(TestIngestorGenericEngine, RejectsAKnobNamingNoMetadataField)
{
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;

    EXPECT_THROW(
        (StubEngine(makeEngineWithKnobs({"no_such_field"}), makeStubStateManager(), resolver)),
        std::invalid_argument);
}

TEST(TestIngestorGenericEngine, IdHashesTheUedNameIntoHipdnnsEngineIdSpace)
{
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}), makeStubStateManager(), resolver);

    EXPECT_NE(engine.id(), 0);
}

TEST(TestIngestorGenericEngine, IsApplicableTrueWhenTheStateManagerHasASurvivingKernel)
{
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}), makeStubStateManager(), resolver);

    StubHandle handle;
    const TestGraph graph(makeGraphId(0x60));

    EXPECT_TRUE(engine.isApplicable(handle, graph));
}

TEST(TestIngestorGenericEngine, IsApplicableFalseWhenNoMatcherAccepts)
{
    // Distinct symbol avoids colliding with ScopedTestSymbols' graph match elsewhere.
    constexpr const char* REJECT_SYMBOL = "hipdnn.kernel_ingestor.test.generic_engine.reject";
    GraphMatchRegistry::registerSymbol(REJECT_SYMBOL, &rejectGraph);
    const ScopedBlockSizeScore scorer;

    MetadataSchema schema;
    schema.id = SCHEMA_ID;
    schema.name = "test schema";
    schema.fields = {{BLOCK_SIZE, MetadataType::INT, MetadataValue{int64_t{64}}},
                     {DTYPE, MetadataType::STRING, std::nullopt}};

    KernelDescriptorPack pack;
    pack.id = PACK_ID;
    pack.name = "test pack";
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    pack.kernels = {makeTestKernel(testId(0x64), "kernel_64_float", 64, "FLOAT")};

    auto stateManager = std::make_unique<KernelIngestorStateManager<StubHandle>>(
        std::move(schema),
        std::vector<MatchDescriptor>{},
        makeStubDispatches(),
        std::vector<KernelDescriptorPack>{std::move(pack)},
        std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
        REJECT_SYMBOL);

    const StubDeviceResolver resolver;
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}), std::move(stateManager), resolver);

    StubHandle handle;
    const TestGraph graph(makeGraphId(0x61));

    EXPECT_FALSE(engine.isApplicable(handle, graph));

    GraphMatchRegistry::unregisterSymbol(REJECT_SYMBOL);
}

TEST(TestIngestorGenericEngine, GetDetailsReportsTheEnginesKnobs)
{
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubEngine engine(
        makeEngineWithKnobs({BLOCK_SIZE, DTYPE}), makeStubStateManager(), resolver);

    StubHandle handle;
    const TestGraph graph(makeGraphId(0x62));
    hipdnnPluginConstData_t details{};

    engine.getDetails(handle, graph, details);

    ASSERT_NE(details.ptr, nullptr);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineDetailsWrapper wrapper(details.ptr,
                                                                                     details.size);
    ASSERT_TRUE(wrapper.isValid());
    EXPECT_EQ(wrapper.engineId(), engine.id());
    // The UED name, so a graph-time record identifies its engine the same way the
    // getEngineName entry point does.
    EXPECT_EQ(wrapper.name(), "test:engine");
    // GenericEngine::getDetails() always prepends the out-of-band benchmarking knob (Task 1.4).
    ASSERT_EQ(wrapper.knobCount(), 3U);
    EXPECT_EQ(wrapper.getKnobByName(BLOCK_SIZE).knobId(), BLOCK_SIZE);
    const auto& knobs = wrapper.knobWrappers();
    ASSERT_EQ(knobs.size(), 3U);
    EXPECT_EQ(knobs[0]->knobId(), "global.benchmarking");
    EXPECT_EQ(knobs[0]->description(), "Enable benchmarking");
    EXPECT_EQ(knobs[1]->knobId(), "block_size");
    EXPECT_EQ(knobs[2]->knobId(), "dtype");
}

/// Absent numerical_notes stays absent in the buffer (the backend reads that as unknown);
/// an authored empty list and an authored note are carried through verbatim, alongside the
/// engine's behavior notes.
TEST(TestIngestorGenericEngine, GetDetailsCarriesTheEnginesNumericalNotes)
{
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;

    const std::vector<int32_t> behaviorNotes
        = {HIPDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION, HIPDNN_BEHAVIOR_NOTE_SUPPORTS_GRAPH_CAPTURE};

    const auto notesFor = [&](const std::optional<std::vector<int32_t>>& authored) {
        auto descriptor = makeEngineWithKnobs({BLOCK_SIZE});
        descriptor.behaviorNotes = behaviorNotes;
        descriptor.numericalNotes = authored;
        const StubEngine engine(std::move(descriptor), makeStubStateManager(), resolver);
        StubHandle handle;
        const TestGraph graph(makeGraphId(0x67));
        hipdnnPluginConstData_t details{};
        engine.getDetails(handle, graph, details);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineDetailsWrapper wrapper(
            details.ptr, details.size);
        EXPECT_TRUE(wrapper.isValid());
        EXPECT_EQ(wrapper.behaviorNotes(), behaviorNotes);
        return wrapper.numericalNotes();
    };

    EXPECT_FALSE(notesFor(std::nullopt).has_value());

    const auto empty = notesFor(std::vector<int32_t>{});
    ASSERT_TRUE(empty.has_value());
    EXPECT_TRUE(empty->empty());

    const auto nondeterministic
        = notesFor(std::vector<int32_t>{HIPDNN_NUMERICAL_NOTE_NONDETERMINISTIC});
    ASSERT_TRUE(nondeterministic.has_value());
    EXPECT_EQ(*nondeterministic, (std::vector<int32_t>{4}));
}

/// GenericEngine::getDetails() advertises global.benchmarking out-of-band, so a UED
/// declaring zero knobs of its own still reports exactly this one knob -- and its
/// value semantics (int, default 0, min/max 0/1) match MIOpen's createBenchmarkingKnob
/// (plan design record, Finding 1). Looked up by name: the prepend fixes a position
/// no test should assume by index.
TEST(TestIngestorGenericEngine, GetDetailsAdvertisesTheBenchmarkingKnobOutOfBand)
{
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}), makeStubStateManager(), resolver);

    StubHandle handle;
    const TestGraph graph(makeGraphId(0x65));
    hipdnnPluginConstData_t details{};

    engine.getDetails(handle, graph, details);

    ASSERT_NE(details.ptr, nullptr);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineDetailsWrapper wrapper(details.ptr,
                                                                                     details.size);
    ASSERT_TRUE(wrapper.isValid());

    const auto& knob = wrapper.getKnobByName(hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME);
    EXPECT_EQ(knob.knobId(), hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME);

    ASSERT_TRUE(knob.hasDefaultValue());
    EXPECT_EQ(knob.defaultValueType(), hipdnn_flatbuffers_sdk::data_objects::KnobValue::IntValue);
    const auto& defaultValue
        = knob.defaultValueAs<hipdnn_flatbuffers_sdk::data_objects::IntValue>();
    EXPECT_EQ(defaultValue.value(), 0);

    ASSERT_TRUE(knob.hasConstraint());
    EXPECT_EQ(knob.constraintType(),
              hipdnn_flatbuffers_sdk::data_objects::KnobConstraint::IntConstraint);
    const auto& constraint
        = knob.constraintAs<hipdnn_flatbuffers_sdk::data_objects::IntConstraint>();
    EXPECT_EQ(constraint.min_value(), 0);
    EXPECT_EQ(constraint.max_value(), 1);
    EXPECT_EQ(constraint.step(), 1);
}

/// A UED naming no knobs of its own still gets the out-of-band prepend: advertisement
/// does not depend on the engine declaring anything.
TEST(TestIngestorGenericEngine, GetDetailsAdvertisesExactlyTheBenchmarkingKnobWhenNoneAreDeclared)
{
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubEngine engine(makeEngineWithKnobs({}), makeStubStateManager(), resolver);

    StubHandle handle;
    const TestGraph graph(makeGraphId(0x66));
    hipdnnPluginConstData_t details{};

    engine.getDetails(handle, graph, details);

    ASSERT_NE(details.ptr, nullptr);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineDetailsWrapper wrapper(details.ptr,
                                                                                     details.size);
    ASSERT_TRUE(wrapper.isValid());
    ASSERT_EQ(wrapper.knobCount(), 1U);
    EXPECT_EQ(wrapper.getKnobByName(hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME).knobId(),
              hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME);
}

/// The out-of-band knob never enters EngineDescriptor.knobs, so a UED declaring no
/// knobs must not trip findUndeclaredKnob's std::invalid_argument.
TEST(TestIngestorGenericEngine, ConstructingAnEngineWithNoDeclaredKnobsNeverThrows)
{
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;

    EXPECT_NO_THROW((StubEngine(makeEngineWithKnobs({}), makeStubStateManager(), resolver)));
}

TEST(TestIngestorGenericEngine, GetMaxWorkspaceSizeDelegatesToThePlanBuilder)
{
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubWorkspaceHandler handler;
    const ScopedDispatchRegistration<StubHandle> dispatch("hipdnn.kernel_ingestor.test.dispatch",
                                                          handler);
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}), makeStubStateManager(), resolver);

    const StubHandle handle;
    const TestGraph graph(makeGraphId(0x63));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper emptyConfig(nullptr, 0);

    // Stub manager ships one 64-block kernel; only the plan builder having run
    // explains this value.
    EXPECT_EQ(engine.getMaxWorkspaceSize(handle, graph, emptyConfig), 64U);
}

TEST(TestIngestorGenericEngine, InitializeExecutionContextDelegatesToThePlanBuilder)
{
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubWorkspaceHandler handler;
    const ScopedDispatchRegistration<StubHandle> dispatch("hipdnn.kernel_ingestor.test.dispatch",
                                                          handler);
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}), makeStubStateManager(), resolver);

    const StubHandle handle;
    const TestGraph graph(makeGraphId(0x64));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper emptyConfig(nullptr, 0);
    StubContext context;

    engine.initializeExecutionContext(handle, graph, emptyConfig, context);

    EXPECT_TRUE(context.hasPlan());
}

TEST(TestIngestorGenericEngine, BrokenEngineModelDoesNotRemoveGraphApplicability)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    auto descriptor = makeEngineWithKnobs({BLOCK_SIZE});
    HeuristicDescriptor model;
    model.id = testId(0xA4);
    model.name = "invalid kernel-dependent L1 model";
    model.adapter = UhdAdapter::NATIVE;
    model.nativeSymbol = "missing.l1.scorer";
    model.featuresSignature = {"$kernel.block_size"};
    model.score = {"tflops", true, "identity"};
    model.engineName = descriptor.name;
    model.role = "predict_engine";
    model.arch = "default";
    // Provenance matches, so only the kernel feature refuses this model.
    model.trainedAgainstSelectorRevision = "selector-test";
    model.trainedAgainstJson = {
        {"ued", {{"id", "20112233-4455-6677-8899-aabbccddeeff"}, {"revision", "1.0"}}},
        {"kmd", {{"id", "30112233-4455-6677-8899-aabbccddeeff"}, {"revision", "1.0"}}},
        {"umd", nlohmann::json::array()},
        {"feature_semantics_revision", hipdnn_plugin_sdk::heuristics::FEATURE_SEMANTICS_REVISION}};
    const StubEngine engine(std::move(descriptor),
                            makeStubStateManager(),
                            resolver,
                            {{"tflops", {{"default", model}}}},
                            {},
                            "selector-test");
    StubHandle handle;
    const TestGraph graph(makeGraphId(0x67));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(nullptr, 0);
    const auto described
        = engine.getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, false);
    EXPECT_EQ(nlohmann::json::parse(described.features_json).at("device.cu_count"), 304);
    EXPECT_FALSE(nlohmann::json::parse(described.features_json).contains("graph.flops"));
    const auto evaluated
        = engine.getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true);
    EXPECT_EQ(evaluated.status, PredictionStatus::INVALID);
    EXPECT_EQ(evaluated.metric, "tflops") << "a config naming no metric asks in the default";
    EXPECT_TRUE(engine.isApplicable(handle, graph));
}

/// The L1 test scorer: its single feature, `device.cu_count` (304 on the stub device).
double firstL1Feature(const double* values, size_t count)
{
    return count == 0 ? 0.0 : values[0];
}

/// A descriptor-backed engine's `predict_engine` model answers only for the selector revision
/// it was trained against, as on the opaque-engine path.
TEST(TestIngestorGenericEngine, AnEngineModelAnswersOnlyForTheSelectorItWasTrainedAgainst)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    constexpr const char* L1_SYMBOL = "hipdnn.kernel_ingestor.test.generic_engine.l1_cu_count";
    hipdnn_plugin_sdk::uhd::NativeScorerRegistry::registerSymbol(L1_SYMBOL, firstL1Feature);
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const std::vector<nlohmann::json> signature = {"$device.cu_count"};
    HeuristicDescriptor model;
    model.id = testId(0xA5);
    model.name = "engine throughput";
    model.adapter = UhdAdapter::NATIVE;
    model.nativeSymbol = L1_SYMBOL;
    model.featuresSignature = signature;
    model.featuresHash = hipdnn_plugin_sdk::uhd::FeatureExtractor::computeHash(signature);
    model.objective = "max";
    model.score = {"tflops", true, "identity"};
    const auto evaluate = [&](const std::string& trainedAgainst) {
        model.trainedAgainstSelectorRevision = trainedAgainst;
        model.trainedAgainstJson
            = {{"ued", {{"id", "20112233-4455-6677-8899-aabbccddeeff"}, {"revision", "1.0"}}},
               {"kmd", {{"id", "30112233-4455-6677-8899-aabbccddeeff"}, {"revision", "1.0"}}},
               {"umd", nlohmann::json::array()},
               {"feature_semantics_revision",
                hipdnn_plugin_sdk::heuristics::FEATURE_SEMANTICS_REVISION}};
        if(!trainedAgainst.empty())
        {
            model.trainedAgainstJson["selector_revision"] = trainedAgainst;
        }
        const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}),
                                makeStubStateManager(),
                                resolver,
                                {{"tflops", {{"default", model}}}},
                                {},
                                "selector-new");
        StubHandle handle;
        const TestGraph graph(makeGraphId(0x6C));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(nullptr, 0);
        return engine.getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true);
    };

    const auto current = evaluate("selector-new");
    EXPECT_EQ(current.status, PredictionStatus::AVAILABLE) << current.reason;
    EXPECT_DOUBLE_EQ(current.value, 304.0);

    // Wrong build, not a bad model: UNAVAILABLE, naming both revisions.
    const auto stale = evaluate("selector-old");
    EXPECT_EQ(stale.status, PredictionStatus::UNAVAILABLE);
    EXPECT_NE(stale.reason.find("selector-old"), std::string::npos) << stale.reason;
    EXPECT_NE(stale.reason.find("selector-new"), std::string::npos) << stale.reason;
    EXPECT_DOUBLE_EQ(stale.value, 0.0);

    // Nothing to compare against is a contract failure, as on the opaque-engine path.
    const auto unrecorded = evaluate("");
    EXPECT_EQ(unrecorded.status, PredictionStatus::INVALID);
    EXPECT_NE(unrecorded.reason.find("selector_revision"), std::string::npos) << unrecorded.reason;

    hipdnn_plugin_sdk::uhd::NativeScorerRegistry::unregisterSymbol(L1_SYMBOL);
}

/// An engine config as the backend stamps one: no knobs, only the ranking metric.
flatbuffers::FlatBufferBuilder configWithMetric(const std::string& metric)
{
    hipdnn_flatbuffers_sdk::data_objects::EngineConfigT config;
    config.ranking_metric = metric;
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::data_objects::EngineConfig::Pack(builder, &config));
    return builder;
}

/// RFC 0019 §4.4: an unregistered metric has no direction to rank by. BAD_PARAM rather than
/// UNAVAILABLE, so a typo does not read as "no engine serves this".
TEST(TestIngestorGenericEngine, AnUnregisteredRankingMetricIsABadParameter)
{
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubWorkspaceHandler handler;
    const ScopedDispatchRegistration<StubHandle> dispatch("hipdnn.kernel_ingestor.test.dispatch",
                                                          handler);
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}), makeStubStateManager(), resolver);
    StubHandle handle;
    const TestGraph graph(makeGraphId(0x69));
    const auto buffer = configWithMetric("latency");
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(
        buffer.GetBufferPointer(), buffer.GetSize());

    const auto expectBadParam = [](const auto& call) {
        try
        {
            call();
            ADD_FAILURE() << "an unregistered metric was accepted";
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
        {
            EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
        }
    };
    for(const auto kind : {HIPDNN_ENGINE_PREDICTION_ENGINE, HIPDNN_ENGINE_PREDICTION_CONFIGURATION})
    {
        expectBadParam([&] { engine.getPrediction(handle, graph, config, kind, true); });
    }
    // Plan build ranks by the same field, so it refuses the same way.
    StubContext context;
    expectBadParam([&] { engine.initializeExecutionContext(handle, graph, config, context); });
}

/// A request no exact prediction can honour is a fault in the request, not a missing estimate.
TEST(TestIngestorGenericEngine, AConfigurationPredictionOfABenchmarkingRequestIsAnInvalidValue)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}), makeStubStateManager(), resolver);
    StubHandle handle;
    const TestGraph graph(makeGraphId(0x71));

    EngineConfigT request;
    auto benchmarking = std::make_unique<KnobSettingT>();
    benchmarking->knob_id = hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME;
    IntValueT enabled;
    enabled.value = 1;
    benchmarking->value.Set(enabled);
    request.knobs.push_back(std::move(benchmarking));
    flatbuffers::FlatBufferBuilder buffer;
    buffer.Finish(EngineConfig::Pack(buffer, &request));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(
        buffer.GetBufferPointer(), buffer.GetSize());

    try
    {
        const auto prediction = engine.getPrediction(
            handle, graph, config, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, true);
        ADD_FAILURE() << "answered with status " << static_cast<int>(prediction.status) << ": "
                      << prediction.reason;
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
    }
}

enum class ConfigurationCatalog
{
    SINGLETON,
    DISTINCT_KNOBS,
    AMBIGUOUS_KNOBS
};

class TestIngestorConfigurationPrediction : public ::testing::TestWithParam<ConfigurationCatalog>
{
};

TEST_P(TestIngestorConfigurationPrediction, ReturnsOnlyUniquelyAddressableConfigurations)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubWorkspaceHandler handler;
    const ScopedDispatchRegistration<StubHandle> dispatch("hipdnn.kernel_ingestor.test.dispatch",
                                                          handler);
    MetadataSchema schema;
    schema.id = SCHEMA_ID;
    schema.fields = {{BLOCK_SIZE, MetadataType::INT, MetadataValue{int64_t{64}}},
                     {DTYPE, MetadataType::STRING, std::nullopt}};
    KernelDescriptorPack pack;
    pack.id = PACK_ID;
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    pack.kernels = {makeTestKernel(testId(0x64), "kernel_64_float", 64, "FLOAT")};
    if(GetParam() != ConfigurationCatalog::SINGLETON)
    {
        // Distinct metadata tuples may still share every exposed integer knob.
        pack.kernels.push_back(
            makeTestKernel(testId(0x65),
                           "other_kernel",
                           GetParam() == ConfigurationCatalog::DISTINCT_KNOBS ? 128 : 64,
                           GetParam() == ConfigurationCatalog::AMBIGUOUS_KNOBS ? "HALF" : "FLOAT"));
    }
    HeuristicDescriptor model;
    model.id = HEURISTIC_ID;
    model.adapter = UhdAdapter::NATIVE;
    model.nativeSymbol = SCORE_SYMBOL;
    model.score = {"tflops", true, "identity"};
    auto ranker = UhdKernelHeuristic::tryCreate(model, "calibrated configuration", {BLOCK_SIZE});
    ASSERT_NE(ranker, nullptr);
    auto manager = std::make_unique<KernelIngestorStateManager<StubHandle>>(
        std::move(schema),
        std::vector<MatchDescriptor>{},
        makeStubDispatches(),
        std::vector<KernelDescriptorPack>{std::move(pack)},
        std::move(ranker),
        GRAPH_MATCH_SYMBOL);
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}), std::move(manager), resolver);
    StubHandle handle;
    const TestGraph graph(makeGraphId(0x68));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(nullptr, 0);
    const auto prediction
        = engine.getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, true);
    if(GetParam() == ConfigurationCatalog::AMBIGUOUS_KNOBS)
    {
        EXPECT_EQ(prediction.status, PredictionStatus::UNAVAILABLE);
        EXPECT_EQ(prediction.engine_config, nullptr);
        return;
    }
    ASSERT_EQ(prediction.status, PredictionStatus::AVAILABLE);
    const auto expectedBlockSize = GetParam() == ConfigurationCatalog::SINGLETON ? 64 : 128;
    EXPECT_EQ(prediction.metric, "tflops");
    EXPECT_DOUBLE_EQ(prediction.value, expectedBlockSize);
    ASSERT_NE(prediction.engine_config, nullptr);
    flatbuffers::FlatBufferBuilder serialized;
    serialized.Finish(EngineConfig::Pack(serialized, prediction.engine_config.get()));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper selected(
        serialized.GetBufferPointer(), serialized.GetSize());
    EXPECT_EQ(engine.getMaxWorkspaceSize(handle, graph, selected), expectedBlockSize);
    hipdnnPluginConstData_t details{};
    engine.enumerateCandidates(handle, graph, selected, 0, 10, details);
    const auto* candidates = GetEngineDetails(details.ptr)->candidate_page();
    ASSERT_NE(candidates, nullptr);
    EXPECT_EQ(candidates->total_count(), 1U);
    ASSERT_EQ(candidates->candidates()->size(), 1U);
    EXPECT_EQ(candidates->candidates()->Get(0)->id()->str(),
              toString(testId(GetParam() == ConfigurationCatalog::SINGLETON ? 0x64 : 0x65)));

    // Asked in `time`, L2 has no ranker of that metric and must not report the tflops value as
    // a time (RFC 0019 §11.4).
    const auto timeBuffer = configWithMetric("time");
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper timeConfig(
        timeBuffer.GetBufferPointer(), timeBuffer.GetSize());
    const auto inTime = engine.getPrediction(
        handle, graph, timeConfig, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, true);
    EXPECT_EQ(inTime.status, PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(inTime.metric, "time");
    EXPECT_EQ(inTime.engine_config, nullptr);
}

INSTANTIATE_TEST_SUITE_P(KnobTuples,
                         TestIngestorConfigurationPrediction,
                         ::testing::Values(ConfigurationCatalog::SINGLETON,
                                           ConfigurationCatalog::DISTINCT_KNOBS,
                                           ConfigurationCatalog::AMBIGUOUS_KNOBS));

/// RFC 0019 §5 step 9: the prediction names the configuration plan build serves. When knobs
/// cannot name it, a lower-ranked configuration is not a substitute.
TEST(TestIngestorGenericEngine, AnUnnameableServedConfigurationIsNotPredictedAsTheNextOne)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubWorkspaceHandler handler; // sizes workspace by block size: names the built kernel
    const ScopedDispatchRegistration<StubHandle> dispatch("hipdnn.kernel_ingestor.test.dispatch",
                                                          handler);
    MetadataSchema schema;
    schema.id = SCHEMA_ID;
    schema.fields = {{BLOCK_SIZE, MetadataType::INT, MetadataValue{int64_t{64}}},
                     {DTYPE, MetadataType::STRING, std::nullopt}};
    KernelDescriptorPack pack;
    pack.id = PACK_ID;
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    // The two 128 kernels rank first and share the only exposed knob; K64 alone is nameable.
    pack.kernels = {makeTestKernel(testId(0x64), "kernel_64_float", 64, "FLOAT"),
                    makeTestKernel(testId(0x65), "kernel_128_float", 128, "FLOAT"),
                    makeTestKernel(testId(0x66), "kernel_128_half", 128, "HALF")};
    HeuristicDescriptor model;
    model.id = HEURISTIC_ID;
    model.adapter = UhdAdapter::NATIVE;
    model.nativeSymbol = SCORE_SYMBOL; // the block size
    model.score = {"tflops", true, "identity"};
    auto ranker = UhdKernelHeuristic::tryCreate(model, "calibrated configuration", {BLOCK_SIZE});
    ASSERT_NE(ranker, nullptr);
    auto manager = std::make_unique<KernelIngestorStateManager<StubHandle>>(
        std::move(schema),
        std::vector<MatchDescriptor>{},
        makeStubDispatches(),
        std::vector<KernelDescriptorPack>{std::move(pack)},
        std::move(ranker),
        GRAPH_MATCH_SYMBOL);
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}), std::move(manager), resolver);
    StubHandle handle;
    const TestGraph graph(makeGraphId(0x72));
    const auto buffer = configWithMetric("tflops");
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(
        buffer.GetBufferPointer(), buffer.GetSize());

    StubContext context;
    engine.initializeExecutionContext(handle, graph, config, context);
    ASSERT_EQ(context.plan().getWorkspaceSize(handle), 128U)
        << "the precondition: plan build serves a kernel its knobs cannot name";

    const auto prediction
        = engine.getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, true);
    EXPECT_EQ(prediction.status, PredictionStatus::UNAVAILABLE)
        << "predicted value " << prediction.value << " for a kernel plan build does not serve";
    EXPECT_EQ(prediction.engine_config, nullptr);
}

/// RFC 0019 §5 step 9: a benchmark record covering the catalog decides the predicted
/// configuration and its value. The model prefers K128; the record measured K64 faster.
TEST(TestIngestorGenericEngine, ACoveringRecordDecidesTheConfigurationPredictionAndItsValue)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubWorkspaceHandler handler;
    const ScopedDispatchRegistration<StubHandle> dispatch("hipdnn.kernel_ingestor.test.dispatch",
                                                          handler);
    MetadataSchema schema;
    schema.id = SCHEMA_ID;
    schema.fields = {{BLOCK_SIZE, MetadataType::INT, MetadataValue{int64_t{64}}},
                     {DTYPE, MetadataType::STRING, std::nullopt}};
    KernelDescriptorPack pack;
    pack.id = PACK_ID;
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    pack.kernels = {makeTestKernel(testId(0x64), "kernel_64_float", 64, "FLOAT"),
                    makeTestKernel(testId(0x65), "kernel_128_float", 128, "FLOAT")};
    HeuristicDescriptor model;
    model.id = HEURISTIC_ID;
    model.adapter = UhdAdapter::NATIVE;
    model.nativeSymbol = SCORE_SYMBOL; // scores each kernel by its block size, so K128 ranks first
    model.score = {"tflops", true, "identity"};
    auto ranker = UhdKernelHeuristic::tryCreate(model, "calibrated configuration", {BLOCK_SIZE});
    ASSERT_NE(ranker, nullptr);
    auto owned = std::make_unique<KernelIngestorStateManager<StubHandle>>(
        std::move(schema),
        std::vector<MatchDescriptor>{},
        makeStubDispatches(),
        std::vector<KernelDescriptorPack>{std::move(pack)},
        std::move(ranker),
        GRAPH_MATCH_SYMBOL);
    auto& manager = *owned;
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}), std::move(owned), resolver);
    StubHandle handle;
    const auto properties = testDeviceProperties();

    // A stub record covering the whole catalog, in which K64 takes half K128's time.
    const auto measure = [&](const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph) {
        WinnerRecord record;
        for(const KernelDefinition* kernel :
            manager.unsortedDefinitions(MatchContext{graph, 0, properties}))
        {
            record.push_back({kernel->kernelId,
                              kernel->packId,
                              kernel->dispatchId,
                              kernel->getIntMetadata(BLOCK_SIZE) == 64 ? 1.0 : 2.0});
        }
        std::sort(record.begin(), record.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.timeMs < rhs.timeMs;
        });
        ASSERT_EQ(record.size(), 2U);
        manager.recordWinner(
            WinnerKey{hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphContentKey{graph},
                      DeviceKey{properties}},
            record,
            WinnerWriteCause::FRESH_MISS);
    };
    const auto predict = [&](const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                             const std::string& metric) {
        const auto buffer = configWithMetric(metric);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(
            buffer.GetBufferPointer(), buffer.GetSize());
        return engine.getPrediction(
            handle, graph, config, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, true);
    };
    // The kernel a predicted configuration replays to.
    const auto pinned = [&](const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                            const EnginePredictionT& prediction) {
        flatbuffers::FlatBufferBuilder serialized;
        serialized.Finish(EngineConfig::Pack(serialized, prediction.engine_config.get()));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper selected(
            serialized.GetBufferPointer(), serialized.GetSize());
        hipdnnPluginConstData_t details{};
        engine.enumerateCandidates(handle, graph, selected, 0, 10, details);
        const auto* candidates = GetEngineDetails(details.ptr)->candidate_page()->candidates();
        return candidates->size() == 1 ? candidates->Get(0)->id()->str() : std::string();
    };

    // The record measures time, so it answers without a model.
    const TestGraph timed(makeGraphId(0x6D));
    measure(timed);
    const auto inTime = predict(timed, "time");
    ASSERT_EQ(inTime.status, PredictionStatus::AVAILABLE) << inTime.reason;
    ASSERT_NE(inTime.engine_config, nullptr);
    EXPECT_EQ(pinned(timed, inTime), toString(testId(0x64)));
    EXPECT_DOUBLE_EQ(inTime.value, 1.0);
    EXPECT_TRUE(inTime.uhd_id.empty()) << "a measured value was attributed to a model";

    // Throughput derives from the recorded time and the graph's FLOP count.
    const MatmulTestGraph matmul(1024, 1024, 1024);
    measure(matmul.graph());
    const auto inTflops = predict(matmul.graph(), "tflops");
    ASSERT_EQ(inTflops.status, PredictionStatus::AVAILABLE) << inTflops.reason;
    ASSERT_NE(inTflops.engine_config, nullptr);
    EXPECT_EQ(pinned(matmul.graph(), inTflops), toString(testId(0x64)));
    EXPECT_DOUBLE_EQ(inTflops.value, 2.0 * 1024 * 1024 * 1024 / 1e9);
    EXPECT_TRUE(inTflops.uhd_id.empty());

    // With no published work a time cannot become a throughput: the record still picks the
    // configuration and the model estimates its value.
    const TestGraph unknownWork(makeGraphId(0x6E));
    measure(unknownWork);
    const auto estimated = predict(unknownWork, "tflops");
    ASSERT_EQ(estimated.status, PredictionStatus::AVAILABLE) << estimated.reason;
    ASSERT_NE(estimated.engine_config, nullptr);
    EXPECT_EQ(pinned(unknownWork, estimated), toString(testId(0x64)));
    EXPECT_DOUBLE_EQ(estimated.value, 64.0);
    EXPECT_EQ(estimated.uhd_id, toString(HEURISTIC_ID));
}

/// Plan build and configuration prediction must read one measured snapshot: the catalog cache
/// keeps a measured order after the winner cache (capacity 1 here) evicts its record.
TEST(TestIngestorGenericEngine, AnEvictedRecordStillDecidesBothPlanAndPrediction)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubWorkspaceHandler handler; // sizes workspace by block size: names the built kernel
    const ScopedDispatchRegistration<StubHandle> dispatch("hipdnn.kernel_ingestor.test.dispatch",
                                                          handler);
    MetadataSchema schema;
    schema.id = SCHEMA_ID;
    schema.fields = {{BLOCK_SIZE, MetadataType::INT, MetadataValue{int64_t{64}}},
                     {DTYPE, MetadataType::STRING, std::nullopt}};
    KernelDescriptorPack pack;
    pack.id = PACK_ID;
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    pack.kernels = {makeTestKernel(testId(0x64), "kernel_64_float", 64, "FLOAT"),
                    makeTestKernel(testId(0x65), "kernel_128_float", 128, "FLOAT")};
    HeuristicDescriptor model;
    model.id = HEURISTIC_ID;
    model.adapter = UhdAdapter::NATIVE;
    model.nativeSymbol = SCORE_SYMBOL; // the block size: the model prefers K128
    model.score = {"tflops", true, "identity"};
    auto ranker = UhdKernelHeuristic::tryCreate(model, "calibrated configuration", {BLOCK_SIZE});
    ASSERT_NE(ranker, nullptr);
    auto owned = std::make_unique<KernelIngestorStateManager<StubHandle>>(
        std::move(schema),
        std::vector<MatchDescriptor>{},
        makeStubDispatches(),
        std::vector<KernelDescriptorPack>{std::move(pack)},
        std::move(ranker),
        GRAPH_MATCH_SYMBOL,
        "",
        KernelIngestorStateManager<StubHandle>::DEFAULT_CATALOG_CACHE_CAPACITY,
        EngineIdentity{},
        /*winnerCacheCapacity=*/1);
    const auto& manager = *owned;
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}), std::move(owned), resolver);
    StubHandle handle;
    const auto properties = testDeviceProperties();
    const auto keyFor = [&](const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph) {
        return WinnerKey{hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphContentKey{graph},
                         DeviceKey{properties}};
    };
    // Identified, so its catalog is cached; real work, so a time converts to a throughput.
    const MatmulTestGraph matmul(1024, 1024, 1024, makeGraphId(0x6F));
    const auto& graph = matmul.graph();

    // A stub record covering the whole catalog, in which K64 takes half K128's time.
    WinnerRecord record;
    for(const KernelDefinition* kernel :
        manager.unsortedDefinitions(MatchContext{graph, 0, properties}))
    {
        record.push_back({kernel->kernelId,
                          kernel->packId,
                          kernel->dispatchId,
                          kernel->getIntMetadata(BLOCK_SIZE) == 64 ? 1.0 : 2.0});
    }
    std::sort(record.begin(), record.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.timeMs < rhs.timeMs;
    });
    ASSERT_EQ(record.size(), 2U);
    manager.recordWinner(keyFor(graph), record, WinnerWriteCause::FRESH_MISS);

    const auto buffer = configWithMetric("tflops");
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(
        buffer.GetBufferPointer(), buffer.GetSize());
    const auto builtBlockSize
        = [&](const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& engineConfig) {
              StubContext context;
              engine.initializeExecutionContext(handle, graph, engineConfig, context);
              return context.plan().getWorkspaceSize(handle);
          };
    // Plan build adopts the record and caches the measured catalog.
    ASSERT_EQ(builtBlockSize(config), 64U);

    const MatmulTestGraph other(512, 512, 512);
    manager.recordWinner(keyFor(other.graph()), record, WinnerWriteCause::FRESH_MISS);
    ASSERT_FALSE(manager.winnerFor(keyFor(graph)).has_value())
        << "the precondition: the record that ordered the cached catalog is evicted";

    const auto prediction
        = engine.getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, true);
    ASSERT_EQ(prediction.status, PredictionStatus::AVAILABLE) << prediction.reason;
    ASSERT_NE(prediction.engine_config, nullptr);
    EXPECT_DOUBLE_EQ(prediction.value, 2.0 * 1024 * 1024 * 1024 / 1e9)
        << "the measured K64 throughput, not the model's estimate";
    EXPECT_TRUE(prediction.uhd_id.empty()) << "a measured value was attributed to a model";

    // The predicted configuration builds the same kernel as the unpinned plan.
    flatbuffers::FlatBufferBuilder serialized;
    serialized.Finish(EngineConfig::Pack(serialized, prediction.engine_config.get()));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper predicted(
        serialized.GetBufferPointer(), serialized.GetSize());
    EXPECT_EQ(builtBlockSize(config), 64U);
    EXPECT_EQ(builtBlockSize(predicted), 64U);
}

/// The uniqueness check must compare non-integer knobs by ordinal, so a string knob can be the
/// only thing that distinguishes two kernels.
TEST(TestIngestorGenericEngine, AConfigurationDistinguishedByAStringKnobIsPredictable)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const StubWorkspaceHandler handler;
    const ScopedDispatchRegistration<StubHandle> dispatch("hipdnn.kernel_ingestor.test.dispatch",
                                                          handler);
    MetadataSchema schema;
    schema.id = SCHEMA_ID;
    schema.fields = {{BLOCK_SIZE, MetadataType::INT, MetadataValue{int64_t{64}}},
                     {DTYPE, MetadataType::STRING, std::nullopt}};
    KernelDescriptorPack pack;
    pack.id = PACK_ID;
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    // Equal block sizes: only the string knob addresses either kernel.
    pack.kernels = {makeTestKernel(testId(0x64), "kernel_64_float", 64, "FLOAT"),
                    makeTestKernel(testId(0x65), "kernel_64_half", 64, "HALF")};
    HeuristicDescriptor model;
    model.id = HEURISTIC_ID;
    model.adapter = UhdAdapter::NATIVE;
    model.nativeSymbol = SCORE_SYMBOL;
    model.score = {"tflops", true, "identity"};
    auto ranker
        = UhdKernelHeuristic::tryCreate(model, "calibrated configuration", {BLOCK_SIZE, DTYPE});
    ASSERT_NE(ranker, nullptr);
    auto manager = std::make_unique<KernelIngestorStateManager<StubHandle>>(
        std::move(schema),
        std::vector<MatchDescriptor>{},
        makeStubDispatches(),
        std::vector<KernelDescriptorPack>{std::move(pack)},
        std::move(ranker),
        GRAPH_MATCH_SYMBOL);
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE, DTYPE}), std::move(manager), resolver);
    StubHandle handle;
    const TestGraph graph(makeGraphId(0x6A));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(nullptr, 0);

    const auto prediction
        = engine.getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, true);

    ASSERT_EQ(prediction.status, PredictionStatus::AVAILABLE) << prediction.reason;
    ASSERT_NE(prediction.engine_config, nullptr);
    // Replaying the predicted knobs (the string as its ordinal) enumerates exactly one kernel.
    flatbuffers::FlatBufferBuilder serialized;
    serialized.Finish(EngineConfig::Pack(serialized, prediction.engine_config.get()));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper selected(
        serialized.GetBufferPointer(), serialized.GetSize());
    hipdnnPluginConstData_t details{};
    engine.enumerateCandidates(handle, graph, selected, 0, 10, details);
    const auto* candidates = GetEngineDetails(details.ptr)->candidate_page();
    ASSERT_NE(candidates, nullptr);
    EXPECT_EQ(candidates->total_count(), 1U);
}

/// Counts every kernel a native scorer is asked about, so a test can prove a path ranks nothing.
constexpr const char* COUNTING_BLOCK_SIZE_SYMBOL
    = "hipdnn.kernel_ingestor.test.generic_engine.counting_block_size";
std::atomic<int> scoredKernels{0};

class ScopedCountingScorer
{
public:
    ScopedCountingScorer()
    {
        scoredKernels = 0;
        ScoreRegistry::registerSymbol(
            COUNTING_BLOCK_SIZE_SYMBOL,
            +[](const MatchContext&, const BoundTokens&, const KernelDefinition& kernel) {
                ++scoredKernels;
                return static_cast<double>(kernel.getIntMetadata(BLOCK_SIZE));
            });
    }
    ~ScopedCountingScorer()
    {
        ScoreRegistry::unregisterSymbol(COUNTING_BLOCK_SIZE_SYMBOL);
    }
    ScopedCountingScorer(const ScopedCountingScorer&) = delete;
    ScopedCountingScorer& operator=(const ScopedCountingScorer&) = delete;
};

/// A CONFIGURATION description names the calibrated ranker an evaluation would use, so
/// getPredictionCapabilities can list L2 models, and ranks nothing to do it.
TEST(TestIngestorGenericEngine, AConfigurationDescriptionNamesTheL2ModelWithoutRanking)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    const ScopedTestSymbols symbols;
    const ScopedCountingScorer scorer;
    const StubDeviceResolver resolver;
    const StubWorkspaceHandler handler;
    const ScopedDispatchRegistration<StubHandle> dispatch("hipdnn.kernel_ingestor.test.dispatch",
                                                          handler);
    MetadataSchema schema;
    schema.id = SCHEMA_ID;
    schema.fields = {{BLOCK_SIZE, MetadataType::INT, MetadataValue{int64_t{64}}},
                     {DTYPE, MetadataType::STRING, std::nullopt}};
    KernelDescriptorPack pack;
    pack.id = PACK_ID;
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    pack.kernels = {makeTestKernel(testId(0x64), "kernel_64_float", 64, "FLOAT"),
                    makeTestKernel(testId(0x65), "kernel_128_float", 128, "FLOAT")};
    HeuristicDescriptor model;
    model.id = HEURISTIC_ID;
    model.adapter = UhdAdapter::NATIVE;
    model.nativeSymbol = COUNTING_BLOCK_SIZE_SYMBOL;
    model.score = {"tflops", true, "identity"};
    // As the loader binds a metric's ranker: per metric, then architecture key.
    auto ranker = UhdKernelHeuristic::makeResolver(
        {{"tflops", {{"default", model}}}}, "engine 'test:engine'", {BLOCK_SIZE});
    auto manager = std::make_unique<KernelIngestorStateManager<StubHandle>>(
        std::move(schema),
        std::vector<MatchDescriptor>{},
        makeStubDispatches(),
        std::vector<KernelDescriptorPack>{std::move(pack)},
        std::move(ranker),
        GRAPH_MATCH_SYMBOL);
    const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}), std::move(manager), resolver);
    StubHandle handle;
    const TestGraph graph(makeGraphId(0x6B));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(nullptr, 0);

    const auto described = engine.getPrediction(
        handle, graph, config, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, /*evaluate=*/false);
    EXPECT_EQ(described.status, PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(described.uhd_id, toString(HEURISTIC_ID));
    const auto binding = nlohmann::json::parse(described.binding_json);
    EXPECT_EQ(binding.at("role"), "sort_kernel_catalog");
    EXPECT_EQ(binding.at("uhd_id"), toString(HEURISTIC_ID));

    // The only calibrated ranker estimates tflops, so a time description names no model.
    const auto timeBuffer = configWithMetric("time");
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper timeConfig(
        timeBuffer.GetBufferPointer(), timeBuffer.GetSize());
    const auto inTime = engine.getPrediction(
        handle, graph, timeConfig, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, /*evaluate=*/false);
    EXPECT_TRUE(inTime.uhd_id.empty());
    EXPECT_FALSE(nlohmann::json::parse(inTime.binding_json).contains("uhd_id"));

    (void)engine.getPrediction(
        handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, /*evaluate=*/false);
    EXPECT_EQ(scoredKernels.load(), 0) << "describing a prediction ranked the catalog";

    // The counter is live: evaluating does rank, and names the same model.
    const auto evaluated = engine.getPrediction(
        handle, graph, config, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, /*evaluate=*/true);
    ASSERT_EQ(evaluated.status, PredictionStatus::AVAILABLE) << evaluated.reason;
    EXPECT_EQ(evaluated.uhd_id, described.uhd_id);
    EXPECT_GT(scoredKernels.load(), 0);
}

/// An unslotted descriptor set with one matcher, one dispatch and one kernel, built the
/// way the fixtures build them, so the hashes pinned below are over a fully known value.
DescriptorSet makeUnslottedGoldenSet(bool withRanker)
{
    DescriptorSet set;
    set.engine = makeEngineWithKnobs({BLOCK_SIZE});
    set.engine.heuristicId.reset();
    set.engine.graphMatchNativeSymbol = GRAPH_MATCH_SYMBOL;
    set.schema.id = SCHEMA_ID;
    set.schema.name = "test schema";
    set.schema.fields = {{BLOCK_SIZE, MetadataType::INT, MetadataValue{int64_t{64}}},
                         {DTYPE, MetadataType::STRING, std::nullopt}};
    set.matchers = {{KERNEL_MATCHER_ID, "kernel scoped", MatchScope::KERNEL, KERNEL_MATCH_SYMBOL}};
    set.dispatches = {{DISPATCH_ID, "test dispatch", "hipdnn.kernel_ingestor.test.dispatch"}};

    KernelDescriptorPack pack;
    pack.id = PACK_ID;
    pack.name = "test pack";
    pack.matcherIds = {KERNEL_MATCHER_ID};
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    pack.kernels = {makeTestKernel(testId(0x64), "kernel_64_float", 64, "FLOAT")};
    set.packs = {pack};

    if(withRanker)
    {
        HeuristicDescriptor ranker;
        ranker.id = HEURISTIC_ID;
        ranker.name = "native ranker";
        ranker.adapter = UhdAdapter::NATIVE;
        ranker.nativeSymbol = SCORE_SYMBOL;
        set.engine.heuristicId = HEURISTIC_ID;
        set.heuristic = ranker;
    }
    return set;
}

/// Expected digests were computed independently of the C++ over the set's compact,
/// key-sorted JSON; any change to what an unslotted engine hashes, or
/// how, changes them and orphans every trained model's `trained_against`.
TEST(TestIngestorGenericEngine, UnslottedGoldenSelectorRevisionPinsTheSetWithAndWithoutARanker)
{
    EXPECT_EQ(
        engineSelectorRevision(makeUnslottedGoldenSet(/*withRanker=*/false)),
        "generic-untuned-v1/a19484e1d5bf56d1e57c4b26c42f5af909e3f26325591a6c0bf925b06fde09f6");
    EXPECT_EQ(
        engineSelectorRevision(makeUnslottedGoldenSet(/*withRanker=*/true)),
        "generic-untuned-v1/08d0a086e080663548bcda1ae0e01b557cd58734e6d8281839e337ae6de179b2");
}

/// A code object the packager compiled is named by its identity, not its bytes: rebuilding it
/// with another compiler keeps the selector revision and moves only the codegen revision, for
/// a kernel's single source and for one launch of a multi-launch kernel alike.
TEST(TestIngestorGenericEngine, ACodeObjectIdentityStandsInForItsBytesInTheSelectorRevision)
{
    for(const bool multiLaunch : {false, true})
    {
        SCOPED_TRACE(multiLaunch ? "launch of a multi-launch kernel" : "single source");
        auto base = makeUnslottedGoldenSet(/*withRanker=*/true);
        auto& kernel = base.packs.front().kernels.front();
        if(multiLaunch)
        {
            kernel.sources = {{"decode", kernel.source}, {"merge", kernel.source}};
            kernel.source = {};
        }
        auto& source = multiLaunch ? kernel.sources.at("decode") : kernel.source;
        source.sha256 = std::string(64, '1');
        source.identity = std::string(64, 'a');
        const auto edited = [&](auto edit) {
            auto set = base;
            auto& target = multiLaunch ? set.packs.front().kernels.front().sources.at("decode")
                                       : set.packs.front().kernels.front().source;
            edit(target);
            return set;
        };

        const auto rebuilt = edited([](KernelSource& s) { s.sha256 = std::string(64, '2'); });
        EXPECT_EQ(engineSelectorRevision(rebuilt), engineSelectorRevision(base));
        EXPECT_NE(engineCodegenRevision(rebuilt), engineCodegenRevision(base));

        const auto recompiled = edited([](KernelSource& s) { s.identity = std::string(64, 'b'); });
        EXPECT_NE(engineSelectorRevision(recompiled), engineSelectorRevision(base));
        EXPECT_EQ(engineCodegenRevision(recompiled), engineCodegenRevision(base));

        // Without an identity the bytes are the kernel, so they name it.
        const auto prebuilt = edited([](KernelSource& s) { s.identity.clear(); });
        EXPECT_NE(engineSelectorRevision(prebuilt), engineSelectorRevision(base));
        const auto prebuiltRebuilt = edited([](KernelSource& s) {
            s.identity.clear();
            s.sha256 = std::string(64, '2');
        });
        EXPECT_NE(engineSelectorRevision(prebuiltRebuilt), engineSelectorRevision(prebuilt));
    }
}

/// The golden set with its kernel carrying an identity: the expected digest is the one above
/// with the kernel's `"sha256":""` replaced by `"identity":"a…a"` in the hashed JSON, computed
/// independently of the C++. A change to how an identity enters the selector revision changes
/// it and orphans every rocKE model's `trained_against`.
TEST(TestIngestorGenericEngine, UnslottedGoldenSelectorRevisionPinsAKernelIdentity)
{
    auto set = makeUnslottedGoldenSet(/*withRanker=*/false);
    set.packs.front().kernels.front().source.identity = std::string(64, 'a');
    EXPECT_EQ(
        engineSelectorRevision(set),
        "generic-untuned-v1/d513df6a84222623789788921c89c37f9f8e70d0069ff8f97a91818090fa9a20");
}

/// Expected digest computed independently of the C++, over the compact, key-sorted JSON
/// `{"packs":{"<pack id>/[]":{"<kernel id>":{"sha256":"","sources":{"decode":"1…1",
/// "merge":"2…2"}}}}}` (the kernel keeps an empty default source). A change to what it hashes
/// makes every model's recorded codegen_revision warn.
TEST(TestIngestorGenericEngine, UnslottedGoldenCodegenRevisionPinsEveryCodeObject)
{
    auto set = makeUnslottedGoldenSet(/*withRanker=*/false);
    auto& kernel = set.packs.front().kernels.front();
    kernel.source = {};
    KernelSource decode;
    decode.kind = KernelSourceKind::KPACK;
    decode.sha256 = std::string(64, '1');
    decode.identity = std::string(64, 'a');
    KernelSource merge = decode;
    merge.sha256 = std::string(64, '2');
    kernel.sources = {{"decode", decode}, {"merge", merge}};
    EXPECT_EQ(
        engineCodegenRevision(set),
        "generic-codegen-v1/b1c53652e0629c434d7c9f7bb6069d43ed3b402ff9c982528001c1d93b86a14a");
}

/// No ranker: no UHD id, no model hash, and nothing a cached ranking could be invalidated
/// by, so the disk cache stays enabled.
///
/// With a ranker the model hash is the SHA-256 of the compact JSON `{"<metric>@default":
/// <ranker identity>}` (here the metric-less ranker, key "@default"), computed
/// independently of the C++.
TEST(TestIngestorGenericEngine, UnslottedGoldenEngineIdentity)
{
    {
        const auto set = makeUnslottedGoldenSet(/*withRanker=*/false);
        const auto identity = engineIdentity(set);

        EXPECT_EQ(identity.name, "test:engine");
        EXPECT_EQ(identity.version.str(), "1.0.0");
        EXPECT_EQ(identity.uhdId, "");
        EXPECT_EQ(identity.modelHash, "");
        EXPECT_TRUE(identity.contentIdentified);
        EXPECT_EQ(engineModelHash(set), "");
        EXPECT_TRUE(engineContentIdentified(set));
    }

    {
        const auto set = makeUnslottedGoldenSet(/*withRanker=*/true);
        const auto identity = engineIdentity(set);

        EXPECT_EQ(identity.name, "test:engine");
        EXPECT_EQ(identity.version.str(), "1.0.0");
        EXPECT_EQ(identity.uhdId, "e2e2e2e2-e2e2-e2e2-e2e2-e2e2e2e2e2e2");
        EXPECT_EQ(identity.modelHash,
                  "b8da6ea79cf2e67a5ad47173d35c663ab163fba11d23dce8cc193c0d02c164ee");
        EXPECT_TRUE(identity.contentIdentified);
    }
}

TEST(TestIngestorGenericEngine, UnslottedGoldenContentIdentifiedNeedsADigestForANamedArtifact)
{
    auto set = makeUnslottedGoldenSet(/*withRanker=*/true);
    set.heuristic->modelArtifactPath = "model.bin";
    EXPECT_FALSE(engineContentIdentified(set));
    EXPECT_FALSE(engineIdentity(set).contentIdentified);

    set.heuristic->modelHash = std::string(64, 'a');
    EXPECT_TRUE(engineContentIdentified(set));
    EXPECT_TRUE(engineIdentity(set).contentIdentified);

    auto perMetric = makeUnslottedGoldenSet(/*withRanker=*/false);
    HeuristicDescriptor modelled;
    modelled.id = HEURISTIC_ID;
    modelled.adapter = UhdAdapter::TREE_DATA;
    modelled.modelArtifactPath = "model.bin";
    perMetric.heuristicsByMetric["tflops"]["default"] = modelled;
    EXPECT_FALSE(engineContentIdentified(perMetric));
}

TEST(TestIngestorGenericEngine, UnslottedGoldenDefaultSelectorRevisionIsTheUedIdAndRevision)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    constexpr const char* L1_SYMBOL = "hipdnn.kernel_ingestor.test.generic_engine.golden_l1";
    hipdnn_plugin_sdk::uhd::NativeScorerRegistry::registerSymbol(L1_SYMBOL, firstL1Feature);
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    const std::vector<nlohmann::json> signature = {"$device.cu_count"};
    HeuristicDescriptor model;
    model.id = testId(0xA6);
    model.name = "engine throughput";
    model.adapter = UhdAdapter::NATIVE;
    model.nativeSymbol = L1_SYMBOL;
    model.featuresSignature = signature;
    model.featuresHash = hipdnn_plugin_sdk::uhd::FeatureExtractor::computeHash(signature);
    model.objective = "max";
    model.score = {"tflops", true, "identity"};
    const auto evaluate = [&](const std::string& trainedAgainst) {
        model.trainedAgainstSelectorRevision = trainedAgainst;
        model.trainedAgainstJson
            = {{"ued", {{"id", "20112233-4455-6677-8899-aabbccddeeff"}, {"revision", "1.0"}}},
               {"kmd", {{"id", "30112233-4455-6677-8899-aabbccddeeff"}, {"revision", "1.0"}}},
               {"umd", nlohmann::json::array()},
               {"selector_revision", trainedAgainst},
               {"feature_semantics_revision",
                hipdnn_plugin_sdk::heuristics::FEATURE_SEMANTICS_REVISION}};
        const StubEngine engine(makeEngineWithKnobs({BLOCK_SIZE}),
                                makeStubStateManager(),
                                resolver,
                                {{"tflops", {{"default", model}}}});
        StubHandle handle;
        const TestGraph graph(makeGraphId(0x6F));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(nullptr, 0);
        return engine.getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true);
    };

    const std::string expected = "generic-untuned-v1/e0e0e0e0-e0e0-e0e0-e0e0-e0e0e0e0e0e0/1.0.0";
    const auto current = evaluate(expected);
    EXPECT_EQ(current.status, PredictionStatus::AVAILABLE) << current.reason;

    const auto stale = evaluate("selector-old");
    EXPECT_EQ(stale.status, PredictionStatus::UNAVAILABLE);
    EXPECT_NE(stale.reason.find(", engine reports " + expected), std::string::npos) << stale.reason;

    hipdnn_plugin_sdk::uhd::NativeScorerRegistry::unregisterSymbol(L1_SYMBOL);
}

/// A model measured on other code objects of the same selector still binds: only a compiler
/// rebuilt them. The engine warns once per process, arch and pair of codegen revisions, not once
/// per Container, and publishes its codegen_revision in the binding so a collection records it.
/// A model that records no codegen revision, or an engine that reports none, is not compared.
TEST(TestIngestorGenericEngine, AnEngineModelMeasuredOnOtherCodeObjectsBindsAndWarnsOnce)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    constexpr const char* L1_SYMBOL = "hipdnn.kernel_ingestor.test.generic_engine.l1_codegen";
    constexpr const char* WARNING = "measured on other code objects";
    hipdnn_plugin_sdk::uhd::NativeScorerRegistry::registerSymbol(L1_SYMBOL, firstL1Feature);
    const ScopedTestSymbols symbols;
    auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const StubDeviceResolver resolver;
    const std::vector<nlohmann::json> signature = {"$device.cu_count"};
    HeuristicDescriptor model;
    model.id = testId(0xA6);
    model.name = "engine throughput";
    model.adapter = UhdAdapter::NATIVE;
    model.nativeSymbol = L1_SYMBOL;
    model.featuresSignature = signature;
    model.featuresHash = hipdnn_plugin_sdk::uhd::FeatureExtractor::computeHash(signature);
    model.objective = "max";
    model.score = {"tflops", true, "identity"};
    model.trainedAgainstSelectorRevision = "selector-new";
    model.trainedAgainstCodegenRevision = "codegen-old";
    model.trainedAgainstJson = {
        {"selector_revision", "selector-new"},
        {"codegen_revision", "codegen-old"},
        {"feature_semantics_revision", hipdnn_plugin_sdk::heuristics::FEATURE_SEMANTICS_REVISION}};
    // Unique per run, so the once-per-process warning is this test's own under --gtest_repeat.
    static int s_run = 0;
    auto engineDescriptor = makeEngineWithKnobs({BLOCK_SIZE});
    engineDescriptor.name += ".codegen" + std::to_string(s_run++);
    auto unrecorded = model;
    unrecorded.trainedAgainstCodegenRevision.clear();
    unrecorded.trainedAgainstJson.erase("codegen_revision");
    const auto makeEngine = [&](const std::string& codegenRevision) {
        return std::make_unique<StubEngine>(
            engineDescriptor,
            makeStubStateManager(),
            resolver,
            std::map<std::string, std::map<std::string, HeuristicDescriptor>>{
                {"tflops", {{"default", model}, {"gfx950", model}, {"gfx90a", unrecorded}}}},
            std::map<std::string, std::set<std::string>>{},
            "selector-new",
            nlohmann::json{{"codegen_revision", codegenRevision}});
    };
    const auto countWarnings = [&] {
        const auto logs = recorder.getRecordedLogs();
        return std::count_if(logs.begin(), logs.end(), [&](const auto& log) {
            return log.message.find(WARNING) != std::string::npos
                   && log.message.find(engineDescriptor.name) != std::string::npos;
        });
    };
    StubHandle handle;
    const TestGraph graph(makeGraphId(0x6D));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(nullptr, 0);

    // Same code objects, or an engine reporting none: binds silently.
    for(const auto* codegen : {"codegen-old", ""})
    {
        const auto current = makeEngine(codegen);
        EXPECT_EQ(
            current->getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true)
                .status,
            PredictionStatus::AVAILABLE);
    }
    // A null provenance, what `{}` constructs, is no provenance: it binds silently too.
    const auto unprovenanced = std::make_unique<StubEngine>(
        engineDescriptor,
        makeStubStateManager(),
        resolver,
        std::map<std::string, std::map<std::string, HeuristicDescriptor>>{
            {"tflops", {{"default", model}}}},
        std::map<std::string, std::set<std::string>>{},
        "selector-new",
        nlohmann::json{});
    EXPECT_EQ(
        unprovenanced->getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true)
            .status,
        PredictionStatus::AVAILABLE);
    EXPECT_EQ(countWarnings(), 0);

    // Rebuilt code objects: binds, and warns naming both revisions once per arch whose model
    // records a codegen revision, however many Containers build the engine.
    const auto first = makeEngine("codegen-new");
    const auto second = makeEngine("codegen-new");
    const auto evaluated
        = second->getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true);
    EXPECT_EQ(evaluated.status, PredictionStatus::AVAILABLE) << evaluated.reason;
    EXPECT_DOUBLE_EQ(evaluated.value, 304.0);
    EXPECT_EQ(countWarnings(), 2);
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "model for gfx90a"));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "codegen-old"));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "codegen-new"));

    // A different mismatch for the same engine, metric and arch warns again, once per arch.
    (void)makeEngine("codegen-newer");
    (void)makeEngine("codegen-newer");
    EXPECT_EQ(countWarnings(), 4);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "codegen-newer"));

    const auto described
        = first->getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, false);
    EXPECT_EQ(
        nlohmann::json::parse(described.binding_json).at("trained_against").at("codegen_revision"),
        "codegen-new");

    hipdnn_plugin_sdk::uhd::NativeScorerRegistry::unregisterSymbol(L1_SYMBOL);
}

/// makeEngine hands the engine the set's own codegen revision: the binding publishes it, and an
/// L1 recorded against other code objects binds with a warning naming it.
TEST(TestIngestorGenericEngine, MakeEngineComparesAModelToTheSetsCodegenRevision)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    constexpr const char* L1_SYMBOL = "hipdnn.kernel_ingestor.test.generic_engine.l1_make_engine";
    hipdnn_plugin_sdk::uhd::NativeScorerRegistry::registerSymbol(L1_SYMBOL, firstL1Feature);
    const ScopedTestSymbols symbols;
    ensureNoopDispatchRegistered<StubHandle>("hipdnn.kernel_ingestor.test.dispatch");
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const StubDeviceResolver resolver;
    auto set = makeUnslottedGoldenSet(/*withRanker=*/false);
    // Unique per run, so the once-per-process warning is this test's own under --gtest_repeat.
    static int s_run = 0;
    set.engine.name += ".make_engine" + std::to_string(s_run++);
    auto& source = set.packs.front().kernels.front().source;
    source.sha256 = std::string(64, '1');
    source.identity = std::string(64, 'a');
    const std::vector<nlohmann::json> signature = {"$device.cu_count"};
    HeuristicDescriptor model;
    model.id = testId(0xA7);
    model.name = "engine throughput";
    model.adapter = UhdAdapter::NATIVE;
    model.nativeSymbol = L1_SYMBOL;
    model.featuresSignature = signature;
    model.featuresHash = hipdnn_plugin_sdk::uhd::FeatureExtractor::computeHash(signature);
    model.objective = "max";
    model.score = {"tflops", true, "identity"};
    model.trainedAgainstSelectorRevision = engineSelectorRevision(set);
    model.trainedAgainstCodegenRevision = "codegen-old";
    model.trainedAgainstJson = {
        {"selector_revision", model.trainedAgainstSelectorRevision},
        {"codegen_revision", "codegen-old"},
        {"feature_semantics_revision", hipdnn_plugin_sdk::heuristics::FEATURE_SEMANTICS_REVISION}};
    set.enginePredictionsByMetric = {{"tflops", {{"default", model}}}};

    StubHandle handle;
    const TestGraph graph(makeGraphId(0x6E));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(nullptr, 0);
    // Both overloads: the one that builds the state manager, and the one a provider uses over a
    // state manager it already built.
    for(const bool prebuilt : {false, true})
    {
        SCOPED_TRACE(prebuilt ? "prebuilt state manager" : "owning");
        const auto engine = prebuilt
                                ? makeEngine<StubHandle, StubSettings, StubContext>(
                                      set, makeStubStateManager(), resolver)
                                : makeEngine<StubHandle, StubSettings, StubContext>(set, resolver);
        const auto evaluated
            = engine->getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true);
        EXPECT_EQ(evaluated.status, PredictionStatus::AVAILABLE) << evaluated.reason;
        const auto described
            = engine->getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, false);
        const auto binding = nlohmann::json::parse(described.binding_json);
        EXPECT_EQ(binding.at("trained_against").value("codegen_revision", std::string{}),
                  engineCodegenRevision(set))
            << binding.dump();
    }
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, engineCodegenRevision(set)))
        << recorder.getRecordedLogsAsString();

    hipdnn_plugin_sdk::uhd::NativeScorerRegistry::unregisterSymbol(L1_SYMBOL);
}

/// The unslotted golden set with its one kernel spelled as a multi-launch `sources` map
/// (two KPACK launches, no `source`). `sources` is part of the selector revision, so the
/// digests differ from the single-source ones above.
TEST(TestIngestorGenericEngine, UnslottedGoldenSelectorRevisionPinsAKernelSpelledAsSources)
{
    const auto withSources = [](bool withRanker) {
        auto set = makeUnslottedGoldenSet(withRanker);
        auto& kernel = set.packs.front().kernels.front();
        kernel.source = {};
        KernelSource decode;
        decode.kind = KernelSourceKind::KPACK;
        decode.library = "kpack/golden.kpack";
        decode.tocKey = "golden/decode";
        decode.symbol = "decode_kernel";
        decode.sha256 = std::string(64, '1');
        KernelSource merge = decode;
        merge.tocKey = "golden/merge";
        merge.symbol = "merge_kernel";
        merge.sha256 = std::string(64, '2');
        kernel.sources = {{"decode", decode}, {"merge", merge}};
        return set;
    };
    EXPECT_EQ(
        engineSelectorRevision(withSources(/*withRanker=*/false)),
        "generic-untuned-v1/aae4dd24617344167bbc75680a10a7646cb2bda7efd47ecf12a924c3a01c93c4");
    EXPECT_EQ(
        engineSelectorRevision(withSources(/*withRanker=*/true)),
        "generic-untuned-v1/647d7b25549616277009966aed87c0ef50ca1a22979729c5e8daa154cfbb5e72");
}

TEST(TestIngestorGenericEngine, SelectorRevisionScopesRankersToPackArchitecture)
{
    const auto makeRanker
        = [](uint8_t byte, const std::string& hashChar, const std::string& metric) {
              HeuristicDescriptor ranker;
              ranker.id = testId(byte);
              ranker.name = "ranker";
              ranker.adapter = UhdAdapter::TREE_DATA;
              ranker.modelHash = std::string(64, hashChar.front());
              ranker.score.metric = metric;
              return ranker;
          };

    auto base = makeUnslottedGoldenSet(/*withRanker=*/false);
    base.packs.front().arch = {"gfx942"};
    base.heuristicsByMetric[""]["default"] = makeRanker(0x90, "1", "");
    base.heuristicsByMetric[""]["gfx942"] = makeRanker(0x91, "2", "");
    base.heuristic = base.heuristicsByMetric[""]["default"];

    const auto baseRevision = engineSelectorRevision(base);

    // Adding, updating, or marking unavailable a sibling-arch L2 ranker (same or new metric)
    // must not change gfx942's selector revision.
    auto withSibling = base;
    withSibling.heuristicsByMetric[""]["gfx950"] = makeRanker(0x92, "3", "");
    withSibling.heuristicsByMetric["tflops"]["gfx950"] = makeRanker(0x93, "4", "tflops");
    withSibling.unavailableHeuristicArches[""].insert("gfx90a");
    withSibling.unavailableHeuristicArches["latency"].insert("gfx90a");
    EXPECT_EQ(engineSelectorRevision(withSibling), baseRevision);
    const auto doc = engineSelectorDocument(withSibling);
    EXPECT_FALSE(doc.at("rankers").contains("tflops"));
    EXPECT_FALSE(doc.at("rankers").contains("latency"));
    EXPECT_FALSE(doc.at("rankers").at("").contains("gfx950"));
    EXPECT_FALSE(doc.at("rankers").at("").contains("gfx90a"));

    auto updatedSibling = withSibling;
    updatedSibling.heuristicsByMetric[""]["gfx950"] = makeRanker(0x92, "9", "");
    EXPECT_EQ(engineSelectorRevision(updatedSibling), baseRevision);

    // Changing gfx942's own ranker, marking it unavailable, or changing "default" must invalidate.
    auto updatedOwn = base;
    updatedOwn.heuristicsByMetric[""]["gfx942"] = makeRanker(0x91, "a", "");
    EXPECT_NE(engineSelectorRevision(updatedOwn), baseRevision);

    auto erasedOwn = base;
    erasedOwn.heuristicsByMetric[""].erase("gfx942");
    auto unavailableOwn = erasedOwn;
    unavailableOwn.unavailableHeuristicArches[""].insert("gfx942");
    EXPECT_NE(engineSelectorRevision(unavailableOwn), baseRevision);
    EXPECT_NE(engineSelectorRevision(unavailableOwn), engineSelectorRevision(erasedOwn));
    EXPECT_EQ(engineSelectorDocument(unavailableOwn).at("rankers").at("").at("gfx942"),
              "unavailable");

    // "default" in heuristicsByMetric must stay in scope even without mirroring into `heuristic`.
    auto defaultWithoutFallback = base;
    defaultWithoutFallback.heuristic.reset();
    defaultWithoutFallback.heuristicsByMetric["tflops"]["default"]
        = makeRanker(0x97, "c", "tflops");
    const auto defaultMetricBase = engineSelectorRevision(defaultWithoutFallback);
    EXPECT_TRUE(engineSelectorDocument(defaultWithoutFallback)
                    .at("rankers")
                    .at("tflops")
                    .contains("default"));
    auto updatedDefaultMetric = defaultWithoutFallback;
    updatedDefaultMetric.heuristicsByMetric["tflops"]["default"] = makeRanker(0x97, "d", "tflops");
    EXPECT_NE(engineSelectorRevision(updatedDefaultMetric), defaultMetricBase);

    auto updatedDefault = base;
    updatedDefault.heuristicsByMetric[""]["default"] = makeRanker(0x90, "b", "");
    updatedDefault.heuristic = updatedDefault.heuristicsByMetric[""]["default"];
    EXPECT_NE(engineSelectorRevision(updatedDefault), baseRevision);

    // Bidirectional PREFIX matching with feature suffixes and rejection of bare prefix stems.
    auto withFeatureRanker = base;
    withFeatureRanker.heuristicsByMetric[""]["gfx942:sramecc+:xnack-"] = makeRanker(0x98, "e", "");
    EXPECT_NE(engineSelectorRevision(withFeatureRanker), baseRevision);
    EXPECT_TRUE(engineSelectorDocument(withFeatureRanker)
                    .at("rankers")
                    .at("")
                    .contains("gfx942:sramecc+:xnack-"));

    auto featurePack = makeUnslottedGoldenSet(/*withRanker=*/false);
    featurePack.packs.front().arch = {"gfx942:sramecc+:xnack-"};
    const auto featurePackBase = engineSelectorRevision(featurePack);
    auto featurePackWithBaseRanker = featurePack;
    featurePackWithBaseRanker.heuristicsByMetric[""]["gfx942"] = makeRanker(0x91, "2", "");
    EXPECT_NE(engineSelectorRevision(featurePackWithBaseRanker), featurePackBase);

    auto withPrefixStem = base;
    withPrefixStem.heuristicsByMetric[""]["gfx94"] = makeRanker(0x99, "f", "");
    EXPECT_EQ(engineSelectorRevision(withPrefixStem), baseRevision);

    // A generic-target pack includes rankers keyed to its concrete members (with or without
    // feature suffixes) and ignores non-members.
    auto genericPack = makeUnslottedGoldenSet(/*withRanker=*/false);
    genericPack.packs.front().arch = {"gfx11-generic"};
    genericPack.heuristicsByMetric[""]["gfx1151"] = makeRanker(0x94, "5", "");
    const auto genericBase = engineSelectorRevision(genericPack);
    auto genericWithUnrelated = genericPack;
    genericWithUnrelated.heuristicsByMetric[""]["gfx942"] = makeRanker(0x95, "6", "");
    EXPECT_EQ(engineSelectorRevision(genericWithUnrelated), genericBase);
    auto genericWithMemberUpdated = genericPack;
    genericWithMemberUpdated.heuristicsByMetric[""]["gfx1151"] = makeRanker(0x94, "7", "");
    EXPECT_NE(engineSelectorRevision(genericWithMemberUpdated), genericBase);
    auto genericWithFeatureMember = genericPack;
    genericWithFeatureMember.heuristicsByMetric[""]["gfx1151:xnack-"] = makeRanker(0x9a, "1", "");
    EXPECT_NE(engineSelectorRevision(genericWithFeatureMember), genericBase);

    // Multi-arch packs (single pack or unioned across multiple packs) include every listed arch
    // and exclude unlisted ones; mixed scoped+unrestricted, wildcard, and empty packs keep all.
    auto multiArch = base;
    multiArch.packs.front().arch = {"gfx942", "gfx950"};
    const auto multiBase = engineSelectorRevision(multiArch);
    auto multiWithUnlisted = multiArch;
    multiWithUnlisted.heuristicsByMetric[""]["gfx90a"] = makeRanker(0x96, "8", "");
    EXPECT_EQ(engineSelectorRevision(multiWithUnlisted), multiBase);
    auto multiWithListed = multiArch;
    multiWithListed.heuristicsByMetric[""]["gfx950"] = makeRanker(0x92, "3", "");
    EXPECT_NE(engineSelectorRevision(multiWithListed), multiBase);

    auto twoPacks = base;
    auto secondPack = base.packs.front();
    secondPack.id = testId(0x65);
    secondPack.arch = {"gfx950"};
    twoPacks.packs.push_back(secondPack);
    const auto twoPacksBase = engineSelectorRevision(twoPacks);
    auto twoPacksWithUnlisted = twoPacks;
    twoPacksWithUnlisted.heuristicsByMetric[""]["gfx90a"] = makeRanker(0x96, "8", "");
    EXPECT_EQ(engineSelectorRevision(twoPacksWithUnlisted), twoPacksBase);
    auto twoPacksWithSecondArch = twoPacks;
    twoPacksWithSecondArch.heuristicsByMetric[""]["gfx950"] = makeRanker(0x92, "3", "");
    EXPECT_NE(engineSelectorRevision(twoPacksWithSecondArch), twoPacksBase);

    auto mixedPacks = base;
    auto unrestrictedSecond = base.packs.front();
    unrestrictedSecond.id = testId(0x66);
    unrestrictedSecond.arch.clear();
    mixedPacks.packs.push_back(unrestrictedSecond);
    const auto mixedBase = engineSelectorRevision(mixedPacks);
    auto mixedWithSibling = mixedPacks;
    mixedWithSibling.heuristicsByMetric[""]["gfx950"] = makeRanker(0x92, "3", "");
    EXPECT_NE(engineSelectorRevision(mixedWithSibling), mixedBase);

    auto wildcard = base;
    wildcard.packs.front().arch.clear();
    const auto wildcardBase = engineSelectorRevision(wildcard);
    auto wildcardWithSibling = wildcard;
    wildcardWithSibling.heuristicsByMetric[""]["gfx950"] = makeRanker(0x92, "3", "");
    EXPECT_NE(engineSelectorRevision(wildcardWithSibling), wildcardBase);

    auto emptyPacks = base;
    emptyPacks.packs.clear();
    const auto emptyPacksBase = engineSelectorRevision(emptyPacks);
    auto emptyPacksWithSibling = emptyPacks;
    emptyPacksWithSibling.heuristicsByMetric[""]["gfx950"] = makeRanker(0x92, "3", "");
    EXPECT_NE(engineSelectorRevision(emptyPacksWithSibling), emptyPacksBase);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
