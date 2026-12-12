// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/mlp_model_generated.h>
#include <hipdnn_plugin_sdk/heuristics/FeatureSemantics.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/EnginePredictor.hpp>
#include <hipdnn_test_sdk/utilities/FileUtilities.hpp>
#include <hipdnn_test_sdk/utilities/GbdtModelTestBuilder.hpp>

#include "../../TestResourcePaths.hpp"

namespace
{
using namespace hipdnn_plugin_sdk::uhd;
using hipdnn_flatbuffers_sdk::data_objects::PredictionStatus;
using hipdnn_test_sdk::utilities::GbdtModelTestBuilder;

std::atomic<size_t> scorerCalls{0};

double firstFeature(const double* values, size_t count)
{
    ++scorerCalls;
    return count == 0 ? 0.0 : values[0];
}

std::filesystem::path uniqueDirectory()
{
    static std::atomic<size_t> s_counter{0};
    static const auto s_session = std::chrono::steady_clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path()
           / ("engine_prediction_" + std::to_string(s_session) + "_" + std::to_string(s_counter++));
}

/// Every case hands predictEngine an already-resolved config, as the loader would (§3.1).
class TestEnginePredictor : public ::testing::Test
{
protected:
    using Model = prediction_detail::Model;

    hipdnn_test_sdk::utilities::ScopedDirectory _directory{uniqueDirectory()};
    std::string _symbol = _directory.path().string();
    FeatureExtractionContext _features;

    void SetUp() override
    {
        NativeScorerRegistry::registerSymbol(_symbol, firstFeature);
        _features.bind("graph.work", std::log1p(42.0));
        scorerCalls = 0;
    }

    void TearDown() override
    {
        NativeScorerRegistry::unregisterSymbol(_symbol);
    }

    nlohmann::json document() const
    {
        const std::vector<nlohmann::json> signature = {"$graph.work"};
        return {{"version", "1.0"},
                {"id", "00112233-4455-6677-8899-aabbccddeeff"},
                {"name", "Engine throughput"},
                {"adapter", "native"},
                {"native", {{"symbol", _symbol}}},
                {"features_signature", signature},
                {"features_hash", FeatureExtractor::computeHash(signature)},
                {"objective", "max"},
                {"score", {{"metric", "tflops"}, {"calibrated", true}, {"transform", "log1p"}}},
                {"trained_against",
                 {{"ued", {{"id", "20112233-4455-6677-8899-aabbccddeeff"}, {"revision", "1.0"}}},
                  {"kmd", {{"id", "30112233-4455-6677-8899-aabbccddeeff"}, {"revision", "1.0"}}},
                  {"umd", nlohmann::json::array()},
                  {"feature_semantics_revision",
                   hipdnn_plugin_sdk::heuristics::FEATURE_SEMANTICS_REVISION}}}};
    }

    UhdConfig config(const nlohmann::json& doc) const
    {
        return parseUhdConfig(doc, _directory.path() / "model.uhd.json");
    }

    hipdnn_flatbuffers_sdk::data_objects::EnginePredictionT predict(const UhdConfig& cfg,
                                                                    bool evaluate = true,
                                                                    const std::string& arch
                                                                    = "gfx942") const
    {
        return predictEngine(
            17, "test:opaque", "selector-1", "tflops", arch, _features, evaluate, &cfg, [&] {
                return prediction_detail::model(cfg);
            });
    }

    hipdnn_flatbuffers_sdk::data_objects::EnginePredictionT
        predictWith(const UhdConfig& cfg,
                    const std::shared_ptr<const Model>& compiled,
                    bool evaluate = true,
                    const std::string& arch = "gfx942",
                    const std::string& metric = "tflops") const
    {
        return predictEngine(
            17, "test:opaque", "selector-1", metric, arch, _features, evaluate, &cfg, [&] {
                return compiled;
            });
    }

    /// A calibrated time model (objective `min`) on the same scorer.
    UhdConfig timeConfig() const
    {
        auto doc = document();
        doc["id"] = "01112233-4455-6677-8899-aabbccddeeff";
        doc["objective"] = "min";
        doc["score"] = {{"metric", "time"}, {"calibrated", true}, {"transform", "identity"}};
        return config(doc);
    }

    /// document() as a tree_data model naming @p artifact relative to the UHD, declaring no hash.
    nlohmann::json treeDocument(const std::string& artifact) const
    {
        auto doc = document();
        doc["adapter"] = "tree_data";
        doc.erase("native");
        doc["tree_data"] = {{"artifact", artifact}};
        return doc;
    }

    /// A flat ensemble matching document()'s signature predicting @p throughput everywhere.
    GbdtModelTestBuilder treeModel(double throughput,
                                   const std::vector<std::string>& trainingArches
                                   = {"gfx942"}) const
    {
        GbdtModelTestBuilder builder;
        builder.setNumFeatures(1)
            .setFeaturesHash(document().at("features_hash").get<std::string>())
            .setBaseScore(std::log1p(throughput))
            .setTrainingArches(trainingArches);
        return builder;
    }

    std::string artifactPath(const std::string& artifact) const
    {
        return (_directory.path() / artifact).string();
    }

    /// The SHA-256 of the file at @p path, as a descriptor declares it.
    static std::string fileDigest(const std::filesystem::path& path)
    {
        std::ifstream file(path, std::ios::binary);
        const std::string bytes{std::istreambuf_iterator<char>(file),
                                std::istreambuf_iterator<char>()};
        return sha256(bytes);
    }
};

TEST_F(TestEnginePredictor, NativeCustomAndTreeRecoverTheSamePhysicalThroughput)
{
    const auto native = config(document());
    const auto nativeResult = predict(native);
    ASSERT_EQ(nativeResult.status, PredictionStatus::AVAILABLE);
    EXPECT_EQ(nativeResult.metric, "tflops");
    EXPECT_NEAR(nativeResult.value, 42.0, 1e-12);

    auto custom = native;
    custom.adapterType = "custom_library";
    custom.modelArtifactPath = hipdnn_plugin_sdk::test::testScorerLibrary().string();
    custom.customLibrarySymbol = "testLinearScorer";
    custom.modelHash = fileDigest(custom.modelArtifactPath);
    const auto customResult = predict(custom);
#ifdef _WIN32
    // A descriptor cannot name a Windows build of the library (RFC 0019 §7.3).
    EXPECT_EQ(customResult.status, PredictionStatus::INVALID);
#else
    ASSERT_EQ(customResult.status, PredictionStatus::AVAILABLE);
    EXPECT_NEAR(customResult.value, nativeResult.value, 1e-12);
#endif

    auto tree = native;
    tree.adapterType = "tree_data";
    tree.modelArtifactPath = (_directory.path() / "tree.fb").string();
    ASSERT_TRUE(GbdtModelTestBuilder()
                    .setNumFeatures(1)
                    .setFeaturesHash(tree.featuresHash)
                    .setBaseScore(std::log1p(42.0))
                    .buildToFile(tree.modelArtifactPath));
    const auto treeResult = predict(tree);
    ASSERT_EQ(treeResult.status, PredictionStatus::AVAILABLE);
    EXPECT_NEAR(treeResult.value, nativeResult.value, 1e-12);
}

/// RFC 0019 §7.3: the adapter verifies the digest; the engine role must still see the refusal.
TEST_F(TestEnginePredictor, ACustomLibraryWhoseDeclaredHashIsNotItsBytesYieldsNoEstimate)
{
    auto custom = config(document());
    custom.adapterType = "custom_library";
    custom.modelArtifactPath = hipdnn_plugin_sdk::test::testScorerLibrary().string();
    custom.customLibrarySymbol = "testLinearScorer";
    custom.modelHash = sha256(std::string("not this library"));

    const auto result = predict(custom);
    // INVALID, not UNAVAILABLE (§11.2): reporting it as absent would hide a substituted library.
    EXPECT_EQ(result.status, PredictionStatus::INVALID);
    EXPECT_DOUBLE_EQ(result.value, 0.0);
    // A refusal still names the metric it was asked in.
    EXPECT_EQ(result.metric, "tflops");
}

/// validateBinding runs before the artifact is opened: opening runs the library's initialisers,
/// which a model that can never be used must not get to do.
TEST_F(TestEnginePredictor, ABindingRefusedForItsScoreNeverLoadsItsLibrary)
{
    // A private copy, so another test's load of the shared scorer library is not observed.
    const auto library
        = _directory.path() / hipdnn_data_sdk::utilities::getLibraryName("refused_scorer");
    ASSERT_TRUE(std::filesystem::copy_file(hipdnn_plugin_sdk::test::testScorerLibrary(), library));
    const auto isLoaded = [&]() {
        const auto handle = hipdnn_data_sdk::utilities::openLoadedLibrary(library);
        if(handle == nullptr)
        {
            return false;
        }
        hipdnn_data_sdk::utilities::closeLibrary(handle);
        return true;
    };
    auto custom = config(document());
    custom.adapterType = "custom_library";
    custom.modelArtifactPath = library.string();
    custom.customLibrarySymbol = "testLinearScorer";
    custom.modelHash = fileDigest(library);
    custom.scoreCalibrated = false;
    const auto ask = [&](const EngineModelBinding& binding) {
        return binding.predict(
            17, "test:opaque", "selector-1", "tflops", "gfx942", _features, true);
    };

    EngineModelBinding refused;
    refused.bind("tflops", "default", custom);
    EXPECT_EQ(ask(refused).status, PredictionStatus::INVALID);
    EXPECT_FALSE(isLoaded());

#ifndef _WIN32
    // Control: an accepted binding's cached model holds the library open, so the probe sees it.
    custom.scoreCalibrated = true;
    EngineModelBinding accepted;
    accepted.bind("tflops", "default", custom);
    ASSERT_EQ(ask(accepted).status, PredictionStatus::AVAILABLE);
    EXPECT_TRUE(isLoaded());
#endif
}

/// A model that fails its contract is read and reported once; one whose artifact is not
/// deployed yet is compiled again on the next query (RFC 0019 §5). Both are parsed before
/// any bytes exist, so no content digest pins the artifact.
TEST_F(TestEnginePredictor, ABrokenModelIsCompiledOnceAndAnUndeployedOneIsRetried)
{
    const auto ask = [&](const EngineModelBinding& binding) {
        return binding.predict(
            17, "test:opaque", "selector-1", "tflops", "gfx942", _features, true);
    };

    EngineModelBinding broken;
    broken.bind("tflops", "default", config(treeDocument("broken.fb")));
    std::ofstream(artifactPath("broken.fb"), std::ios::binary) << "not a model";
    EXPECT_EQ(ask(broken).status, PredictionStatus::INVALID);
    // Valid bytes now: only a recompile could see them.
    ASSERT_TRUE(treeModel(42.0).buildToFile(artifactPath("broken.fb")));
    EXPECT_EQ(ask(broken).status, PredictionStatus::INVALID);

    EngineModelBinding pending;
    pending.bind("tflops", "default", config(treeDocument("pending.fb")));
    EXPECT_EQ(ask(pending).status, PredictionStatus::UNAVAILABLE);
    ASSERT_TRUE(treeModel(42.0).buildToFile(artifactPath("pending.fb")));
    const auto deployed = ask(pending);
    ASSERT_EQ(deployed.status, PredictionStatus::AVAILABLE) << deployed.reason;
    EXPECT_NEAR(deployed.value, 42.0, 1e-12);
}

TEST_F(TestEnginePredictor, DescriptionPublishesBindingWithoutLoadingOrScoring)
{
    auto cfg = config(document());
    cfg.adapterType = "tree_data";
    cfg.modelArtifactPath = (_directory.path() / "not-deployed.fb").string();
    const auto description = predict(cfg, false);
    EXPECT_EQ(description.status, PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(scorerCalls, 0U);
    const auto binding = nlohmann::json::parse(description.binding_json);
    EXPECT_EQ(binding.at("engine"), "test:opaque");
    EXPECT_EQ(binding.at("role"), "predict_engine");
    EXPECT_EQ(binding.at("metric"), "tflops");
    EXPECT_EQ(binding.at("selector_revision"), "selector-1");
    EXPECT_EQ(binding.at("uhd_id"), cfg.uhdId);
    // An engine with no descriptors trains against its selector revision alone (§4.1);
    // descriptor-backed engines add their set in GenericEngine.
    EXPECT_EQ(binding.at("trained_against").at("selector_revision"), "selector-1");
    EXPECT_FALSE(binding.at("trained_against").contains("ued"));
    EXPECT_EQ(nlohmann::json::parse(description.features_json).at("graph.work"), std::log1p(42.0));
    EXPECT_EQ(predict(cfg).status, PredictionStatus::UNAVAILABLE);
}

/// RFC 0019 §11.2: an unbound engine still describes its binding, which is how the first model
/// gets collected.
TEST_F(TestEnginePredictor, EngineWithNoResolvedRoleDescribesItsBindingAndDeclinesToScore)
{
    const auto unbound = [&](bool evaluate) {
        return predictEngine(
            17, "test:opaque", "selector-1", "tflops", "gfx942", _features, evaluate, nullptr, [] {
                return std::shared_ptr<const Model>();
            });
    };
    const auto evaluated = unbound(true);
    EXPECT_EQ(evaluated.status, PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(evaluated.reason, "no predict_engine UHD for metric 'tflops' on arch 'gfx942'");
    EXPECT_TRUE(evaluated.binding_json.empty());
    EXPECT_EQ(scorerCalls, 0U);

    const auto description = unbound(false);
    const auto binding = nlohmann::json::parse(description.binding_json);
    EXPECT_EQ(binding.at("engine"), "test:opaque");
    EXPECT_EQ(binding.at("arch"), "gfx942");
    EXPECT_EQ(binding.at("selector_revision"), "selector-1");
    EXPECT_FALSE(binding.contains("uhd_id"));
    EXPECT_EQ(binding.at("trained_against").at("selector_revision"), "selector-1");
    // The features' revision rides on the binding, so collected rows record it, and stays out
    // of trained_against: the model's own revision comes from the evaluator that trains it.
    EXPECT_EQ(binding.at("feature_semantics_revision"),
              hipdnn_plugin_sdk::heuristics::FEATURE_SEMANTICS_REVISION);
    EXPECT_FALSE(binding.at("trained_against").contains("feature_semantics_revision"));
    EXPECT_EQ(nlohmann::json::parse(description.features_json).at("graph.work"), std::log1p(42.0));
}

TEST_F(TestEnginePredictor, LoaderBackfilledAttachmentMustAgreeWithTheAskingEngine)
{
    auto cfg = config(document());
    cfg.engineName = "test:opaque";
    cfg.role = "predict_engine";
    cfg.arch = "default";
    ASSERT_EQ(predict(cfg).status, PredictionStatus::AVAILABLE);

    cfg.engineName = "test:other";
    EXPECT_EQ(predict(cfg).status, PredictionStatus::INVALID);
    cfg.engineName = "test:opaque";
    cfg.role = "sort_kernel_catalog";
    EXPECT_EQ(predict(cfg).status, PredictionStatus::INVALID);
    cfg.role = "predict_engine";
    cfg.arch = "gfx950";
    EXPECT_EQ(predict(cfg).status, PredictionStatus::INVALID);
}

/// RFC 0019 §4.4: the answer would be in the wrong units.
TEST_F(TestEnginePredictor, AModelIsNeverAnsweredInAnotherMetric)
{
    const auto tflops = config(document());
    ASSERT_EQ(predict(tflops).status, PredictionStatus::AVAILABLE);
    const auto asTime
        = predictWith(tflops, prediction_detail::model(tflops), true, "gfx942", "time");
    EXPECT_EQ(asTime.status, PredictionStatus::INVALID);
    EXPECT_EQ(asTime.metric, "time");
    EXPECT_DOUBLE_EQ(asTime.value, 0.0);
}

/// An mlp_data model whose one network outputs 0, so the score is its target mean: the log of
/// @p value in @p metric.
bool writeConstantMlp(const std::string& path,
                      const std::string& featuresHash,
                      const std::string& metric,
                      double value)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    fb::MlpModelT model;
    model.num_features = 1;
    model.metric = metric;
    model.features_hash = featuresHash;
    auto input = std::make_unique<fb::MlpInputT>();
    input->feature = 0;
    model.inputs.push_back(std::move(input));
    auto layer = std::make_unique<fb::MlpLayerT>();
    layer->inputs = 1;
    layer->outputs = 1;
    layer->weights = {0.0F};
    layer->biases = {0.0F};
    auto network = std::make_unique<fb::MlpNetworkT>();
    network->layers.push_back(std::move(layer));
    model.networks.push_back(std::move(network));
    model.target_mean = std::log(value);
    model.target_scale = 1.0;
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(fb::MlpModel::Pack(builder, &model), fb::MlpModelIdentifier());
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),
               static_cast<std::streamsize>(builder.GetSize()));
    return static_cast<bool>(file);
}

/// RFC 0019 §7.6: an mlp_data score is the log of the metric its artifact names.
TEST_F(TestEnginePredictor, AnMlpModelEstimatesTheMetricItsArtifactNames)
{
    auto doc = document();
    doc["adapter"] = "mlp_data";
    doc.erase("native");
    doc["score"]["transform"] = "log";
    doc["mlp_data"] = {{"artifact", "mlp.fb"}};
    const auto hash = doc.at("features_hash").get<std::string>();

    ASSERT_TRUE(writeConstantMlp(artifactPath("mlp.fb"), hash, "tflops", 42.0));
    const auto estimate = predict(config(doc));
    ASSERT_EQ(estimate.status, PredictionStatus::AVAILABLE) << estimate.reason;
    EXPECT_EQ(estimate.metric, "tflops");
    EXPECT_NEAR(estimate.value, 42.0, 1e-9);

    // The same network trained on time cannot answer as throughput.
    doc["mlp_data"] = {{"artifact", "mlp_time.fb"}};
    ASSERT_TRUE(writeConstantMlp(artifactPath("mlp_time.fb"), hash, "time", 42.0));
    EXPECT_EQ(predict(config(doc)).status, PredictionStatus::INVALID);
}

/// Same names and features_hash, different meaning, so UNAVAILABLE naming both revisions.
/// A document recording no revision is revision 1, and an older revision is refused like a
/// newer one.
TEST_F(TestEnginePredictor, AModelTrainedOnOtherFeatureSemanticsIsUnavailable)
{
    using hipdnn_plugin_sdk::heuristics::FEATURE_SEMANTICS_REVISION;
    const auto current = document();
    ASSERT_EQ(current.at("trained_against").at("feature_semantics_revision"),
              FEATURE_SEMANTICS_REVISION);
    ASSERT_EQ(predict(config(current)).status, PredictionStatus::AVAILABLE);

    auto unrecorded = document();
    unrecorded["trained_against"].erase("feature_semantics_revision");
    auto one = document();
    one["trained_against"]["feature_semantics_revision"] = 1;
    const auto absent = predict(config(unrecorded));
    const auto recordedOne = predict(config(one));
    EXPECT_EQ(absent.status, recordedOne.status);
    EXPECT_EQ(absent.reason, recordedOne.reason);
    if(FEATURE_SEMANTICS_REVISION > 1)
    {
        EXPECT_EQ(absent.status, PredictionStatus::UNAVAILABLE) << absent.reason;
    }

    const auto newer = FEATURE_SEMANTICS_REVISION + 1;
    auto stale = document();
    stale["trained_against"]["feature_semantics_revision"] = newer;
    scorerCalls = 0;
    const auto refused = predict(config(stale));
    EXPECT_EQ(refused.status, PredictionStatus::UNAVAILABLE);
    EXPECT_NE(refused.reason.find("revision " + std::to_string(newer)), std::string::npos)
        << refused.reason;
    EXPECT_NE(refused.reason.find("revision " + std::to_string(FEATURE_SEMANTICS_REVISION)),
              std::string::npos)
        << refused.reason;
    EXPECT_EQ(scorerCalls, 0U);
}

/// RFC 0021 §9: a slotted engine's model records `kmds` in a 1.1 document.
TEST_F(TestEnginePredictor, AModelNamingEverySlotsKmdIsEstimatedAndAMalformedOneIsNot)
{
    auto slotted = document();
    slotted["version"] = "1.1";
    slotted["trained_against"].erase("kmd");
    slotted["trained_against"]["kmds"]
        = {{{"slot", "prep"}, {"id", "31112233-4455-6677-8899-aabbccddeeff"}, {"revision", "1.0"}},
           {{"slot", "dkdv"}, {"id", "32112233-4455-6677-8899-aabbccddeeff"}, {"revision", "1.0"}}};
    auto cfg = config(slotted);

    const auto result = predict(cfg);
    ASSERT_EQ(result.status, PredictionStatus::AVAILABLE) << result.reason;
    EXPECT_NEAR(result.value, 42.0, 1e-12);

    // A config that bypassed the parser is judged by the same slot rules.
    scorerCalls = 0;
    cfg.trainedAgainst["kmds"].push_back(cfg.trainedAgainst["kmds"][0]);
    const auto refused = predict(cfg);
    EXPECT_NE(refused.status, PredictionStatus::AVAILABLE);
    EXPECT_NE(refused.reason.find("twice"), std::string::npos) << refused.reason;
    EXPECT_EQ(scorerCalls, 0U);
}

/// Revisions compare for equality, so 1.0, "1" or true must not be read as 1.
TEST_F(TestEnginePredictor, AFeatureSemanticsRevisionMustBeAPositiveInteger)
{
    for(const auto& value : {nlohmann::json(0),
                             nlohmann::json(-1),
                             nlohmann::json(1.0),
                             nlohmann::json("1"),
                             nlohmann::json(true),
                             nlohmann::json(std::numeric_limits<uint64_t>::max())})
    {
        auto doc = document();
        doc["trained_against"]["feature_semantics_revision"] = value;
        EXPECT_THROW(config(doc), std::invalid_argument) << value.dump();
    }
}

/// RFC 0019 §3.1: the arch fallback never crosses metrics, which would report a throughput as
/// a time.
TEST_F(TestEnginePredictor, BindingSelectsByMetricAndFallsBackWithinIt)
{
    EngineModelBinding binding;
    binding.bind("tflops", "default", config(document()));
    binding.bind("time", "gfx942", timeConfig());
    const auto ask = [&](const std::string& metric, const std::string& arch) {
        return binding.predict(17, "test:opaque", "selector-1", metric, arch, _features, true);
    };

    const auto tflops = ask("tflops", "gfx942");
    ASSERT_EQ(tflops.status, PredictionStatus::AVAILABLE);
    EXPECT_EQ(tflops.metric, "tflops");
    EXPECT_NEAR(tflops.value, 42.0, 1e-12);

    // The identity transform makes this distinguishable from the tflops model's value.
    const auto time = ask("time", "gfx942");
    ASSERT_EQ(time.status, PredictionStatus::AVAILABLE);
    EXPECT_EQ(time.metric, "time");
    EXPECT_NEAR(time.value, std::log1p(42.0), 1e-12);
    EXPECT_EQ(time.uhd_id, "01112233-4455-6677-8899-aabbccddeeff");

    const auto otherArch = ask("time", "gfx950");
    EXPECT_EQ(otherArch.status, PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(otherArch.metric, "time");
    EXPECT_EQ(otherArch.reason, "no predict_engine UHD for metric 'time' on arch 'gfx950'");

    // A refusal is per metric too.
    binding.markUnusable("time", "gfx942", PredictionStatus::INVALID, "refused");
    EXPECT_EQ(ask("time", "gfx942").status, PredictionStatus::INVALID);
    EXPECT_EQ(ask("tflops", "gfx942").status, PredictionStatus::AVAILABLE);
}

/// RFC 0019 §11.4: a value must be strictly positive in every metric; a 0 throughput is
/// what kernel rankings write for "no measurement", so it is not a worst-case estimate.
TEST_F(TestEnginePredictor, ValidityIsTheRequestedMetrics)
{
    _features.bind("graph.work", 0.0);
    const auto tflops = config(document());
    const auto zeroThroughput = predictWith(tflops, prediction_detail::model(tflops));
    EXPECT_EQ(zeroThroughput.status, PredictionStatus::INVALID);
    EXPECT_EQ(zeroThroughput.metric, "tflops");

    const auto cfg = timeConfig();
    const auto zero = predictWith(cfg, prediction_detail::model(cfg), true, "gfx942", "time");
    EXPECT_EQ(zero.status, PredictionStatus::INVALID);
    EXPECT_EQ(zero.metric, "time");

    _features.bind("graph.work", 0.5);
    const auto positive = predictWith(cfg, prediction_detail::model(cfg), true, "gfx942", "time");
    ASSERT_EQ(positive.status, PredictionStatus::AVAILABLE);
    EXPECT_DOUBLE_EQ(positive.value, 0.5);
}

/// RFC 0019 §4.1: the ued/kmd/umd triple is all-or-nothing.
TEST_F(TestEnginePredictor, DescriptorProvenanceIsRequiredWholeAndAdmitsNoEngineVariant)
{
    auto doc = document();
    doc["trained_against"].erase("kmd");
    EXPECT_THROW(config(doc), std::invalid_argument);

    doc = document();
    doc["trained_against"]["engine"] = {{"name", "test:opaque"}, {"version", "selector-1"}};
    EXPECT_THROW(config(doc), std::invalid_argument);

    doc = document();
    doc["engine"] = "test:opaque";
    EXPECT_THROW(config(doc), std::invalid_argument);
}

/// RFC 0019 §4.1: `provenance` is a root-only block; extension keys stay allowed everywhere.
TEST_F(TestEnginePredictor, ProvenanceIsAcceptedOnlyAtTheRoot)
{
    const nlohmann::json notes = {{"author", "tests"}};
    auto doc = document();
    doc["provenance"] = notes;
    doc["score"]["x-notes"] = notes;
    EXPECT_NO_THROW(config(doc));

    for(const auto& pointer : {"/score", "/native", "/trained_against", "/trained_against/ued"})
    {
        doc = document();
        doc[nlohmann::json::json_pointer(pointer)]["provenance"] = notes;
        EXPECT_THROW(config(doc), std::invalid_argument) << pointer;
    }
}

TEST_F(TestEnginePredictor, KernelReferenceInUnselectedBranchIsNotAnEngineModel)
{
    auto cfg = config(document());
    cfg.featuresSignature = {nlohmann::json{{"if", {true, "$graph.work", "$kernel.tile"}}}};
    cfg.featuresHash = FeatureExtractor::computeHash(cfg.featuresSignature);
    _features.bindKernelVars({{"tile", 128.0}});
    EXPECT_EQ(predict(cfg).status, PredictionStatus::INVALID);
    EXPECT_EQ(scorerCalls, 0U);
}

TEST_F(TestEnginePredictor, MissingFeatureDeclinesButLazyDefaultRetainsCoverage)
{
    auto cfg = config(document());
    _features.clear();
    EXPECT_EQ(predict(cfg).status, PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(scorerCalls, 0U);
    cfg.featuresSignature
        = {nlohmann::json{{"value_or_default", {"$graph.work", std::log1p(7.0)}}}};
    cfg.featuresHash = FeatureExtractor::computeHash(cfg.featuresSignature);
    const auto withDefault = predict(cfg);
    ASSERT_EQ(withDefault.status, PredictionStatus::AVAILABLE);
    EXPECT_NEAR(withDefault.value, 7.0, 1e-12);
}

TEST_F(TestEnginePredictor, InvalidScoreAndTransformNeverBecomeAvailable)
{
    auto cfg = config(document());
    _features.bind("graph.work", -1.0);
    EXPECT_EQ(predict(cfg).status, PredictionStatus::INVALID);
    _features.bind("graph.work", 1000.0);
    EXPECT_EQ(predict(cfg).status, PredictionStatus::INVALID);
    // Uninvertible: a z-score needs the training mean and variance, which no UHD carries.
    cfg.scoreTransform = "zscore";
    _features.bind("graph.work", 2.0);
    EXPECT_EQ(predict(cfg).status, PredictionStatus::INVALID);
    cfg.scoreTransform = "identity";
    cfg.scoreCalibrated = false;
    EXPECT_EQ(predict(cfg).status, PredictionStatus::INVALID);
}

/// A compiled model is reused, so it must not reach back to its artifact.
TEST_F(TestEnginePredictor, LoadedModelIsImmutableAndTrainingArchitectureLimitsCoverage)
{
    auto cfg = config(document());
    cfg.adapterType = "tree_data";
    cfg.modelArtifactPath = (_directory.path() / "cached.fb").string();
    ASSERT_TRUE(GbdtModelTestBuilder()
                    .setNumFeatures(1)
                    .setFeaturesHash(cfg.featuresHash)
                    .setBaseScore(std::log1p(9.0))
                    .setTrainingArches({"gfx942"})
                    .buildToFile(cfg.modelArtifactPath));
    const auto compiled = prediction_detail::model(cfg);
    ASSERT_EQ(predictWith(cfg, compiled, true, "gfx942:sramecc+:xnack-").status,
              PredictionStatus::AVAILABLE);
    ASSERT_TRUE(std::filesystem::remove(cfg.modelArtifactPath));
    const auto cached = predictWith(cfg, compiled);
    ASSERT_EQ(cached.status, PredictionStatus::AVAILABLE);
    EXPECT_NEAR(cached.value, 9.0, 1e-12);
    EXPECT_EQ(predictWith(cfg, compiled, true, "gfx950").status, PredictionStatus::UNAVAILABLE);
}

/// Coverage comes from the artifact's `training_arches`, not the binding. The artifact is
/// removed between queries: a per-arch recompile would report "not deployed" instead.
TEST_F(TestEnginePredictor, OneUuidBoundUnderTwoArchesIsOneModelAnsweringOnlyWhereTrained)
{
    ASSERT_TRUE(treeModel(42.0, {"gfx942"}).buildToFile(artifactPath("shared.fb")));
    const auto shared = config(treeDocument("shared.fb"));
    EngineModelBinding binding;
    binding.bind("tflops", "gfx942", shared);
    binding.bind("tflops", "gfx950", shared);
    const auto ask = [&](const std::string& arch) {
        return binding.predict(17, "test:opaque", "selector-1", "tflops", arch, _features, true);
    };

    const auto trained = ask("gfx942:sramecc+:xnack-");
    ASSERT_EQ(trained.status, PredictionStatus::AVAILABLE) << trained.reason;
    EXPECT_NEAR(trained.value, 42.0, 1e-12);

    ASSERT_TRUE(std::filesystem::remove(artifactPath("shared.fb")));
    const auto untrained = ask("gfx950");
    EXPECT_EQ(untrained.status, PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(untrained.reason, "UHD model has no coverage for this architecture");
    EXPECT_EQ(untrained.uhd_id, shared.uhdId);
}

/// Weights replaced after parse are refused, never scored under the old identity.
TEST_F(TestEnginePredictor, AModelDeclaringNoHashIsIdentifiedByTheBytesItWasParsedWith)
{
    const auto path = artifactPath("weights.fb");
    const auto bytesDigest = [&]() {
        std::ifstream file(path, std::ios::binary);
        const std::string bytes{std::istreambuf_iterator<char>(file),
                                std::istreambuf_iterator<char>()};
        return sha256(bytes);
    };
    ASSERT_TRUE(treeModel(42.0).buildToFile(path));
    const auto original = config(treeDocument("weights.fb"));
    EXPECT_EQ(original.modelHash, bytesDigest());

    ASSERT_TRUE(treeModel(9.0).buildToFile(path));
    const auto retrained = config(treeDocument("weights.fb"));
    EXPECT_EQ(retrained.modelHash, bytesDigest());
    EXPECT_NE(retrained.modelHash, original.modelHash);

    const auto stale = predict(original);
    EXPECT_EQ(stale.status, PredictionStatus::INVALID);
    const auto current = predict(retrained);
    ASSERT_EQ(current.status, PredictionStatus::AVAILABLE) << current.reason;
    EXPECT_NEAR(current.value, 9.0, 1e-12);

    // Nothing deployed yet: no bytes, so no content identity (RFC 0019 §5).
    ASSERT_TRUE(std::filesystem::remove(path));
    EXPECT_TRUE(config(treeDocument("weights.fb")).modelHash.empty());
}

/// An engine estimate is one row with no group, so only the untrained root ensemble could
/// answer. The ungrouped ensemble is the control.
TEST_F(TestEnginePredictor, AGroupedTreeArtifactIsRefusedForTheEngineRole)
{
    GbdtModelTestBuilder::TreeSpec zero;
    zero.featureIndices = {0};
    zero.thresholds = {0.0};
    zero.leftChildren = {-1};
    zero.rightChildren = {-1};
    zero.leafValues = {0.0};
    zero.defaultLeft = {1};

    ASSERT_TRUE(treeModel(42.0).addTree(zero).buildToFile(artifactPath("flat.fb")));
    const auto flat = predict(config(treeDocument("flat.fb")));
    ASSERT_EQ(flat.status, PredictionStatus::AVAILABLE) << flat.reason;

    ASSERT_TRUE(treeModel(42.0)
                    .addTree(zero)
                    .setGroupByFeatureIndex(0)
                    .addGroup(0.0, {zero})
                    .addGroup(1.0, {zero})
                    .buildToFile(artifactPath("grouped.fb")));
    const auto grouped = predict(config(treeDocument("grouped.fb")));
    EXPECT_EQ(grouped.status, PredictionStatus::INVALID);
    EXPECT_NE(grouped.reason.find("grouped"), std::string::npos) << grouped.reason;
    EXPECT_DOUBLE_EQ(grouped.value, 0.0);
}

/// RFC 0019 §4.1: a model `hash` is the artifact's SHA-256 as 64 lowercase hexadecimal
/// digits, the form the adapters compute. Any other spelling could never match.
TEST_F(TestEnginePredictor, AModelHashMustBeALowercaseSha256Digest)
{
    const auto digest = sha256(std::string("model bytes"));
    auto doc = treeDocument("weights.fb");
    doc["tree_data"]["hash"] = digest;
    EXPECT_EQ(config(doc).modelHash, digest);

    std::string uppercase = digest;
    std::transform(uppercase.begin(), uppercase.end(), uppercase.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    ASSERT_NE(uppercase, digest);
    for(const auto& malformed : std::vector<std::string>{
            uppercase, "sha256:" + digest, digest.substr(1), digest + "0", digest + "\n"})
    {
        doc["tree_data"]["hash"] = malformed;
        EXPECT_THROW(config(doc), std::invalid_argument) << malformed;
    }
}

/// RFC 0019 §4.1: a library is loaded as code, so its descriptor must declare the digest it
/// is verified against. A data artifact may leave its digest to be computed at load.
TEST_F(TestEnginePredictor, ACustomLibraryMustDeclareItsHash)
{
    auto doc = document();
    doc["adapter"] = "custom_library";
    doc.erase("native");
    doc["custom_library"] = {{"library", "lib/scorer.so"},
                             {"symbol", "testLinearScorer"},
                             {"hash", sha256(std::string("library bytes"))}};
    EXPECT_EQ(config(doc).modelHash, sha256(std::string("library bytes")));

    doc["custom_library"].erase("hash");
    EXPECT_THROW(config(doc), std::invalid_argument);
}

/// Portable asset names use '/' only and cannot contain parent segments. This admission
/// rule must agree with the schema and packer before the host interprets the path.
TEST_F(TestEnginePredictor, AModelPathMustNameAFileInsideTheDescriptorDirectory)
{
    const auto expected
        = std::filesystem::weakly_canonical(_directory.path() / "models" / "model.fb").string();
    for(const auto* inside : {"models/model.fb", "./models/model.fb", "models//model.fb"})
    {
        EXPECT_EQ(config(treeDocument(inside)).modelArtifactPath, expected) << inside;
    }

    const std::vector<std::string> outside
        = {std::filesystem::absolute(_directory.path() / "model.fb").string(),
           "/model.fb",
           R"(\model.fb)",
           R"(\\server\share\model.fb)",
           R"(C:\model.fb)",
           "c:model.fb",
           "../model.fb",
           R"(..\model.fb)",
           "models/../../model.fb",
           R"(a\b/../../outside.so)",
           R"(models\model.fb)",
           "scratch/../models/model.fb",
           "models/model.fb:stream",
           std::string("model\0.fb", 9),
           "models/",
           "models/.",
           "models/..",
           "."};
    for(const auto& path : outside)
    {
        EXPECT_THROW(config(treeDocument(path)), std::invalid_argument) << path;
    }

    // The same rule binds a custom library.
    auto custom = document();
    custom["adapter"] = "custom_library";
    custom.erase("native");
    custom["custom_library"] = {{"library", R"(a\b/../../outside.so)"},
                                {"symbol", "testLinearScorer"},
                                {"hash", sha256(std::string("library bytes"))}};
    EXPECT_THROW(config(custom), std::invalid_argument);
}

TEST_F(TestEnginePredictor, ArtifactSymlinksMustStayInsideTheirDescriptorDirectory)
{
    const auto path = artifactPath("inside.fb");
    ASSERT_TRUE(treeModel(42.0).buildToFile(path));
    const auto link = _directory.path() / "linked.fb";
    std::error_code error;
    std::filesystem::create_symlink("inside.fb", link, error);
    if(error)
    {
        GTEST_SKIP() << "cannot create symlinks: " << error.message();
    }
    const auto inside = predict(config(treeDocument("linked.fb")));
    ASSERT_EQ(inside.status, PredictionStatus::AVAILABLE) << inside.reason;
    EXPECT_NEAR(inside.value, 42.0, 1e-12);

    // The same target is outside a nested descriptor's directory, even though it is
    // inside the catalog root. A prefix-matching sibling directory must not count either.
    const auto nested = _directory.path() / "nested";
    const auto sibling = _directory.path() / "nested-sibling";
    std::filesystem::create_directory(nested);
    std::filesystem::create_directory(sibling);
    std::filesystem::create_symlink("../inside.fb", nested / "linked.fb");
    EXPECT_THROW(parseUhdConfig(treeDocument("linked.fb"), nested / "model.uhd.json"),
                 std::invalid_argument);
    std::filesystem::create_directory_symlink("../nested-sibling", nested / "models");
    EXPECT_THROW(parseUhdConfig(treeDocument("models/absent.fb"), nested / "model.uhd.json"),
                 std::invalid_argument);
}

TEST_F(TestEnginePredictor, ParserRejectsDuplicateKeysAndOversizedNesting)
{
    const auto path = _directory.path() / "duplicate.uhd.json";
    {
        std::ofstream file(path);
        file << R"({"name":"first","name":"second"})";
    }
    EXPECT_THROW(readUhdDocument(path), std::invalid_argument);
    {
        std::ofstream file(path);
        file << std::string(200, '[') << "0" << std::string(200, ']');
    }
    EXPECT_THROW(readUhdDocument(path), std::invalid_argument);
}

TEST_F(TestEnginePredictor, OnnxEnginePredictionFollowsBuildSupport)
{
    const std::vector<nlohmann::json> signature = {"$graph.work", "$graph.extra"};
    _features.bind("graph.work", 64.0);
    _features.bind("graph.extra", 0.0);

    auto doc = document();
    doc["adapter"] = "onnx";
    doc.erase("native");
    doc["onnx"] = {{"artifact", "model.onnx"}};
    doc["features_signature"] = signature;
    doc["features_hash"] = FeatureExtractor::computeHash(signature);
    doc["score"] = {{"metric", "tflops"}, {"calibrated", true}, {"transform", "identity"}};

    auto cfg = config(doc);
    const auto dummy = artifactPath("model.onnx");
    std::ofstream(dummy, std::ios::binary) << "not-an-onnx-model";
    cfg.modelArtifactPath = dummy;

#ifndef HIPDNN_UHD_ENABLE_ONNX
    const auto offResult = predict(cfg);
    EXPECT_EQ(offResult.status, PredictionStatus::UNAVAILABLE);
    EXPECT_NE(offResult.reason.find("HIPDNN_ENABLE_UHD_ONNX"), std::string::npos)
        << offResult.reason;
#else
    const auto badOnnxResult = predict(cfg);
    EXPECT_EQ(badOnnxResult.status, PredictionStatus::INVALID);
    EXPECT_NE(badOnnxResult.reason.find("unavailable or its model failed validation"),
              std::string::npos)
        << badOnnxResult.reason;
#endif

    auto emptySigCfg = cfg;
    emptySigCfg.featuresSignature.clear();
    EXPECT_EQ(predict(emptySigCfg).status, PredictionStatus::INVALID);
}

#ifdef HIPDNN_UHD_ENABLE_ONNX
TEST_F(TestEnginePredictor, OnnxEnginePredictionScoresAvailableModel)
{
    // good.onnx expects 2 features with hipdnn.uhd.features_hash = "sha256:dc383749ddf2600c"
    // (length 23) and splits feature 0 at 96: <= 96 scores 1.0, > 96 scores 9.0. Copy good.onnx
    // and replace its 23-byte features_hash string in-place with the 23-byte hash of our
    // 2-feature graph-only signature so both FeatureExtractor and OnnxAdapter accept it.
    const std::vector<nlohmann::json> signature = {"$graph.work", "$graph.extra"};
    const std::string sigHash = FeatureExtractor::computeHash(signature);
    ASSERT_EQ(sigHash.size(), 23U);

    const auto sourcePath = hipdnn_plugin_sdk::test::onnxFixtureDir() / "good.onnx";
    std::ifstream in(sourcePath, std::ios::binary);
    ASSERT_TRUE(in);
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::string oldHash = "sha256:dc383749ddf2600c";
    const auto pos = bytes.find(oldHash);
    ASSERT_NE(pos, std::string::npos);
    bytes.replace(pos, oldHash.size(), sigHash);

    const auto modelPath = artifactPath("l1_good.onnx");
    std::ofstream(modelPath, std::ios::binary)
        .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));

    auto doc = document();
    doc["adapter"] = "onnx";
    doc.erase("native");
    doc["onnx"] = {{"artifact", "l1_good.onnx"}};
    doc["features_signature"] = signature;
    doc["features_hash"] = sigHash;
    doc["score"] = {{"metric", "tflops"}, {"calibrated", true}, {"transform", "identity"}};
    const auto cfg = config(doc);

    _features.bind("graph.work", 64.0);
    _features.bind("graph.extra", 0.0);
    const auto low = predict(cfg);
    ASSERT_EQ(low.status, PredictionStatus::AVAILABLE) << low.reason;
    EXPECT_NEAR(low.value, 1.0, 1e-12);

    _features.bind("graph.work", 128.0);
    const auto high = predict(cfg);
    ASSERT_EQ(high.status, PredictionStatus::AVAILABLE) << high.reason;
    EXPECT_NEAR(high.value, 9.0, 1e-12);

    // trained_archs = "gfx942": another arch is UNAVAILABLE.
    EXPECT_EQ(predict(cfg, true, "gfx950").status, PredictionStatus::UNAVAILABLE);
}
#endif
} // namespace
