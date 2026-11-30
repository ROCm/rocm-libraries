// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestOnnxAdapter.cpp
 * @brief Tests for OnnxAdapter (a model in ONNX format run by ONNX Runtime) per RFC 0019 §7
 *        "onnx". The models are written by fixtures/onnx/make_onnx_fixtures.py.
 */

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_UHD_ENABLE_ONNX)

#include <hipdnn_plugin_sdk/heuristics/uhd/Sha256.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/adapters/OnnxAdapter.hpp>

#include <hipdnn_test_sdk/utilities/FileUtilities.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include "../../TestResourcePaths.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

using namespace hipdnn_plugin_sdk::uhd;

namespace
{
// FeatureExtractor::computeHash({"$kernel.tile_m", "$attention.seqlen"}): what the fixtures'
// `hipdnn.uhd.features_hash` records.
constexpr const char* SIGNATURE_HASH = "sha256:dc383749ddf2600c";
constexpr const char* METRIC = "tflops";

std::string fixture(const std::string& name)
{
    return (hipdnn_plugin_sdk::test::onnxFixtureDir() / name).string();
}

std::vector<uint8_t> bytesOf(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::unique_ptr<OnnxAdapter> loadFixture(const std::string& name)
{
    return OnnxAdapter::load(fixture(name), SIGNATURE_HASH, METRIC);
}

std::filesystem::path uniqueDirectory(const std::string& stem)
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path() / (stem + "_" + std::to_string(now));
}

// Scores the fixtures' tree gives: feature 0 <= 96 scores 1, otherwise 9.
const std::vector<double> ROWS = {64.0, 0.0, 128.0, 0.0, 96.0, 5.0, 97.0, -1.0};
const std::vector<double> EXPECTED = {1.0, 9.0, 1.0, 9.0};

void expectScoresOfTheTree(const OnnxAdapter& adapter)
{
    EXPECT_DOUBLE_EQ(adapter.score({64.0, 0.0}), 1.0);
    EXPECT_DOUBLE_EQ(adapter.score({128.0, 0.0}), 9.0);
    const auto batch = adapter.scoreBatch(FeatureRows{ROWS.data(), EXPECTED.size(), 2});
    EXPECT_EQ(batch.raw, EXPECTED);
}

} // namespace

TEST(TestOnnxAdapter, ScoresEachRowByTheModel)
{
    const auto adapter = loadFixture("good.onnx");
    ASSERT_NE(adapter, nullptr);
    expectScoresOfTheTree(*adapter);
    EXPECT_EQ(adapter->expectedFeatureCount(), 2U);
    EXPECT_EQ(adapter->getFeaturesHash(), SIGNATURE_HASH);
}

TEST(TestOnnxAdapter, RunsAFloatModelInFloat)
{
    const auto adapter = loadFixture("float_io.onnx");
    ASSERT_NE(adapter, nullptr);
    expectScoresOfTheTree(*adapter);
}

TEST(TestOnnxAdapter, KnowsTheArchitecturesItWasTrainedOn)
{
    const auto adapter = loadFixture("good.onnx");
    ASSERT_NE(adapter, nullptr);
    EXPECT_TRUE(adapter->isTrainedForArch("gfx942"));
    EXPECT_TRUE(adapter->isTrainedForArch("gfx942:sramecc+:xnack-"));
    EXPECT_FALSE(adapter->isTrainedForArch("gfx90a"));
}

TEST(TestOnnxAdapter, LoadsOnlyTheArtifactTheDescriptorPinned)
{
    const auto bytes = bytesOf(fixture("good.onnx"));
    ASSERT_FALSE(bytes.empty());
    const auto digest = sha256(bytes.data(), bytes.size());

    EXPECT_NE(OnnxAdapter::load(fixture("good.onnx"), SIGNATURE_HASH, METRIC, digest), nullptr);

    auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    EXPECT_EQ(OnnxAdapter::load(fixture("good.onnx"), SIGNATURE_HASH, METRIC, std::string(64, '0')),
              nullptr);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "hash"))
        << recorder.getRecordedLogsAsString();
}

TEST(TestOnnxAdapter, AnEmptyExpectationSkipsItsCheck)
{
    EXPECT_NE(OnnxAdapter::load(fixture("wrong_metric.onnx"), SIGNATURE_HASH, ""), nullptr);
    EXPECT_NE(OnnxAdapter::load(fixture("wrong_features_hash.onnx"), "", METRIC), nullptr);
    EXPECT_NE(OnnxAdapter::load(fixture("missing_features_hash.onnx"), "", METRIC), nullptr);
}

TEST(TestOnnxAdapter, DeclinesARowOfAnotherWidth)
{
    // The metadata matches, so the model loads; the selector refuses it on the width check
    // (RFC 0019 §6.3), and the adapter itself declines any row it cannot score.
    const auto adapter = loadFixture("wrong_width.onnx");
    ASSERT_NE(adapter, nullptr);
    EXPECT_EQ(adapter->expectedFeatureCount(), 3U);
    EXPECT_TRUE(std::isnan(adapter->score({64.0, 0.0})));

    const auto batch = adapter->scoreBatch(FeatureRows{ROWS.data(), EXPECTED.size(), 2});
    ASSERT_EQ(batch.raw.size(), EXPECTED.size());
    for(const double value : batch.raw)
    {
        EXPECT_TRUE(std::isnan(value));
    }
}

TEST(TestOnnxAdapter, ScoresNothingForAnEmptyBatch)
{
    const auto adapter = loadFixture("good.onnx");
    ASSERT_NE(adapter, nullptr);
    EXPECT_TRUE(adapter->scoreBatch(FeatureRows{nullptr, 0, 2}).raw.empty());
}

/// Every way a model can break the contract is refused at load, with the reason logged,
/// rather than reaching a ranking.
TEST(TestOnnxAdapter, RefusesAModelOutsideTheContract)
{
    const std::vector<std::pair<std::string, std::string>> refusals = {
        {"two_inputs.onnx", "one input"},
        {"two_output_columns.onnx", "[N, 1]"},
        {"rank3_input.onnx", "[N, F]"},
        {"int64_input.onnx", "float or double"},
        {"fixed_batch.onnx", "[N, F]"},
        {"missing_features_hash.onnx", "features hash"},
        {"wrong_features_hash.onnx", "features hash mismatch"},
        {"wrong_metric.onnx", "predicts 'time'"},
        {"bad_format.onnx", "hipdnn.uhd.format"},
        {"no_format.onnx", "hipdnn.uhd.format"},
        {"garbage.onnx", "cannot load"},
        {"truncated.onnx", "cannot load"},
    };
    for(const auto& [name, reason] : refusals)
    {
        SCOPED_TRACE(name);
        auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
        EXPECT_EQ(loadFixture(name), nullptr);
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, reason))
            << recorder.getRecordedLogsAsString();
    }
}

TEST(TestOnnxAdapter, RefusesAMissingFile)
{
    EXPECT_EQ(loadFixture("not_written.onnx"), nullptr);
}

TEST(TestOnnxAdapter, RefusesAnArtifactPastTheSizeLimit)
{
    const hipdnn_test_sdk::utilities::ScopedDirectory dir(uniqueDirectory("onnx_oversized"));
    const auto path = dir.path() / "huge.onnx";
    std::filesystem::copy_file(fixture("good.onnx"), path);
    // Sparse on most filesystems: the size check comes before any read.
    std::filesystem::resize_file(path, std::uintmax_t{64} * 1024 * 1024 + 1);

    EXPECT_EQ(OnnxAdapter::load(path.string(), SIGNATURE_HASH, METRIC), nullptr);
}

TEST(TestOnnxAdapter, RefusesABufferThatIsNotAModel)
{
    const auto bytes = bytesOf(fixture("garbage.onnx"));
    ASSERT_FALSE(bytes.empty());
    EXPECT_EQ(OnnxAdapter::loadFromBuffer(bytes.data(), bytes.size(), SIGNATURE_HASH, METRIC),
              nullptr);
    EXPECT_EQ(OnnxAdapter::loadFromBuffer(nullptr, 0, SIGNATURE_HASH, METRIC), nullptr);
}

TEST(TestOnnxAdapter, LoadsFromABufferItDoesNotKeep)
{
    auto bytes = bytesOf(fixture("good.onnx"));
    const auto adapter
        = OnnxAdapter::loadFromBuffer(bytes.data(), bytes.size(), SIGNATURE_HASH, METRIC);
    bytes.assign(bytes.size(), 0);
    bytes.clear();
    bytes.shrink_to_fit();
    ASSERT_NE(adapter, nullptr);
    expectScoresOfTheTree(*adapter);
}

/// The selector scores from several threads at once; one session serves them all.
TEST(TestOnnxAdapter, ConcurrentScoresAgreeWithSerialOnes)
{
    const auto adapter = loadFixture("good.onnx");
    ASSERT_NE(adapter, nullptr);

    constexpr size_t THREADS = 8;
    constexpr size_t ROUNDS = 200;
    std::vector<std::vector<double>> results(THREADS);
    std::vector<std::thread> threads;
    threads.reserve(THREADS);
    for(size_t t = 0; t < THREADS; ++t)
    {
        threads.emplace_back([&adapter, &results, t]() {
            for(size_t round = 0; round < ROUNDS; ++round)
            {
                const auto batch
                    = adapter->scoreBatch(FeatureRows{ROWS.data(), EXPECTED.size(), 2});
                if(batch.raw != EXPECTED)
                {
                    results[t] = batch.raw;
                    return;
                }
            }
            results[t] = EXPECTED;
        });
    }
    for(auto& thread : threads)
    {
        thread.join();
    }
    for(const auto& result : results)
    {
        EXPECT_EQ(result, EXPECTED);
    }
}

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_UHD_ENABLE_ONNX
