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
#include <nlohmann/json.hpp>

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

// OnnxAdapter's artifact size bound.
constexpr size_t SIZE_LIMIT = size_t{64} * 1024 * 1024;

void appendVarint(std::vector<uint8_t>& out, uint64_t value)
{
    while(value >= 0x80)
    {
        out.push_back(static_cast<uint8_t>(value | 0x80U));
        value >>= 7;
    }
    out.push_back(static_cast<uint8_t>(value));
}

// The start of a model that is valid but `totalSize` bytes long: good.onnx followed by an
// unknown protobuf field (number 9999, length delimited) whose payload makes up the rest of
// the size. The payload is zeros and is left to the caller, so a test can resize a file or a
// buffer to `totalSize` instead of writing it. Only the size can make this model unusable.
std::vector<uint8_t> paddedModelPrefix(size_t totalSize)
{
    constexpr uint64_t UNKNOWN_FIELD_TAG = (uint64_t{9999} << 3U) | 2U;
    auto bytes = bytesOf(fixture("good.onnx"));
    std::vector<uint8_t> header;
    appendVarint(header, UNKNOWN_FIELD_TAG);
    // The payload length is a varint whose own size depends on the length, so try each size.
    for(size_t lengthSize = 1; lengthSize <= 5; ++lengthSize)
    {
        const size_t payload = totalSize - bytes.size() - header.size() - lengthSize;
        std::vector<uint8_t> length;
        appendVarint(length, payload);
        if(length.size() == lengthSize)
        {
            header.insert(header.end(), length.begin(), length.end());
            bytes.insert(bytes.end(), header.begin(), header.end());
            return bytes;
        }
    }
    return {};
}

// Writes the model padded to `totalSize` bytes as a sparse file.
std::filesystem::path writePaddedModel(const std::filesystem::path& directory, size_t totalSize)
{
    const auto path = directory / "padded.onnx";
    const auto prefix = paddedModelPrefix(totalSize);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(prefix.data()),
               static_cast<std::streamsize>(prefix.size()));
    file.close();
    std::filesystem::resize_file(path, totalSize);
    return path;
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

    const auto recorder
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
        {"fixed_output_batch.onnx", "[N, 1]"},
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
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
        EXPECT_EQ(loadFixture(name), nullptr);
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, reason))
            << recorder.getRecordedLogsAsString();
    }
}

TEST(TestOnnxAdapter, RefusesAMissingFile)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    EXPECT_EQ(loadFixture("not_written.onnx"), nullptr);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "cannot stat"))
        << recorder.getRecordedLogsAsString();
}

TEST(TestOnnxAdapter, RefusesAnEmptyFile)
{
    const hipdnn_test_sdk::utilities::ScopedDirectory dir(uniqueDirectory("onnx_empty"));
    const auto path = dir.path() / "empty.onnx";
    std::ofstream(path, std::ios::binary).close();

    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    EXPECT_EQ(OnnxAdapter::load(path.string(), SIGNATURE_HASH, METRIC), nullptr);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "is empty"))
        << recorder.getRecordedLogsAsString();
}

// A directory opens for reading on Linux and reports a huge size. It must be refused for what
// it is, not as a model past the size limit. The read-failure log line ("cannot read") sits
// after these checks and has no deterministic trigger without root or timing tricks, so it
// has no test.
TEST(TestOnnxAdapter, RefusesADirectoryAsNotAFile)
{
    const hipdnn_test_sdk::utilities::ScopedDirectory dir(uniqueDirectory("onnx_directory"));

    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    EXPECT_EQ(OnnxAdapter::load(dir.path().string(), SIGNATURE_HASH, METRIC), nullptr);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "is not a regular file"))
        << recorder.getRecordedLogsAsString();
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "larger than the limit"))
        << recorder.getRecordedLogsAsString();
}

// The padded model is a valid model, so a refusal one byte past the limit can only come from
// a size check. A model exactly at the limit loads, which also shows the padding is valid.
// load() checks the size before it reads the file and loadFromBuffer() checks it again, so the
// test looks for the log line that names the file, which only load()'s own check writes.
TEST(TestOnnxAdapter, RefusesAFileOnlyBecauseItIsPastTheSizeLimit)
{
    const hipdnn_test_sdk::utilities::ScopedDirectory dir(uniqueDirectory("onnx_oversized"));

    const auto atLimit = writePaddedModel(dir.path(), SIZE_LIMIT);
    ASSERT_EQ(std::filesystem::file_size(atLimit), SIZE_LIMIT);
    const auto accepted = OnnxAdapter::load(atLimit.string(), SIGNATURE_HASH, METRIC);
    ASSERT_NE(accepted, nullptr);
    expectScoresOfTheTree(*accepted);

    const auto pastLimit = writePaddedModel(dir.path(), SIZE_LIMIT + 1);
    ASSERT_EQ(std::filesystem::file_size(pastLimit), SIZE_LIMIT + 1);
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    EXPECT_EQ(OnnxAdapter::load(pastLimit.string(), SIGNATURE_HASH, METRIC), nullptr);
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_ERROR, "padded.onnx' is larger than the limit"))
        << recorder.getRecordedLogsAsString();
}

TEST(TestOnnxAdapter, RefusesABufferOnlyBecauseItIsPastTheSizeLimit)
{
    auto atLimit = paddedModelPrefix(SIZE_LIMIT);
    ASSERT_FALSE(atLimit.empty());
    atLimit.resize(SIZE_LIMIT);
    const auto accepted
        = OnnxAdapter::loadFromBuffer(atLimit.data(), atLimit.size(), SIGNATURE_HASH, METRIC);
    ASSERT_NE(accepted, nullptr);
    expectScoresOfTheTree(*accepted);

    auto pastLimit = paddedModelPrefix(SIZE_LIMIT + 1);
    ASSERT_FALSE(pastLimit.empty());
    pastLimit.resize(SIZE_LIMIT + 1);
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    EXPECT_EQ(
        OnnxAdapter::loadFromBuffer(pastLimit.data(), pastLimit.size(), SIGNATURE_HASH, METRIC),
        nullptr);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR,
                                          "model buffer of " + std::to_string(SIZE_LIMIT + 1)
                                              + " bytes is larger than the limit"))
        << recorder.getRecordedLogsAsString();
}

TEST(TestOnnxAdapter, RefusesABufferThatIsNotAModel)
{
    const auto bytes = bytesOf(fixture("garbage.onnx"));
    ASSERT_FALSE(bytes.empty());
    EXPECT_EQ(OnnxAdapter::loadFromBuffer(bytes.data(), bytes.size(), SIGNATURE_HASH, METRIC),
              nullptr);
}

TEST(TestOnnxAdapter, RefusesANullOrEmptyBufferAndSaysSo)
{
    const auto bytes = bytesOf(fixture("good.onnx"));
    ASSERT_FALSE(bytes.empty());
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    EXPECT_EQ(OnnxAdapter::loadFromBuffer(nullptr, 0, SIGNATURE_HASH, METRIC), nullptr);
    EXPECT_EQ(OnnxAdapter::loadFromBuffer(nullptr, bytes.size(), SIGNATURE_HASH, METRIC), nullptr);
    EXPECT_EQ(OnnxAdapter::loadFromBuffer(bytes.data(), 0, SIGNATURE_HASH, METRIC), nullptr);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "null or empty"))
        << recorder.getRecordedLogsAsString();
}

TEST(TestOnnxAdapter, ScoresTheRowsInTheExpectedScoresFile)
{
    std::ifstream file(fixture("expected_scores.json"));
    ASSERT_TRUE(file.is_open());
    const auto expected = nlohmann::json::parse(file);
    const auto rows = expected.at("rows").get<std::vector<std::vector<double>>>();
    ASSERT_FALSE(rows.empty());
    const size_t width = rows.front().size();
    std::vector<double> flat;
    for(const auto& row : rows)
    {
        ASSERT_EQ(row.size(), width);
        flat.insert(flat.end(), row.begin(), row.end());
    }

    ASSERT_FALSE(expected.at("models").empty());
    for(const auto& [name, scores] : expected.at("models").items())
    {
        SCOPED_TRACE(name);
        // The models carry different features hashes, so only the contract is checked here.
        const auto adapter = OnnxAdapter::load(fixture(name), "", "");
        ASSERT_NE(adapter, nullptr);
        ASSERT_EQ(adapter->expectedFeatureCount(), width);
        EXPECT_EQ(adapter->scoreBatch(FeatureRows{flat.data(), rows.size(), width}).raw,
                  scores.get<std::vector<double>>());
    }
}

TEST(TestOnnxAdapter, KnowsSeveralTrainedArchitecturesAroundSpacesAndEmptyEntries)
{
    // The model lists " gfx90a , gfx942 ,, gfx1100 ".
    const auto adapter = loadFixture("multi_arch.onnx");
    ASSERT_NE(adapter, nullptr);
    EXPECT_TRUE(adapter->isTrainedForArch("gfx90a"));
    EXPECT_TRUE(adapter->isTrainedForArch("gfx942"));
    EXPECT_TRUE(adapter->isTrainedForArch("gfx1100"));
    EXPECT_TRUE(adapter->isTrainedForArch("gfx942:sramecc+:xnack-"));
    EXPECT_FALSE(adapter->isTrainedForArch("gfx1201"));
    EXPECT_FALSE(adapter->isTrainedForArch("gfx9"));
    EXPECT_FALSE(adapter->isTrainedForArch(""));
}

TEST(TestOnnxAdapter, SplitsAListAtCommasAndTrimsSpacesAndTabs)
{
    using onnx_detail::splitList;
    using Entries = std::vector<std::string>;
    EXPECT_EQ(splitList(""), Entries{});
    EXPECT_EQ(splitList("gfx942"), Entries{"gfx942"});
    EXPECT_EQ(splitList(" gfx90a , gfx942 ,, \tgfx1100\t"),
              (Entries{"gfx90a", "gfx942", "gfx1100"}));
    EXPECT_EQ(splitList("gfx942,"), Entries{"gfx942"});
    EXPECT_EQ(splitList(", ,\t,"), Entries{});
    EXPECT_EQ(splitList("gfx 942"), Entries{"gfx 942"});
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
