// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "model-runner/Fuzz.hpp"
#include "model-runner/Generator.hpp"
#include "model-runner/Model.hpp"
#include "model-runner/ModelLoader.hpp"
#include "model-runner/RunRecord.hpp"
#include "model-runner/detail/NonFinite.hpp"

namespace mr = hipdnn_integration_tests::model_runner;
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::half;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::data_objects::DataType;

namespace
{

mr::FuzzState sampleState()
{
    mr::FuzzState state;
    state.op = "sdpa_fwd";
    state.seed = 7;
    state.fingerprint = "0123456789abcdef";
    state.dataMode = mr::DataMode::NanInf;
    state.split = mr::ShardSpec{3, 1};
    state.engine = "ASM_SDPA_ENGINE";
    state.dataSeed = 5;
    state.oracle = "gpu";
    state.start = 10;
    state.end = 2010;
    state.lastFinished = 41;
    return state;
}

bool sameState(const mr::FuzzState& a, const mr::FuzzState& b)
{
    return mr::formatFuzzState(a) == mr::formatFuzzState(b);
}

int nonFiniteCount(const std::vector<float>& values)
{
    int n = 0;
    for(const float v : values)
    {
        n += std::isfinite(v) ? 0 : 1;
    }
    return n;
}

} // namespace

TEST(TestModelRunnerFuzz, CaseIDependsOnlyOnSeedAndIAndEqualsRandomGenerator)
{
    for(const char* op : {"sdpa_fwd", "pointwise", "conv_fwd", "sdpa_bwd"})
    {
        SCOPED_TRACE(op);
        const mr::Model model = mr::loadModel(mr::modelDirectory(op));
        const mr::FuzzSampler sampler(model);
        constexpr std::uint64_t SEED = 12345;
        constexpr std::uint64_t COUNT = 200;
        auto generator = mr::makeRandomGenerator(model, SEED);
        std::vector<mr::Case> forward(COUNT);
        for(std::uint64_t i = 0; i < COUNT; ++i)
        {
            ASSERT_TRUE(generator->next(forward[i]));
            ASSERT_LT(mr::firstViolatedRule(model, forward[i]), 0);
        }
        mr::Case c;
        for(std::uint64_t i = COUNT; i-- > 0;)
        {
            sampler.caseAt(SEED, i, c);
            ASSERT_EQ(c, forward[i]) << "i " << i;
        }
        sampler.caseAt(SEED + 1, 0, c);
        mr::Case other;
        bool anyDiffers = c != forward[0];
        for(std::uint64_t i = 1; i < 20 && !anyDiffers; ++i)
        {
            sampler.caseAt(SEED + 1, i, other);
            anyDiffers = other != forward[i];
        }
        EXPECT_TRUE(anyDiffers) << "another seed gives the same cases";
    }
}

TEST(TestModelRunnerFuzz, SplitParsesKOverN)
{
    const mr::ShardSpec split = mr::parseSplit("1/2");
    EXPECT_EQ(split.index, 1U);
    EXPECT_EQ(split.total, 2U);
    EXPECT_EQ(mr::splitText(split), "1/2");
    for(const char* bad : {"2/2", "0/0", "1", "a/2", "1/", "/2", "-1/2", "1/2x"})
    {
        EXPECT_THROW(mr::parseSplit(bad), std::invalid_argument) << bad;
    }
}

TEST(TestModelRunnerFuzz, DataModeNames)
{
    EXPECT_EQ(mr::parseDataMode("normal"), mr::DataMode::Normal);
    EXPECT_EQ(mr::parseDataMode("nan-inf"), mr::DataMode::NanInf);
    EXPECT_FALSE(mr::parseDataMode("nan").has_value());
    EXPECT_STREQ(mr::dataModeName(mr::DataMode::NanInf), "nan-inf");
}

TEST(TestModelRunnerFuzz, StateRoundTripsAndResumesAfterLastFinished)
{
    const mr::FuzzState state = sampleState();
    const mr::FuzzState parsed = mr::parseFuzzState(mr::formatFuzzState(state), "unit");
    EXPECT_TRUE(sameState(state, parsed));
    EXPECT_EQ(parsed.resumePosition(), 42U);

    mr::FuzzState fresh = state;
    fresh.end.reset();
    fresh.lastFinished.reset();
    const mr::FuzzState parsedFresh = mr::parseFuzzState(mr::formatFuzzState(fresh), "unit");
    EXPECT_FALSE(parsedFresh.end.has_value());
    EXPECT_FALSE(parsedFresh.lastFinished.has_value());
    EXPECT_EQ(parsedFresh.resumePosition(), 10U);
}

TEST(TestModelRunnerFuzz, StateParseRejectsBadText)
{
    const std::string good = mr::formatFuzzState(sampleState());
    EXPECT_THROW(mr::parseFuzzState(good + "extra=1\n", "unit"), std::runtime_error);
    EXPECT_THROW(mr::parseFuzzState(good + "seed=8\n", "unit"), std::runtime_error);
    EXPECT_THROW(mr::parseFuzzState(good + "no equals sign\n", "unit"), std::runtime_error);
    std::string missing = good;
    missing.erase(missing.find("engine="),
                  missing.find('\n', missing.find("engine=")) + 1 - missing.find("engine="));
    EXPECT_THROW(mr::parseFuzzState(missing, "unit"), std::runtime_error);
    std::string badNumber = good;
    badNumber.replace(badNumber.find("seed=7"), 6, "seed=x");
    EXPECT_THROW(mr::parseFuzzState(badNumber, "unit"), std::runtime_error);
    std::string badMode = good;
    badMode.replace(badMode.find("nan-inf"), 7, "other");
    EXPECT_THROW(mr::parseFuzzState(badMode, "unit"), std::runtime_error);
}

TEST(TestModelRunnerFuzz, ConflictNamesEachIdentifyingField)
{
    const mr::FuzzState saved = sampleState();
    EXPECT_EQ(mr::fuzzStateConflict(saved, saved), "");

    mr::FuzzState progress = saved;
    progress.start = 0;
    progress.end.reset();
    progress.lastFinished = 99;
    EXPECT_EQ(mr::fuzzStateConflict(saved, progress), "");

    auto conflictOf = [&](auto change) {
        mr::FuzzState run = saved;
        change(run);
        return mr::fuzzStateConflict(saved, run);
    };
    EXPECT_NE(conflictOf([](mr::FuzzState& s) { s.op = "pointwise"; }).find("op"),
              std::string::npos);
    EXPECT_NE(conflictOf([](mr::FuzzState& s) {
                  s.fingerprint = "fedcba9876543210";
              }).find("model fingerprint"),
              std::string::npos);
    EXPECT_NE(conflictOf([](mr::FuzzState& s) { s.seed = 8; }).find("seed"), std::string::npos);
    EXPECT_NE(
        conflictOf([](mr::FuzzState& s) { s.dataMode = mr::DataMode::Normal; }).find("data mode"),
        std::string::npos);
    EXPECT_NE(conflictOf([](mr::FuzzState& s) { s.split = mr::ShardSpec{3, 2}; }).find("split"),
              std::string::npos);
    EXPECT_NE(conflictOf([](mr::FuzzState& s) { s.engine = "GPU_REF"; }).find("engine"),
              std::string::npos);
    EXPECT_NE(conflictOf([](mr::FuzzState& s) { s.dataSeed = 6; }).find("data seed"),
              std::string::npos);
    EXPECT_NE(
        conflictOf([](mr::FuzzState& s) { s.nanInfOneElement = true; }).find("nan_inf_one_element"),
        std::string::npos);
    EXPECT_NE(conflictOf([](mr::FuzzState& s) { s.oracle = "cpu"; }).find("oracle"),
              std::string::npos);
}

TEST(TestModelRunnerFuzz, SaveReplacesTheStateFileAndLeavesNoTemporary)
{
    auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(), "model_runner_fuzz_state");
    const std::filesystem::path file = scratch.path() / "run.state";
    mr::FuzzState state = sampleState();
    mr::saveFuzzState(state, file);
    state.lastFinished = 44;
    mr::saveFuzzState(state, file);
    EXPECT_TRUE(sameState(mr::loadFuzzState(file), state));
    EXPECT_FALSE(std::filesystem::exists(scratch.path() / "run.state.tmp"));
    EXPECT_THROW(mr::loadFuzzState(scratch.path() / "absent.state"), std::runtime_error);
    EXPECT_EQ(mr::defaultFuzzStatePath(
                  "conv_fwd", "MIOPEN_ENGINE", mr::DataMode::Normal, 3, mr::ShardSpec{2, 1})
                  .string(),
              "mr-fuzz-conv_fwd-MIOPEN_ENGINE-normal-s3-1of2.state");
    EXPECT_EQ(mr::defaultFuzzStatePath("sdpa_fwd",
                                       "hipkernel:Gfx942AttentionDense",
                                       mr::DataMode::NanInf,
                                       7,
                                       mr::ShardSpec{1, 0})
                  .string(),
              "mr-fuzz-sdpa_fwd-hipkernel_Gfx942AttentionDense-nan-inf-s7-0of1.state");
}

TEST(TestModelRunnerFuzz, TrimDropsRecordsPastTheStateAndAPartialLine)
{
    auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(), "model_runner_fuzz_trim");
    const std::filesystem::path file = scratch.path() / "records.jsonl";
    const std::string header = R"({"fuzz_header":"1","start":"0"})"
                               "\n";
    const std::string case0 = R"({"op":"x","key":"a","i":0,"wall_ms":1.0})"
                              "\n";
    const std::string case1 = R"({"op":"x","key":"b","i":11,"wall_ms":1.0})"
                              "\n";
    const std::string case2 = R"({"op":"x","key":"c","i":12,"wall_ms":1.0})"
                              "\n";
    const auto write = [&](const std::string& text) {
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out << text;
    };
    const auto read = [&]() {
        std::ifstream in(file, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    write(header + case0 + case1 + case2 + R"({"op":"x","ke)");
    EXPECT_EQ(mr::trimFuzzRecords(file, 11), 2U);
    EXPECT_EQ(read(), header + case0 + case1);
    EXPECT_EQ(mr::trimFuzzRecords(file, 11), 0U);
    EXPECT_EQ(mr::trimFuzzRecords(file, std::nullopt), 2U);
    EXPECT_EQ(read(), header);
    EXPECT_EQ(mr::trimFuzzRecords(scratch.path() / "absent.jsonl", 3), 0U);
}

TEST(TestModelRunnerFuzz, TrimHandlesInterleavedStartedAndFinishedLinesCorrectly)
{
    auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(),
        "model_runner_fuzz_trim_started");
    const std::filesystem::path file = scratch.path() / "records.jsonl";
    const auto write = [&](const std::string& text) {
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out << text;
    };
    const auto read = [&]() {
        std::ifstream in(file, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };

    const auto finishedLine = [](std::uint64_t position, const std::string& key) {
        mr::CaseRecord record;
        record.op = "x";
        record.key = key;
        record.position = position;
        record.verdict = "PASS";
        return mr::toJsonLine(record) + "\n";
    };
    const auto startedLine = [](std::uint64_t position, const std::string& key) {
        return mr::startedJsonLine(position, key, "") + "\n";
    };

    const std::string header = R"({"fuzz_header":"1","start":"0"})"
                               "\n";
    const std::string started0 = startedLine(0, "a");
    const std::string case0 = finishedLine(0, "a");
    const std::string started1 = startedLine(11, "b");
    const std::string case1 = finishedLine(11, "b");
    const std::string started2 = startedLine(12, "c");
    const std::string case2 = finishedLine(12, "c");

    write(header + started0 + case0 + started1 + case1 + started2 + case2);
    EXPECT_EQ(mr::trimFuzzRecords(file, 11), 2U);
    EXPECT_EQ(read(), header + started0 + case0 + started1 + case1);
    EXPECT_EQ(mr::trimFuzzRecords(file, 11), 0U);
    EXPECT_EQ(mr::trimFuzzRecords(file, std::nullopt), 4U);
    EXPECT_EQ(read(), header);
}

TEST(TestModelRunnerFuzz, InjectWritesOneToThreeNonFiniteValuesDeterministically)
{
    for(std::uint64_t seed = 0; seed < 20; ++seed)
    {
        Tensor<float> a({2, 3, 4});
        Tensor<float> b({2, 3, 4});
        a.fillTensorWithValue(0.5f);
        b.fillTensorWithValue(0.5f);
        mr::SplitMix64 rngA(seed);
        mr::SplitMix64 rngB(seed);
        const std::size_t writes = mr::detail::injectNonFinite(a, DataType::FLOAT, rngA);
        mr::detail::injectNonFinite(b, DataType::FLOAT, rngB);
        EXPECT_GE(writes, 1U);
        EXPECT_LE(writes, 3U);
        const auto* pa = static_cast<const float*>(a.rawHostData());
        const auto* pb = static_cast<const float*>(b.rawHostData());
        std::vector<float> values(pa, pa + a.elementSpace());
        const int n = nonFiniteCount(values);
        EXPECT_GE(n, 1);
        EXPECT_LE(static_cast<std::size_t>(n), writes);
        EXPECT_EQ(std::memcmp(pa, pb, a.elementSpace() * sizeof(float)), 0);
    }
    EXPECT_FALSE(mr::detail::holdsNonFinite(DataType::INT32));
    EXPECT_TRUE(mr::detail::holdsNonFinite(DataType::BFLOAT16));
    Tensor<std::int32_t> ints({4});
    mr::SplitMix64 rng(1);
    EXPECT_THROW(mr::detail::injectNonFinite(ints, DataType::INT32, rng), std::invalid_argument);
    Tensor<float> scalar({1, 1, 1});
    scalar.fillTensorWithValue(0.5f);
    EXPECT_EQ(mr::detail::injectNonFinite(scalar, DataType::FLOAT, rng), 0U);
    EXPECT_EQ(*static_cast<const float*>(scalar.rawHostData()), 0.5f);
}

TEST(TestModelRunnerFuzz, OneElementSwitchWritesOneNonFiniteValue)
{
    for(std::uint64_t seed = 0; seed < 20; ++seed)
    {
        Tensor<float> scalar({1, 1, 1});
        scalar.fillTensorWithValue(0.5f);
        mr::SplitMix64 rng(seed);
        mr::SplitMix64 oneElementRng(seed + 100);
        EXPECT_EQ(mr::detail::injectNonFinite(scalar, DataType::FLOAT, rng, &oneElementRng), 1U);
        EXPECT_FALSE(std::isfinite(*static_cast<const float*>(scalar.rawHostData())));
        EXPECT_EQ(rng.next(), mr::SplitMix64(seed).next());

        Tensor<bfloat16> scale({1});
        scale.fillTensorWithValue(0.5f);
        EXPECT_EQ(mr::detail::injectNonFinite(scale, DataType::BFLOAT16, rng, &oneElementRng), 1U);
        std::uint16_t bits = 0;
        std::memcpy(&bits, scale.rawHostData(), sizeof(bits));
        EXPECT_EQ(bits & 0x7f80U, 0x7f80U);

        Tensor<float> untouched({1});
        untouched.fillTensorWithValue(0.5f);
        EXPECT_EQ(mr::detail::injectNonFinite(untouched, DataType::FLOAT, rng, nullptr), 0U);
        EXPECT_EQ(*static_cast<const float*>(untouched.rawHostData()), 0.5f);
    }
}

TEST(TestModelRunnerFuzz, OneElementSwitchLeavesLargerTensorsUnchanged)
{
    for(std::uint64_t seed = 0; seed < 20; ++seed)
    {
        Tensor<float> without({2, 3, 4});
        Tensor<float> with({2, 3, 4});
        without.fillTensorWithValue(0.5f);
        with.fillTensorWithValue(0.5f);
        mr::SplitMix64 rngWithout(seed);
        mr::SplitMix64 rngWith(seed);
        mr::SplitMix64 oneElementRng(seed + 100);
        const std::size_t writesWithout
            = mr::detail::injectNonFinite(without, DataType::FLOAT, rngWithout);
        const std::size_t writesWith
            = mr::detail::injectNonFinite(with, DataType::FLOAT, rngWith, &oneElementRng);
        EXPECT_EQ(writesWith, writesWithout);
        EXPECT_EQ(std::memcmp(without.rawHostData(),
                              with.rawHostData(),
                              without.elementSpace() * sizeof(float)),
                  0);
        EXPECT_EQ(oneElementRng.next(), mr::SplitMix64(seed + 100).next());
    }
}

TEST(TestModelRunnerFuzz, UnwrittenMarkerMatchesOnlyItself)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Tensor<float> engine({4});
    Tensor<float> reference({4});
    mr::detail::fillUnwrittenMarker(engine, DataType::FLOAT);
    mr::detail::fillUnwrittenMarker(reference, DataType::FLOAT);
    auto* pe = static_cast<float*>(engine.rawHostData());
    auto* pr = static_cast<float*>(reference.rawHostData());
    EXPECT_TRUE(std::isnan(pe[0]));
    pe[1] = nan;
    pr[1] = nan;
    pr[2] = nan;
    pr[3] = 1.0f;
    const mr::detail::NonFiniteMatch match
        = mr::detail::zeroMatchingNonFinite(engine, reference, DataType::FLOAT);
    EXPECT_EQ(match.zeroed, 2U);
    EXPECT_EQ(match.disagreements, 2U);
    EXPECT_EQ(match.first, "storage element 2: engine unwritten, reference NaN");

    for(const DataType type : {DataType::HALF, DataType::BFLOAT16})
    {
        Tensor<half> written({2});
        Tensor<half> unwritten({2});
        mr::detail::fillUnwrittenMarker(unwritten, type);
        const std::vector<std::uint16_t> computedNan = {0x7fc0, 0x7fc0};
        written.fillWithData(computedNan.data(), computedNan.size() * sizeof(std::uint16_t));
        EXPECT_EQ(mr::detail::zeroMatchingNonFinite(unwritten, written, type).disagreements, 2U);
    }
}

TEST(TestModelRunnerFuzz, ZeroMatchingNonFiniteKeepsDisagreementsForTheComparison)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    Tensor<float> engine({6});
    Tensor<float> reference({6});
    const std::vector<float> e = {nan, inf, -inf, nan, 1.0f, inf};
    const std::vector<float> r = {nan, inf, -inf, inf, 1.0f, 2.0f};
    engine.fillWithData(e.data(), e.size() * sizeof(float));
    reference.fillWithData(r.data(), r.size() * sizeof(float));
    const mr::detail::NonFiniteMatch match
        = mr::detail::zeroMatchingNonFinite(engine, reference, DataType::FLOAT);
    EXPECT_EQ(match.zeroed, 3U);
    EXPECT_EQ(match.disagreements, 2U);
    EXPECT_EQ(match.first, "storage element 3: engine NaN, reference +inf");
    const auto* pe = static_cast<const float*>(engine.rawHostData());
    const auto* pr = static_cast<const float*>(reference.rawHostData());
    for(int i = 0; i < 3; ++i)
    {
        EXPECT_EQ(pe[i], 0.0f);
        EXPECT_EQ(pr[i], 0.0f);
    }
    EXPECT_TRUE(std::isnan(pe[3]));
    EXPECT_TRUE(std::isinf(pr[3]));
    EXPECT_EQ(pe[4], 1.0f);
    EXPECT_TRUE(std::isinf(pe[5]));
    EXPECT_EQ(pr[5], 2.0f);
}

TEST(TestModelRunnerFuzz, SixteenBitFormatsUseTheirOwnExponentBits)
{
    // As half, all four are non-finite. As bfloat16, only 0xff80 (-inf) and 0x7fc0 (NaN) are.
    const std::vector<std::uint16_t> bits = {0x7e01, 0x7c00, 0xff80, 0x7fc0};
    Tensor<half> halfEngine({4});
    Tensor<half> halfReference({4});
    halfEngine.fillWithData(bits.data(), bits.size() * sizeof(std::uint16_t));
    halfReference.fillWithData(bits.data(), bits.size() * sizeof(std::uint16_t));
    const mr::detail::NonFiniteMatch halfMatch
        = mr::detail::zeroMatchingNonFinite(halfEngine, halfReference, DataType::HALF);
    EXPECT_EQ(halfMatch.zeroed, 4U);
    EXPECT_EQ(halfMatch.disagreements, 0U);

    Tensor<bfloat16> engine({4});
    Tensor<bfloat16> reference({4});
    engine.fillWithData(bits.data(), bits.size() * sizeof(std::uint16_t));
    reference.fillWithData(bits.data(), bits.size() * sizeof(std::uint16_t));
    EXPECT_EQ(mr::detail::zeroMatchingNonFinite(engine, reference, DataType::BFLOAT16).zeroed, 2U);
    std::uint16_t kept = 0;
    std::memcpy(&kept, static_cast<const unsigned char*>(engine.rawHostData()) + 2, 2);
    EXPECT_EQ(kept, 0x7c00);

    Tensor<bfloat16> target({8});
    target.fillTensorWithValue(0.0f);
    mr::SplitMix64 rng(3);
    const std::size_t writes = mr::detail::injectNonFinite(target, DataType::BFLOAT16, rng);
    int nonFinite = 0;
    std::vector<std::uint16_t> p(8);
    std::memcpy(p.data(), target.rawHostData(), p.size() * sizeof(std::uint16_t));
    for(const std::uint16_t value : p)
    {
        nonFinite += (value & 0x7f80U) == 0x7f80U ? 1 : 0;
        EXPECT_TRUE(value == 0 || (value & 0x7f80U) == 0x7f80U) << std::hex << value;
    }
    EXPECT_GE(nonFinite, 1);
    EXPECT_LE(static_cast<std::size_t>(nonFinite), writes);
}
