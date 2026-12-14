// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// How the bundle harness grades the outputs of an SDPA backward graph: the selection in
// IntegrationBundleVerificationHarness::compareAgainst() between the dynamic tolerance, a settings
// row and the per-op default, and where the dynamic tolerance gets the maximum of the reference.
//
// A failing comparison prints the atol and rtol it graded with, so the tests read the tolerance
// the harness handed to the comparison from that report. The reference writes a constant per output
// and the engine writes 0, or the value a test gives for an output, so a comparison fails and names
// its tolerance whenever the engine value is outside it.
// The band function is covered in TestSdpaBwdDynamicTolerance.cpp: the tests here take the band
// of the library table from it and check which maximum and which type the harness gave it.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/json/Graph.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "BundleFixtureFiles.hpp"
#include "HarnessTestSupport.hpp"
#include "SdpaBwdGraphTestUtils.hpp"
#include "harness/TestConfig.hpp"
#include "harness/TestSettings.hpp"
#include "harness/VariantPack.hpp"
#include "harness/bundle/IntegrationBundleVerificationHarness.hpp"
#include "harness/bundle/IntegrationTestBundle.hpp"
#include "harness/tolerance/SdpaBwdDynamicTolerance.hpp"

// NOLINTBEGIN(readability-identifier-naming)

namespace tol = hipdnn_integration_tests::tolerance;
namespace support = hipdnn_integration_tests::bundle::testing_support;
namespace fixtures = hipdnn_integration_tests::bundle::fixtures;
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::half;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_integration_tests::TestSettings;
using hipdnn_integration_tests::VariantPack;
using hipdnn_integration_tests::VerificationMode;
using hipdnn_integration_tests::bundle::IntegrationBundleVerificationHarness;
using hipdnn_integration_tests::bundle::IntegrationTestBundle;
using hipdnn_integration_tests::testing_support::makeRawSdpaBwdGraph;
using hipdnn_integration_tests::testing_support::RawBwdSpec;
using hipdnn_test_sdk::utilities::claimScratchDirectory;
using tol::SdpaBwdGradient;

namespace
{

// The output uids of the graph that makeRawSdpaBwdGraph builds, and the element counts of its
// default dims (2 heads, 5 query rows, 9 key rows, head size 8, a bias of 5 x 9).
constexpr int64_t DQ_UID = 7;
constexpr int64_t DK_UID = 8;
constexpr int64_t DV_UID = 9;
constexpr int64_t DBIAS_UID = 11;
constexpr size_t DQ_ELEMS = 80;
constexpr size_t DKV_ELEMS = 144;
constexpr size_t DBIAS_ELEMS = 45;

// The outputs of the second node of a graph built with extraNode.
constexpr int64_t DQ2_UID = 27;
constexpr int64_t DK2_UID = 28;
constexpr int64_t DV2_UID = 29;

// The reference values of the four outputs of one graph. Each is far from the engine's 0, and
// each gives a different maximum.
constexpr float REF_DQ = 1024.0f;
constexpr float REF_DK = 256.0f;
constexpr float REF_DV = 64.0f;
constexpr float REF_DBIAS = 16.0f;

struct Output
{
    int64_t uid;
    size_t elements;
    DataType type;
    float reference;
};

double pow2(int exponent)
{
    return std::ldexp(1.0, exponent);
}

void writeConstant(void* destination, size_t count, DataType type, float value)
{
    switch(type)
    {
    case DataType::FLOAT:
        std::fill_n(static_cast<float*>(destination), count, value);
        break;
    case DataType::HALF:
        std::fill_n(static_cast<half*>(destination), count, static_cast<half>(value));
        break;
    case DataType::BFLOAT16:
        std::fill_n(static_cast<bfloat16*>(destination), count, static_cast<bfloat16>(value));
        break;
    default:
        throw std::invalid_argument("writeConstant: type without a writer");
    }
}

// The four gradients of a single-node graph, each in the type the spec gives it.
std::vector<Output> gradientOutputs(const RawBwdSpec& spec, float refDbias = REF_DBIAS)
{
    return {{DQ_UID, DQ_ELEMS, spec.io, REF_DQ},
            {DK_UID, DKV_ELEMS, spec.io, REF_DK},
            {DV_UID, DKV_ELEMS, spec.io, REF_DV},
            {DBIAS_UID, DBIAS_ELEMS, spec.dBiasType.value_or(spec.io), refDbias}};
}

// The band of the library table for an output whose reference has this maximum.
tol::SdpaBwdBand libraryBand(SdpaBwdGradient gradient, DataType type, float maxAbs)
{
    return tol::sdpaBwdOutputBand(
               gradient, type, static_cast<double>(maxAbs), tol::librarySdpaBwdConstants().value())
        .value();
}

// 2 * the machine epsilon of the type, written out here.
double relativeToleranceOf(DataType type)
{
    switch(type)
    {
    case DataType::BFLOAT16:
        return pow2(-6);
    case DataType::HALF:
        return pow2(-9);
    case DataType::FLOAT:
        return pow2(-22);
    default:
        throw std::invalid_argument("relativeToleranceOf: type without a rule");
    }
}

// The per-op default of the type: 1e-2 for half and bfloat16, 1e-5 for float.
double flatDefaultOf(DataType type)
{
    return type == DataType::FLOAT ? 1e-5 : 1e-2;
}

struct Tolerance
{
    double atol;
    double rtol;
};

// What a comparison reported.
struct Graded
{
    bool failed = false;
    std::string messages;

    // The atol and rtol of the failure report of the output with this uid.
    std::optional<Tolerance> reportedToleranceOf(int64_t uid) const
    {
        const std::regex pattern(
            R"(Tensor: [^\n]*\(UID )" + std::to_string(uid)
            + R"(, output\)\n[^\n]*\n  Tolerance: atol=([^ ]+) rtol=([^\s]+))");
        std::smatch match;
        if(!std::regex_search(messages, match, pattern))
        {
            return std::nullopt;
        }
        return Tolerance{std::stod(match[1].str()), std::stod(match[2].str())};
    }
};

// The report prints a float with six digits.
void expectReported(const Graded& graded, int64_t uid, double atol, double rtol)
{
    SCOPED_TRACE(::testing::Message() << "output uid " << uid);
    const auto reported = graded.reportedToleranceOf(uid);
    ASSERT_TRUE(reported.has_value()) << graded.messages;
    EXPECT_NEAR(reported->atol, atol, 1e-4 * atol);
    EXPECT_NEAR(reported->rtol, rtol, 1e-4 * rtol);
}

class TestSdpaBwdToleranceGradingFixture : public ::testing::Test
{
protected:
    std::optional<hipdnn_test_sdk::utilities::ScopedDirectory> _scopedDir;
    std::filesystem::path _tempDir;
    support::HarnessMocks _mocks;
    int _bundleCount = 0;
    std::optional<TestSettings> _settings;
    const TestSettings* _policySettings = nullptr;

    void SetUp() override
    {
        support::ensureTestConfigInitialized();
        _scopedDir.emplace(claimScratchDirectory("sdpabwdtol"));
        _tempDir = _scopedDir->path();
    }

    // Grades with the settings rows of this text, which the harness policy carries.
    void useTomlSettings(const std::string& toml)
    {
        const auto path = _tempDir / "settings.toml";
        std::ofstream(path) << toml;
        _settings.emplace(path);
        _policySettings = &*_settings;
    }

    static nlohmann::json plainMetadata()
    {
        return nlohmann::json::parse(R"({"format_version": 1, "operation": "SdpaBwd"})");
    }

    std::shared_ptr<IntegrationTestBundle> loadBundle(const RawBwdSpec& spec,
                                                      const nlohmann::json& metadata)
    {
        const std::string name = "sdpa_bwd_tol_" + std::to_string(_bundleCount++);
        const auto dir = _tempDir / name;
        std::filesystem::create_directories(dir);
        const auto builder = makeRawSdpaBwdGraph(spec);
        nlohmann::json graphJson;
        hipdnn_flatbuffers_sdk::data_objects::to_json(
            graphJson, *hipdnn_flatbuffers_sdk::data_objects::GetGraph(builder.GetBufferPointer()));
        std::ofstream(dir / (name + ".json")) << graphJson.dump();
        std::ofstream(dir / (name + ".meta.json")) << metadata.dump();
        return fixtures::loadWrittenBundle(dir, name);
    }

    // Runs the bundle with an engine that writes 0 to every output, or the value given for the
    // uid, and a reference that writes the constant of each output.
    Graded grade(const RawBwdSpec& spec,
                 const std::vector<Output>& outputs,
                 const nlohmann::json& metadata,
                 const std::map<int64_t, float>& engineValues = {})
    {
        using ::testing::_;
        support::engineWrites(
            _mocks.engineRunner,
            [outputs, engineValues](VariantPack& pack, float value) {
                for(const auto& output : outputs)
                {
                    const auto given = engineValues.find(output.uid);
                    writeConstant(pack.at(output.uid),
                                  output.elements,
                                  output.type,
                                  given != engineValues.end() ? given->second : value);
                }
            },
            0.0f);
        for(auto* reference : {&_mocks.cpuReference, &_mocks.gpuReference})
        {
            ON_CALL(*reference, execute(_, _, _))
                .WillByDefault([outputs](void*, size_t, const VariantPack& pack) {
                    // The forward that derives O and stats from Q, K and V calls the same
                    // reference with a pack that holds no gradient.
                    for(const auto& output : outputs)
                    {
                        if(pack.count(output.uid) != 0)
                        {
                            writeConstant(pack.at(output.uid),
                                          output.elements,
                                          output.type,
                                          output.reference);
                        }
                    }
                });
        }

        auto policy = support::hostPolicy(VerificationMode::AUTO);
        policy.testSettings = _policySettings;
        IntegrationBundleVerificationHarness harness(_mocks.dependencies(std::move(policy)));
        harness.setBundle(loadBundle(spec, metadata), "sdpa-bwd-tolerance-test-bundle");

        ::testing::TestPartResultArray results;
        support::driveHarness(harness, &results);
        return Graded{support::anyFailed(results), support::allMessages(results)};
    }

    Graded grade(const RawBwdSpec& spec, const std::vector<Output>& outputs)
    {
        return grade(spec, outputs, plainMetadata());
    }

    // Expects the band of the library table, from the reference maximum of each output, on all
    // four gradients of `spec`.
    static void expectLibraryBands(const Graded& graded, const RawBwdSpec& spec, float refDbias)
    {
        ASSERT_TRUE(graded.failed) << graded.messages;
        const DataType dbiasType = spec.dBiasType.value_or(spec.io);
        const auto dq = libraryBand(SdpaBwdGradient::DQ, spec.io, REF_DQ);
        const auto dk = libraryBand(SdpaBwdGradient::DK, spec.io, REF_DK);
        const auto dv = libraryBand(SdpaBwdGradient::DV, spec.io, REF_DV);
        const auto dbias = libraryBand(SdpaBwdGradient::DBIAS, dbiasType, refDbias);
        expectReported(graded, DQ_UID, dq.atol, relativeToleranceOf(spec.io));
        expectReported(graded, DK_UID, dk.atol, relativeToleranceOf(spec.io));
        expectReported(graded, DV_UID, dv.atol, relativeToleranceOf(spec.io));
        expectReported(graded, DBIAS_UID, dbias.atol, relativeToleranceOf(dbiasType));
    }
};

} // namespace

// The maximum comes from the reference output of the graded tensor: each output has its own
// maximum, and the engine's output (all zero) does not give it.
TEST_F(TestSdpaBwdToleranceGradingFixture, EachOutputIsGradedWithTheMaximumOfItsOwnReference)
{
    if(!tol::librarySdpaBwdConstants().has_value())
    {
        GTEST_SKIP() << "the dynamic rule has no constants";
    }
    for(const DataType type : {DataType::BFLOAT16, DataType::HALF, DataType::FLOAT})
    {
        SCOPED_TRACE(hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(type));
        RawBwdSpec spec;
        spec.io = type;
        expectLibraryBands(grade(spec, gradientOutputs(spec)), spec, REF_DBIAS);
    }
}

// The element type that reads the maximum is the type of the output, not the type of the graph:
// a bfloat16 graph with a float dBias reads dBias as float.
TEST_F(TestSdpaBwdToleranceGradingFixture, AnOutputOfAnotherTypeIsReadAndGradedInItsOwnType)
{
    if(!tol::librarySdpaBwdConstants().has_value())
    {
        GTEST_SKIP() << "the dynamic rule has no constants";
    }
    RawBwdSpec spec;
    spec.io = DataType::BFLOAT16;
    spec.dBiasType = DataType::FLOAT;
    // The low half of the bits of 0.1f is not zero, so a read as bfloat16 gives another maximum.
    constexpr float REF_FLOAT_DBIAS = 0.1f;
    expectLibraryBands(grade(spec, gradientOutputs(spec, REF_FLOAT_DBIAS)), spec, REF_FLOAT_DBIAS);
}

// A settings row that matches the test replaces the dynamic band whole.
TEST_F(TestSdpaBwdToleranceGradingFixture, ClassRowReplacesTheDynamicBand)
{
    useTomlSettings(R"([meta]
version = 1

[[tolerance_overrides]]
filters = ["TestSdpaBwdToleranceGradingFixture.ClassRow*"]
atol = 0.5
rtol = 0.25
)");
    const RawBwdSpec spec;
    const auto graded = grade(spec, gradientOutputs(spec));
    ASSERT_TRUE(graded.failed) << graded.messages;
    for(const int64_t uid : {DQ_UID, DK_UID, DV_UID, DBIAS_UID})
    {
        expectReported(graded, uid, 0.5, 0.25);
    }
}

// A graph of two SDPA backward nodes has the per-op default on every output.
TEST_F(TestSdpaBwdToleranceGradingFixture, TwoNodeGraphKeepsTheFlatDefault)
{
    for(const DataType type : {DataType::BFLOAT16, DataType::HALF, DataType::FLOAT})
    {
        SCOPED_TRACE(hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(type));
        RawBwdSpec spec;
        spec.io = type;
        spec.extraNode = true;
        auto outputs = gradientOutputs(spec);
        outputs.push_back({DQ2_UID, DQ_ELEMS, type, REF_DQ});
        outputs.push_back({DK2_UID, DKV_ELEMS, type, REF_DK});
        outputs.push_back({DV2_UID, DKV_ELEMS, type, REF_DV});
        const auto graded = grade(spec, outputs);
        ASSERT_TRUE(graded.failed) << graded.messages;
        for(const auto& output : outputs)
        {
            expectReported(graded, output.uid, flatDefaultOf(type), flatDefaultOf(type));
        }
    }
}

// The per-op default of an output is the default of the type of that output: a graph of float
// gradients with a bfloat16 dBias grades dBias with the bfloat16 default and the other outputs
// with the float default. The second node makes the dynamic rule refuse the graph. The reference
// is 0 everywhere, so an engine value is the whole difference.
TEST_F(TestSdpaBwdToleranceGradingFixture, FlatDefaultIsTakenFromTheTypeOfEachOutput)
{
    RawBwdSpec spec;
    spec.io = DataType::FLOAT;
    spec.dBiasType = DataType::BFLOAT16;
    spec.extraNode = true;
    auto outputs = gradientOutputs(spec);
    outputs.push_back({DQ2_UID, DQ_ELEMS, DataType::FLOAT, 0.0f});
    outputs.push_back({DK2_UID, DKV_ELEMS, DataType::FLOAT, 0.0f});
    outputs.push_back({DV2_UID, DKV_ELEMS, DataType::FLOAT, 0.0f});
    for(auto& output : outputs)
    {
        output.reference = 0.0f;
    }

    // The float outputs fail at 2e-5 and pass at 5e-6; the bfloat16 dBias passes at 5e-3.
    const auto floatFails = grade(
        spec,
        outputs,
        plainMetadata(),
        {{DQ_UID, 2e-5f}, {DK_UID, 5e-6f}, {DV_UID, 2e-5f}, {DBIAS_UID, 5e-3f}, {DQ2_UID, 5e-6f}});
    ASSERT_TRUE(floatFails.failed) << floatFails.messages;
    expectReported(floatFails, DQ_UID, 1e-5, 1e-5);
    expectReported(floatFails, DV_UID, 1e-5, 1e-5);
    EXPECT_FALSE(floatFails.reportedToleranceOf(DK_UID).has_value()) << floatFails.messages;
    EXPECT_FALSE(floatFails.reportedToleranceOf(DBIAS_UID).has_value()) << floatFails.messages;
    EXPECT_FALSE(floatFails.reportedToleranceOf(DQ2_UID).has_value()) << floatFails.messages;

    // The bfloat16 dBias fails at 2e-2 while the float outputs pass at 5e-6.
    const auto bfloatFails = grade(
        spec,
        outputs,
        plainMetadata(),
        {{DQ_UID, 5e-6f}, {DK_UID, 5e-6f}, {DV_UID, 5e-6f}, {DBIAS_UID, 2e-2f}, {DQ2_UID, 5e-6f}});
    ASSERT_TRUE(bfloatFails.failed) << bfloatFails.messages;
    expectReported(bfloatFails, DBIAS_UID, 1e-2, 1e-2);
    for(const int64_t uid : {DQ_UID, DK_UID, DV_UID, DQ2_UID})
    {
        EXPECT_FALSE(bfloatFails.reportedToleranceOf(uid).has_value()) << bfloatFails.messages;
    }
}

// An output with live rows has the per-op default while another output of the same graph has the
// dynamic band.
TEST_F(TestSdpaBwdToleranceGradingFixture, LiveRowOutputKeepsTheFlatDefault)
{
    if(!tol::librarySdpaBwdConstants().has_value())
    {
        GTEST_SKIP() << "the dynamic rule has no constants";
    }
    RawBwdSpec spec;
    spec.io = DataType::BFLOAT16;
    spec.paddingMask = true;
    spec.seqLenDims = std::vector<int64_t>{1};
    // dQ [1, 2, 5, 8] has live rows 0 to 2 on axis 2, the length of its one batch from SeqLenQ.
    const auto metadata = nlohmann::json::parse(R"({
        "format_version": 2, "operation": "SdpaBwd", "seed": 7,
        "inputs": {"15": {"kind": "values", "values": [3], "repeat": false},
                   "16": {"kind": "values", "values": [9], "repeat": false}},
        "live_rows": [{"uid": 7, "axis": 2, "lengths": 15}]})");
    const auto graded = grade(spec, gradientOutputs(spec), metadata);
    ASSERT_TRUE(graded.failed) << graded.messages;
    expectReported(
        graded, DQ_UID, flatDefaultOf(DataType::BFLOAT16), flatDefaultOf(DataType::BFLOAT16));
    const auto dk = libraryBand(SdpaBwdGradient::DK, DataType::BFLOAT16, REF_DK);
    expectReported(graded, DK_UID, dk.atol, relativeToleranceOf(DataType::BFLOAT16));
}

// NOLINTEND(readability-identifier-naming)
