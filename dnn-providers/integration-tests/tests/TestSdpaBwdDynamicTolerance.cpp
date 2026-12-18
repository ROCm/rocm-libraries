// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/RaggedTensor.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

#include "SdpaBwdGraphTestUtils.hpp"
#include "harness/ValidationSite.hpp"
#include "harness/tolerance/SdpaBwdDynamicTolerance.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
namespace tol = hipdnn_integration_tests::tolerance;
namespace fb = hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::half;
using hipdnn_data_sdk::utilities::RaggedTensor;
using hipdnn_data_sdk::utilities::SDPA_SEQ_AXIS;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_integration_tests::ValidationSite;
using hipdnn_integration_tests::testing_support::makeRawSdpaBwdGraph;
using hipdnn_integration_tests::testing_support::RawBwdSpec;
using tol::SdpaBwdGradient;

namespace
{

// Output uids of the graph that makeRawSdpaBwdGraph builds.
constexpr int64_t DQ_UID = 7;
constexpr int64_t DK_UID = 8;
constexpr int64_t DBIAS_UID = 11;

double pow2(int exponent)
{
    return std::ldexp(1.0, exponent);
}

// Not the library numbers. The floors are small enough that lambda * eps * M is above the floor at
// M = 1 for every gradient and type.
tol::SdpaBwdConstants syntheticConstants()
{
    tol::SdpaBwdConstants constants;
    constants.bfloat16 = {1.0, 2.0, 3.0, 4.0, pow2(-13)};
    constants.half = {5.0, 6.0, 7.0, 8.0, pow2(-17)};
    constants.floatType = {9.0, 10.0, 11.0, 12.0, pow2(-30)};
    return constants;
}

std::optional<tol::SdpaBwdBand> bandOf(SdpaBwdGradient gradient, DataType type, double maxAbs)
{
    return tol::sdpaBwdOutputBand(gradient, type, maxAbs, syntheticConstants());
}

void expectBand(SdpaBwdGradient gradient,
                DataType type,
                double maxAbs,
                double expectedAtol,
                double expectedRtol)
{
    const auto band = bandOf(gradient, type, maxAbs);
    ASSERT_TRUE(band.has_value());
    EXPECT_EQ(band->atol, expectedAtol);
    EXPECT_EQ(band->rtol, expectedRtol);
}

// A lookup that answers the given values by uid and records the uids it was asked for.
struct RecordingLookup
{
    std::vector<std::pair<int64_t, double>> answers;
    std::vector<int64_t> asked;

    tol::MaxAbsLookup lookup()
    {
        return [this](int64_t uid) -> std::optional<double> {
            asked.push_back(uid);
            for(const auto& [answerUid, value] : answers)
            {
                if(answerUid == uid)
                {
                    return value;
                }
            }
            return std::nullopt;
        };
    }
};

template <typename T>
void fillWhole(Tensor<T>& tensor, float value)
{
    auto* host = tensor.memory().hostData();
    for(size_t i = 0; i < tensor.memory().count(); ++i)
    {
        host[i] = static_cast<T>(value);
    }
}

} // namespace

// The factor 2 of rtol and the epsilon of each type.
TEST(TestSdpaBwdDynamicTolerance, EpsilonAndRelativeFactor)
{
    expectBand(SdpaBwdGradient::DQ, DataType::BFLOAT16, 4.0, pow2(-5), pow2(-6));
    expectBand(SdpaBwdGradient::DK, DataType::HALF, 0.5, std::ldexp(3.0, -10), pow2(-9));
    expectBand(SdpaBwdGradient::DV, DataType::FLOAT, 1.0, std::ldexp(11.0, -23), pow2(-22));
}

// Each gradient reads its own lambda.
TEST(TestSdpaBwdDynamicTolerance, EachGradientUsesItsOwnLambda)
{
    expectBand(SdpaBwdGradient::DQ, DataType::BFLOAT16, 1.0, std::ldexp(1.0, -7), pow2(-6));
    expectBand(SdpaBwdGradient::DK, DataType::BFLOAT16, 1.0, std::ldexp(2.0, -7), pow2(-6));
    expectBand(SdpaBwdGradient::DV, DataType::BFLOAT16, 1.0, std::ldexp(3.0, -7), pow2(-6));
    expectBand(SdpaBwdGradient::DBIAS, DataType::BFLOAT16, 1.0, std::ldexp(4.0, -7), pow2(-6));
}

// Each type reads its own row of the table and its own epsilon.
TEST(TestSdpaBwdDynamicTolerance, EachTypeUsesItsOwnConstants)
{
    expectBand(SdpaBwdGradient::DQ, DataType::BFLOAT16, 1.0, std::ldexp(1.0, -7), pow2(-6));
    expectBand(SdpaBwdGradient::DQ, DataType::HALF, 1.0, std::ldexp(5.0, -10), pow2(-9));
    expectBand(SdpaBwdGradient::DQ, DataType::FLOAT, 1.0, std::ldexp(9.0, -23), pow2(-22));
}

// The allowance is the larger of the two terms; the floor does not add to the lambda term.
TEST(TestSdpaBwdDynamicTolerance, FloorAndLambdaTermAreCombinedByMax)
{
    // The crossover of bf16 dQ is M = 2^-6.
    expectBand(SdpaBwdGradient::DQ, DataType::BFLOAT16, 0.0, pow2(-13), pow2(-6));
    expectBand(SdpaBwdGradient::DQ, DataType::BFLOAT16, pow2(-7), pow2(-13), pow2(-6));
    expectBand(SdpaBwdGradient::DQ, DataType::BFLOAT16, pow2(-6), pow2(-13), pow2(-6));
    expectBand(SdpaBwdGradient::DQ, DataType::BFLOAT16, pow2(-5), pow2(-12), pow2(-6));

    expectBand(SdpaBwdGradient::DQ, DataType::HALF, 0.0, pow2(-17), pow2(-9));
    expectBand(SdpaBwdGradient::DQ, DataType::FLOAT, 0.0, pow2(-30), pow2(-22));
}

// A reference maximum that is not a finite non-negative number, or a band that does not fit a
// float, gives no band.
TEST(TestSdpaBwdDynamicTolerance, UnusableMaximumGivesNoBand)
{
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    const auto inf = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(bandOf(SdpaBwdGradient::DQ, DataType::BFLOAT16, nan).has_value());
    EXPECT_FALSE(bandOf(SdpaBwdGradient::DQ, DataType::BFLOAT16, inf).has_value());
    EXPECT_FALSE(bandOf(SdpaBwdGradient::DQ, DataType::BFLOAT16, -1.0).has_value());
    EXPECT_FALSE(bandOf(SdpaBwdGradient::DQ, DataType::BFLOAT16, 1e300).has_value());
    EXPECT_TRUE(bandOf(SdpaBwdGradient::DQ, DataType::BFLOAT16, 1.0).has_value());

    auto builder = makeRawSdpaBwdGraph(RawBwdSpec{});
    const fb::GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());
    const tol::MaxAbsLookup noValue = [](int64_t) { return std::optional<double>(); };
    EXPECT_FALSE(tol::sdpaBwdDynamicBand(
                     wrapper, DQ_UID, false, noValue, std::optional(syntheticConstants()), {})
                     .has_value());
}

// Only half, bfloat16 and float have a rule.
TEST(TestSdpaBwdDynamicTolerance, OnlyThreeTypesHaveARule)
{
    for(const auto type : EnumValuesDataType())
    {
        const bool expected
            = type == DataType::HALF || type == DataType::BFLOAT16 || type == DataType::FLOAT;
        EXPECT_EQ(tol::hasSdpaBwdDynamicToleranceFor(type), expected) << EnumNameDataType(type);
        EXPECT_EQ(bandOf(SdpaBwdGradient::DQ, type, 1.0).has_value(), expected)
            << EnumNameDataType(type);
    }
}

// The gradient comes from the node attributes, not from the order of the uids or the names.
TEST(TestSdpaBwdDynamicTolerance, GradientComesFromNodeAttributes)
{
    RawBwdSpec spec;
    spec.shuffledOutputUids = true;
    spec.unnamedTensors = true;
    auto builder = makeRawSdpaBwdGraph(spec);
    const fb::GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());

    // dQ has the highest uid of the three gradients and dV the lowest.
    EXPECT_EQ(tol::sdpaBwdGradientOf(wrapper, 9), SdpaBwdGradient::DQ);
    EXPECT_EQ(tol::sdpaBwdGradientOf(wrapper, 8), SdpaBwdGradient::DK);
    EXPECT_EQ(tol::sdpaBwdGradientOf(wrapper, 7), SdpaBwdGradient::DV);
    EXPECT_EQ(tol::sdpaBwdGradientOf(wrapper, DBIAS_UID), SdpaBwdGradient::DBIAS);

    // Inputs and a uid the graph does not have.
    for(const int64_t uid : {1, 2, 3, 4, 5, 6, 10, 99})
    {
        EXPECT_FALSE(tol::sdpaBwdGradientOf(wrapper, uid).has_value()) << uid;
    }
}

// A graph that is not exactly one SDPA backward node has no rule.
TEST(TestSdpaBwdDynamicTolerance, OtherGraphsHaveNoGradient)
{
    {
        RawBwdSpec spec;
        spec.extraNode = true;
        auto builder = makeRawSdpaBwdGraph(spec);
        const fb::GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(tol::sdpaBwdGradientOf(wrapper, DQ_UID).has_value());
        EXPECT_FALSE(tol::sdpaBwdGradientOf(wrapper, 27).has_value());
    }
    {
        auto builder = hipdnn_test_sdk::utilities::createValidMatmulGraph();
        const fb::GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());
        for(const int64_t uid : std::vector<int64_t>{1, 2, 3, DQ_UID})
        {
            EXPECT_FALSE(tol::sdpaBwdGradientOf(wrapper, uid).has_value()) << uid;
        }
    }
    {
        RawBwdSpec spec;
        spec.bias = false;
        spec.dBias = false;
        auto builder = makeRawSdpaBwdGraph(spec);
        const fb::GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_EQ(tol::sdpaBwdGradientOf(wrapper, DQ_UID), SdpaBwdGradient::DQ);
        EXPECT_FALSE(tol::sdpaBwdGradientOf(wrapper, DBIAS_UID).has_value());
    }
}

// The lookup is asked for the graded output only, so each output gets the maximum of its own
// tensor.
TEST(TestSdpaBwdDynamicTolerance, MaximumIsReadFromTheGradedTensor)
{
    tol::SdpaBwdConstants constants;
    constants.bfloat16 = {1.0, 1.0, 1.0, 1.0, pow2(-13)};
    constants.half = constants.bfloat16;
    constants.floatType = constants.bfloat16;
    const std::optional<tol::SdpaBwdConstants> table = constants;

    auto builder = makeRawSdpaBwdGraph(RawBwdSpec{});
    const fb::GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());
    RecordingLookup recorder;
    recorder.answers = {{DQ_UID, 1.0}, {DK_UID, 8.0}};

    const auto dq = tol::sdpaBwdDynamicBand(wrapper, DQ_UID, false, recorder.lookup(), table, {});
    ASSERT_TRUE(dq.has_value());
    EXPECT_EQ(recorder.asked, std::vector<int64_t>({DQ_UID}));

    const auto dk = tol::sdpaBwdDynamicBand(wrapper, DK_UID, false, recorder.lookup(), table, {});
    ASSERT_TRUE(dk.has_value());
    EXPECT_EQ(recorder.asked, std::vector<int64_t>({DQ_UID, DK_UID}));

    EXPECT_EQ(dq->atol, pow2(-7));
    EXPECT_EQ(dk->atol, pow2(-4));
}

// Each output of a mixed graph uses the type and constants of its own tensor.
TEST(TestSdpaBwdDynamicTolerance, EachOutputUsesItsOwnTypeInAMixedGraph)
{
    RawBwdSpec spec;
    spec.io = DataType::FLOAT;
    spec.dBiasType = DataType::BFLOAT16;
    auto builder = makeRawSdpaBwdGraph(spec);
    const fb::GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());
    const std::optional<tol::SdpaBwdConstants> table = syntheticConstants();

    const auto withMaximum = [&](int64_t uid, double maxAbs) {
        const tol::MaxAbsLookup lookup
            = [maxAbs](int64_t) { return std::optional<double>(maxAbs); };
        return tol::sdpaBwdDynamicBand(wrapper, uid, false, lookup, table, {});
    };

    const auto dq = withMaximum(DQ_UID, 1.0);
    const auto dBias = withMaximum(DBIAS_UID, 1.0);
    ASSERT_TRUE(dq.has_value());
    ASSERT_TRUE(dBias.has_value());
    EXPECT_EQ(dq->atol, std::ldexp(9.0, -23));
    EXPECT_EQ(dq->rtol, pow2(-22));
    EXPECT_EQ(dBias->atol, std::ldexp(4.0, -7));
    EXPECT_EQ(dBias->rtol, pow2(-6));

    const auto dqFloor = withMaximum(DQ_UID, 0.0);
    const auto dBiasFloor = withMaximum(DBIAS_UID, 0.0);
    ASSERT_TRUE(dqFloor.has_value());
    ASSERT_TRUE(dBiasFloor.has_value());
    EXPECT_EQ(dqFloor->atol, pow2(-30));
    EXPECT_EQ(dBiasFloor->atol, pow2(-13));
}

// The band reads the numbers of the table it is given.
TEST(TestSdpaBwdDynamicTolerance, BandFollowsTheTable)
{
    tol::SdpaBwdConstants doubled;
    doubled.bfloat16 = {2.0, 4.0, 6.0, 8.0, pow2(-11)};
    doubled.half = {10.0, 12.0, 14.0, 16.0, pow2(-15)};
    doubled.floatType = {18.0, 20.0, 22.0, 24.0, pow2(-28)};

    const SdpaBwdGradient gradients[]
        = {SdpaBwdGradient::DQ, SdpaBwdGradient::DK, SdpaBwdGradient::DV, SdpaBwdGradient::DBIAS};
    const struct
    {
        DataType type;
        int epsExponent;
        double lambdaFirst;
        int floorExponent;
    } types[] = {{DataType::BFLOAT16, -7, 2.0, -11},
                 {DataType::HALF, -10, 10.0, -15},
                 {DataType::FLOAT, -23, 18.0, -28}};
    for(const auto& type : types)
    {
        for(int g = 0; g < 4; ++g)
        {
            // Lambda region at M = 1, floor region at M = 0.
            const auto atLambda = tol::sdpaBwdOutputBand(gradients[g], type.type, 1.0, doubled);
            const auto atFloor = tol::sdpaBwdOutputBand(gradients[g], type.type, 0.0, doubled);
            ASSERT_TRUE(atLambda.has_value());
            ASSERT_TRUE(atFloor.has_value());
            EXPECT_EQ(atLambda->atol, std::ldexp(type.lambdaFirst + 2.0 * g, type.epsExponent));
            EXPECT_EQ(atFloor->atol, pow2(type.floorExponent));
        }
    }

    // The crossover moves with the table: the bf16 dQ crossover is 2^-6 in the synthetic table and
    // 2^-5 in this one, whose floor is 2^-11 and whose lambda is 2.
    tol::SdpaBwdConstants moved = syntheticConstants();
    moved.bfloat16 = {2.0, 2.0, 2.0, 2.0, pow2(-11)};
    const auto before = bandOf(SdpaBwdGradient::DQ, DataType::BFLOAT16, pow2(-6));
    const auto after
        = tol::sdpaBwdOutputBand(SdpaBwdGradient::DQ, DataType::BFLOAT16, pow2(-6), moved);
    ASSERT_TRUE(before.has_value());
    ASSERT_TRUE(after.has_value());
    EXPECT_EQ(before->atol, pow2(-13));
    EXPECT_EQ(after->atol, pow2(-11));
}

// A missing table keeps the flat default; it is not a table of zeros.
TEST(TestSdpaBwdDynamicTolerance, MissingTableGivesNoBand)
{
    auto builder = makeRawSdpaBwdGraph(RawBwdSpec{});
    const fb::GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());
    RecordingLookup recorder;
    recorder.answers = {{DQ_UID, 1.0}};

    EXPECT_FALSE(
        tol::sdpaBwdDynamicBand(wrapper, DQ_UID, false, recorder.lookup(), std::nullopt, {})
            .has_value());
    EXPECT_TRUE(recorder.asked.empty());
}

// The numbers the library holds are usable: finite and positive.
TEST(TestSdpaBwdDynamicTolerance, LibraryTableIsComplete)
{
    const auto& table = tol::librarySdpaBwdConstants();
    ASSERT_TRUE(table.has_value());
    for(const auto* row : {&table->bfloat16, &table->half, &table->floatType})
    {
        for(const double lambda : {row->lambdaDq, row->lambdaDk, row->lambdaDv, row->lambdaDbias})
        {
            EXPECT_TRUE(std::isfinite(lambda));
            EXPECT_GT(lambda, 0.0);
        }
        EXPECT_TRUE(std::isfinite(row->floorAtol));
        EXPECT_GT(row->floorAtol, 0.0);
    }
}

// An output with live rows, or one that shares its label with another output, is graded by the
// flat default and its reference is not read.
TEST(TestSdpaBwdDynamicTolerance, SharedLabelOrLiveRowsGiveNoBand)
{
    auto builder = makeRawSdpaBwdGraph(RawBwdSpec{});
    const fb::GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());
    const std::optional<tol::SdpaBwdConstants> table = syntheticConstants();
    RecordingLookup recorder;
    recorder.answers = {{DQ_UID, 1.0}};

    EXPECT_FALSE(tol::sdpaBwdDynamicBand(wrapper, std::nullopt, false, recorder.lookup(), table, {})
                     .has_value());
    EXPECT_FALSE(
        tol::sdpaBwdDynamicBand(wrapper, DQ_UID, true, recorder.lookup(), table, {}).has_value());
    EXPECT_TRUE(recorder.asked.empty());

    const auto band = tol::sdpaBwdDynamicBand(wrapper, DQ_UID, false, recorder.lookup(), table, {});
    ASSERT_TRUE(band.has_value());
    EXPECT_EQ(recorder.asked, std::vector<int64_t>({DQ_UID}));
}

// The allowance never decreases when M grows, and it is the floor up to the crossover and the
// lambda term above it.
TEST(TestSdpaBwdDynamicTolerance, AllowanceNeverDecreasesWithM)
{
    const auto sweep = [](SdpaBwdGradient gradient,
                          DataType type,
                          const std::vector<double>& maxima,
                          const std::vector<double>& expected) {
        ASSERT_EQ(maxima.size(), expected.size());
        double previous = 0.0;
        for(size_t i = 0; i < maxima.size(); ++i)
        {
            const auto band = bandOf(gradient, type, maxima[i]);
            ASSERT_TRUE(band.has_value());
            EXPECT_EQ(band->atol, expected[i]) << "M = " << maxima[i];
            EXPECT_GE(band->atol, previous) << "M = " << maxima[i];
            previous = band->atol;
        }
    };

    // bf16 dQ: floor 2^-13, lambda * eps = 2^-7, crossover 2^-6.
    sweep(SdpaBwdGradient::DQ,
          DataType::BFLOAT16,
          {0.0, pow2(-8), pow2(-7), pow2(-6), pow2(-5), pow2(-4), 1.0, 8.0},
          {pow2(-13), pow2(-13), pow2(-13), pow2(-13), pow2(-12), pow2(-11), pow2(-7), pow2(-4)});

    // fp16 dK: floor 2^-17, lambda * eps = 6 * 2^-10; the crossover lies between 2^-12 and 2^-8.
    sweep(SdpaBwdGradient::DK,
          DataType::HALF,
          {0.0, pow2(-12), pow2(-8), pow2(-7), pow2(-6), pow2(-5), pow2(-4), 1.0, 8.0},
          {pow2(-17),
           pow2(-17),
           std::ldexp(6.0, -18),
           std::ldexp(6.0, -17),
           std::ldexp(6.0, -16),
           std::ldexp(6.0, -15),
           std::ldexp(6.0, -14),
           std::ldexp(6.0, -10),
           std::ldexp(6.0, -7)});
}

// The host reads the magnitude, not the signed value.
TEST(TestSdpaBwdDynamicToleranceHostMaxAbs, SignDoesNotCount)
{
    const auto check = [](auto zero, DataType type) {
        using T = decltype(zero);
        Tensor<T> tensor({3});
        tensor.setHostValue(static_cast<T>(-7.0f), 0);
        tensor.setHostValue(static_cast<T>(3.0f), 1);
        tensor.setHostValue(static_cast<T>(0.5f), 2);
        const auto maxAbs = tol::hostMaxAbs(tensor, type);
        ASSERT_TRUE(maxAbs.has_value());
        EXPECT_EQ(*maxAbs, 7.0);
    };
    check(0.0f, DataType::FLOAT);
    check(half{}, DataType::HALF);
    check(bfloat16{}, DataType::BFLOAT16);
}

// The gaps between the elements of a strided tensor are not read.
TEST(TestSdpaBwdDynamicToleranceHostMaxAbs, StridedGapsAreNotRead)
{
    Tensor<float> tensor({2, 3}, {4, 1});
    fillWhole(tensor, 1e30f);
    float value = 1.0f;
    for(int64_t row = 0; row < 2; ++row)
    {
        for(int64_t col = 0; col < 3; ++col)
        {
            tensor(row, col) = value;
            value += 1.0f;
        }
    }

    const auto maxAbs = tol::hostMaxAbs(tensor, DataType::FLOAT);
    ASSERT_TRUE(maxAbs.has_value());
    EXPECT_EQ(*maxAbs, 6.0);
}

// A NaN or an infinity gives no value, whatever else the tensor holds.
TEST(TestSdpaBwdDynamicToleranceHostMaxAbs, NonFiniteDataGivesNoValue)
{
    for(const float planted : {std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity()})
    {
        Tensor<float> tensor({8});
        fillWhole(tensor, 1.0f);
        tensor.setHostValue(planted, 2);
        EXPECT_FALSE(tol::hostMaxAbs(tensor, DataType::FLOAT).has_value());
    }

    Tensor<bfloat16> narrow({8});
    fillWhole(narrow, 1.0f);
    narrow.setHostValue(static_cast<bfloat16>(std::numeric_limits<float>::quiet_NaN()), 2);
    EXPECT_FALSE(tol::hostMaxAbs(narrow, DataType::BFLOAT16).has_value());
}

// A type without a rule gives no value.
TEST(TestSdpaBwdDynamicToleranceHostMaxAbs, UnmodeledTypeGivesNoValue)
{
    Tensor<double> tensor({4});
    fillWhole(tensor, 1.0f);
    EXPECT_FALSE(tol::hostMaxAbs(tensor, DataType::DOUBLE).has_value());
}

// A ragged tensor holds padded rows that alias other batches, so it has no maximum.
TEST(TestSdpaBwdDynamicToleranceHostMaxAbs, RaggedTensorGivesNoValue)
{
    const std::vector<int64_t> dims = {2, 2, 3, 2};
    const std::vector<int64_t> strides = {12, 2, 4, 1};
    const std::vector<int32_t> offsets = {0, 8, 20};
    auto offsetTensor = std::make_shared<Tensor<int32_t>>(
        std::vector<int64_t>{static_cast<int64_t>(offsets.size()), 1, 1, 1});
    for(size_t i = 0; i < offsets.size(); ++i)
    {
        offsetTensor->setHostValue(offsets[i], static_cast<int64_t>(i), 0, 0, 0);
    }
    RaggedTensor<float> ragged(dims, strides, SDPA_SEQ_AXIS, offsetTensor);
    ragged.fillTensorWithValue(1.0f);

    EXPECT_FALSE(tol::referenceMaxAbs(ragged, DataType::FLOAT, ValidationSite::HOST).has_value());
}

// A field the override sets replaces the number of the output's own type. A field it does not set
// keeps that number, and the other types keep theirs.
TEST(TestSdpaBwdDynamicTolerance, OverrideReplacesOnlyTheFieldsItSets)
{
    tol::SdpaBwdTypeOverride only;
    only.lambdaDk = 0.25;
    const auto applied = tol::applySdpaBwdOverride(syntheticConstants(), DataType::HALF, only);

    EXPECT_EQ(applied.half.lambdaDq, 5.0);
    EXPECT_EQ(applied.half.lambdaDk, 0.25);
    EXPECT_EQ(applied.half.lambdaDv, 7.0);
    EXPECT_EQ(applied.half.lambdaDbias, 8.0);
    EXPECT_EQ(applied.half.floorAtol, pow2(-17));
    EXPECT_EQ(applied.bfloat16.lambdaDk, 2.0);
    EXPECT_EQ(applied.floatType.lambdaDk, 10.0);
}

// A lambda of 0 is a set value, not an unset one.
TEST(TestSdpaBwdDynamicTolerance, OverrideOfZeroIsASetValue)
{
    tol::SdpaBwdTypeOverride zero;
    zero.lambdaDk = 0.0;
    const auto applied = tol::applySdpaBwdOverride(syntheticConstants(), DataType::HALF, zero);

    EXPECT_EQ(applied.half.lambdaDk, 0.0);
    EXPECT_EQ(applied.half.lambdaDq, 5.0);
}

// The output's own type picks the constants that the override replaces. A type without a rule
// keeps every constant.
TEST(TestSdpaBwdDynamicTolerance, OverrideReachesTheConstantsOfTheOutputType)
{
    tol::SdpaBwdTypeOverride only;
    only.lambdaDk = 0.25;

    const auto bf16 = tol::applySdpaBwdOverride(syntheticConstants(), DataType::BFLOAT16, only);
    EXPECT_EQ(bf16.bfloat16.lambdaDk, 0.25);
    EXPECT_EQ(bf16.half.lambdaDk, 6.0);
    EXPECT_EQ(bf16.floatType.lambdaDk, 10.0);

    const auto fp32 = tol::applySdpaBwdOverride(syntheticConstants(), DataType::FLOAT, only);
    EXPECT_EQ(fp32.floatType.lambdaDk, 0.25);
    EXPECT_EQ(fp32.bfloat16.lambdaDk, 2.0);
    EXPECT_EQ(fp32.half.lambdaDk, 6.0);

    const auto other = tol::applySdpaBwdOverride(syntheticConstants(), DataType::DOUBLE, only);
    EXPECT_EQ(other.bfloat16.lambdaDk, 2.0);
    EXPECT_EQ(other.half.lambdaDk, 6.0);
    EXPECT_EQ(other.floatType.lambdaDk, 10.0);
}

// The band of an output is computed from the overridden constants: the lambda term and the floor.
TEST(TestSdpaBwdDynamicTolerance, OverrideChangesTheBandOfThatOutput)
{
    RawBwdSpec spec;
    spec.io = DataType::FLOAT;
    auto builder = makeRawSdpaBwdGraph(spec);
    const fb::GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());
    const std::optional<tol::SdpaBwdConstants> table = syntheticConstants();

    tol::SdpaBwdTypeOverride custom;
    custom.lambdaDq = 100.0;
    custom.floorAtol = pow2(-20);
    const auto bandAt = [&](double maxAbs) {
        const tol::MaxAbsLookup lookup
            = [maxAbs](int64_t) { return std::optional<double>(maxAbs); };
        return tol::sdpaBwdDynamicBand(wrapper, DQ_UID, false, lookup, table, custom);
    };

    const auto atOne = bandAt(1.0);
    ASSERT_TRUE(atOne.has_value());
    EXPECT_EQ(atOne->atol, std::ldexp(100.0, -23));
    EXPECT_EQ(atOne->rtol, pow2(-22));

    const auto atZero = bandAt(0.0);
    ASSERT_TRUE(atZero.has_value());
    EXPECT_EQ(atZero->atol, pow2(-20));
}

// An override changes constants only. It does not give a band when no table switches the rule on.
TEST(TestSdpaBwdDynamicTolerance, OverrideDoesNotSwitchTheRuleOn)
{
    auto builder = makeRawSdpaBwdGraph(RawBwdSpec{});
    const fb::GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());
    RecordingLookup recorder;
    recorder.answers = {{DQ_UID, 1.0}};

    tol::SdpaBwdTypeOverride everything;
    everything.lambdaDq = 1.0;
    everything.lambdaDk = 1.0;
    everything.lambdaDv = 1.0;
    everything.lambdaDbias = 1.0;
    everything.floorAtol = pow2(-20);
    EXPECT_FALSE(
        tol::sdpaBwdDynamicBand(wrapper, DQ_UID, false, recorder.lookup(), std::nullopt, everything)
            .has_value());
    EXPECT_TRUE(recorder.asked.empty());
}
