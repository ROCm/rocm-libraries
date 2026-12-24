// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../cpu_graph_executor/LayernormGraphUtils.hpp"
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/LayernormRules.hpp>

using namespace hipdnn_test_sdk::utilities::reference_rules;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_sdk_test_utils;

namespace
{

// The data types a graph could plausibly name: the float types, the integer types, fp8, the
// other fp8 families, BOOLEAN and UNSET.
const std::vector<DataType>& probedTypes()
{
    static const std::vector<DataType> s_types = {DataType::UNSET,
                                                  DataType::FLOAT,
                                                  DataType::HALF,
                                                  DataType::BFLOAT16,
                                                  DataType::DOUBLE,
                                                  DataType::INT8,
                                                  DataType::INT32,
                                                  DataType::FP8_E4M3,
                                                  DataType::FP8_E5M2_FNUZ,
                                                  DataType::BOOLEAN};
    return s_types;
}

// The reference family, written out here and not taken from the rule under test.
bool isStorage(DataType type)
{
    return type == DataType::FLOAT || type == DataType::HALF || type == DataType::BFLOAT16
           || type == DataType::FP8_E4M3 || type == DataType::FP8_E5M2
           || type == DataType::FP8_E4M3_FNUZ || type == DataType::FP8_E5M2_FNUZ;
}

bool isParameter(DataType type)
{
    return type == DataType::FLOAT || type == DataType::HALF || type == DataType::BFLOAT16;
}

bool isCompute(DataType type)
{
    return type == DataType::FLOAT || type == DataType::DOUBLE || type == DataType::HALF
           || type == DataType::BFLOAT16;
}

// Reads the node of a serialized frontend graph.
struct SerializedGraph
{
    explicit SerializedGraph(const std::shared_ptr<hipdnn_frontend::graph::Graph>& graph)
    {
        auto [serialized, error] = graph->to_binary();
        EXPECT_TRUE(error.is_good()) << error.get_message();
        data = std::move(serialized);
    }

    std::vector<uint8_t> data;
};

} // namespace

// The set both references accept. A change here changes what the CPU and GPU references grade,
// so it is a contract, not a detail: x and y each FLOAT, HALF, BFLOAT16 or an fp8 type, and scale
// (and bias) and the statistics (mean and inverse variance) each FLOAT, HALF or BFLOAT16, in any
// combination, with FLOAT, DOUBLE, HALF or BFLOAT16 compute.
TEST(TestLayernormRules, FwdAcceptsExactlyTheReferenceSet)
{
    size_t accepted = 0;
    for(const auto x : probedTypes())
    {
        for(const auto scaleBias : probedTypes())
        {
            for(const auto y : probedTypes())
            {
                for(const auto statistics : probedTypes())
                {
                    for(const auto compute : probedTypes())
                    {
                        const bool expected = isStorage(x) && isParameter(scaleBias) && isStorage(y)
                                              && isParameter(statistics) && isCompute(compute);
                        EXPECT_EQ(
                            acceptsLayernormFwd(
                                {x, scaleBias, scaleBias, y, statistics, statistics, compute}),
                            expected)
                            << "x=" << x << " scaleBias=" << scaleBias << " y=" << y
                            << " statistics=" << statistics << " compute=" << compute;
                        accepted += expected ? 1 : 0;
                    }
                }
            }
        }
    }
    EXPECT_GT(accepted, 0U);
}

// The old reference lists: every tuple either executor accepted before the rule is still accepted.
TEST(TestLayernormRules, FwdKeepsEveryPreviouslyAcceptedCombination)
{
    constexpr DataType F = DataType::FLOAT;
    constexpr DataType H = DataType::HALF;
    constexpr DataType B = DataType::BFLOAT16;
    // x, scale/bias, statistics, y, compute
    const std::vector<std::vector<DataType>> previous
        = {{F, F, F, F, F},
           {H, F, F, H, F},
           {B, F, F, B, F},
           {H, F, F, F, F},
           {B, F, F, F, F},
           {H, H, H, H, H},
           {B, B, B, B, B},
           {H, H, H, H, F},
           {B, B, B, B, F},
           // inference phase, previously defaulted to x
           {H, F, H, H, F},
           {B, F, B, B, F},
           {H, F, H, F, F},
           {B, F, B, F, F}};
    for(const auto& t : previous)
    {
        EXPECT_TRUE(acceptsLayernormFwd({t[0], t[1], t[1], t[3], t[2], t[2], t[4]}))
            << "x=" << t[0] << " scaleBias=" << t[1] << " statistics=" << t[2] << " y=" << t[3]
            << " compute=" << t[4];
    }
}

TEST(TestLayernormRules, FwdScaleAndBiasShareOneTypeAndStatisticsShareOne)
{
    constexpr DataType F = DataType::FLOAT;
    constexpr DataType H = DataType::HALF;
    constexpr DataType E4 = DataType::FP8_E4M3;
    EXPECT_TRUE(acceptsLayernormFwd({F, F, F, F, F, F, F}));
    EXPECT_FALSE(acceptsLayernormFwd({F, F, H, F, F, F, F})) << "bias differs from scale";
    EXPECT_FALSE(acceptsLayernormFwd({F, F, F, F, F, H, F})) << "inv variance differs from mean";
    EXPECT_FALSE(acceptsLayernormFwd({F, E4, E4, F, F, F, F})) << "fp8 scale and bias";
    EXPECT_FALSE(acceptsLayernormFwd({F, F, F, F, E4, E4, F})) << "fp8 statistics";
}

TEST(TestLayernormRules, FwdDataTypesReadsEveryRole)
{
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto graph = buildLayernormFpropGraph(DataType::HALF,
                                                DataType::FLOAT,
                                                DataType::BFLOAT16,
                                                DataType::FLOAT,
                                                dims,
                                                3,
                                                TensorLayout::NCHW,
                                                true);
    const SerializedGraph serialized(graph);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(
        serialized.data.data(), serialized.data.size());

    const auto types = layernormFwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap());
    EXPECT_EQ(types.x, DataType::HALF);
    EXPECT_EQ(types.scale, DataType::FLOAT);
    EXPECT_EQ(types.bias, DataType::FLOAT);
    EXPECT_EQ(types.y, DataType::HALF);
    EXPECT_EQ(types.mean, DataType::BFLOAT16);
    EXPECT_EQ(types.invVariance, DataType::BFLOAT16);
    EXPECT_EQ(types.compute, DataType::FLOAT);

    const auto attributes = wrapper.getNode(0).attributes_as_LayernormAttributes();
    auto withoutBias = wrapper.getTensorMap();
    withoutBias.erase(attributes->bias_tensor_uid());
    EXPECT_THROW(layernormFwdDataTypes(wrapper.getNode(0), withoutBias), std::invalid_argument);

    auto withoutMean = wrapper.getTensorMap();
    withoutMean.erase(attributes->mean_tensor_uid().value());
    EXPECT_THROW(layernormFwdDataTypes(wrapper.getNode(0), withoutMean), std::invalid_argument);
}

TEST(TestLayernormRules, FwdDataTypesLeavesAbsentStatisticsUnset)
{
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto graph = buildLayernormFpropGraph(DataType::HALF,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                dims,
                                                3,
                                                TensorLayout::NCHW,
                                                false);
    const SerializedGraph serialized(graph);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(
        serialized.data.data(), serialized.data.size());

    const auto types = layernormFwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap());
    EXPECT_EQ(types.mean, DataType::UNSET);
    EXPECT_EQ(types.invVariance, DataType::UNSET);

    // Both executors run with scale's type for the absent statistics
    const auto resolved = resolveLayernormFwdDataTypes(types);
    EXPECT_EQ(resolved.mean, DataType::FLOAT);
    EXPECT_EQ(resolved.invVariance, DataType::FLOAT);
    EXPECT_TRUE(acceptsLayernormFwd(resolved));
}

TEST(TestLayernormRules, FwdDataTypesRejectsAnotherOperation)
{
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto graph = buildLayernormBpropGraph(DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                dims,
                                                3,
                                                TensorLayout::NCHW);
    const SerializedGraph serialized(graph);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(
        serialized.data.data(), serialized.data.size());

    EXPECT_THROW(layernormFwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap()),
                 std::invalid_argument);
}

TEST(TestLayernormRules, ResolveFwdStatisticsDefaults)
{
    constexpr DataType F = DataType::FLOAT;
    constexpr DataType H = DataType::HALF;
    constexpr DataType B = DataType::BFLOAT16;
    constexpr DataType E4 = DataType::FP8_E4M3;
    constexpr DataType E5 = DataType::FP8_E5M2;
    constexpr DataType U = DataType::UNSET;

    // Neither statistic: scale's type
    auto resolved = resolveLayernormFwdDataTypes({B, F, F, B, U, U, F});
    EXPECT_EQ(resolved.mean, F);
    EXPECT_EQ(resolved.invVariance, F);

    // FP8 activations with absent statistics resolve to scale's type and are accepted
    resolved = resolveLayernormFwdDataTypes({E4, F, F, E5, U, U, F});
    EXPECT_EQ(resolved.mean, F);
    EXPECT_EQ(resolved.invVariance, F);
    EXPECT_TRUE(acceptsLayernormFwd(resolved));

    // Only one: the other takes its type
    resolved = resolveLayernormFwdDataTypes({B, F, F, B, H, U, F});
    EXPECT_EQ(resolved.mean, H);
    EXPECT_EQ(resolved.invVariance, H);
    resolved = resolveLayernormFwdDataTypes({B, F, F, B, U, H, F});
    EXPECT_EQ(resolved.mean, H);
    EXPECT_EQ(resolved.invVariance, H);

    // Both: unchanged, and every other role is left alone
    resolved = resolveLayernormFwdDataTypes({B, F, F, B, H, F, H});
    EXPECT_EQ(resolved.mean, H);
    EXPECT_EQ(resolved.invVariance, F);
    EXPECT_EQ(resolved.x, B);
    EXPECT_EQ(resolved.compute, H);
}

// dy, x and dx each FLOAT, HALF, BFLOAT16 or an fp8 type, independently; scale, dscale and dbias
// one FLOAT, HALF or BFLOAT16 type; the statistics one FLOAT, HALF or BFLOAT16 type; FLOAT, DOUBLE,
// HALF or BFLOAT16 compute.
TEST(TestLayernormRules, BwdAcceptsExactlyTheReferenceSet)
{
    size_t accepted = 0;
    for(const auto dy : probedTypes())
    {
        for(const auto x : probedTypes())
        {
            for(const auto dx : probedTypes())
            {
                for(const auto scaleBias : probedTypes())
                {
                    for(const auto statistics : probedTypes())
                    {
                        for(const auto compute : probedTypes())
                        {
                            const bool expected = isStorage(dy) && isStorage(x) && isStorage(dx)
                                                  && isParameter(scaleBias)
                                                  && isParameter(statistics) && isCompute(compute);
                            EXPECT_EQ(acceptsLayernormBwd({dy,
                                                           x,
                                                           scaleBias,
                                                           dx,
                                                           scaleBias,
                                                           scaleBias,
                                                           statistics,
                                                           statistics,
                                                           compute}),
                                      expected)
                                << "dy=" << dy << " x=" << x << " dx=" << dx
                                << " scaleBias=" << scaleBias << " statistics=" << statistics
                                << " compute=" << compute;
                            accepted += expected ? 1 : 0;
                        }
                    }
                }
            }
        }
    }
    EXPECT_GT(accepted, 0U);
}

// Every tuple either executor accepted before the rule is still accepted.
TEST(TestLayernormRules, BwdKeepsEveryPreviouslyAcceptedCombination)
{
    constexpr DataType F = DataType::FLOAT;
    constexpr DataType H = DataType::HALF;
    constexpr DataType B = DataType::BFLOAT16;
    // dy, scale/bias, statistics, dx (x has the same type), compute
    const std::vector<std::vector<DataType>> previous = {{F, F, F, F, F},
                                                         {H, F, F, H, F},
                                                         {B, F, F, B, F},
                                                         {F, F, F, H, F},
                                                         {F, F, F, B, F},
                                                         {H, H, H, H, H},
                                                         {B, B, B, B, B},
                                                         {H, H, H, H, F},
                                                         {B, B, B, B, F},
                                                         // previously defaulted statistics to x's
                                                         // type
                                                         {H, F, H, H, F},
                                                         {B, F, B, B, F},
                                                         {F, F, H, H, F},
                                                         {F, F, B, B, F}};
    for(const auto& t : previous)
    {
        EXPECT_TRUE(acceptsLayernormBwd({t[0], t[3], t[1], t[3], t[1], t[1], t[2], t[2], t[4]}))
            << "dy=" << t[0] << " scaleBias=" << t[1] << " statistics=" << t[2] << " dx=" << t[3]
            << " compute=" << t[4];
    }
}

// Jira ALMIOPEN-3614: x half or bfloat16 with float scale and statistics, statistics in half,
// and dx typed differently from x.
TEST(TestLayernormRules, BwdAcceptsMixedPrecision)
{
    constexpr DataType F = DataType::FLOAT;
    constexpr DataType H = DataType::HALF;
    constexpr DataType B = DataType::BFLOAT16;
    // dy, x, scale, dx, dscale, dbias, mean, inv variance, compute
    EXPECT_TRUE(acceptsLayernormBwd({H, H, F, H, F, F, F, F, F}));
    EXPECT_TRUE(acceptsLayernormBwd({B, B, F, B, F, F, F, F, F}));
    EXPECT_TRUE(acceptsLayernormBwd({H, H, F, H, F, F, H, H, F}));
    EXPECT_TRUE(acceptsLayernormBwd({H, H, F, F, F, F, F, F, F})) << "dx differs from x";
    EXPECT_TRUE(acceptsLayernormBwd({F, B, F, H, F, F, F, F, F})) << "dy, x and dx all differ";
}

TEST(TestLayernormRules, BwdScaleGradientsShareScalesTypeAndStatisticsShareOne)
{
    constexpr DataType F = DataType::FLOAT;
    constexpr DataType H = DataType::HALF;
    constexpr DataType E4 = DataType::FP8_E4M3;
    EXPECT_TRUE(acceptsLayernormBwd({F, F, F, F, F, F, F, F, F}));
    EXPECT_FALSE(acceptsLayernormBwd({F, F, F, F, H, F, F, F, F})) << "dscale differs from scale";
    EXPECT_FALSE(acceptsLayernormBwd({F, F, F, F, F, H, F, F, F})) << "dbias differs from scale";
    EXPECT_FALSE(acceptsLayernormBwd({F, F, F, F, F, F, F, H, F})) << "inv variance differs";
    EXPECT_FALSE(acceptsLayernormBwd({F, F, E4, F, E4, E4, F, F, F}))
        << "fp8 scale and scale gradients";
    EXPECT_FALSE(acceptsLayernormBwd({F, F, F, F, F, F, E4, E4, F})) << "fp8 statistics";
}

TEST(TestLayernormRules, BwdDataTypesReadsEveryRole)
{
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto graph = buildLayernormBpropGraph(DataType::HALF,
                                                DataType::BFLOAT16,
                                                DataType::FLOAT,
                                                DataType::HALF,
                                                DataType::FLOAT,
                                                dims,
                                                3,
                                                TensorLayout::NCHW,
                                                true);
    const SerializedGraph serialized(graph);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(
        serialized.data.data(), serialized.data.size());

    const auto types = layernormBwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap());
    EXPECT_EQ(types.dy, DataType::HALF);
    EXPECT_EQ(types.x, DataType::BFLOAT16);
    EXPECT_EQ(types.scale, DataType::FLOAT);
    EXPECT_EQ(types.dx, DataType::BFLOAT16);
    EXPECT_EQ(types.dscale, DataType::FLOAT);
    EXPECT_EQ(types.dbias, DataType::FLOAT);
    EXPECT_EQ(types.mean, DataType::HALF);
    EXPECT_EQ(types.invVariance, DataType::HALF);
    EXPECT_EQ(types.compute, DataType::FLOAT);

    const auto attributes = wrapper.getNode(0).attributes_as_LayernormBackwardAttributes();
    auto withoutDbias = wrapper.getTensorMap();
    withoutDbias.erase(attributes->dbias_tensor_uid());
    EXPECT_THROW(layernormBwdDataTypes(wrapper.getNode(0), withoutDbias), std::invalid_argument);
}

TEST(TestLayernormRules, BwdDataTypesLeavesAbsentStatisticsUnsetAndResolvesThemToScale)
{
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto graph = buildLayernormBpropGraph(DataType::FLOAT,
                                                DataType::HALF,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                dims,
                                                3,
                                                TensorLayout::NCHW,
                                                false);
    const SerializedGraph serialized(graph);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(
        serialized.data.data(), serialized.data.size());

    const auto types = layernormBwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap());
    EXPECT_EQ(types.mean, DataType::UNSET);
    EXPECT_EQ(types.invVariance, DataType::UNSET);

    const auto resolved = resolveLayernormBwdDataTypes(types);
    EXPECT_EQ(resolved.mean, DataType::FLOAT);
    EXPECT_EQ(resolved.invVariance, DataType::FLOAT);
    EXPECT_TRUE(acceptsLayernormBwd(resolved));

    const auto fp8Resolved = resolveLayernormBwdDataTypes({DataType::FP8_E4M3,
                                                           DataType::FP8_E5M2,
                                                           DataType::HALF,
                                                           DataType::FP8_E4M3,
                                                           DataType::HALF,
                                                           DataType::HALF,
                                                           DataType::UNSET,
                                                           DataType::UNSET,
                                                           DataType::FLOAT});
    EXPECT_EQ(fp8Resolved.mean, DataType::HALF);
    EXPECT_EQ(fp8Resolved.invVariance, DataType::HALF);
    EXPECT_TRUE(acceptsLayernormBwd(fp8Resolved));
}

TEST(TestLayernormRules, BwdDataTypesRejectsAnotherOperation)
{
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto graph = buildLayernormFpropGraph(DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                dims,
                                                3,
                                                TensorLayout::NCHW);
    const SerializedGraph serialized(graph);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(
        serialized.data.data(), serialized.data.size());

    EXPECT_THROW(layernormBwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap()),
                 std::invalid_argument);
}
