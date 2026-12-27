// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../cpu_graph_executor/RMSNormGraphUtils.hpp"
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/RMSNormRules.hpp>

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
// (and bias) each FLOAT, HALF or BFLOAT16, in any combination, with FLOAT, DOUBLE, HALF or BFLOAT16
// compute. The inverse RMS is checked separately below.
TEST(TestRMSNormRules, FwdAcceptsExactlyTheReferenceSet)
{
    size_t accepted = 0;
    for(const auto x : probedTypes())
    {
        for(const auto scale : probedTypes())
        {
            for(const auto y : probedTypes())
            {
                for(const auto compute : probedTypes())
                {
                    const bool expected
                        = isStorage(x) && isParameter(scale) && isStorage(y) && isCompute(compute);
                    EXPECT_EQ(acceptsRMSNormFwd({x, scale, scale, y, compute, compute}), expected)
                        << "x=" << x << " scale=" << scale << " y=" << y << " compute=" << compute;
                    accepted += expected ? 1 : 0;
                }
            }
        }
    }
    EXPECT_GT(accepted, 0U);
}

// Every tuple either executor accepted before the rule is still accepted, including the ones the
// CPU alone accepted with HALF or BFLOAT16 compute.
TEST(TestRMSNormRules, FwdKeepsEveryPreviouslyAcceptedCombination)
{
    constexpr DataType FP32 = DataType::FLOAT;
    constexpr DataType FP16 = DataType::HALF;
    constexpr DataType BF16 = DataType::BFLOAT16;
    // x, scale, y, compute
    const std::vector<std::vector<DataType>> previous = {{FP32, FP32, FP32, FP32},
                                                         {FP16, FP32, FP16, FP32},
                                                         {BF16, FP32, BF16, FP32},
                                                         {FP16, FP32, FP32, FP32},
                                                         {BF16, FP32, FP32, FP32},
                                                         {FP16, FP16, FP16, FP16},
                                                         {BF16, BF16, BF16, BF16},
                                                         {FP16, FP16, FP32, FP16},
                                                         {BF16, BF16, FP32, BF16},
                                                         {FP16, FP16, FP16, FP32},
                                                         {BF16, BF16, BF16, FP32},
                                                         {FP16, FP16, FP32, FP32},
                                                         {BF16, BF16, FP32, FP32}};
    for(const auto& t : previous)
    {
        EXPECT_TRUE(acceptsRMSNormFwd({t[0], t[1], t[1], t[2], t[3], t[3]}))
            << "x=" << t[0] << " scale=" << t[1] << " y=" << t[2] << " compute=" << t[3];
    }
}

TEST(TestRMSNormRules, FwdBiasSharesScalesTypeAndInverseRmsIsAnyComputeType)
{
    constexpr DataType FP32 = DataType::FLOAT;
    constexpr DataType FP16 = DataType::HALF;
    constexpr DataType BF16 = DataType::BFLOAT16;
    constexpr DataType E4 = DataType::FP8_E4M3;
    constexpr DataType E5 = DataType::FP8_E5M2;
    EXPECT_TRUE(acceptsRMSNormFwd({FP32, FP32, FP32, FP32, FP32, FP32}));
    EXPECT_TRUE(acceptsRMSNormFwd({E4, FP16, FP16, E5, FP32, FP32}))
        << "fp8 x and y with half parameters";
    EXPECT_TRUE(acceptsRMSNormFwd({E5, BF16, BF16, E4, FP32, FP32}))
        << "fp8 x and y with bfloat16 parameters";
    EXPECT_FALSE(acceptsRMSNormFwd({FP32, FP32, FP16, FP32, FP32, FP32}))
        << "bias differs from scale";
    EXPECT_FALSE(acceptsRMSNormFwd({FP32, E4, E4, FP32, FP32, FP32})) << "fp8 scale and bias";
    EXPECT_TRUE(acceptsRMSNormFwd({FP16, FP16, FP16, FP16, FP16, FP32}))
        << "inverse RMS stored narrower than the compute type";
    EXPECT_TRUE(acceptsRMSNormFwd({FP32, FP32, FP32, FP32, DataType::DOUBLE, FP16}))
        << "inverse RMS stored wider than the compute type";
    EXPECT_FALSE(acceptsRMSNormFwd({FP32, FP32, FP32, FP32, DataType::FP8_E4M3, FP32}))
        << "inverse RMS in an fp8 type";
    EXPECT_FALSE(acceptsRMSNormFwd({FP32, FP32, FP32, FP32, DataType::INT32, FP32}))
        << "inverse RMS in an integer type";
}

TEST(TestRMSNormRules, FwdDataTypesReadsEveryRole)
{
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto graph = buildRMSNormFwdGraphWithBias(
        DataType::HALF, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NCHW);
    const SerializedGraph serialized(graph);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(
        serialized.data.data(), serialized.data.size());

    const auto types = rmsNormFwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap());
    EXPECT_EQ(types.x, DataType::HALF);
    EXPECT_EQ(types.scale, DataType::FLOAT);
    EXPECT_EQ(types.bias, DataType::FLOAT);
    EXPECT_EQ(types.y, DataType::HALF);
    EXPECT_EQ(types.invRms, DataType::FLOAT);
    EXPECT_EQ(types.compute, DataType::FLOAT);

    const auto attributes = wrapper.getNode(0).attributes_as_RMSNormAttributes();
    auto withoutScale = wrapper.getTensorMap();
    withoutScale.erase(attributes->scale_tensor_uid());
    EXPECT_THROW(rmsNormFwdDataTypes(wrapper.getNode(0), withoutScale), std::invalid_argument);
    auto withoutBias = wrapper.getTensorMap();
    withoutBias.erase(attributes->bias_tensor_uid().value());
    EXPECT_THROW(rmsNormFwdDataTypes(wrapper.getNode(0), withoutBias), std::invalid_argument);
}

TEST(TestRMSNormRules, ResolveFwdAbsentTensorsTakeTheirDefaults)
{
    constexpr DataType FP32 = DataType::FLOAT;
    constexpr DataType FP16 = DataType::HALF;
    constexpr DataType NONE = DataType::UNSET;

    // No bias: the scale's type; no inverse RMS: the compute type
    auto resolved = resolveRMSNormFwdDataTypes({FP16, FP32, NONE, FP16, NONE, FP16});
    EXPECT_EQ(resolved.bias, FP32);
    EXPECT_EQ(resolved.invRms, FP16);
    EXPECT_TRUE(acceptsRMSNormFwd(resolved));

    // Present ones are left alone
    resolved = resolveRMSNormFwdDataTypes({FP16, FP32, FP32, FP16, FP32, FP32});
    EXPECT_EQ(resolved.bias, FP32);
    EXPECT_EQ(resolved.invRms, FP32);
    EXPECT_EQ(resolved.x, FP16);
}

TEST(TestRMSNormRules, FwdDataTypesRejectsAnotherOperation)
{
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto graph = buildRMSNormBwdGraph(
        DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NCHW);
    const SerializedGraph serialized(graph);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(
        serialized.data.data(), serialized.data.size());

    EXPECT_THROW(rmsNormFwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap()),
                 std::invalid_argument);
}

// dy, x and dx each FLOAT, HALF, BFLOAT16 or an fp8 type (dy, x and dx independent), and scale
// FLOAT, HALF or BFLOAT16, with FLOAT, DOUBLE, HALF or BFLOAT16 compute. The inverse RMS is
// checked separately below.
TEST(TestRMSNormRules, BwdAcceptsExactlyTheReferenceSet)
{
    size_t accepted = 0;
    for(const auto dy : probedTypes())
    {
        for(const auto x : probedTypes())
        {
            for(const auto dx : probedTypes())
            {
                for(const auto scale : probedTypes())
                {
                    for(const auto compute : probedTypes())
                    {
                        const bool expected = isStorage(dy) && isStorage(x) && isStorage(dx)
                                              && isParameter(scale) && isCompute(compute);
                        EXPECT_EQ(
                            acceptsRMSNormBwd({dy, x, scale, compute, dx, scale, scale, compute}),
                            expected)
                            << "dy=" << dy << " x=" << x << " dx=" << dx << " scale=" << scale
                            << " compute=" << compute;
                        accepted += expected ? 1 : 0;
                    }
                }
            }
        }
    }
    EXPECT_GT(accepted, 0U);
}

// Every tuple either executor accepted before the rule is still accepted, including the ones the
// CPU alone accepted with HALF or BFLOAT16 compute.
TEST(TestRMSNormRules, BwdKeepsEveryPreviouslyAcceptedCombination)
{
    constexpr DataType FP32 = DataType::FLOAT;
    constexpr DataType FP16 = DataType::HALF;
    constexpr DataType BF16 = DataType::BFLOAT16;
    // dy, x, scale, dx, compute
    const std::vector<std::vector<DataType>> previous = {{FP32, FP32, FP32, FP32, FP32},
                                                         {FP16, FP16, FP16, FP16, FP16},
                                                         {BF16, BF16, BF16, BF16, BF16},
                                                         {FP32, FP16, FP16, FP16, FP16},
                                                         {FP32, BF16, BF16, BF16, BF16},
                                                         {FP16, FP32, FP32, FP32, FP32},
                                                         {BF16, FP32, FP32, FP32, FP32},
                                                         {FP16, FP16, FP32, FP16, FP32},
                                                         {BF16, BF16, FP32, BF16, FP32},
                                                         {BF16, BF16, BF16, BF16, FP32},
                                                         {FP16, FP16, FP16, FP16, FP32},
                                                         {FP32, FP16, FP32, FP16, FP32},
                                                         {FP32, BF16, FP32, BF16, FP32}};
    for(const auto& t : previous)
    {
        EXPECT_TRUE(acceptsRMSNormBwd({t[0], t[1], t[2], t[4], t[3], t[2], t[2], t[4]}))
            << "dy=" << t[0] << " x=" << t[1] << " scale=" << t[2] << " dx=" << t[3]
            << " compute=" << t[4];
    }
}

TEST(TestRMSNormRules, BwdScaleGradientsShareScalesTypeAndInverseRmsIsAnyComputeType)
{
    constexpr DataType FP32 = DataType::FLOAT;
    constexpr DataType FP16 = DataType::HALF;
    constexpr DataType BF16 = DataType::BFLOAT16;
    constexpr DataType E4 = DataType::FP8_E4M3;
    constexpr DataType E5 = DataType::FP8_E5M2;
    EXPECT_TRUE(acceptsRMSNormBwd({FP32, FP32, FP32, FP32, FP32, FP32, FP32, FP32}));
    EXPECT_TRUE(acceptsRMSNormBwd({E4, E5, FP16, FP32, E4, FP16, FP16, FP32}))
        << "fp8 dy, x and dx with half parameters";
    EXPECT_TRUE(acceptsRMSNormBwd({E5, E4, BF16, FP32, E5, BF16, BF16, FP32}))
        << "fp8 dy, x and dx with bfloat16 parameters";
    EXPECT_FALSE(acceptsRMSNormBwd({FP32, FP32, FP32, FP32, FP32, FP16, FP32, FP32}))
        << "dscale differs from scale";
    EXPECT_FALSE(acceptsRMSNormBwd({FP32, FP32, FP32, FP32, FP32, FP32, FP16, FP32}))
        << "dbias differs from scale";
    EXPECT_FALSE(acceptsRMSNormBwd({FP32, FP32, E4, FP32, FP32, E4, E4, FP32}))
        << "fp8 scale, dscale and dbias";
    EXPECT_TRUE(acceptsRMSNormBwd({FP32, FP32, FP32, FP16, FP32, FP32, FP32, FP32}))
        << "inverse RMS stored narrower than the compute type";
    EXPECT_FALSE(acceptsRMSNormBwd({FP32, FP32, FP32, DataType::FP8_E4M3, FP32, FP32, FP32, FP32}))
        << "inverse RMS in an fp8 type";
}

TEST(TestRMSNormRules, BwdDataTypesReadsEveryRole)
{
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto graph = buildRMSNormBwdGraph(
        DataType::BFLOAT16, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NCHW);
    const SerializedGraph serialized(graph);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(
        serialized.data.data(), serialized.data.size());

    const auto types = rmsNormBwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap());
    EXPECT_EQ(types.dy, DataType::BFLOAT16);
    EXPECT_EQ(types.x, DataType::BFLOAT16);
    EXPECT_EQ(types.scale, DataType::FLOAT);
    EXPECT_EQ(types.invRms, DataType::FLOAT);
    EXPECT_EQ(types.dx, DataType::BFLOAT16);
    EXPECT_EQ(types.dscale, DataType::FLOAT);
    EXPECT_EQ(types.dbias, DataType::FLOAT);
    EXPECT_EQ(types.compute, DataType::FLOAT);

    const auto attributes = wrapper.getNode(0).attributes_as_RMSNormBackwardAttributes();
    auto withoutInvRms = wrapper.getTensorMap();
    withoutInvRms.erase(attributes->inv_rms_tensor_uid());
    EXPECT_THROW(rmsNormBwdDataTypes(wrapper.getNode(0), withoutInvRms), std::invalid_argument);
}

TEST(TestRMSNormRules, ResolveBwdAbsentDbiasTakesScalesType)
{
    constexpr DataType FP32 = DataType::FLOAT;
    constexpr DataType FP16 = DataType::HALF;
    constexpr DataType NONE = DataType::UNSET;

    auto resolved = resolveRMSNormBwdDataTypes({FP16, FP16, FP32, FP32, FP16, FP32, NONE, FP32});
    EXPECT_EQ(resolved.dbias, FP32);
    EXPECT_TRUE(acceptsRMSNormBwd(resolved));

    resolved = resolveRMSNormBwdDataTypes({FP16, FP16, FP32, FP32, FP16, FP32, FP32, FP32});
    EXPECT_EQ(resolved.dbias, FP32);
    EXPECT_EQ(resolved.dy, FP16);
}

TEST(TestRMSNormRules, BwdDataTypesRejectsAnotherOperation)
{
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto graph = buildRMSNormFwdGraph(
        DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NCHW);
    const SerializedGraph serialized(graph);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(
        serialized.data.data(), serialized.data.size());

    EXPECT_THROW(rmsNormBwdDataTypes(wrapper.getNode(0), wrapper.getTensorMap()),
                 std::invalid_argument);
}
