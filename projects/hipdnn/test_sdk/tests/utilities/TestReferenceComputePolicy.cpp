// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/SerializedGraphContainer.hpp>
#include <hipdnn_test_sdk/utilities/ReferenceComputePolicy.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>
#ifdef HIPDNN_ENABLE_SDPA
#include <hipdnn_test_sdk/utilities/RaggedSdpaDensifyTestGraphs.hpp>
#endif

using namespace hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::half;
using hipdnn_test_sdk::utilities::applyReferenceComputePolicy;
using hipdnn_test_sdk::utilities::CpuReferenceGraphExecutor;
using hipdnn_test_sdk::utilities::effectiveComputeType;
using hipdnn_test_sdk::utilities::parseReferenceComputePolicy;
using hipdnn_test_sdk::utilities::ReferenceComputePolicy;
using hipdnn_test_sdk::utilities::repackGraphWithComputePolicy;
using hipdnn_test_sdk::utilities::toString;

namespace
{

constexpr int64_t X_UID = 1;
constexpr int64_t W_UID = 2;
constexpr int64_t Y_UID = 3;
constexpr int64_t CHANNELS = 3;

// One identity pointwise node per entry of `computeTypes`, each with the entry as its compute type.
// The policy reads nothing but the nodes' compute types, so the nodes are not chained.
flatbuffers::FlatBufferBuilder pointwiseGraph(const std::vector<DataType>& computeTypes)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const std::vector<int64_t> strides = {1, 1, 1, 1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    std::vector<flatbuffers::Offset<Node>> nodes;
    int64_t uid = 1;
    for(const auto computeType : computeTypes)
    {
        const int64_t inUid = uid++;
        const int64_t outUid = uid++;
        tensors.push_back(
            CreateTensorAttributesDirect(builder, inUid, "in", DataType::FLOAT, &strides, &dims));
        tensors.push_back(
            CreateTensorAttributesDirect(builder, outUid, "out", DataType::FLOAT, &strides, &dims));
        const auto attributes = CreatePointwiseAttributes(builder,
                                                          PointwiseMode::IDENTITY,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          inUid,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          outUid);
        nodes.push_back(CreateNodeDirect(builder,
                                         "identity",
                                         computeType,
                                         NodeAttributes::PointwiseAttributes,
                                         attributes.Union()));
    }
    builder.Finish(CreateGraphDirect(
        builder, "policy_graph", DataType::HALF, DataType::HALF, DataType::HALF, &tensors, &nodes));
    return builder;
}

std::vector<uint8_t> bytesOf(const flatbuffers::FlatBufferBuilder& builder)
{
    return {builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize()};
}

std::vector<DataType> nodeComputeTypes(const uint8_t* graphBuffer)
{
    std::vector<DataType> types;
    for(const auto* node : *GetGraph(graphBuffer)->nodes())
    {
        types.push_back(node->compute_data_type());
    }
    return types;
}

bool verifies(const std::vector<uint8_t>& graphBuffer)
{
    flatbuffers::Verifier verifier(graphBuffer.data(), graphBuffer.size());
    return VerifyGraphBuffer(verifier);
}

// y = sum over three channels of x * w, a 1x1 convolution with `ioType` tensors and the node
// compute type `computeType`.
flatbuffers::FlatBufferBuilder convFwdGraph(DataType ioType, DataType computeType)
{
    const std::vector<int64_t> xDims = {1, CHANNELS, 1, 1};
    const std::vector<int64_t> xStrides = {CHANNELS, 1, 1, 1};
    const std::vector<int64_t> yDims = {1, 1, 1, 1};
    const std::vector<int64_t> yStrides = {1, 1, 1, 1};
    const std::vector<int64_t> padding = {0, 0};
    const std::vector<int64_t> ones = {1, 1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(builder, X_UID, "x", ioType, &xStrides, &xDims));
    tensors.push_back(CreateTensorAttributesDirect(builder, W_UID, "w", ioType, &xStrides, &xDims));
    tensors.push_back(CreateTensorAttributesDirect(builder, Y_UID, "y", ioType, &yStrides, &yDims));
    const auto attributes = CreateConvolutionFwdAttributesDirect(builder,
                                                                 X_UID,
                                                                 W_UID,
                                                                 Y_UID,
                                                                 &padding,
                                                                 &padding,
                                                                 &ones,
                                                                 &ones,
                                                                 ConvMode::CROSS_CORRELATION);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "conv_fwd",
                                     computeType,
                                     NodeAttributes::ConvolutionFwdAttributes,
                                     attributes.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "compute_policy", computeType, ioType, ioType, &tensors, &nodes));
    return builder;
}

// Runs the convolution on `executor` from x = {large, 1, 1} and w = {1, 1, 1}; returns y.
template <typename T>
T runConvFwd(CpuReferenceGraphExecutor& executor,
             DataType ioType,
             DataType computeType,
             float large)
{
    const auto graph = convFwdGraph(ioType, computeType);
    std::vector<T> x = {static_cast<T>(large), static_cast<T>(1.0f), static_cast<T>(1.0f)};
    std::vector<T> w(x.size(), static_cast<T>(1.0f));
    T y = static_cast<T>(0.0f);

    // The executor takes a mutable buffer; a copy keeps the builder's own bytes intact.
    auto buffer = bytesOf(graph);
    executor.execute(
        buffer.data(), buffer.size(), {{X_UID, x.data()}, {W_UID, w.data()}, {Y_UID, &y}});
    return y;
}

template <typename T>
bool sameBits(const T& lhs, const T& rhs)
{
    return std::memcmp(&lhs, &rhs, sizeof(T)) == 0;
}

} // namespace

// NOLINTBEGIN(readability-identifier-naming) -- gtest macro-generated names

TEST(TestReferenceComputePolicy, EffectiveComputeTypeRaisesNarrowTypesByDefault)
{
    constexpr auto POLICY = ReferenceComputePolicy::AT_LEAST_FLOAT;
    static_assert(effectiveComputeType(DataType::HALF, POLICY) == DataType::FLOAT);
    static_assert(effectiveComputeType(DataType::BFLOAT16, POLICY) == DataType::FLOAT);
    static_assert(effectiveComputeType(DataType::FP8_E4M3, POLICY) == DataType::FLOAT);
    static_assert(effectiveComputeType(DataType::FP4_E2M1, POLICY) == DataType::FLOAT);
    static_assert(effectiveComputeType(DataType::FLOAT, POLICY) == DataType::FLOAT);
    static_assert(effectiveComputeType(DataType::DOUBLE, POLICY) == DataType::DOUBLE);
    static_assert(effectiveComputeType(DataType::INT32, POLICY) == DataType::INT32);

    // Every floating-point type narrower than FLOAT runs in FLOAT; FLOAT, DOUBLE, the integer
    // types, BOOLEAN and UNSET are kept.
    const std::set<DataType> raised = {DataType::HALF,
                                       DataType::BFLOAT16,
                                       DataType::FP8_E4M3,
                                       DataType::FP8_E5M2,
                                       DataType::FP8_E4M3_FNUZ,
                                       DataType::FP8_E5M2_FNUZ,
                                       DataType::FP8_E8M0,
                                       DataType::FP6_E2M3,
                                       DataType::FP6_E3M2,
                                       DataType::FP4_E2M1};
    for(const auto type : EnumValuesDataType())
    {
        const auto expected = raised.count(type) != 0 ? DataType::FLOAT : type;
        EXPECT_EQ(effectiveComputeType(type, POLICY), expected) << EnumNameDataType(type);
    }
}

TEST(TestReferenceComputePolicy, EffectiveComputeTypeKeepsEveryTypeUnderGraphPolicy)
{
    for(const auto type : EnumValuesDataType())
    {
        EXPECT_EQ(effectiveComputeType(type, ReferenceComputePolicy::GRAPH), type)
            << EnumNameDataType(type);
    }
}

TEST(TestReferenceComputePolicy, ParseAndToStringRoundTrip)
{
    for(const auto policy : {ReferenceComputePolicy::AT_LEAST_FLOAT, ReferenceComputePolicy::GRAPH})
    {
        EXPECT_EQ(parseReferenceComputePolicy(toString(policy)), policy);
    }
    EXPECT_EQ(toString(ReferenceComputePolicy::AT_LEAST_FLOAT), "float");
    EXPECT_EQ(toString(ReferenceComputePolicy::GRAPH), "graph");
}

TEST(TestReferenceComputePolicy, ParseIsCaseInsensitiveAndRejectsOtherSpellings)
{
    EXPECT_EQ(parseReferenceComputePolicy("FLOAT"), ReferenceComputePolicy::AT_LEAST_FLOAT);
    EXPECT_EQ(parseReferenceComputePolicy("Graph"), ReferenceComputePolicy::GRAPH);

    for(const std::string text : {"", "half", "double", "at_least_float", "node", " graph"})
    {
        EXPECT_FALSE(parseReferenceComputePolicy(text).has_value()) << "'" << text << "'";
    }
}

TEST(TestReferenceComputePolicy, ApplyChangesNothingUnderGraphPolicy)
{
    const auto graph = pointwiseGraph({DataType::HALF, DataType::BFLOAT16});
    EXPECT_FALSE(applyReferenceComputePolicy(
                     graph.GetBufferPointer(), graph.GetSize(), ReferenceComputePolicy::GRAPH)
                     .has_value());
}

TEST(TestReferenceComputePolicy, ApplyChangesNothingWithoutNarrowCompute)
{
    for(const auto& computeTypes :
        {std::vector<DataType>{},
         std::vector<DataType>{DataType::FLOAT},
         std::vector<DataType>{DataType::DOUBLE, DataType::FLOAT},
         std::vector<DataType>{DataType::UNSET, DataType::INT32, DataType::BOOLEAN}})
    {
        const auto graph = pointwiseGraph(computeTypes);
        EXPECT_FALSE(applyReferenceComputePolicy(graph.GetBufferPointer(),
                                                 graph.GetSize(),
                                                 ReferenceComputePolicy::AT_LEAST_FLOAT)
                         .has_value());
    }
}

TEST(TestReferenceComputePolicy, ApplyRaisesQuantizedComputeAndKeepsIntegerCompute)
{
    const std::vector<DataType> computeTypes
        = {DataType::FP8_E4M3, DataType::INT32, DataType::FP4_E2M1, DataType::UNSET};
    const auto graph = pointwiseGraph(computeTypes);

    const auto rewritten = applyReferenceComputePolicy(
        graph.GetBufferPointer(), graph.GetSize(), ReferenceComputePolicy::AT_LEAST_FLOAT);

    ASSERT_TRUE(rewritten.has_value());
    EXPECT_EQ(nodeComputeTypes(rewritten->data()),
              (std::vector<DataType>{
                  DataType::FLOAT, DataType::INT32, DataType::FLOAT, DataType::UNSET}));
}

TEST(TestReferenceComputePolicy, ApplyRewritesNarrowNodesInACopyAndLeavesTheInput)
{
    const std::vector<DataType> computeTypes
        = {DataType::HALF, DataType::FLOAT, DataType::BFLOAT16, DataType::DOUBLE, DataType::HALF};
    const auto graph = pointwiseGraph(computeTypes);
    const auto before = bytesOf(graph);

    const auto rewritten = applyReferenceComputePolicy(
        graph.GetBufferPointer(), graph.GetSize(), ReferenceComputePolicy::AT_LEAST_FLOAT);

    ASSERT_TRUE(rewritten.has_value());
    EXPECT_TRUE(verifies(*rewritten));
    EXPECT_EQ(
        nodeComputeTypes(rewritten->data()),
        (std::vector<DataType>{
            DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT}));
    // Nothing but the compute types differs in meaning: the graph-level types are the graph's own.
    EXPECT_EQ(GetGraph(rewritten->data())->compute_data_type(), DataType::HALF);
    EXPECT_EQ(GetGraph(rewritten->data())->tensors()->size(), computeTypes.size() * 2);

    // The input buffer is byte for byte what it was, and so are its node compute types.
    EXPECT_EQ(bytesOf(graph), before);
    EXPECT_EQ(nodeComputeTypes(graph.GetBufferPointer()), computeTypes);
}

TEST(TestReferenceComputePolicy, ApplyUnwrapsAGraphAndPlanContainer)
{
    const auto graph = pointwiseGraph({DataType::BFLOAT16});
    const auto container = hipdnn_flatbuffers_sdk::flatbuffer_utilities::buildGraphAndPlanContainer(
        graph.GetBufferPointer(), graph.GetSize(), nullptr, 0);

    const auto rewritten = applyReferenceComputePolicy(
        container.data(), container.size(), ReferenceComputePolicy::AT_LEAST_FLOAT);

    ASSERT_TRUE(rewritten.has_value());
    EXPECT_TRUE(verifies(*rewritten));
    EXPECT_EQ(nodeComputeTypes(rewritten->data()), std::vector<DataType>{DataType::FLOAT});
}

// The slow path, for a buffer whose compute type field cannot be changed in place.
TEST(TestReferenceComputePolicy, RepackRewritesNodeComputeTypesAndKeepsTheGraph)
{
    const auto graph = pointwiseGraph({DataType::HALF, DataType::DOUBLE, DataType::BFLOAT16});

    const auto repacked
        = repackGraphWithComputePolicy(bytesOf(graph), ReferenceComputePolicy::AT_LEAST_FLOAT);

    EXPECT_TRUE(verifies(repacked));
    EXPECT_EQ(nodeComputeTypes(repacked.data()),
              (std::vector<DataType>{DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT}));
    EXPECT_EQ(GetGraph(repacked.data())->tensors()->size(), 6U);
    EXPECT_EQ(GetGraph(repacked.data())->nodes()->Get(0)->attributes_type(),
              NodeAttributes::PointwiseAttributes);
}

TEST(TestReferenceComputePolicy, ExecutorDefaultsToRaisingNarrowCompute)
{
    EXPECT_EQ(CpuReferenceGraphExecutor().policy(), ReferenceComputePolicy::AT_LEAST_FLOAT);
    EXPECT_EQ(CpuReferenceGraphExecutor(ReferenceComputePolicy::GRAPH).policy(),
              ReferenceComputePolicy::GRAPH);
}

// 2048 + 1 is not representable in half, so a half accumulator drops each 1 (ties go to even):
// 2048 + 1 + 1 comes out as 2048 where float gives 2050. bfloat16 does the same from 256.
TEST(TestReferenceComputePolicy, DefaultExecutorMatchesWideComputeBitForBit)
{
    CpuReferenceGraphExecutor executor;

    const auto wideIeee = runConvFwd<half>(executor, DataType::HALF, DataType::FLOAT, 2048.0f);
    EXPECT_EQ(static_cast<float>(wideIeee), 2050.0f);
    EXPECT_TRUE(
        sameBits(runConvFwd<half>(executor, DataType::HALF, DataType::HALF, 2048.0f), wideIeee));

    const auto wideBrain
        = runConvFwd<bfloat16>(executor, DataType::BFLOAT16, DataType::FLOAT, 256.0f);
    EXPECT_EQ(static_cast<float>(wideBrain), 258.0f);
    EXPECT_TRUE(sameBits(
        runConvFwd<bfloat16>(executor, DataType::BFLOAT16, DataType::BFLOAT16, 256.0f), wideBrain));
}

TEST(TestReferenceComputePolicy, GraphPolicyExecutorFollowsTheNodeCompute)
{
    CpuReferenceGraphExecutor executor(ReferenceComputePolicy::GRAPH);

    const auto narrowIeee = runConvFwd<half>(executor, DataType::HALF, DataType::HALF, 2048.0f);
    const auto wideIeee = runConvFwd<half>(executor, DataType::HALF, DataType::FLOAT, 2048.0f);
    EXPECT_EQ(static_cast<float>(narrowIeee), 2048.0f);
    EXPECT_EQ(static_cast<float>(wideIeee), 2050.0f);
    EXPECT_FALSE(sameBits(narrowIeee, wideIeee));

    const auto narrowBrain
        = runConvFwd<bfloat16>(executor, DataType::BFLOAT16, DataType::BFLOAT16, 256.0f);
    const auto wideBrain
        = runConvFwd<bfloat16>(executor, DataType::BFLOAT16, DataType::FLOAT, 256.0f);
    EXPECT_EQ(static_cast<float>(narrowBrain), 256.0f);
    EXPECT_EQ(static_cast<float>(wideBrain), 258.0f);
    EXPECT_FALSE(sameBits(narrowBrain, wideBrain));
}

// A node that already computes wide is not touched by either policy.
TEST(TestReferenceComputePolicy, WideComputeIsKeptByBothPolicies)
{
    for(const auto policy : {ReferenceComputePolicy::AT_LEAST_FLOAT, ReferenceComputePolicy::GRAPH})
    {
        CpuReferenceGraphExecutor executor(policy);
        EXPECT_EQ(static_cast<float>(
                      runConvFwd<half>(executor, DataType::HALF, DataType::DOUBLE, 2048.0f)),
                  2050.0f)
            << toString(policy);
    }

    const auto graph = convFwdGraph(DataType::HALF, DataType::DOUBLE);
    EXPECT_FALSE(applyReferenceComputePolicy(graph.GetBufferPointer(),
                                             graph.GetSize(),
                                             ReferenceComputePolicy::AT_LEAST_FLOAT)
                     .has_value());
}

TEST(TestReferenceComputePolicy, ExecutorAcceptsTheGraphUnderBothPolicies)
{
    const auto graph = convFwdGraph(DataType::HALF, DataType::HALF);
    auto buffer = bytesOf(graph);
    for(const auto policy : {ReferenceComputePolicy::AT_LEAST_FLOAT, ReferenceComputePolicy::GRAPH})
    {
        CpuReferenceGraphExecutor executor(policy);
        EXPECT_TRUE(executor.isApplicable(buffer.data(), buffer.size())) << toString(policy);
    }
}

// A node that asks for fp8 compute runs in FLOAT by default, bit for bit like its FLOAT twin; the
// GRAPH policy keeps fp8 compute, which no reference implements, so the node is declined.
TEST(TestReferenceComputePolicy, QuantizedComputeRunsInFloatByDefaultAndIsDeclinedUnderGraph)
{
    CpuReferenceGraphExecutor floatExecutor;
    const auto wide = runConvFwd<half>(floatExecutor, DataType::HALF, DataType::FLOAT, 2048.0f);
    EXPECT_TRUE(sameBits(
        runConvFwd<half>(floatExecutor, DataType::HALF, DataType::FP8_E4M3, 2048.0f), wide));

    const auto graph = convFwdGraph(DataType::HALF, DataType::FP8_E4M3);
    auto buffer = bytesOf(graph);
    EXPECT_TRUE(floatExecutor.isApplicable(buffer.data(), buffer.size()));
    CpuReferenceGraphExecutor graphExecutor(ReferenceComputePolicy::GRAPH);
    EXPECT_FALSE(graphExecutor.isApplicable(buffer.data(), buffer.size()));
}

// NOLINTEND(readability-identifier-naming)
