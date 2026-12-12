// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <algorithm>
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

// A buffer that holds no valid graph is left to the executor's own validation: the policy path
// must not read it.
TEST(TestReferenceComputePolicy, ApplyReturnsNulloptForABufferThatIsNoGraph)
{
    const auto graph = pointwiseGraph({DataType::HALF});
    const auto valid = bytesOf(graph);
    auto truncated = valid;
    truncated.resize(valid.size() / 2);
    ASSERT_TRUE(verifies(valid));
    ASSERT_FALSE(verifies(truncated));
    const std::vector<uint8_t> garbage(64, 0xFF);
    const std::vector<uint8_t> tiny = {1, 2, 3};

    constexpr auto POLICY = ReferenceComputePolicy::AT_LEAST_FLOAT;
    EXPECT_FALSE(applyReferenceComputePolicy(nullptr, 0, POLICY).has_value());
    EXPECT_FALSE(applyReferenceComputePolicy(nullptr, valid.size(), POLICY).has_value());
    EXPECT_FALSE(applyReferenceComputePolicy(valid.data(), 0, POLICY).has_value());
    EXPECT_FALSE(
        applyReferenceComputePolicy(truncated.data(), truncated.size(), POLICY).has_value());
    EXPECT_FALSE(applyReferenceComputePolicy(garbage.data(), garbage.size(), POLICY).has_value());
    EXPECT_FALSE(applyReferenceComputePolicy(tiny.data(), tiny.size(), POLICY).has_value());
}

// The policy must not change how the executor reports a buffer that is no graph: both policies
// throw std::invalid_argument, from isApplicable and from execute.
TEST(TestReferenceComputePolicy, ExecutorReportsABufferThatIsNoGraphUnderBothPolicies)
{
    const auto graph = pointwiseGraph({DataType::HALF});
    auto truncated = bytesOf(graph);
    truncated.resize(truncated.size() / 2);
    std::vector<uint8_t> garbage(64, 0xFF);

    for(const auto policy : {ReferenceComputePolicy::AT_LEAST_FLOAT, ReferenceComputePolicy::GRAPH})
    {
        CpuReferenceGraphExecutor executor(policy);
        const std::unordered_map<int64_t, void*> noVariants;
        const std::string label(toString(policy));

        EXPECT_THROW(executor.isApplicable(nullptr, 0), std::invalid_argument) << label;
        EXPECT_THROW(executor.execute(nullptr, 0, noVariants), std::invalid_argument) << label;
        EXPECT_THROW(executor.isApplicable(truncated.data(), truncated.size()),
                     std::invalid_argument)
            << label;
        EXPECT_THROW(executor.execute(truncated.data(), truncated.size(), noVariants),
                     std::invalid_argument)
            << label;
        EXPECT_THROW(executor.isApplicable(garbage.data(), garbage.size()), std::invalid_argument)
            << label;
        EXPECT_THROW(executor.execute(garbage.data(), garbage.size(), noVariants),
                     std::invalid_argument)
            << label;
    }
}

#ifdef HIPDNN_ENABLE_SDPA
namespace
{

namespace ragged = hipdnn_test_sdk::utilities::ragged_densify_test;

struct RaggedSdpaResult
{
    std::vector<half> o;
    std::vector<float> lse;
};

// A one-node ragged forward SDPA graph over HALF tensors whose node asks for HALF compute. No
// native ragged plan takes HALF, so the executor runs it as its dense padded equivalent.
std::vector<uint8_t> raggedHalfSdpaWithHalfCompute()
{
    return ragged::editGraph(
        ragged::raggedGraph(false, false, true, DataType::HALF),
        [](GraphT& graph) { graph.nodes.front()->compute_data_type = DataType::HALF; });
}

std::vector<half> toHalf(const std::vector<float>& values)
{
    std::vector<half> out;
    out.reserve(values.size());
    for(const auto value : values)
    {
        out.push_back(static_cast<half>(value));
    }
    return out;
}

RaggedSdpaResult runRaggedSdpa(CpuReferenceGraphExecutor& executor, std::vector<uint8_t> graph)
{
    auto q = toHalf(ragged::packedValues(10, ragged::H * ragged::D, 11));
    auto k = toHalf(ragged::packedValues(13, ragged::H * ragged::D, 12));
    auto v = toHalf(ragged::packedValues(13, ragged::H * ragged::D, 13));
    auto qOffsets = ragged::Q_TOKENS;
    auto kvOffsets = ragged::KV_TOKENS;
    RaggedSdpaResult result{std::vector<half>(10 * ragged::H * ragged::D, static_cast<half>(-7.0F)),
                            std::vector<float>(10 * ragged::H, -7.0F)};

    executor.execute(graph.data(),
                     graph.size(),
                     {{ragged::Q, q.data()},
                      {ragged::K, k.data()},
                      {ragged::V, v.data()},
                      {ragged::O, result.o.data()},
                      {ragged::STATS, result.lse.data()},
                      {ragged::Q_OFFSETS, qOffsets.data()},
                      {ragged::KV_OFFSETS, kvOffsets.data()}});
    return result;
}

} // namespace

// The policy output is a bare graph copy even when the input is a graph-and-plan container, and
// the dense rewrite of a ragged SDPA graph reads a bare graph. A ragged graph with a narrow node
// compute type therefore runs from a container only because the executor hands the rewritten copy
// to the dense rewrite: dropping the copy on that path leaves the rewrite a container it declines.
TEST(TestReferenceComputePolicy, RaggedSdpaInAContainerRunsAsDenseUnderTheDefaultPolicy)
{
    const auto bare = raggedHalfSdpaWithHalfCompute();
    const auto container = hipdnn_flatbuffers_sdk::flatbuffer_utilities::buildGraphAndPlanContainer(
        bare.data(), bare.size(), nullptr, 0);
    const std::vector<uint8_t> wrapped(container.data(), container.data() + container.size());

    CpuReferenceGraphExecutor executor;
    auto bareCopy = bare;
    auto wrappedCopy = wrapped;
    ASSERT_TRUE(executor.isApplicable(bareCopy.data(), bareCopy.size()));
    EXPECT_TRUE(executor.isApplicable(wrappedCopy.data(), wrappedCopy.size()));

    const auto fromBare = runRaggedSdpa(executor, bare);
    RaggedSdpaResult fromWrapped;
    ASSERT_NO_THROW(fromWrapped = runRaggedSdpa(executor, wrapped));

    // Every live token is written, so no -7 sentinel is left in O.
    for(const auto value : fromBare.o)
    {
        EXPECT_NE(static_cast<float>(value), -7.0F);
    }
    ASSERT_EQ(fromWrapped.o.size(), fromBare.o.size());
    EXPECT_EQ(
        std::memcmp(fromWrapped.o.data(), fromBare.o.data(), fromBare.o.size() * sizeof(half)), 0);
    EXPECT_EQ(fromWrapped.lse, fromBare.lse);
}
#endif

// The fused convolution forward graph of the conv + scale + bias + relu bundles, with their type mix:
// a float virtual chain, a bfloat16 per-channel bias, a baked bfloat16 scale, a bfloat16 output and a
// bfloat16 compute type on the bias node. The scale is a pass-by-value scalar: its value is the
// graph's (0.5), whatever its variant-pack slot holds, so the slot is filled with 7 here.
TEST(TestReferenceComputePolicy, FusedConvScaleBiasReluWithMixedTypesMatchesFloat64)
{
    constexpr int64_t N = 2;
    constexpr int64_t C = 4;
    constexpr int64_t K = 3;
    constexpr int64_t Q = 5;
    enum : int64_t
    {
        FUSED_CONV_Y = 0,
        FUSED_SCALED,
        FUSED_BIASED,
        FUSED_OUTPUT,
        FUSED_SCALE,
        FUSED_BIAS,
        FUSED_WEIGHT,
        FUSED_INPUT
    };
    const std::vector<int64_t> yDims = {N, K, Q};
    const std::vector<int64_t> yStrides = {Q * K, 1, K};
    const std::vector<int64_t> xDims = {N, C, Q};
    const std::vector<int64_t> xStrides = {Q * C, 1, C};
    const std::vector<int64_t> wDims = {K, C, 1};
    const std::vector<int64_t> wStrides = {C, 1, C};
    const std::vector<int64_t> bDims = {1, K, 1};
    const std::vector<int64_t> bStrides = {K, 1, K};
    const std::vector<int64_t> sDims = {1, 1, 1};
    const std::vector<int64_t> sStrides = {1, 1, 1};
    const std::vector<int64_t> zero = {0};
    const std::vector<int64_t> one = {1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    for(const int64_t uid : {FUSED_CONV_Y, FUSED_SCALED, FUSED_BIASED})
    {
        tensors.push_back(CreateTensorAttributesDirect(
            builder, uid, "chain", DataType::FLOAT, &yStrides, &yDims, /*virtual_=*/true));
    }
    tensors.push_back(CreateTensorAttributesDirect(
        builder, FUSED_OUTPUT, "out", DataType::BFLOAT16, &yStrides, &yDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder,
                                     FUSED_SCALE,
                                     "scale",
                                     DataType::BFLOAT16,
                                     &sStrides,
                                     &sDims,
                                     false,
                                     TensorValue::BFloat16Value,
                                     builder.CreateStruct(BFloat16Value(0.5F)).Union()));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, FUSED_BIAS, "bias", DataType::BFLOAT16, &bStrides, &bDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, FUSED_WEIGHT, "w", DataType::BFLOAT16, &wStrides, &wDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, FUSED_INPUT, "x", DataType::BFLOAT16, &xStrides, &xDims));

    const auto pointwise
        = [&](PointwiseMode mode, int64_t in0, flatbuffers::Optional<int64_t> in1, int64_t out) {
              return CreatePointwiseAttributes(builder,
                                               mode,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               in0,
                                               in1,
                                               flatbuffers::nullopt,
                                               out)
                  .Union();
          };
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(
        CreateNodeDirect(builder,
                         "conv",
                         DataType::FLOAT,
                         NodeAttributes::ConvolutionFwdAttributes,
                         CreateConvolutionFwdAttributesDirect(builder,
                                                              FUSED_INPUT,
                                                              FUSED_WEIGHT,
                                                              FUSED_CONV_Y,
                                                              &zero,
                                                              &zero,
                                                              &one,
                                                              &one,
                                                              ConvMode::CROSS_CORRELATION)
                             .Union()));
    nodes.push_back(
        CreateNodeDirect(builder,
                         "scale",
                         DataType::FLOAT,
                         NodeAttributes::PointwiseAttributes,
                         pointwise(PointwiseMode::MUL, FUSED_CONV_Y, FUSED_SCALE, FUSED_SCALED)));
    nodes.push_back(
        CreateNodeDirect(builder,
                         "bias",
                         DataType::BFLOAT16,
                         NodeAttributes::PointwiseAttributes,
                         pointwise(PointwiseMode::ADD, FUSED_SCALED, FUSED_BIAS, FUSED_BIASED)));
    nodes.push_back(CreateNodeDirect(
        builder,
        "relu",
        DataType::FLOAT,
        NodeAttributes::PointwiseAttributes,
        pointwise(PointwiseMode::RELU_FWD, FUSED_BIASED, flatbuffers::nullopt, FUSED_OUTPUT)));
    builder.Finish(CreateGraphDirect(builder,
                                     "fused_conv",
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     DataType::BFLOAT16,
                                     &tensors,
                                     &nodes));

    // Values exact in bfloat16, so the float64 oracle sees what the executor sees.
    std::vector<bfloat16> x(static_cast<size_t>(N * Q * C));
    std::vector<bfloat16> w(static_cast<size_t>(K * C));
    std::vector<bfloat16> bias(static_cast<size_t>(K));
    for(size_t i = 0; i < x.size(); ++i)
    {
        x[i] = bfloat16(static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25F);
    }
    for(size_t i = 0; i < w.size(); ++i)
    {
        w[i] = bfloat16(static_cast<float>(static_cast<int>(i % 5) - 2) * 0.5F);
    }
    for(size_t i = 0; i < bias.size(); ++i)
    {
        bias[i] = bfloat16(static_cast<float>(i) * 0.25F - 0.25F);
    }
    bfloat16 scaleSlot(7.0F);

    for(const auto policy : {ReferenceComputePolicy::AT_LEAST_FLOAT, ReferenceComputePolicy::GRAPH})
    {
        std::vector<bfloat16> out(static_cast<size_t>(N * Q * K), bfloat16(-99.0F));
        const std::unordered_map<int64_t, void*> variantPack = {{FUSED_INPUT, x.data()},
                                                                {FUSED_WEIGHT, w.data()},
                                                                {FUSED_BIAS, bias.data()},
                                                                {FUSED_SCALE, &scaleSlot},
                                                                {FUSED_OUTPUT, out.data()}};
        CpuReferenceGraphExecutor executor(policy);
        executor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);

        for(int64_t n = 0; n < N; ++n)
        {
            for(int64_t q = 0; q < Q; ++q)
            {
                for(int64_t k = 0; k < K; ++k)
                {
                    double conv = 0.0;
                    for(int64_t c = 0; c < C; ++c)
                    {
                        conv += static_cast<double>(static_cast<float>(
                                    x[static_cast<size_t>(n * Q * C + q * C + c)]))
                                * static_cast<double>(
                                    static_cast<float>(w[static_cast<size_t>(k * C + c)]));
                    }
                    const double expected = std::max(
                        0.5 * conv
                            + static_cast<double>(static_cast<float>(bias[static_cast<size_t>(k)])),
                        0.0);
                    EXPECT_EQ(static_cast<float>(out[static_cast<size_t>(n * Q * K + q * K + k)]),
                              static_cast<float>(bfloat16(static_cast<float>(expected))))
                        << "policy " << toString(policy) << " at n " << n << " q " << q << " k "
                        << k;
                }
            }
        }
    }
}

// NOLINTEND(readability-identifier-naming)
