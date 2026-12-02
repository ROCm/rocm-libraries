// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hipblaslt/hipblaslt.h>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/MockGraph.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "HipdnnEnginePluginHandle.hpp"
#include "TestWorkarounds.hpp"
#include "engines/plans/HipblasltMatmulPlanBuilder.hpp"

using namespace hipblaslt_plugin;
using namespace hipdnn_plugin_sdk;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace hipdnn_test_sdk::utilities;

namespace
{

using PointwiseMode = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;

// Re-serializes a test-helper matmul graph with the virtual layout a frontend emits:
// every fused intermediate (the matmul output when bias or activation follows, the
// bias output when activation follows) is virtual and every other tensor is not.
// Each tensor named in `flipped` then has its virtual flag inverted. The test graph
// helper names the tensors A, B, bias, C_matmul, C_bias and C.
flatbuffers::FlatBufferBuilder frontendVirtualLayout(const flatbuffers::FlatBufferBuilder& source,
                                                     const std::set<std::string>& flipped = {})
{
    return hipdnn_test_sdk::utilities::mutateGraph(source, [&flipped](auto& graph) {
        const size_t nodeCount = graph.nodes.size();
        for(const auto& tensor : graph.tensors)
        {
            const bool intermediate = (tensor->name == "C_matmul" && nodeCount > 1)
                                      || (tensor->name == "C_bias" && nodeCount > 2);
            tensor->virtual_ = intermediate != (flipped.count(tensor->name) != 0);
        }
    });
}

// Re-serializes the graph with the named tensor's strides replaced.
flatbuffers::FlatBufferBuilder withTensorStrides(const flatbuffers::FlatBufferBuilder& source,
                                                 const std::string& tensorName,
                                                 const std::vector<int64_t>& strides)
{
    return hipdnn_test_sdk::utilities::mutateGraph(source, [&](auto& graph) {
        for(const auto& tensor : graph.tensors)
        {
            if(tensor->name == tensorName)
            {
                tensor->strides = strides;
            }
        }
    });
}

// Bias node whose operands are in_0 = bias, in_1 = matmul output when `biasFirst` is set.
flatbuffers::FlatBufferBuilder
    createMatmulBiasGraph(bool doBias, PointwiseMode activMode, bool biasFirst = false)
{
    return createValidMatmulBiasActivGraph({4, 8},
                                           {8, 1},
                                           {8, 5},
                                           {5, 1},
                                           {4, 5},
                                           {5, 1},
                                           doBias,
                                           activMode,
                                           std::nullopt,
                                           std::nullopt,
                                           std::nullopt,
                                           hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                           std::nullopt,
                                           biasFirst);
}

flatbuffers::FlatBufferBuilder createFusedGraph(bool doBias,
                                                PointwiseMode activMode,
                                                const std::set<std::string>& flipped = {},
                                                bool biasFirst = false)
{
    return frontendVirtualLayout(createMatmulBiasGraph(doBias, activMode, biasFirst), flipped);
}

// Re-serializes the graph with the named tensor's data type replaced.
flatbuffers::FlatBufferBuilder
    withTensorDataType(const flatbuffers::FlatBufferBuilder& source,
                       const std::string& tensorName,
                       hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    return hipdnn_test_sdk::utilities::mutateGraph(source, [&](auto& graph) {
        for(const auto& tensor : graph.tensors)
        {
            if(tensor->name == tensorName)
            {
                tensor->data_type = type;
            }
        }
    });
}

} // namespace

// Host-only fixture: the default handle is never used because the virtual and
// bias checks run before plan construction. Without a GPU handle every graph is
// eventually rejected, so the decline cause is asserted from the plugin log.
class TestHipblasltMatmulPlanBuilderDecline : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // Other suites install their own plugin logging callback; route plugin logs to
        // the shared recorder so tests can assert decline causes.
        hipdnn_plugin_sdk::logging::initializeCallbackLogging(
            "hipblaslt_plugin_tests",
            hipdnn_test_sdk::utilities::initializeTestLogRecordingShared());
    }

    HipblasltMatmulPlanBuilder _planBuilder;
    HipdnnEnginePluginHandle _handle{};
};

// One fusion shape and the tensors whose virtual flag is flipped, one per case,
// with the role the decline message names.
struct VirtualCase
{
    const char* shape;
    bool doBias;
    PointwiseMode activMode;
    const char* tensorName;
    const char* role;
};

class TestHipblasltMatmulPlanBuilderDeclineRoles : public TestHipblasltMatmulPlanBuilderDecline,
                                                   public ::testing::WithParamInterface<VirtualCase>
{
};

TEST_P(TestHipblasltMatmulPlanBuilderDeclineRoles, IsApplicableDeclinesFlippedVirtualFlag)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto& param = GetParam();
    const auto builder = createFusedGraph(param.doBias, param.activMode, {param.tensorName});
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                          std::string("Matmul: ") + param.role + " tensor must be"))
        << recorder.getRecordedLogsAsString();
}

INSTANTIATE_TEST_SUITE_P(
    Roles,
    TestHipblasltMatmulPlanBuilderDeclineRoles,
    ::testing::Values(
        VirtualCase{"matmul", false, PointwiseMode::UNSET, "A", "A"},
        VirtualCase{"matmul", false, PointwiseMode::UNSET, "B", "B"},
        VirtualCase{"matmul", false, PointwiseMode::UNSET, "C_matmul", "matmul output"},
        VirtualCase{"matmul_bias", true, PointwiseMode::UNSET, "A", "A"},
        VirtualCase{"matmul_bias", true, PointwiseMode::UNSET, "B", "B"},
        VirtualCase{"matmul_bias", true, PointwiseMode::UNSET, "bias", "bias input"},
        VirtualCase{"matmul_bias", true, PointwiseMode::UNSET, "C_matmul", "matmul output"},
        VirtualCase{"matmul_bias", true, PointwiseMode::UNSET, "C_bias", "bias output"},
        VirtualCase{"matmul_act", false, PointwiseMode::RELU_FWD, "A", "A"},
        VirtualCase{"matmul_act", false, PointwiseMode::RELU_FWD, "B", "B"},
        VirtualCase{"matmul_act", false, PointwiseMode::RELU_FWD, "C_matmul", "matmul output"},
        VirtualCase{"matmul_act", false, PointwiseMode::RELU_FWD, "C", "activation output"},
        VirtualCase{"matmul_bias_act", true, PointwiseMode::RELU_FWD, "A", "A"},
        VirtualCase{"matmul_bias_act", true, PointwiseMode::RELU_FWD, "B", "B"},
        VirtualCase{"matmul_bias_act", true, PointwiseMode::RELU_FWD, "bias", "bias input"},
        VirtualCase{"matmul_bias_act", true, PointwiseMode::RELU_FWD, "C_matmul", "matmul output"},
        VirtualCase{"matmul_bias_act", true, PointwiseMode::RELU_FWD, "C_bias", "bias output"},
        VirtualCase{"matmul_bias_act", true, PointwiseMode::RELU_FWD, "C", "activation output"}),
    [](const ::testing::TestParamInfo<VirtualCase>& info) {
        return std::string(info.param.shape) + "_" + info.param.tensorName;
    });

// The virtual layout a frontend emits for each fusion shape is not declined for
// virtuality.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableDoesNotDeclineFrontendVirtualLayout)
{
    const std::array<std::pair<bool, PointwiseMode>, 4> shapes{{{false, PointwiseMode::UNSET},
                                                                {true, PointwiseMode::UNSET},
                                                                {false, PointwiseMode::RELU_FWD},
                                                                {true, PointwiseMode::RELU_FWD}}};
    for(const auto& [doBias, activMode] : shapes)
    {
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        const auto builder = createFusedGraph(doBias, activMode);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        (void)_planBuilder.isApplicable(_handle, graph);
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "tensor must be"))
            << recorder.getRecordedLogsAsString();
    }
}

// The bias is whichever bias-node operand is not the matmul output, in either position.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableDeclinesVirtualBiasInFirstOperand)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = createFusedGraph(true, PointwiseMode::RELU_FWD, {"bias"}, true);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_INFO, "Matmul: bias input tensor must be non-virtual"))
        << recorder.getRecordedLogsAsString();
}

TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableDoesNotDeclineFrontendLayoutBiasFirst)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = createFusedGraph(true, PointwiseMode::RELU_FWD, {}, true);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    (void)_planBuilder.isApplicable(_handle, graph);
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "tensor must be"))
        << recorder.getRecordedLogsAsString();
}

// A frontend-layout graph that reaches the activation compute-type check and fails only it.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableDeclinesActivationComputeTypeMismatch)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = hipdnn_test_sdk::utilities::mutateGraph(
        createFusedGraph(true, PointwiseMode::GELU_APPROX_TANH_FWD), [](auto& graph) {
            graph.nodes.at(2)->compute_data_type
                = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF;
        });
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(recorder.hasLogContaining(
        HIPDNN_SEV_INFO, "Activation node compute data type must be equal to matmul"))
        << recorder.getRecordedLogsAsString();
}

TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableDeclinesLeakyRelu)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = frontendVirtualLayout(
        createValidMatmulBiasActivGraph({4, 8},
                                        {8, 1},
                                        {8, 5},
                                        {5, 1},
                                        {4, 5},
                                        {5, 1},
                                        false,
                                        PointwiseMode::RELU_FWD,
                                        0.f,
                                        std::nullopt,
                                        std::nullopt,
                                        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                        0.01f));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "Leaky relu"))
        << recorder.getRecordedLogsAsString();
}

// The bias of a [4, 5] output has dims [1, 5]; hipBLASLt reads it as a packed
// vector of 5 elements. Strides of size-1 dims do not affect the layout.
struct BiasStridesCase
{
    std::vector<int64_t> strides;
    bool packed;
};

class TestHipblasltMatmulPlanBuilderBiasStridesCases
    : public TestHipblasltMatmulPlanBuilderDecline,
      public ::testing::WithParamInterface<BiasStridesCase>
{
};

TEST_P(TestHipblasltMatmulPlanBuilderBiasStridesCases, IsApplicableDeclinesNonPackedBias)
{
    for(const auto activMode : {PointwiseMode::UNSET, PointwiseMode::RELU_FWD})
    {
        for(const bool biasFirst : {false, true})
        {
            const auto recorder
                = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
            const auto builder = withTensorStrides(
                createMatmulBiasGraph(true, activMode, biasFirst), "bias", GetParam().strides);
            const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

            (void)_planBuilder.isApplicable(_handle, graph);
            EXPECT_EQ(
                recorder.hasLogContaining(HIPDNN_SEV_INFO, "Matmul: bias strides must be packed"),
                !GetParam().packed)
                << "biasFirst=" << biasFirst << "\n"
                << recorder.getRecordedLogsAsString();
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Strides,
                         TestHipblasltMatmulPlanBuilderBiasStridesCases,
                         ::testing::Values(BiasStridesCase{{5, 1}, true},
                                           BiasStridesCase{{0, 1}, true},
                                           BiasStridesCase{{99, 1}, true},
                                           BiasStridesCase{{5, 2}, false},
                                           BiasStridesCase{{5, 0}, false},
                                           BiasStridesCase{{1, 5}, false}));

// The bias input is validated on its own data type, independent of the matmul
// output type (which stays fp32 here). A HALF or BF16 bias on an FP32 graph passes the
// type check; hipBLASLt declines it when it has no kernel.
struct BiasTypeCase
{
    hipdnn_flatbuffers_sdk::data_objects::DataType type;
    bool passesTypeCheck;
};

class TestHipblasltMatmulPlanBuilderBiasTypeCases
    : public TestHipblasltMatmulPlanBuilderDecline,
      public ::testing::WithParamInterface<BiasTypeCase>
{
};

TEST_P(TestHipblasltMatmulPlanBuilderBiasTypeCases, IsApplicableDeclinesUnservedBiasType)
{
    for(const bool biasFirst : {false, true})
    {
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        const auto builder = withTensorDataType(
            createMatmulBiasGraph(true, PointwiseMode::UNSET, biasFirst), "bias", GetParam().type);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        (void)_planBuilder.isApplicable(_handle, graph);
        EXPECT_EQ(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                            "Bias node input and output data types must be"),
                  !GetParam().passesTypeCheck)
            << "biasFirst=" << biasFirst << "\n"
            << recorder.getRecordedLogsAsString();
    }
}

INSTANTIATE_TEST_SUITE_P(
    Types,
    TestHipblasltMatmulPlanBuilderBiasTypeCases,
    ::testing::Values(BiasTypeCase{hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, true},
                      BiasTypeCase{hipdnn_flatbuffers_sdk::data_objects::DataType::HALF, true},
                      BiasTypeCase{hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16, true},
                      BiasTypeCase{hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE, false},
                      BiasTypeCase{hipdnn_flatbuffers_sdk::data_objects::DataType::INT8, false},
                      BiasTypeCase{hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E4M3,
                                   false}));

// Frontend-layout fused graph with batched operands. Tensors are named as in the helper:
// A, B, C_matmul (virtual when fused) and C (the final output of the activation).
static flatbuffers::FlatBufferBuilder createBatchedGraph(const std::vector<int64_t>& aDims,
                                                         const std::vector<int64_t>& aStrides,
                                                         const std::vector<int64_t>& bDims,
                                                         const std::vector<int64_t>& bStrides,
                                                         const std::vector<int64_t>& cDims,
                                                         const std::vector<int64_t>& cStrides,
                                                         PointwiseMode activMode)
{
    return frontendVirtualLayout(createValidMatmulBiasActivGraph(
        aDims, aStrides, bDims, bStrides, cDims, cStrides, false, activMode));
}

// Re-serializes the graph with the named tensor's dims replaced.
static flatbuffers::FlatBufferBuilder withTensorDims(const flatbuffers::FlatBufferBuilder& source,
                                                     const std::string& tensorName,
                                                     const std::vector<int64_t>& dims)
{
    return hipdnn_test_sdk::utilities::mutateGraph(source, [&](auto& graph) {
        for(const auto& tensor : graph.tensors)
        {
            if(tensor->name == tensorName)
            {
                tensor->dims = dims;
            }
        }
    });
}

// hipBLASLt takes one flattened batch count and one batch stride, so the batch axes must
// nest contiguously. The matmul output is the final tensor of a one-node graph, so
// "C_matmul" names the output there. With an activation the matmul output is a virtual
// intermediate and "C" is the final output the layout takes its strides from.
struct BatchStrideCase
{
    const char* name;
    const char* tensorName;
    std::vector<int64_t> strides;
    bool uniform;
    PointwiseMode activMode = PointwiseMode::UNSET;
};

class TestHipblasltMatmulPlanBuilderBatchStrideCases
    : public TestHipblasltMatmulPlanBuilderDecline,
      public ::testing::WithParamInterface<BatchStrideCase>
{
};

TEST_P(TestHipblasltMatmulPlanBuilderBatchStrideCases, IsApplicableDeclinesNonUniformBatchStrides)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    // Dense [2, 3, M, K] x [2, 3, K, N] with a two-axis batch.
    const auto builder = withTensorStrides(createBatchedGraph({2, 3, 4, 8},
                                                              {96, 32, 8, 1},
                                                              {2, 3, 8, 5},
                                                              {120, 40, 5, 1},
                                                              {2, 3, 4, 5},
                                                              {60, 20, 5, 1},
                                                              GetParam().activMode),
                                           GetParam().tensorName,
                                           GetParam().strides);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    (void)_planBuilder.isApplicable(_handle, graph);
    EXPECT_EQ(recorder.hasLogContaining(HIPDNN_SEV_INFO, "are not uniform"), !GetParam().uniform)
        << recorder.getRecordedLogsAsString();
}

INSTANTIATE_TEST_SUITE_P(
    Strides,
    TestHipblasltMatmulPlanBuilderBatchStrideCases,
    ::testing::Values(
        BatchStrideCase{"DenseA", "A", {96, 32, 8, 1}, true},
        BatchStrideCase{"GapInOuterAxisA", "A", {160, 32, 8, 1}, false},
        BatchStrideCase{"GapInOuterAxisB", "B", {200, 40, 5, 1}, false},
        BatchStrideCase{"GapInOuterAxisOutput", "C_matmul", {100, 20, 5, 1}, false},
        BatchStrideCase{"PaddedInnerAxisA", "A", {192, 64, 8, 1}, true},
        BatchStrideCase{
            "FusedGapInOuterAxisFinal", "C", {100, 20, 5, 1}, false, PointwiseMode::RELU_FWD},
        BatchStrideCase{"FusedNestedFinal", "C", {60, 20, 5, 1}, true, PointwiseMode::RELU_FWD}),
    [](const auto& info) { return std::string(info.param.name); });

// A singleton trailing batch axis can carry an arbitrary stride; it never advances, so the
// flattened batch stride comes from the next axis with extent above one.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableAcceptsSingletonBatchAxisStrideOnA)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = withTensorStrides(createBatchedGraph({4, 1, 4, 8},
                                                              {32, 32, 8, 1},
                                                              {4, 1, 8, 5},
                                                              {40, 40, 5, 1},
                                                              {4, 1, 4, 5},
                                                              {20, 20, 5, 1},
                                                              PointwiseMode::UNSET),
                                           "A",
                                           {32, 7, 8, 1});
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    (void)_planBuilder.isApplicable(_handle, graph);
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "are not uniform"))
        << recorder.getRecordedLogsAsString();
}

// A fused final output with a singleton batch axis keeps the matmul output's flattened batch
// stride, so it is not declined for a batch stride or batch dimensions mismatch.
TEST_F(TestHipblasltMatmulPlanBuilderDecline,
       IsApplicableDoesNotDeclineFusedFinalWithSingletonBatchAxis)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    // The virtual matmul output is packed; the final output keeps a stride of 5 on the
    // singleton axis.
    const auto builder = withTensorStrides(createBatchedGraph({2, 1, 4, 8},
                                                              {32, 32, 8, 1},
                                                              {2, 1, 8, 5},
                                                              {40, 40, 5, 1},
                                                              {2, 1, 4, 5},
                                                              {20, 5, 5, 1},
                                                              PointwiseMode::RELU_FWD),
                                           "C_matmul",
                                           {20, 20, 5, 1});
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    (void)_planBuilder.isApplicable(_handle, graph);
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "are not uniform"))
        << recorder.getRecordedLogsAsString();
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "final output batch"))
        << recorder.getRecordedLogsAsString();
}

// A batch axis of extent one never advances, so its stride is irrelevant.
TEST_F(TestHipblasltMatmulPlanBuilderDecline,
       IsApplicableAcceptsArbitraryStrideOnSingletonOuterBatchAxis)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = withTensorStrides(createBatchedGraph({1, 3, 4, 8},
                                                              {96, 32, 8, 1},
                                                              {1, 3, 8, 5},
                                                              {120, 40, 5, 1},
                                                              {1, 3, 4, 5},
                                                              {60, 20, 5, 1},
                                                              PointwiseMode::UNSET),
                                           "A",
                                           {999, 32, 8, 1});
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    (void)_planBuilder.isApplicable(_handle, graph);
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "are not uniform"))
        << recorder.getRecordedLogsAsString();
}

// An input broadcast along the whole batch uses no batch stride, so its strides are not checked.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableAcceptsUnusedBroadcastBatchStrides)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = createBatchedGraph({2, 3, 4, 8},
                                            {96, 32, 8, 1},
                                            {1, 1, 8, 5},
                                            {777, 99, 5, 1},
                                            {2, 3, 4, 5},
                                            {60, 20, 5, 1},
                                            PointwiseMode::UNSET);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    (void)_planBuilder.isApplicable(_handle, graph);
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "are not uniform"))
        << recorder.getRecordedLogsAsString();
}

// The plan lays out the final output but takes its batch count and offset from the matmul
// output, so a padded final output would be written at the wrong batch offsets.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableDeclinesFinalBatchStrideMismatch)
{
    const auto base = createBatchedGraph({2, 4, 8},
                                         {32, 8, 1},
                                         {2, 8, 5},
                                         {40, 5, 1},
                                         {2, 4, 5},
                                         {20, 5, 1},
                                         PointwiseMode::RELU_FWD);
    {
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        const GraphWrapper graph(base.GetBufferPointer(), base.GetSize());
        (void)_planBuilder.isApplicable(_handle, graph);
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "final output batch"))
            << recorder.getRecordedLogsAsString();
    }

    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = withTensorStrides(base, "C", {27, 5, 1});
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                          "final output batch stride must equal the matmul output"))
        << recorder.getRecordedLogsAsString();
}

TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableDeclinesFinalBatchDimsMismatch)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = withTensorDims(createBatchedGraph({2, 4, 8},
                                                           {32, 8, 1},
                                                           {2, 8, 5},
                                                           {40, 5, 1},
                                                           {2, 4, 5},
                                                           {20, 5, 1},
                                                           PointwiseMode::RELU_FWD),
                                        "C",
                                        {3, 4, 5});
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(recorder.hasLogContaining(
        HIPDNN_SEV_INFO, "final output batch dimensions must equal the matmul output"))
        << recorder.getRecordedLogsAsString();
}

// hipBLASLt documents only equal-typed A and B for the plain matmul tuples.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableDeclinesMixedABTypes)
{
    using DataType = hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder
        = withTensorDataType(createFusedGraph(false, PointwiseMode::UNSET), "B", DataType::HALF);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "A and B data types must be equal"))
        << recorder.getRecordedLogsAsString();
}

TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableAcceptsEqualHalfABTypes)
{
    using DataType = hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = withTensorDataType(
        withTensorDataType(createFusedGraph(false, PointwiseMode::UNSET), "A", DataType::HALF),
        "B",
        DataType::HALF);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    (void)_planBuilder.isApplicable(_handle, graph);
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "A and B data types must be equal"))
        << recorder.getRecordedLogsAsString();
}

// The cuDNN v8 mixed-precision fused shape: half operands, bias and final output, with
// float virtual intermediates (matmul and bias outputs). No type check may decline it.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableAcceptsCudnnV8MixedPrecisionFusedGraph)
{
    using DataType = hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    auto builder = createFusedGraph(true, PointwiseMode::RELU_FWD);
    for(const char* name : {"A", "B", "bias", "C"})
    {
        builder = withTensorDataType(builder, name, DataType::HALF);
    }
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    (void)_planBuilder.isApplicable(_handle, graph);
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "data type"))
        << recorder.getRecordedLogsAsString();
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "tensor must be"))
        << recorder.getRecordedLogsAsString();
}

// The activation output is the tensor the plan writes; its type must be one hipBLASLt serves.
struct ActivOutputTypeCase
{
    hipdnn_flatbuffers_sdk::data_objects::DataType type;
    bool served;
};

class TestHipblasltMatmulPlanBuilderActivOutputTypeCases
    : public TestHipblasltMatmulPlanBuilderDecline,
      public ::testing::WithParamInterface<ActivOutputTypeCase>
{
};

TEST_P(TestHipblasltMatmulPlanBuilderActivOutputTypeCases,
       IsApplicableDeclinesUnservedActivationOutputType)
{
    for(const bool doBias : {false, true})
    {
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        const auto builder = withTensorDataType(
            createFusedGraph(doBias, PointwiseMode::RELU_FWD), "C", GetParam().type);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        (void)_planBuilder.isApplicable(_handle, graph);
        EXPECT_EQ(
            recorder.hasLogContaining(HIPDNN_SEV_INFO, "Activation node output data type must be"),
            !GetParam().served)
            << "doBias=" << doBias << "\n"
            << recorder.getRecordedLogsAsString();
    }
}

INSTANTIATE_TEST_SUITE_P(
    Types,
    TestHipblasltMatmulPlanBuilderActivOutputTypeCases,
    ::testing::Values(
        ActivOutputTypeCase{hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, true},
        ActivOutputTypeCase{hipdnn_flatbuffers_sdk::data_objects::DataType::HALF, true},
        ActivOutputTypeCase{hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16, true},
        ActivOutputTypeCase{hipdnn_flatbuffers_sdk::data_objects::DataType::INT8, false},
        ActivOutputTypeCase{hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE, false}));

// The plan binds A, B, the bias input and the final output to device buffers, so a
// pass-by-value tensor (compile-time or runtime scalar) on any of them has no buffer.
struct ScalarCase
{
    const char* name;
    bool doBias;
    PointwiseMode activMode;
    const char* tensorName;
    const char* role;
    bool runtime = false;
};

class TestHipblasltMatmulPlanBuilderScalarCases : public TestHipblasltMatmulPlanBuilderDecline,
                                                  public ::testing::WithParamInterface<ScalarCase>
{
};

TEST_P(TestHipblasltMatmulPlanBuilderScalarCases, IsApplicableDeclinesPassByValue)
{
    const auto& param = GetParam();
    const auto base = createFusedGraph(param.doBias, param.activMode);
    {
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        const GraphWrapper graph(base.GetBufferPointer(), base.GetSize());
        (void)_planBuilder.isApplicable(_handle, graph);
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "must not be pass-by-value"))
            << recorder.getRecordedLogsAsString();
    }

    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = hipdnn_test_sdk::utilities::mutateGraph(base, [&](auto& graph) {
        for(const auto& tensor : graph.tensors)
        {
            if(tensor->name == param.tensorName)
            {
                if(param.runtime)
                {
                    tensor->is_runtime_pass_by_value = true;
                }
                else
                {
                    tensor->value.Set(hipdnn_flatbuffers_sdk::data_objects::Float32Value(2.0f));
                }
            }
        }
    });
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                          std::string("Matmul: ") + param.role
                                              + " tensor must not be pass-by-value"))
        << recorder.getRecordedLogsAsString();
}

INSTANTIATE_TEST_SUITE_P(
    Roles,
    TestHipblasltMatmulPlanBuilderScalarCases,
    ::testing::Values(
        ScalarCase{"A", true, PointwiseMode::RELU_FWD, "A", "A"},
        ScalarCase{"B", true, PointwiseMode::RELU_FWD, "B", "B"},
        ScalarCase{"BiasInput", true, PointwiseMode::RELU_FWD, "bias", "bias input"},
        ScalarCase{"BiasInputRuntime", true, PointwiseMode::RELU_FWD, "bias", "bias input", true},
        ScalarCase{"BiasActivOutput", true, PointwiseMode::RELU_FWD, "C", "activation output"},
        ScalarCase{"BiasOnlyOutput", true, PointwiseMode::UNSET, "C_bias", "bias output"},
        ScalarCase{"ActivOnlyOutput", false, PointwiseMode::RELU_FWD, "C", "activation output"},
        ScalarCase{"MatmulOutput", false, PointwiseMode::UNSET, "C_matmul", "matmul output"}),
    [](const auto& info) { return std::string(info.param.name); });

class TestHipblasltMatmulPlanBuilder : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        SKIP_IF_WORKAROUND_ISSUE_9962(_handle);
        ASSERT_EQ(hipblasLtCreate(&_handle.hipblasltHandle), HIPBLAS_STATUS_SUCCESS);
    }

    void TearDown() override
    {
        if(_handle.hipblasltHandle != nullptr)
        {
            EXPECT_EQ(hipblasLtDestroy(_handle.hipblasltHandle), HIPBLAS_STATUS_SUCCESS);
        }
    }

    HipblasltMatmulPlanBuilder _planBuilder;
    HipdnnEnginePluginHandle _handle;
};

// Size-1 batch axes are ignored, so the plan builder serves these graphs. Values are not
// compared here.
TEST_F(TestHipblasltMatmulPlanBuilder, IsApplicableAcceptsSingletonBatchAxisGraphs)
{
    {
        const auto builder = withTensorStrides(createBatchedGraph({2, 1, 4, 8},
                                                                  {32, 32, 8, 1},
                                                                  {2, 1, 8, 5},
                                                                  {40, 40, 5, 1},
                                                                  {2, 1, 4, 5},
                                                                  {20, 5, 5, 1},
                                                                  PointwiseMode::RELU_FWD),
                                               "C_matmul",
                                               {20, 20, 5, 1});
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }
    {
        const auto builder = withTensorStrides(createBatchedGraph({4, 1, 4, 8},
                                                                  {32, 32, 8, 1},
                                                                  {4, 1, 8, 5},
                                                                  {40, 40, 5, 1},
                                                                  {4, 1, 4, 5},
                                                                  {20, 20, 5, 1},
                                                                  PointwiseMode::UNSET),
                                               "A",
                                               {32, 7, 8, 1});
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }
}

TEST_F(TestHipblasltMatmulPlanBuilder, IsApplicable)
{
    // Too many nodes (> 3)
    {
        const MockGraph mockGraph;
        EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(4));
        EXPECT_FALSE(_planBuilder.isApplicable(_handle, mockGraph));
    }

    // Unsupported Graph with batchnorm
    {
        const auto builder = createValidBatchnormInferenceGraph();
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported broadcastable batch dimensions
    {
        const std::vector<int64_t> aDims = {2, 4, 8};
        const std::vector<int64_t> aStrides = {32, 8, 1};
        const std::vector<int64_t> bDims = {1, 8, 5};
        const std::vector<int64_t> bStrides = {40, 5, 1};
        const std::vector<int64_t> cDims = {2, 4, 5};
        const std::vector<int64_t> cStrides = {20, 5, 1};

        const auto builder
            = createValidMatmulGraph(aDims, aStrides, bDims, bStrides, cDims, cStrides);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Different tensor ranks
    {
        const std::vector<int64_t> aDims = {2, 4, 8};
        const std::vector<int64_t> aStrides = {32, 8, 1};
        const std::vector<int64_t> bDims = {8, 5};
        const std::vector<int64_t> bStrides = {5, 1};
        const std::vector<int64_t> cDims = {2, 4, 5};
        const std::vector<int64_t> cStrides = {20, 5, 1};

        const auto builder
            = createValidMatmulGraph(aDims, aStrides, bDims, bStrides, cDims, cStrides);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    }

    // Incorrect C batch dimension
    {
        const std::vector<int64_t> aDims = {2, 4, 8};
        const std::vector<int64_t> aStrides = {32, 8, 1};
        const std::vector<int64_t> bDims = {3, 8, 5};
        const std::vector<int64_t> bStrides = {40, 5, 1};
        const std::vector<int64_t> cDims = {6, 4, 5};
        const std::vector<int64_t> cStrides = {20, 5, 1};

        const auto builder
            = createValidMatmulGraph(aDims, aStrides, bDims, bStrides, cDims, cStrides);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    }

    // Unsupported data type
    {
        const std::vector<int64_t> aDims = {2, 4, 8};
        const std::vector<int64_t> aStrides = {32, 8, 1};
        const std::vector<int64_t> bDims = {2, 8, 5};
        const std::vector<int64_t> bStrides = {40, 5, 1};
        const std::vector<int64_t> cDims = {2, 4, 5};
        const std::vector<int64_t> cStrides = {20, 5, 1};

        const auto builder
            = createValidMatmulGraph(aDims,
                                     aStrides,
                                     bDims,
                                     bStrides,
                                     cDims,
                                     cStrides,
                                     hipdnn_flatbuffers_sdk::data_objects::DataType::INT32);

        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    }

    // Unsupported compute data type
    {
        const flatbuffers::FlatBufferBuilder builder = createValidMatmulGraph();

        auto mutableGraph
            = hipdnn_flatbuffers_sdk::data_objects::GetMutableGraph(builder.GetBufferPointer());
        mutableGraph->mutable_nodes()->GetMutableObject(0)->mutate_compute_data_type(
            hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);

        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul
    {
        const auto builder = createValidMatmulGraph();
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul + bias only (no activation)
    {
        const auto builder = frontendVirtualLayout(createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::UNSET));
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul + bias + activation (GELU)
    {
        const auto builder = frontendVirtualLayout(createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GELU_APPROX_TANH_FWD));
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul + activation only (no bias, standard ReLU)
    {
        const auto builder = frontendVirtualLayout(createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            false,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
            0.0f));
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul + bias + activation (Swish)
    {
        const auto builder = frontendVirtualLayout(createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SWISH_FWD,
            std::nullopt,
            std::nullopt,
            1.0f));
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul + bias + activation (clamp)
    {
        const auto builder = frontendVirtualLayout(createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
            0.f,
            6.f));
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul + activation (ReLU with no clip or slope set)
    {
        const auto builder = frontendVirtualLayout(createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            false,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD));
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul + bias + activation (ReLU6: upper clip only)
    {
        const auto builder = frontendVirtualLayout(createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
            std::nullopt,
            6.f));
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Unsupported leaky ReLU (no hipBLASLt epilogue), even with an explicit zero lower clip
    {
        const auto builder = frontendVirtualLayout(createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            false,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
            0.f,
            std::nullopt,
            std::nullopt,
            hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
            0.01f));
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    }

    // Unsupported compute data type on activation node
    {
        const auto builder = frontendVirtualLayout(createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GELU_APPROX_TANH_FWD));

        auto mutableGraph
            = hipdnn_flatbuffers_sdk::data_objects::GetMutableGraph(builder.GetBufferPointer());
        mutableGraph->mutable_nodes()->GetMutableObject(2)->mutate_compute_data_type(
            hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);

        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    }
}

TEST_F(TestHipblasltMatmulPlanBuilder, GetWorkspaceSize)
{
    // Too many nodes (> 3)
    {
        const MockGraph mockGraph;
        EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(4));

        EXPECT_THROW(_planBuilder.getWorkspaceSize(_handle, mockGraph), HipdnnPluginException);
    }

    // Unsupported Graph with batchnorm
    {
        const auto builder = createValidBatchnormInferenceGraph();
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_THROW(_planBuilder.getWorkspaceSize(_handle, graph), HipdnnPluginException);
    }

    // Supported Graph with matmul only
    {
        const auto builder = createValidMatmulGraph();
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_NO_THROW(_planBuilder.getWorkspaceSize(_handle, graph));
    }

    // Supported Graph with matmul + bias only (no activation)
    {
        const auto builder = createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::UNSET);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_NO_THROW(_planBuilder.getWorkspaceSize(_handle, graph));
    }

    // Supported Graph with matmul + bias + activation
    {
        const auto builder = frontendVirtualLayout(createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GELU_APPROX_TANH_FWD));
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_NO_THROW(_planBuilder.getWorkspaceSize(_handle, graph));
    }

    // Supported Graph with matmul + activation only (no bias)
    {
        const auto builder = createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            false,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
            0.0f);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_NO_THROW(_planBuilder.getWorkspaceSize(_handle, graph));
    }
}

TEST_F(TestHipblasltMatmulPlanBuilder, BuildPlan)
{
    // Too many nodes (> 3)
    {
        const MockGraph mockGraph;
        EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(4));
        HipdnnEnginePluginExecutionContext ctx;

        EXPECT_THROW(_planBuilder.buildPlan(_handle, mockGraph, ctx), HipdnnPluginException);
        EXPECT_FALSE(ctx.hasValidPlan());
    }

    // Unsupported Graph with batchnorm
    {
        const auto builder = createValidBatchnormInferenceGraph();
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        HipdnnEnginePluginExecutionContext ctx;

        EXPECT_THROW(_planBuilder.buildPlan(_handle, graph, ctx), HipdnnPluginException);
        EXPECT_FALSE(ctx.hasValidPlan());
    }

    // Supported Graph with matmul
    {
        const auto builder = createValidMatmulGraph();
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        HipdnnEnginePluginExecutionContext ctx;

        EXPECT_NO_THROW(_planBuilder.buildPlan(_handle, graph, ctx));
        EXPECT_TRUE(ctx.hasValidPlan());
    }

    // Supported Graph with matmul + bias only (no activation)
    {
        const auto builder = createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::UNSET);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        HipdnnEnginePluginExecutionContext ctx;

        EXPECT_NO_THROW(_planBuilder.buildPlan(_handle, graph, ctx));
        EXPECT_TRUE(ctx.hasValidPlan());
    }

    // Supported Graph with matmul + bias + activation
    {
        const auto builder = frontendVirtualLayout(createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GELU_APPROX_TANH_FWD));
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        HipdnnEnginePluginExecutionContext ctx;

        EXPECT_NO_THROW(_planBuilder.buildPlan(_handle, graph, ctx));
        EXPECT_TRUE(ctx.hasValidPlan());
    }

    // Supported Graph with matmul + activation only (no bias)
    {
        const auto builder = createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            false,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
            0.0f);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        HipdnnEnginePluginExecutionContext ctx;

        EXPECT_NO_THROW(_planBuilder.buildPlan(_handle, graph, ctx));
        EXPECT_TRUE(ctx.hasValidPlan());
    }
}

// The A operand's batch stride (48) exceeds one [4, 8] matrix (32 elements), so every
// batch slice has trailing padding; the plan builds with that stride.
TEST_F(TestHipblasltMatmulPlanBuilder, BuildPlanWithPaddedBatchStride)
{
    const std::vector<int64_t> aDims = {2, 4, 8};
    const std::vector<int64_t> aStrides = {48, 8, 1};
    const std::vector<int64_t> bDims = {2, 8, 5};
    const std::vector<int64_t> bStrides = {40, 5, 1};
    const std::vector<int64_t> cDims = {2, 4, 5};
    const std::vector<int64_t> cStrides = {20, 5, 1};

    const auto builder = createValidMatmulGraph(aDims, aStrides, bDims, bStrides, cDims, cStrides);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    HipdnnEnginePluginExecutionContext ctx;

    EXPECT_NO_THROW(_planBuilder.buildPlan(_handle, graph, ctx));
    EXPECT_TRUE(ctx.hasValidPlan());
}

// The scratch buffers of the build-time GEMM are sized from the element type, here
// HALF for the operands, the output and the bias.
TEST_F(TestHipblasltMatmulPlanBuilder, BuildPlanWithHalfPrecisionBias)
{
    const auto builder = createValidMatmulBiasActivGraph(
        {4, 8},
        {8, 1},
        {8, 5},
        {5, 1},
        {4, 5},
        {5, 1},
        true,
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::UNSET,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    HipdnnEnginePluginExecutionContext ctx;

    EXPECT_NO_THROW(_planBuilder.buildPlan(_handle, graph, ctx));
    EXPECT_TRUE(ctx.hasValidPlan());
}

// An M = 1 operand A [1, K] with strides [1, 1] has a layout of K rows, one column and
// a leading dimension of 1: the scratch buffer must cover all K elements.
TEST_F(TestHipblasltMatmulPlanBuilder, BuildPlanWithSingleRowOperandUnitStrides)
{
    const auto builder = createValidMatmulGraph({1, 8}, {1, 1}, {8, 5}, {5, 1}, {1, 5}, {5, 1});
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    HipdnnEnginePluginExecutionContext ctx;

    EXPECT_NO_THROW(_planBuilder.buildPlan(_handle, graph, ctx));
    EXPECT_TRUE(ctx.hasValidPlan());
}

// An N = 1 operand B [K, 1] with strides [1, 1]: one row, K columns, leading dimension 1.
TEST_F(TestHipblasltMatmulPlanBuilder, BuildPlanWithSingleColumnOperandUnitStrides)
{
    const auto builder = createValidMatmulGraph({4, 8}, {8, 1}, {8, 1}, {1, 1}, {4, 1}, {1, 1});
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    HipdnnEnginePluginExecutionContext ctx;

    EXPECT_NO_THROW(_planBuilder.buildPlan(_handle, graph, ctx));
    EXPECT_TRUE(ctx.hasValidPlan());
}

// A weight shared by every batch ([1, K, N] against [B, M, K]) has a batch count above
// one and no batch stride: the build-time GEMM addresses one weight matrix.
TEST_F(TestHipblasltMatmulPlanBuilder, BuildPlanWithBroadcastWeightBatch)
{
    const auto builder = createValidMatmulGraph(
        {3, 4, 8}, {32, 8, 1}, {1, 8, 5}, {40, 5, 1}, {3, 4, 5}, {20, 5, 1});
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    HipdnnEnginePluginExecutionContext ctx;

    EXPECT_NO_THROW(_planBuilder.buildPlan(_handle, graph, ctx));
    EXPECT_TRUE(ctx.hasValidPlan());
}
