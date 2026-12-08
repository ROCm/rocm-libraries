// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hipblaslt/hipblaslt.h>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/MockGraph.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "GraphTestHelpers.hpp"
#include "HipdnnEnginePluginHandle.hpp"
#include "TestWorkarounds.hpp"
#include "engines/plans/HipblasltMatmulPlanBuilder.hpp"

using namespace hipblaslt_plugin;
using namespace hipdnn_plugin_sdk;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace hipdnn_test_sdk::utilities;
using hipblaslt_plugin_test::withoutTensorNamed;

namespace
{

using PointwiseMode = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;

// Re-serializes a test-helper matmul graph with the virtual flag of each tensor named in
// `flipped` inverted. The helper emits the virtual layout a frontend produces and names
// the tensors A, B, bias, C_matmul, C_bias and C.
flatbuffers::FlatBufferBuilder flipVirtualFlags(const flatbuffers::FlatBufferBuilder& source,
                                                const std::set<std::string>& flipped)
{
    return hipdnn_test_sdk::utilities::mutateGraph(source, [&flipped](auto& graph) {
        for(auto& tensor : graph.tensors)
        {
            if(flipped.count(tensor->name) != 0)
            {
                tensor->virtual_ = !tensor->virtual_;
            }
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
    return flipVirtualFlags(createMatmulBiasGraph(doBias, activMode, biasFirst), flipped);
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
    const auto builder
        = createValidMatmulBiasActivGraph({4, 8},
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
                                          0.01f);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "Leaky relu"))
        << recorder.getRecordedLogsAsString();
    // A decline is quiet: it is an info record, never an error.
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_ERROR), 0U)
        << recorder.getRecordedLogsAsString();
}

// A check that fails for a reason other than "this graph is not served" still makes
// isApplicable() return false, but the cause must be logged at error so it can be told
// apart from a decline.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableLogsTensorMissingFromMapAsError)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder
        = withoutTensorNamed(createMatmulBiasGraph(false, PointwiseMode::UNSET), "B");
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "Failed to find tensor with UID"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_ERROR, "Matmul plan builder isApplicable failed"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "(plugin status 3)"))
        << recorder.getRecordedLogsAsString();
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "Failed to find tensor with UID"))
        << recorder.getRecordedLogsAsString();
}

TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableLogsStandardExceptionAsError)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const MockGraph mockGraph;
    EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(1));
    EXPECT_CALL(mockGraph, getNodeWrapper(::testing::_))
        .WillOnce(::testing::Throw(std::invalid_argument("null strides")));

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, mockGraph));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "null strides"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "graph 'mock_graph'"))
        << recorder.getRecordedLogsAsString();
}

// Every way the matmul plan builder declines a graph it does not serve. Each decline is quiet:
// an info record that names its cause and no error record. A decline that started throwing
// anything but BAD_PARAM or NOT_APPLICABLE would turn into an error record and fail here.
//
// Some BAD_PARAM throws on this path have no row because no graph reaches them: an earlier
// check rejects the same graph first (the two bias-shape checks in MatmulParams, `Failed to
// calculate batch count`, `Unsupported stride for input matrix`, which the matrix layout
// rejects before it is asked) or the value is excluded before it gets there (`Unsupported
// activation operation`, `Unsupported data type for hipBLASLt`).
namespace
{

using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::GraphT;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributesT;

struct DeclineCase
{
    const char* name;
    std::function<flatbuffers::FlatBufferBuilder()> makeGraph;
    std::vector<std::string> messageFragments;
};

int64_t uidOf(const GraphT& graph, const std::string& tensorName)
{
    for(const auto& tensor : graph.tensors)
    {
        if(tensor->name == tensorName)
        {
            return tensor->uid;
        }
    }
    throw std::logic_error("no tensor named " + tensorName);
}

PointwiseAttributesT& pointwiseOf(GraphT& graph, size_t nodeIndex)
{
    return *graph.nodes.at(nodeIndex)->attributes.AsPointwiseAttributes();
}

// Puts the node of a batchnorm graph, which is neither a matmul nor a pointwise node, at
// `nodeIndex`.
void replaceNodeWithBatchnorm(GraphT& graph, size_t nodeIndex)
{
    const auto batchnorm = createValidBatchnormInferenceGraph();
    auto donor = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(batchnorm.GetBufferPointer());
    graph.nodes.at(nodeIndex) = std::move(donor->nodes.at(0));
}

flatbuffers::FlatBufferBuilder
    fusedWith(bool doBias, PointwiseMode activMode, const std::function<void(GraphT&)>& mutate)
{
    return hipdnn_test_sdk::utilities::mutateGraph(createFusedGraph(doBias, activMode), mutate);
}

const std::vector<DeclineCase>& declineCases()
{
    static const std::vector<DeclineCase> cases{
        {"FirstNodeNotMatmul",
         [] {
             return fusedWith(
                 true, PointwiseMode::RELU_FWD, [](GraphT& g) { replaceNodeWithBatchnorm(g, 0); });
         },
         {"First node in the graph ("}},
        {"SecondNodeNotPointwise",
         [] {
             return fusedWith(
                 true, PointwiseMode::RELU_FWD, [](GraphT& g) { replaceNodeWithBatchnorm(g, 1); });
         },
         {"Second node in the graph (", "must be pointwise operation"}},
        {"SecondNodeNeitherBiasNorActivation",
         [] {
             return fusedWith(true, PointwiseMode::RELU_FWD, [](GraphT& g) {
                 pointwiseOf(g, 1).operation = PointwiseMode::SUB;
             });
         },
         {"must be either bias addition or supported activation"}},
        {"ActivationFollowedByAnotherNode",
         [] {
             return fusedWith(true, PointwiseMode::RELU_FWD, [](GraphT& g) {
                 pointwiseOf(g, 1).operation = PointwiseMode::RELU_FWD;
             });
         },
         {"Activation cannot be followed by another node"}},
        {"ThirdNodeNotPointwise",
         [] {
             return fusedWith(
                 true, PointwiseMode::RELU_FWD, [](GraphT& g) { replaceNodeWithBatchnorm(g, 2); });
         },
         {"Third node in the graph (", "must be pointwise operation"}},
        {"ThirdNodeNotActivation",
         [] {
             return fusedWith(true, PointwiseMode::RELU_FWD, [](GraphT& g) {
                 pointwiseOf(g, 2).operation = PointwiseMode::SUB;
             });
         },
         {"Third node in the graph (", "must be supported activation"}},
        {"UnsupportedDataType",
         [] {
             return withTensorDataType(
                 createMatmulBiasGraph(false, PointwiseMode::UNSET), "A", DataType::INT8);
         },
         {"must be fp32, fp16 or bf16"}},
        {"DifferentOperandDataTypes",
         [] {
             return withTensorDataType(
                 createMatmulBiasGraph(false, PointwiseMode::UNSET), "A", DataType::HALF);
         },
         {"A and B data types must be equal"}},
        {"BiasWithoutSecondInput",
         [] {
             return fusedWith(true, PointwiseMode::UNSET, [](GraphT& g) {
                 pointwiseOf(g, 1).in_1_tensor_uid = flatbuffers::nullopt;
             });
         },
         {"Bias node must have two input tensors"}},
        {"BiasNotFedByMatmul",
         [] {
             return fusedWith(true, PointwiseMode::UNSET, [](GraphT& g) {
                 pointwiseOf(g, 1).in_0_tensor_uid = uidOf(g, "A");
                 pointwiseOf(g, 1).in_1_tensor_uid = uidOf(g, "B");
             });
         },
         {"One of the bias node inputs must be the matmul output tensor"}},
        {"ActivationNotFedByBias",
         [] {
             return fusedWith(true, PointwiseMode::RELU_FWD, [](GraphT& g) {
                 pointwiseOf(g, 2).in_0_tensor_uid = uidOf(g, "A");
             });
         },
         {"Activation node input must be the bias node output tensor"}},
        {"ActivationNotFedByMatmul",
         [] {
             return fusedWith(false, PointwiseMode::RELU_FWD, [](GraphT& g) {
                 pointwiseOf(g, 1).in_0_tensor_uid = uidOf(g, "A");
             });
         },
         {"Activation node input must be the matmul node output tensor"}},
        {"FusedIntermediateNotFloat",
         [] {
             return withTensorDataType(
                 createFusedGraph(true, PointwiseMode::UNSET), "C_matmul", DataType::HALF);
         },
         {"Fused intermediate data type must be float"}},
        {"MatmulComputeTypeNotFloat",
         [] {
             return fusedWith(false, PointwiseMode::UNSET, [](GraphT& g) {
                 g.nodes.at(0)->compute_data_type = DataType::HALF;
             });
         },
         {"Matmul node compute data type must be float"}},
        {"BiasComputeTypeDiffersFromMatmul",
         [] {
             return fusedWith(true, PointwiseMode::UNSET, [](GraphT& g) {
                 g.nodes.at(1)->compute_data_type = DataType::HALF;
             });
         },
         {"Bias node compute data type must be equal to matmul node compute data type"}},
        {"BiasDimsDifferFromOutputColumns",
         [] {
             return hipdnn_test_sdk::utilities::mutateGraph(
                 createFusedGraph(true, PointwiseMode::UNSET), [](GraphT& g) {
                     for(auto& tensor : g.tensors)
                     {
                         if(tensor->name == "bias")
                         {
                             tensor->dims = {1, 4};
                             tensor->strides = {4, 1};
                         }
                     }
                 });
         },
         {"Bias tensor dims must be equal to column dimension of output matrix"}},
        {"ReluWithNonZeroLowerClip",
         [] {
             return fusedWith(false, PointwiseMode::RELU_FWD, [](GraphT& g) {
                 pointwiseOf(g, 1).relu_lower_clip = 0.5f;
             });
         },
         {"Supports only clamp and standard relu with zero min value"}},
        {"SwishWithoutUnitBeta",
         [] { return createFusedGraph(false, PointwiseMode::SWISH_FWD); },
         {"Supports only swish with beta = 1.0"}},
        {"OperandRanksDiffer",
         [] {
             return createValidMatmulGraph({4, 8}, {8, 1}, {1, 8, 5}, {40, 5, 1}, {4, 5}, {5, 1});
         },
         {"Unsupported input matrix ranks"}},
        {"InputBatchesIncompatible",
         [] {
             return createValidMatmulGraph(
                 {2, 4, 8}, {32, 8, 1}, {3, 8, 5}, {40, 5, 1}, {3, 4, 5}, {20, 5, 1});
         },
         {"Unsupported input matrix batch dimensions"}},
        {"OutputBatchDiffersFromInputs",
         [] {
             return createValidMatmulGraph(
                 {2, 4, 8}, {32, 8, 1}, {2, 8, 5}, {40, 5, 1}, {3, 4, 5}, {20, 5, 1});
         },
         {"output batch should be the same as the max"}},
        {"InputRankBelowTwo",
         [] { return createValidMatmulGraph({8}, {1}, {8, 5}, {5, 1}, {4, 5}, {5, 1}); },
         {"Tensor rank must be at least 2"}},
        {"InputNeitherRowNorColumnMajor",
         [] { return createValidMatmulGraph({4, 8}, {16, 2}, {8, 5}, {5, 1}, {4, 5}, {5, 1}); },
         {"Unsupported matrix: only column major and row major matrices are supported"}},
        {"OutputNotRowMajor",
         [] { return createValidMatmulGraph({4, 8}, {8, 1}, {8, 5}, {5, 1}, {4, 5}, {1, 4}); },
         {"requires a row-major output matrix"}},
    };
    return cases;
}

class TestHipblasltMatmulPlanBuilderDeclineSites : public TestHipblasltMatmulPlanBuilderDecline,
                                                   public ::testing::WithParamInterface<DeclineCase>
{
};

} // namespace

TEST_P(TestHipblasltMatmulPlanBuilderDeclineSites, IsApplicableDeclinesQuietly)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = GetParam().makeGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    for(const auto& fragment : GetParam().messageFragments)
    {
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, fragment))
            << recorder.getRecordedLogsAsString();
    }
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_ERROR), 0U)
        << recorder.getRecordedLogsAsString();
}

INSTANTIATE_TEST_SUITE_P(Sites,
                         TestHipblasltMatmulPlanBuilderDeclineSites,
                         ::testing::ValuesIn(declineCases()),
                         [](const auto& info) { return std::string(info.param.name); });

// A graph with no node, or with more nodes than the builder serves, is declined before any
// node is read.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableDeclinesQuietlyOnWrongNodeCount)
{
    for(const uint32_t nodeCount : {0U, 4U})
    {
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        const MockGraph mockGraph;
        EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(nodeCount));

        EXPECT_FALSE(_planBuilder.isApplicable(_handle, mockGraph));
        EXPECT_TRUE(
            recorder.hasLogContaining(HIPDNN_SEV_INFO, "supports only graphs with 1, 2 or 3"))
            << recorder.getRecordedLogsAsString();
        EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_ERROR), 0U)
            << recorder.getRecordedLogsAsString();
    }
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
    return createValidMatmulBiasActivGraph(
        aDims, aStrides, bDims, bStrides, cDims, cStrides, false, activMode);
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

// A matrix layout takes its leading dimension from the stride of the matrix's non-unit-stride
// axis. A negative one is declined before any plan is built; a zero one is accepted for A and B
// and declined for the output. A is [4, 8] and B is [8, 5], so strides {s, 1} are row-major and
// {1, s} column-major with ld = s.
struct LeadingDimensionCase
{
    const char* name;
    const char* tensorName;
    std::vector<int64_t> strides;
};

class TestHipblasltMatmulPlanBuilderLeadingDimensionCases
    : public TestHipblasltMatmulPlanBuilderDecline,
      public ::testing::WithParamInterface<LeadingDimensionCase>
{
};

TEST_P(TestHipblasltMatmulPlanBuilderLeadingDimensionCases,
       IsApplicableDeclinesNegativeLeadingDimension)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = withTensorStrides(
        createBatchedGraph({4, 8}, {8, 1}, {8, 5}, {5, 1}, {4, 5}, {5, 1}, PointwiseMode::UNSET),
        GetParam().tensorName,
        GetParam().strides);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_INFO, "Leading dimension must not be negative"))
        << recorder.getRecordedLogsAsString();
}

INSTANTIATE_TEST_SUITE_P(
    Strides,
    TestHipblasltMatmulPlanBuilderLeadingDimensionCases,
    ::testing::Values(LeadingDimensionCase{"ARowMajorNegative", "A", {-1, 1}},
                      LeadingDimensionCase{"AColumnMajorNegative", "A", {1, -1}},
                      LeadingDimensionCase{"BRowMajorNegative", "B", {-1, 1}},
                      LeadingDimensionCase{"BColumnMajorNegative", "B", {1, -1}}),
    [](const auto& info) { return std::string(info.param.name); });

// Fails if a zero leading dimension on A or B, which hipBLASLt computes correctly for a
// broadcast operand, is declined.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableAcceptsZeroLeadingDimensionOnInputs)
{
    const std::vector<LeadingDimensionCase> cases = {
        {"ARowMajorZero", "A", {0, 1}},
        {"AColumnMajorZero", "A", {1, 0}},
        {"BRowMajorZero", "B", {0, 1}},
        {"BColumnMajorZero", "B", {1, 0}},
    };

    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.name);
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        const auto builder = withTensorStrides(
            createBatchedGraph(
                {4, 8}, {8, 1}, {8, 5}, {5, 1}, {4, 5}, {5, 1}, PointwiseMode::UNSET),
            testCase.tensorName,
            testCase.strides);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        (void)_planBuilder.isApplicable(_handle, graph);
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "eading dimension must"))
            << recorder.getRecordedLogsAsString();
    }
}

// Fails if a zero-ld output, whose rows would overlap, is accepted.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableDeclinesZeroLeadingDimensionOutput)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = withTensorStrides(
        createBatchedGraph({4, 8}, {8, 1}, {8, 5}, {5, 1}, {4, 5}, {5, 1}, PointwiseMode::UNSET),
        "C_matmul",
        {0, 1});
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "Output rows overlap"))
        << recorder.getRecordedLogsAsString();
}

// Fails if a fused graph whose final output has a batch stride below one output matrix
// ([2, 4, 5] with stride 10 < 20 elements), so that batches overlap, is accepted.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableDeclinesFinalOutputBatchOverlap)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = withTensorStrides(createBatchedGraph({2, 4, 8},
                                                              {32, 8, 1},
                                                              {2, 8, 5},
                                                              {40, 5, 1},
                                                              {2, 4, 5},
                                                              {20, 5, 1},
                                                              PointwiseMode::RELU_FWD),
                                           "C",
                                           {10, 5, 1});
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "Output batches overlap"))
        << recorder.getRecordedLogsAsString();
}

// The stride of a size-1 dimension is never a leading dimension, so a non-positive one is
// not declined for it: A [1, 8] reads its leading dimension from the column count.
TEST_F(TestHipblasltMatmulPlanBuilderDecline, IsApplicableIgnoresNonPositiveStrideOfSizeOneDim)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder
        = createBatchedGraph({1, 8}, {-1, 1}, {8, 5}, {5, 1}, {1, 5}, {5, 1}, PointwiseMode::UNSET);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    (void)_planBuilder.isApplicable(_handle, graph);
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "eading dimension must"))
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

// The layout takes the batch offset from the final output, so a padded final output is
// served and is not declined for its batch stride.
TEST_F(TestHipblasltMatmulPlanBuilderDecline,
       IsApplicableDoesNotDeclineFusedFinalWithPaddedBatchStride)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto builder = withTensorStrides(createBatchedGraph({2, 4, 8},
                                                              {32, 8, 1},
                                                              {2, 8, 5},
                                                              {40, 5, 1},
                                                              {2, 4, 5},
                                                              {20, 5, 1},
                                                              PointwiseMode::RELU_FWD),
                                           "C",
                                           {27, 5, 1});
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    (void)_planBuilder.isApplicable(_handle, graph);
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "final output batch"))
        << recorder.getRecordedLogsAsString();
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "are not uniform"))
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
        SKIP_IF_WORKAROUND_ISSUE_9962(_handle.getStream());
        ASSERT_EQ(hipblasLtCreate(&_handle.hipblasltHandle), HIPBLAS_STATUS_SUCCESS);
        // Route plugin logs to the shared recorder so tests can assert decline and error causes.
        hipdnn_plugin_sdk::logging::initializeCallbackLogging(
            "hipblaslt_plugin_tests",
            hipdnn_test_sdk::utilities::initializeTestLogRecordingShared());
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

// The boundary graphs the host-only tests build are applicable on a device. Those tests
// only check that one decline message is absent; here the verdict itself is asserted.
TEST_F(TestHipblasltMatmulPlanBuilder, IsApplicableAcceptsBatchBoundaryGraphs)
{
    const auto expectApplicable
        = [this](const flatbuffers::FlatBufferBuilder& builder, const char* what) {
              SCOPED_TRACE(what);
              const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
              EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
          };

    expectApplicable(withTensorStrides(createBatchedGraph({1, 3, 4, 8},
                                                          {96, 32, 8, 1},
                                                          {1, 3, 8, 5},
                                                          {120, 40, 5, 1},
                                                          {1, 3, 4, 5},
                                                          {60, 20, 5, 1},
                                                          PointwiseMode::UNSET),
                                       "A",
                                       {999, 32, 8, 1}),
                     "arbitrary stride on a singleton outer batch axis");
    expectApplicable(createBatchedGraph({2, 3, 4, 8},
                                        {96, 32, 8, 1},
                                        {1, 1, 8, 5},
                                        {777, 99, 5, 1},
                                        {2, 3, 4, 5},
                                        {60, 20, 5, 1},
                                        PointwiseMode::UNSET),
                     "unused broadcast batch strides");
    expectApplicable(createBatchedGraph({2, 3, 4, 8},
                                        {96, 32, 8, 1},
                                        {2, 3, 8, 5},
                                        {120, 40, 5, 1},
                                        {2, 3, 4, 5},
                                        {60, 20, 5, 1},
                                        PointwiseMode::UNSET),
                     "dense two-axis batch");
    expectApplicable(withTensorStrides(createBatchedGraph({2, 3, 4, 8},
                                                          {96, 32, 8, 1},
                                                          {2, 3, 8, 5},
                                                          {120, 40, 5, 1},
                                                          {2, 3, 4, 5},
                                                          {60, 20, 5, 1},
                                                          PointwiseMode::UNSET),
                                       "A",
                                       {192, 64, 8, 1}),
                     "padded nested batch strides on A");
    expectApplicable(createBatchedGraph({2, 3, 4, 8},
                                        {96, 32, 8, 1},
                                        {2, 3, 8, 5},
                                        {120, 40, 5, 1},
                                        {2, 3, 4, 5},
                                        {60, 20, 5, 1},
                                        PointwiseMode::RELU_FWD),
                     "fused final output nested like the matmul output");
    expectApplicable(withTensorStrides(createBatchedGraph({2, 4, 8},
                                                          {32, 8, 1},
                                                          {2, 8, 5},
                                                          {40, 5, 1},
                                                          {2, 4, 5},
                                                          {20, 5, 1},
                                                          PointwiseMode::RELU_FWD),
                                       "C",
                                       {27, 5, 1}),
                     "fused final output with a padded batch stride");
}

// Bias in either operand position and every packed bias stride the host tests accept.
TEST_F(TestHipblasltMatmulPlanBuilder, IsApplicableAcceptsBiasBoundaryGraphs)
{
    for(const auto activMode : {PointwiseMode::UNSET, PointwiseMode::RELU_FWD})
    {
        for(const bool biasFirst : {false, true})
        {
            for(const auto& strides : std::vector<std::vector<int64_t>>{{5, 1}, {0, 1}, {99, 1}})
            {
                SCOPED_TRACE("activation=" + std::to_string(static_cast<int>(activMode))
                             + " biasFirst=" + std::to_string(biasFirst) + " biasStrides="
                             + std::to_string(strides[0]) + "," + std::to_string(strides[1]));
                const auto builder = withTensorStrides(
                    createMatmulBiasGraph(true, activMode, biasFirst), "bias", strides);
                const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
                EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
            }
        }
    }
}

// The data-type boundary graphs the host-only tests accept: equal half A and B, and the
// cuDNN v8 mixed-precision fused shape with float virtual intermediates.
TEST_F(TestHipblasltMatmulPlanBuilder, IsApplicableAcceptsHalfOperandGraphs)
{
    using DataType = hipdnn_flatbuffers_sdk::data_objects::DataType;
    {
        const auto builder = withTensorDataType(
            withTensorDataType(createFusedGraph(false, PointwiseMode::UNSET), "A", DataType::HALF),
            "B",
            DataType::HALF);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }
    {
        auto builder = createFusedGraph(true, PointwiseMode::RELU_FWD);
        for(const char* name : {"A", "B", "bias", "C"})
        {
            builder = withTensorDataType(builder, name, DataType::HALF);
        }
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

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul + bias + activation (GELU)
    {
        const auto builder = createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GELU_APPROX_TANH_FWD);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul + activation only (no bias, standard ReLU)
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

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul + bias + activation (Swish)
    {
        const auto builder = createValidMatmulBiasActivGraph(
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
            1.0f);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul + bias + activation (clamp)
    {
        const auto builder = createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
            0.f,
            6.f);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul + activation (ReLU with no clip or slope set)
    {
        const auto builder = createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            false,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Supported graph with matmul + bias + activation (ReLU6: upper clip only)
    {
        const auto builder = createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
            std::nullopt,
            6.f);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_TRUE(_planBuilder.isApplicable(_handle, graph));
    }

    // Unsupported leaky ReLU (no hipBLASLt epilogue), even with an explicit zero lower clip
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
            0.f,
            std::nullopt,
            std::nullopt,
            hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
            0.01f);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

        EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    }

    // Unsupported compute data type on activation node
    {
        const auto builder = createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GELU_APPROX_TANH_FWD);

        auto mutableGraph
            = hipdnn_flatbuffers_sdk::data_objects::GetMutableGraph(builder.GetBufferPointer());
        mutableGraph->mutable_nodes()->GetMutableObject(2)->mutate_compute_data_type(
            hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);

        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    }
}

namespace
{
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;

// Tensor order in createValidMatmulBiasActivGraph: A, B, C_matmul, [bias, C_bias], C.
void setTensorTypes(flatbuffers::FlatBufferBuilder& builder,
                    const std::vector<std::pair<flatbuffers::uoffset_t, DataType>>& types)
{
    auto* mutableGraph
        = hipdnn_flatbuffers_sdk::data_objects::GetMutableGraph(builder.GetBufferPointer());
    for(const auto& [index, type] : types)
    {
        ASSERT_TRUE(
            mutableGraph->mutable_tensors()->GetMutableObject(index)->mutate_data_type(type));
    }
}

bool isApplicableWithTypes(const HipblasltMatmulPlanBuilder& planBuilder,
                           const HipdnnEnginePluginHandle& handle,
                           bool doBias,
                           PointwiseMode activMode,
                           const std::vector<std::pair<flatbuffers::uoffset_t, DataType>>& types)
{
    auto builder = createValidMatmulBiasActivGraph(
        {4, 8}, {8, 1}, {8, 5}, {5, 1}, {4, 5}, {5, 1}, doBias, activMode);
    setTensorTypes(builder, types);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    return planBuilder.isApplicable(handle, graph);
}
} // namespace

// Bias only: A, B, C_matmul, bias, C_bias(final).
TEST_F(TestHipblasltMatmulPlanBuilder, DeclinesNarrowMatmulOutputBeforeBias)
{
    // Mutant: dropping the matmul-output check makes the narrower HALF intermediate applicable.
    EXPECT_TRUE(isApplicableWithTypes(_planBuilder, _handle, true, PointwiseMode::UNSET, {}));
    EXPECT_FALSE(isApplicableWithTypes(
        _planBuilder, _handle, true, PointwiseMode::UNSET, {{2, DataType::HALF}}));
}

// Bias + activation: A, B, C_matmul, bias, C_bias, C(final).
TEST_F(TestHipblasltMatmulPlanBuilder, DeclinesNarrowBiasOutputBeforeActivation)
{
    // Mutant: dropping the bias-output check makes the HALF bias output applicable.
    EXPECT_TRUE(isApplicableWithTypes(_planBuilder, _handle, true, PointwiseMode::RELU_FWD, {}));
    EXPECT_FALSE(isApplicableWithTypes(
        _planBuilder, _handle, true, PointwiseMode::RELU_FWD, {{4, DataType::HALF}}));
}

TEST_F(TestHipblasltMatmulPlanBuilder, AcceptsFloatIntermediatesUnderNarrowOutput)
{
    // Mutant: a rule requiring intermediates to equal the final output declines FLOAT ones.
    for(const auto narrow : {DataType::HALF, DataType::BFLOAT16})
    {
        EXPECT_TRUE(isApplicableWithTypes(_planBuilder,
                                          _handle,
                                          true,
                                          PointwiseMode::RELU_FWD,
                                          {{0, narrow}, {1, narrow}, {5, narrow}}));
    }
}

// hipBLASLt computes the epilogue on the FP32 accumulator, so an intermediate that equals a
// narrow final output type is still declined.
TEST_F(TestHipblasltMatmulPlanBuilder, DeclinesNarrowIntermediatesEqualToNarrowOutput)
{
    // Mutant: an "or equal to the final output type" exemption accepts these graphs.
    for(const auto narrow : {DataType::HALF, DataType::BFLOAT16})
    {
        // Bias + activation, every tensor narrow: the matmul output (2) is the first decline.
        EXPECT_FALSE(isApplicableWithTypes(
            _planBuilder,
            _handle,
            true,
            PointwiseMode::RELU_FWD,
            {{0, narrow}, {1, narrow}, {2, narrow}, {3, narrow}, {4, narrow}, {5, narrow}}));
        // Bias + activation, FLOAT matmul output: the narrow bias output (4) alone declines.
        EXPECT_FALSE(isApplicableWithTypes(
            _planBuilder,
            _handle,
            true,
            PointwiseMode::RELU_FWD,
            {{0, narrow}, {1, narrow}, {3, narrow}, {4, narrow}, {5, narrow}}));
        // Bias only, narrow matmul output (2) equal to the narrow final output (4).
        EXPECT_FALSE(isApplicableWithTypes(
            _planBuilder,
            _handle,
            true,
            PointwiseMode::UNSET,
            {{0, narrow}, {1, narrow}, {2, narrow}, {3, narrow}, {4, narrow}}));
        // Positive control: the same bias-only graph with a FLOAT matmul output is accepted.
        EXPECT_TRUE(isApplicableWithTypes(_planBuilder,
                                          _handle,
                                          true,
                                          PointwiseMode::UNSET,
                                          {{0, narrow}, {1, narrow}, {3, narrow}, {4, narrow}}));
        // Activation only (A, B, C_matmul, C): a narrow matmul output equal to the narrow final
        // output is declined with no bias node in the graph.
        EXPECT_FALSE(isApplicableWithTypes(_planBuilder,
                                           _handle,
                                           false,
                                           PointwiseMode::RELU_FWD,
                                           {{0, narrow}, {1, narrow}, {2, narrow}, {3, narrow}}));
        // Positive control: the same activation-only graph with a FLOAT matmul output.
        EXPECT_TRUE(isApplicableWithTypes(_planBuilder,
                                          _handle,
                                          false,
                                          PointwiseMode::RELU_FWD,
                                          {{0, narrow}, {1, narrow}, {3, narrow}}));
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
        const auto builder = createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GELU_APPROX_TANH_FWD);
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
        const auto builder = createValidMatmulBiasActivGraph(
            {4, 8},
            {8, 1},
            {8, 5},
            {5, 1},
            {4, 5},
            {5, 1},
            true,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GELU_APPROX_TANH_FWD);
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

// A hipBLASLt failure while building the plan is an error, not a graph the provider
// declines: it must be logged at error. Destroying the handle makes the heuristic
// report HIPBLAS_STATUS_NOT_INITIALIZED for an otherwise servable graph.
TEST_F(TestHipblasltMatmulPlanBuilder, IsApplicableLogsHipblasltFailureAsError)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    ASSERT_EQ(hipblasLtDestroy(_handle.hipblasltHandle), HIPBLAS_STATUS_SUCCESS);
    _handle.hipblasltHandle = nullptr;
    const auto builder = createMatmulBiasGraph(false, PointwiseMode::UNSET);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(_planBuilder.isApplicable(_handle, graph));
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_ERROR, "Matmul plan builder isApplicable failed"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "HIPBLAS_STATUS_NOT_INITIALIZED"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "(plugin status 3)"))
        << recorder.getRecordedLogsAsString();
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "HIPBLAS_STATUS_NOT_INITIALIZED"))
        << recorder.getRecordedLogsAsString();
}

// hipBLASLt answering the heuristic with no algorithm is how it says it cannot serve a
// graph. That is a decline: it stays quiet (info, no error) and does not look like the
// internal errors above.
TEST_F(TestHipblasltMatmulPlanBuilder, IsApplicableDeclinesQuietlyWhenHipblasltFindsNoAlgorithm)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    // A zero-row A and C: the heuristic returns no algorithm for it.
    const auto builder = createValidMatmulGraph({0, 8}, {8, 1}, {8, 5}, {5, 1}, {0, 5}, {5, 1});
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    if(_planBuilder.isApplicable(_handle, graph))
    {
        GTEST_SKIP() << "this hipBLASLt build serves the zero-row graph, so it has no decline";
    }
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "has not found algorithm"))
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_ERROR), 0U)
        << recorder.getRecordedLogsAsString();
}
