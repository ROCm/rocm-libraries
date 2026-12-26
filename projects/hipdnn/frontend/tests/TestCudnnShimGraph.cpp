// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Source-compatibility coverage for the cuDNN-shaped graph wrapper. These tests
// include only the shim umbrella so missing public aliases or overloads fail at
// compile time when HIPDNN_ENABLE_CUDNN_COMPATIBILITY is enabled.
#include <hipdnn_compatibility/cudnn/cudnn_frontend.h>

#include <gtest/gtest.h>

#include "CudnnShimTestSupport.hpp"
#include "fake_backend/MockBackendFixture.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace cudnn_frontend = hipdnn_frontend::compatibility::cudnn_frontend;

static_assert(std::is_move_constructible_v<cudnn_frontend::graph::Graph>);
// Upstream's Graph is copyable and samples rely on it; see the copy tests below
// for what a copy shares.
static_assert(std::is_copy_constructible_v<cudnn_frontend::graph::Graph>);
static_assert(std::is_copy_assignable_v<cudnn_frontend::graph::Graph>);
static_assert(std::is_same_v<cudnn_frontend::graph::TensorAttributes,
                             hipdnn_frontend::graph::TensorAttributes>);
static_assert(std::is_same_v<cudnn_frontend::graph::Tensor_attributes,
                             cudnn_frontend::graph::TensorAttributes>);

namespace
{
namespace fe = hipdnn_frontend::compatibility::cudnn_frontend;

TEST(TestCudnnShimGraph, DefaultConstructsAndValidatesEmptyGraph)
{
    fe::graph::Graph graph;

    EXPECT_TRUE(graph.validate().is_good());
    EXPECT_TRUE(graph.build_operation_graph(nullptr).is_good());
    EXPECT_TRUE(graph.build(nullptr).is_good());
    EXPECT_EQ(graph.get_execution_plan_count(), 0);
}

TEST(TestCudnnShimGraph, InvalidOwnedTensorFailsValidate)
{
    fe::graph::Graph graph;
    graph.tensor(fe::graph::Tensor_attributes{}
                     .set_dim({1})
                     .set_data_type(fe::DataType_t::FLOAT)
                     .set_uid(1));

    auto error = graph.validate();
    EXPECT_TRUE(error.is_bad());
    EXPECT_EQ(error.get_code(), fe::error_code_t::INVALID_VALUE);
}

TEST(TestCudnnShimGraph, RecordedSetterErrorSurfacesOnValidate)
{
    fe::graph::Graph graph;
    graph.set_sm_count(1).set_name("still chains");

    auto error = graph.validate();
    EXPECT_TRUE(error.is_bad());
    EXPECT_EQ(error.get_code(), fe::error_code_t::INVALID_VALUE);
    EXPECT_EQ(graph.get_name(), "still chains");
}

TEST(TestCudnnShimGraph, BenignConfigSettersDoNotFailValidation)
{
    fe::graph::Graph graph;
    graph.set_dynamic_shape_enabled(true).set_kernel_cache(nullptr);

    EXPECT_TRUE(graph.validate().is_good());
}

TEST(TestCudnnShimGraph, ScalarTensorFactoriesCompileAndValidateRuntimeParams)
{
    fe::graph::Graph graph;
    graph.tensor(1.0F, fe::graph::ScalarType::RUNTIME_PARAM);
    graph.tensor(fe::graph::half{1.0F}, fe::graph::ScalarType::RUNTIME_PARAM);
    graph.tensor(fe::graph::nv_bfloat16{1.0F}, fe::graph::ScalarType::RUNTIME_PARAM);
    graph.tensor(int32_t{1}, fe::graph::ScalarType::RUNTIME_PARAM);
    graph.tensor(int64_t{1}, fe::graph::ScalarType::RUNTIME_PARAM);
    graph.tensor(1.0, fe::graph::ScalarType::RUNTIME_PARAM);

    EXPECT_TRUE(graph.validate().is_good());
}

TEST(TestCudnnShimGraph, TensorLikeAndQueryByUid)
{
    fe::graph::Graph graph;
    const auto tensor = graph.tensor(fe::graph::Tensor_attributes{}
                                         .set_dim({2, 3})
                                         .set_stride({3, 1})
                                         .set_data_type(fe::DataType_t::FLOAT)
                                         .set_uid(7));
    const auto tensorLike = graph.tensor_like(tensor, "copy");
    tensorLike->set_uid(8);

    fe::graph::Tensor_attributes queried;
    ASSERT_TRUE(graph.query_tensor_attributes_of_uid(8, queried).is_good());
    EXPECT_EQ(queried.get_uid(), 8);
    EXPECT_EQ(queried.get_name(), "copy");
    EXPECT_EQ(queried.get_dim(), std::vector<int64_t>({2, 3}));
    EXPECT_EQ(queried.get_stride(), std::vector<int64_t>({3, 1}));

    EXPECT_TRUE(graph.query_tensor_attributes_of_uid(999, queried).is_bad());
}

TEST(TestCudnnShimGraph, TensorLikeNullDoesNotInvalidateGraph)
{
    fe::graph::Graph graph;
    EXPECT_EQ(graph.tensor_like(nullptr), nullptr);
    EXPECT_TRUE(graph.validate().is_good());
}

TEST(TestCudnnShimGraph, RequiredGraphSurfaceCompiles)
{
    fe::graph::Graph graph;
    const std::vector<fe::HeurMode_t> modes{fe::HeurMode_t::FALLBACK};

    EXPECT_TRUE(graph.build_operation_graph(nullptr).is_good());
    EXPECT_TRUE(graph.build_operation_graph().is_good());
    EXPECT_TRUE(graph.create_execution_plans(modes).is_good());
    EXPECT_TRUE(graph.check_support().is_good());
    EXPECT_TRUE(graph.check_support(nullptr).is_good());
    EXPECT_TRUE(graph.build_plans().is_good());
    EXPECT_TRUE(graph.build_plans(nullptr).is_good());
    EXPECT_TRUE(graph.build_plan_at_index(0).is_bad());
    EXPECT_TRUE(graph.build_plan_at_index(nullptr, 0).is_bad());
    EXPECT_EQ(graph.get_execution_plan_count(), 0);
    EXPECT_TRUE(graph.build(nullptr, modes).is_good());
    EXPECT_TRUE(graph.build(modes).is_good());

    int64_t workspaceSize = -1;
    EXPECT_TRUE(graph.get_workspace_size(workspaceSize).is_good());
    EXPECT_EQ(workspaceSize, 0);
    EXPECT_EQ(graph.get_workspace_size(), 0);

    // Serializing an operation-graph-less graph is unsupported now that the
    // custom empty-graph blob format is gone; the calls must still compile.
    std::vector<uint8_t> data;
    EXPECT_TRUE(graph.serialize(data).is_bad());
    EXPECT_TRUE(graph.deserialize(data).is_bad());
    EXPECT_TRUE(graph.deserialize(nullptr, data).is_bad());

    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void*> tensorMap;
    std::unordered_map<int64_t, void*> uidMap;
    const std::vector<int64_t> overrideUids;
    const std::vector<std::vector<int64_t>> overrideShapes;
    const std::vector<std::vector<int64_t>> overrideStrides;
    void** sortedUserPtrs = nullptr;

    EXPECT_TRUE(graph.execute(nullptr, tensorMap, nullptr).is_bad());
    EXPECT_TRUE(graph.execute(nullptr, uidMap, nullptr).is_bad());
    EXPECT_TRUE(
        graph.execute(nullptr, uidMap, nullptr, overrideUids, overrideShapes, overrideStrides)
            .is_bad());
    EXPECT_TRUE(graph.execute(nullptr, sortedUserPtrs, 0, nullptr).is_bad());

    const auto tensor = graph.tensor(fe::graph::Tensor_attributes{}
                                         .set_dim({1})
                                         .set_stride({1})
                                         .set_data_type(fe::DataType_t::FLOAT)
                                         .set_uid(10));
    const auto tensorLike = graph.tensor_like(tensor);
    tensorLike->set_uid(11);
    fe::graph::Tensor_attributes queried;
    EXPECT_TRUE(graph.query_tensor_attributes_of_uid(10, queried).is_good());
}

TEST(TestCudnnShimGraph, ExecuteOnEmptyGraphFails)
{
    const fe::graph::Graph graph;
    std::unordered_map<int64_t, void*> uidMap;

    EXPECT_TRUE(graph.execute(nullptr, uidMap, nullptr).is_bad());
}

TEST(TestCudnnShimGraph, PoisonedGraphSurfacesRecordedErrorOnExecuteAndWorkspace)
{
    // A setter that records an error must surface it ahead of the generic
    // "no execution plan" result on execute()/get_workspace_size().
    fe::graph::Graph graph;
    graph.set_sm_count(1);

    std::unordered_map<int64_t, void*> uidMap;
    auto execError = graph.execute(nullptr, uidMap, nullptr);
    EXPECT_TRUE(execError.is_bad());
    EXPECT_NE(execError.get_message().find("SM count"), std::string::npos);

    int64_t workspaceSize = -1;
    auto wsError = graph.get_workspace_size(workspaceSize);
    EXPECT_TRUE(wsError.is_bad());
    EXPECT_NE(wsError.get_message().find("SM count"), std::string::npos);
}

// Serialize contract: the custom empty-graph blob format is gone. An
// operation-graph-less graph must refuse to serialize, with the exact message,
// on the const overload...
TEST(TestCudnnShimGraph, SerializeEmptyGraphConstIsUnsupported)
{
    const fe::graph::Graph graph;
    std::vector<uint8_t> data;

    auto error = graph.serialize(data);
    ASSERT_TRUE(error.is_bad());
    EXPECT_EQ(error.get_message(),
              "Serializing a graph without a compiled operation graph is unsupported");
    EXPECT_TRUE(data.empty());
}

// ...and on the non-const overload, which runs validate() first but still lands
// on the same unsupported result for an empty graph.
TEST(TestCudnnShimGraph, SerializeEmptyGraphNonConstIsUnsupported)
{
    fe::graph::Graph graph;
    std::vector<uint8_t> data;

    auto error = graph.serialize(data);
    ASSERT_TRUE(error.is_bad());
    EXPECT_EQ(error.get_message(),
              "Serializing a graph without a compiled operation graph is unsupported");
}

// deserialize() of arbitrary bytes forwards to hipDNN; with no backend installed
// it fails, but crucially NOT via the shim's serialize-unsupported path — proving
// the old shim blob branch is gone and the call reaches the native graph.
TEST(TestCudnnShimGraph, DeserializeArbitraryBytesForwardsToNative)
{
    fe::graph::Graph graph;
    const std::vector<uint8_t> bytes{0x01, 0x02, 0x03, 0x04};

    auto error = graph.deserialize(bytes);
    ASSERT_TRUE(error.is_bad());
    EXPECT_EQ(error.get_message().find("without a compiled operation graph"), std::string::npos);
}

// State machine (M4 fix): a fresh empty graph has no execution plan, so the
// error_t& workspace query ERRORS before any build — it must NOT silently report
// 0. After the empty-path build_operation_graph(), the query succeeds with ws==0.
TEST(TestCudnnShimGraph, WorkspaceQueryErrorsBeforeBuildThenZeroAfter)
{
    fe::graph::Graph graph;

    EXPECT_EQ(graph.get_execution_plan_count(), 0);

    int64_t workspaceSize = -1;
    auto preBuild = graph.get_workspace_size(workspaceSize);
    ASSERT_TRUE(preBuild.is_bad());
    EXPECT_NE(preBuild.get_message().find("no compiled execution plan"), std::string::npos);
    EXPECT_EQ(workspaceSize, -1); // untouched on the error path

    ASSERT_TRUE(graph.build_operation_graph(nullptr).is_good());

    workspaceSize = -1;
    auto postBuild = graph.get_workspace_size(workspaceSize);
    EXPECT_TRUE(postBuild.is_good());
    EXPECT_EQ(workspaceSize, 0);
}

// build_plan_at_index message split: on an empty/no-op-graph graph the guard is
// "no compiled execution plan" (noExecutionPlanError), NOT "index is invalid" —
// even for a non-zero index. The Native-graph "index is invalid" counterpart is
// covered in TestCudnnShimGraphSDPA.
TEST(TestCudnnShimGraph, BuildPlanAtIndexOnEmptyGraphReportsNoPlan)
{
    fe::graph::Graph graph;

    auto zero = graph.build_plan_at_index(0);
    ASSERT_TRUE(zero.is_bad());
    EXPECT_NE(zero.get_message().find("no compiled execution plan"), std::string::npos);

    auto nonZero = graph.build_plan_at_index(5);
    ASSERT_TRUE(nonZero.is_bad());
    EXPECT_NE(nonZero.get_message().find("no compiled execution plan"), std::string::npos);
    EXPECT_EQ(nonZero.get_message().find("index is invalid"), std::string::npos);
}

// Deferred SM/device errors surface at validate() (extends the execute/workspace
// coverage): set_sm_count and set_device_properties each poison the graph and the
// SM/device message must appear from validate().
TEST(TestCudnnShimGraph, ValidateSurfacesRecordedSmCountError)
{
    fe::graph::Graph graph;
    graph.set_sm_count(1);

    auto error = graph.validate();
    ASSERT_TRUE(error.is_bad());
    EXPECT_EQ(error.get_code(), fe::error_code_t::INVALID_VALUE);
    EXPECT_NE(error.get_message().find("SM count"), std::string::npos);
}

TEST(TestCudnnShimGraph, ValidateSurfacesRecordedDevicePropertiesError)
{
    fe::graph::Graph graph;
    graph.set_device_properties(nullptr);

    auto error = graph.validate();
    ASSERT_TRUE(error.is_bad());
    EXPECT_EQ(error.get_code(), fe::error_code_t::INVALID_VALUE);
    EXPECT_NE(error.get_message().find("Device properties"), std::string::npos);
}

// print()/operator<< must never throw or crash on a graph that never reached a
// backend descriptor: 15 upstream samples stream a graph unconditionally.
TEST(TestCudnnShimGraph, PrintOnGraphWithoutBackendDescriptorYieldsEmptyObject)
{
    const fe::graph::Graph graph;

    EXPECT_EQ(graph.print(), "{}");

    std::ostringstream stream;
    stream << graph;
    EXPECT_EQ(stream.str(), "{}");
}

// The native graph is held by shared_ptr, so `*_graph` is non-const even inside
// a const member: without std::as_const the const print()/serialize() would pick
// the native auto-lowering overloads and mutate the graph they report on. The
// backend-descriptor refusal below only comes from the const native overload —
// the auto-lowering one would have tried (and failed) to build a descriptor.
TEST(TestCudnnShimGraph, ConstSerializeDoesNotLowerTheNativeGraph)
{
    fe::graph::Graph graph;
    const auto a = hipdnn_shim_test::makeTensor(graph, {2, 3}, {3, 1}, 1);
    const auto b = hipdnn_shim_test::makeTensor(graph, {2, 3}, {3, 1}, 2);
    const auto c = graph.pointwise(
        a, b, fe::graph::Pointwise_attributes{}.set_mode(fe::PointwiseMode_t::ADD));
    ASSERT_NE(c, nullptr);
    c->set_output(true).set_uid(3);

    const fe::graph::Graph& constGraph = graph;
    std::vector<uint8_t> data;

    auto error = constGraph.serialize(data);
    ASSERT_TRUE(error.is_bad());
    EXPECT_NE(error.get_message().find("Graph has no backend descriptor"), std::string::npos);
    EXPECT_TRUE(data.empty());

    EXPECT_EQ(constGraph.print(), "{}");
}

using ::testing::_;

// A lowered graph reaches the backend; hipdnnBackendGetSerializedJsonGraph_ext refuses JSON export
// of a graph holding a NaN or infinity with HIPDNN_STATUS_NOT_SUPPORTED, so print() falls back
// to "{}". The fixture's JSON serializer mirrors that refusal for any non-finite float the
// lowering sent it, so a graph that never lowered its value cannot reach the fallback.
class TestCudnnShimGraphPrint : public hipdnn_shim_test::ShimMockBackendFixture
{
protected:
    static constexpr const char* K_BACKEND_JSON = R"({"nodes":[{"type":"pointwise"}]})";

    bool _nonFiniteLowered = false;
    int _jsonRequests = 0;
    int _jsonRefusals = 0;

    void SetUp() override
    {
        ShimMockBackendFixture::SetUp();

        ON_CALL(*_mockBackend, backendSetAttribute(_, _, _, _, _))
            .WillByDefault([this](hipdnnBackendDescriptor_t,
                                  hipdnnBackendAttributeName_t name,
                                  hipdnnBackendAttributeType_t type,
                                  int64_t elementCount,
                                  const void* elements) {
                const bool isClip = name == HIPDNN_ATTR_POINTWISE_RELU_LOWER_CLIP
                                    && type == HIPDNN_TYPE_FLOAT && elementCount == 1;
                const bool isTensorValue = name == HIPDNN_ATTR_TENSOR_VALUE_EXT
                                           && type == HIPDNN_TYPE_CHAR
                                           && elementCount == static_cast<int64_t>(sizeof(float));
                if(isClip || isTensorValue)
                {
                    float value = 0.0F;
                    std::memcpy(&value, elements, sizeof(value));
                    _nonFiniteLowered = _nonFiniteLowered || !std::isfinite(value);
                }
                return HIPDNN_STATUS_SUCCESS;
            });

        ON_CALL(*_mockBackend, backendGetSerializedJsonGraphExt(_, _, _, _))
            .WillByDefault([this](hipdnnBackendDescriptor_t,
                                  size_t requestedByteSize,
                                  size_t* graphByteSize,
                                  char* serializedJsonGraph) {
                ++_jsonRequests;
                if(_nonFiniteLowered)
                {
                    ++_jsonRefusals;
                    return HIPDNN_STATUS_NOT_SUPPORTED;
                }
                const std::string json = K_BACKEND_JSON;
                *graphByteSize = json.size() + 1;
                if(serializedJsonGraph != nullptr)
                {
                    if(requestedByteSize < json.size() + 1)
                    {
                        return HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
                    }
                    std::memcpy(serializedJsonGraph, json.c_str(), json.size() + 1);
                }
                return HIPDNN_STATUS_SUCCESS;
            });
    }

    void resetCounters()
    {
        _nonFiniteLowered = false;
        _jsonRequests = 0;
        _jsonRefusals = 0;
    }

    // Builds a one-node graph carrying `value` either as a compile-time scalar operand of a binary
    // ADD (lowered as a tensor value) or as the lower clip of a unary RELU_FWD (lowered as a
    // node attribute).
    static void buildGraphHolding(fe::graph::Graph& graph, bool scalarTensor, float value)
    {
        graph.set_io_data_type(fe::DataType_t::FLOAT).set_compute_data_type(fe::DataType_t::FLOAT);
        const auto input = hipdnn_shim_test::makeTensor(graph, {2, 3}, {3, 1}, 1);

        std::shared_ptr<fe::graph::Tensor_attributes> output;
        if(scalarTensor)
        {
            const auto scalar = graph.tensor(value, fe::graph::ScalarType::COMPILE_TIME_CONST);
            scalar->set_dim({1, 1}).set_stride({1, 1});
            output = graph.pointwise(
                input,
                scalar,
                fe::graph::Pointwise_attributes{}.set_mode(fe::PointwiseMode_t::ADD));
        }
        else
        {
            output = graph.pointwise(input,
                                     fe::graph::Pointwise_attributes{}
                                         .set_mode(fe::PointwiseMode_t::RELU_FWD)
                                         .set_relu_lower_clip(value));
        }
        ASSERT_NE(output, nullptr);
        output->set_output(true).set_uid(3);
    }
};

TEST_F(TestCudnnShimGraphPrint, LoweredGraphHoldingNonFiniteValueFallsBackToEmptyObject)
{
    constexpr auto K_INFINITY = std::numeric_limits<float>::infinity();
    constexpr auto K_NAN = std::numeric_limits<float>::quiet_NaN();

    for(const bool scalarTensor : {true, false})
    {
        SCOPED_TRACE(scalarTensor ? "scalar tensor operand" : "relu lower clip");
        for(const float value : {K_NAN, K_INFINITY, -K_INFINITY})
        {
            SCOPED_TRACE(value);
            resetCounters();

            fe::graph::Graph graph;
            ASSERT_NO_FATAL_FAILURE(buildGraphHolding(graph, scalarTensor, value));
            const auto buildError = graph.build_operation_graph(_handle);
            ASSERT_TRUE(buildError.is_good()) << buildError.get_message();
            ASSERT_TRUE(_nonFiniteLowered) << "the non-finite value never reached the backend";

            EXPECT_EQ(graph.print(), "{}");
            EXPECT_EQ(_jsonRequests, 1);
            EXPECT_EQ(_jsonRefusals, 1);

            std::ostringstream stream;
            stream << graph;
            EXPECT_EQ(stream.str(), "{}");
            EXPECT_EQ(_jsonRefusals, 2);
        }
    }
}

// Positive control for the test above: the same graphs with a finite value print the backend's
// JSON, so a lowering that silently failed cannot make the fallback test pass.
TEST_F(TestCudnnShimGraphPrint, LoweredGraphHoldingFiniteValuePrintsBackendJson)
{
    constexpr float K_FINITE = 0.5F;

    for(const bool scalarTensor : {true, false})
    {
        SCOPED_TRACE(scalarTensor ? "scalar tensor operand" : "relu lower clip");
        resetCounters();

        fe::graph::Graph graph;
        ASSERT_NO_FATAL_FAILURE(buildGraphHolding(graph, scalarTensor, K_FINITE));
        const auto buildError = graph.build_operation_graph(_handle);
        ASSERT_TRUE(buildError.is_good()) << buildError.get_message();
        EXPECT_FALSE(_nonFiniteLowered);

        const auto json = graph.print();
        EXPECT_EQ(json, K_BACKEND_JSON);
        EXPECT_NE(json, "{}");
        EXPECT_EQ(_jsonRequests, 2);
        EXPECT_EQ(_jsonRefusals, 0);
    }
}

TEST(TestCudnnShimGraph, AutotuneWorkspaceSizeIsZeroWithoutPlans)
{
    const fe::graph::Graph graph;

    EXPECT_EQ(graph.get_autotune_workspace_size(), 0);
}

// Runtime shape overrides: an empty override list is the "no override" call and
// must behave exactly like the plain query; a populated one must be refused
// rather than answered with a size that ignores the overrides.
TEST(TestCudnnShimGraph, EmptyShapeOverridesDegradeToPlainWorkspaceQuery)
{
    fe::graph::Graph graph;
    ASSERT_TRUE(graph.build_operation_graph(nullptr).is_good());

    const std::vector<int64_t> uids;
    const std::vector<std::vector<int64_t>> shapes;
    const std::vector<std::vector<int64_t>> strides;

    int64_t workspaceSize = -1;
    EXPECT_TRUE(graph.get_workspace_size(nullptr, workspaceSize, uids, shapes, strides).is_good());
    EXPECT_EQ(workspaceSize, 0);
    EXPECT_EQ(graph.get_workspace_size(nullptr, uids, shapes, strides), 0);
}

TEST(TestCudnnShimGraph, PopulatedShapeOverridesAreRefusedNotIgnored)
{
    fe::graph::Graph graph;
    ASSERT_TRUE(graph.build_operation_graph(nullptr).is_good());

    const std::vector<int64_t> uids{1};
    const std::vector<std::vector<int64_t>> shapes{{4, 8}};
    const std::vector<std::vector<int64_t>> strides{{8, 1}};

    int64_t workspaceSize = -1;
    auto error = graph.get_workspace_size(nullptr, workspaceSize, uids, shapes, strides);
    ASSERT_TRUE(error.is_bad());
    EXPECT_EQ(error.get_code(), fe::error_code_t::GRAPH_NOT_SUPPORTED);
    EXPECT_EQ(workspaceSize, -1);

    auto planError
        = graph.get_workspace_size_plan_at_index(nullptr, 0, workspaceSize, uids, shapes, strides);
    ASSERT_TRUE(planError.is_bad());
    EXPECT_EQ(planError.get_code(), fe::error_code_t::GRAPH_NOT_SUPPORTED);
}

// The corpus shape: a builder lambda configures a Graph and hands it back inside
// a tuple, which copy-constructs it. This is the whole reason Graph is copyable.
TEST(TestCudnnShimGraph, CopiesOutOfABuilderIntoATuple)
{
    const auto build = [] {
        fe::graph::Graph graph;
        const auto tensor = graph.tensor(fe::graph::Tensor_attributes{}
                                             .set_dim({1, 2})
                                             .set_stride({2, 1})
                                             .set_data_type(fe::DataType_t::FLOAT)
                                             .set_uid(1));
        return std::make_tuple(graph, tensor);
    };

    auto [graph, tensor] = build();

    fe::graph::Tensor_attributes queried;
    EXPECT_TRUE(graph.query_tensor_attributes_of_uid(1, queried).is_good());
    EXPECT_EQ(tensor->get_uid(), 1);
}

// As in cuDNN FE, a copy shares the nodes and tensors it was made from, but a node added
// through the copy is not in the original.
TEST(TestCudnnShimGraph, NodesAddedToACopyAreNotInTheOriginal)
{
    constexpr int64_t N = 4;
    const auto squareTensor = [](fe::graph::Graph& g, int64_t uid) {
        return g.tensor(fe::graph::Tensor_attributes{}
                            .set_dim({N, N, N, N})
                            .set_stride({N * N * N, N * N, N, 1})
                            .set_uid(uid));
    };

    fe::graph::Graph original;
    original.set_io_data_type(fe::DataType_t::HALF).set_compute_data_type(fe::DataType_t::FLOAT);
    const auto a = squareTensor(original, 1);
    const auto b = squareTensor(original, 2);
    original.pointwise(a, b, fe::graph::Pointwise_attributes{}.set_mode(fe::PointwiseMode_t::ADD))
        ->set_output(true)
        .set_uid(3);
    ASSERT_TRUE(original.validate().is_good());

    fe::graph::Graph copy = original;

    // A second output node whose dims cannot be inferred: invalid on whichever
    // graph owns it.
    const auto c = squareTensor(copy, 4);
    copy.pointwise(a, c, fe::graph::Pointwise_attributes{}.set_mode(fe::PointwiseMode_t::ADD))
        ->set_output(true)
        .set_uid(5);

    EXPECT_TRUE(copy.validate().is_bad());
    EXPECT_TRUE(original.validate().is_good());
}

// Gaps intentionally not tested host-only (documented, not faked):
//  - mma_core_mode default (HALF when unset): the shim moves the attribute into
//    the native graph where the packer consumes it; there is no host-observable
//    getter and the mock fixture does not decode finalized SDPA descriptor
//    attributes, so a test here would assert nothing.
//  - native-deserialize plan-count (handle -> count 1, null handle -> count 0):
//    reaching the is_good() branch needs a real native serialized blob plus the
//    full backendGetAttribute graph-reconstruction mock; that path (and its
//    resulting plan state) is exercised in TestGraph.cpp and is not cheaply
//    reachable through the shim surface without duplicating that machinery.

} // namespace
