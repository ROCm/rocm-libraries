// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <hip/hip_fp16.h>
#include <hipdnn_data_sdk/types/Bfloat16.hpp>
#include <hipdnn_data_sdk/utilities/ScopedResource.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "tests/engines/kernel_ingestor_engine/packs/hip_mlops/HipMlopsTestSupport.hpp"

namespace
{
using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::hip_mlops;
namespace data = hipdnn_flatbuffers_sdk::data_objects;

constexpr MlopsEngine ENGINE{"hipkernel:PRelu", "hipkernel.prelu.graph_match", 1};
enum class Direction
{
    FORWARD,
    BACKWARD,
    BOTH
};

struct Spec
{
    Direction direction = Direction::BOTH;
    bool shared = false;
    bool channelLast = false;
    bool bakedZero = false;
    // The comparator ("zero") operand's runtime value. Every existing case leaves this at the
    // default, so the comparator and the literal 0 happen to coincide; a nonzero value exercises
    // the ordinary non-baked device-buffer path with a comparator that is not exactly 0.
    float zero = 0.0f;
    data::DataType type = data::DataType::FLOAT;
    std::vector<int64_t> dims{2, 3, 5, 7};
};

data::GraphT makeGraph(const Spec& spec = {})
{
    data::GraphT graph;
    const bool forward = spec.direction != Direction::BACKWARD;
    const bool backward = spec.direction != Direction::FORWARD;
    auto alphaDims = std::vector<int64_t>(spec.dims.size(), 1);
    if(!spec.shared)
    {
        alphaDims[1] = spec.dims[1];
    }
    const auto addTensor = [&](int64_t uid, const std::vector<int64_t>& dims, bool virtualTensor) {
        auto tensor = std::make_unique<data::TensorAttributesT>();
        tensor->uid = uid;
        tensor->data_type = uid == 10 ? data::DataType::BOOLEAN : spec.type;
        tensor->dims = dims;
        tensor->strides = spec.channelLast && dims == spec.dims ? channelLastStrides(dims)
                                                                : packedStrides(dims);
        // Padded storage, including a non-unit innermost stride.
        for(auto& stride : tensor->strides)
        {
            stride *= 2;
        }
        tensor->virtual_ = virtualTensor;
        if(uid == 3 && spec.bakedZero)
        {
            tensor->value.Set(data::Float32Value(0.0f));
        }
        graph.tensors.push_back(std::move(tensor));
    };
    addTensor(1, spec.dims, false);
    addTensor(2, alphaDims, false);
    addTensor(3, std::vector<int64_t>(spec.dims.size(), 1), false);
    if(backward)
    {
        addTensor(4, spec.dims, false);
        addTensor(6, spec.dims, false);
        addTensor(7, alphaDims, false);
    }
    if(forward)
    {
        addTensor(5, spec.dims, false);
    }
    const auto pointwise = [&](data::PointwiseMode mode,
                               int64_t a,
                               int64_t b,
                               int64_t out,
                               std::optional<int64_t> mask = std::nullopt) {
        data::PointwiseAttributesT attrs;
        attrs.operation = mode;
        attrs.in_0_tensor_uid = a;
        attrs.in_1_tensor_uid = b;
        attrs.in_2_tensor_uid = mask;
        attrs.out_0_tensor_uid = out;
        auto node = std::make_unique<data::NodeT>();
        node->compute_data_type = data::DataType::FLOAT;
        node->attributes.Set(attrs);
        graph.nodes.push_back(std::move(node));
        if(out >= 10)
        {
            addTensor(out, spec.dims, true);
        }
    };
    pointwise(data::PointwiseMode::CMP_GT, 1, 3, 10);
    if(forward)
    {
        pointwise(data::PointwiseMode::MUL, 1, 2, 11);
        pointwise(data::PointwiseMode::BINARY_SELECT, 1, 11, 5, 10);
    }
    if(backward)
    {
        pointwise(data::PointwiseMode::MUL, 4, 2, 12);
        pointwise(data::PointwiseMode::BINARY_SELECT, 4, 12, 6, 10);
        pointwise(data::PointwiseMode::MUL, 4, 1, 13);
        pointwise(data::PointwiseMode::BINARY_SELECT, 3, 13, 14, 10);
        data::ReductionAttributesT attrs;
        attrs.mode = data::ReductionMode::ADD;
        attrs.in_tensor_uid = 14;
        attrs.out_tensor_uid = 7;
        attrs.is_deterministic = true;
        auto node = std::make_unique<data::NodeT>();
        node->compute_data_type = data::DataType::FLOAT;
        node->attributes.Set(attrs);
        graph.nodes.push_back(std::move(node));
    }
    return graph;
}

flatbuffers::FlatBufferBuilder pack(const data::GraphT& graph)
{
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(data::CreateGraph(builder, &graph));
    return builder;
}

data::TensorAttributesT& tensor(data::GraphT& graph, int64_t uid)
{
    return **std::find_if(
        graph.tensors.begin(), graph.tensors.end(), [uid](const auto& t) { return t->uid == uid; });
}

bool matches(const data::GraphT& graph)
{
    return matchGraph(ENGINE, pack(graph)).has_value();
}

TEST(TestHipMlopsPreluPack, ShipsAndMatchesForwardBackwardAndCombinedGraphs)
{
    expectOfferedUnderItsOwnNameAndId(ENGINE);
    for(const auto direction : {Direction::FORWARD, Direction::BACKWARD, Direction::BOTH})
    {
        for(const bool shared : {false, true})
        {
            EXPECT_TRUE(matches(makeGraph({direction, shared})));
        }
    }
    auto graph = makeGraph();
    for(auto& node : graph.nodes)
    {
        if(auto* op = node->attributes.AsPointwiseAttributes();
           op != nullptr && op->operation == data::PointwiseMode::MUL)
        {
            const auto first = op->in_0_tensor_uid;
            op->in_0_tensor_uid = *op->in_1_tensor_uid;
            op->in_1_tensor_uid = first;
        }
    }
    EXPECT_TRUE(matches(graph));
}

TEST(TestHipMlopsPreluPack, DeclinesMiswiredGraphsAndObservableIntermediates)
{
    using Mutation = std::function<void(data::GraphT&)>;
    const std::vector<Mutation> mutations{
        [](data::GraphT& g) {
            g.nodes[0]->attributes.AsPointwiseAttributes()->operation = data::PointwiseMode::CMP_GE;
        },
        [](data::GraphT& g) {
            g.nodes[2]->attributes.AsPointwiseAttributes()->in_2_tensor_uid = 1;
        },
        [](data::GraphT& g) {
            g.nodes[2]->attributes.AsPointwiseAttributes()->in_1_tensor_uid = 13;
        },
        [](data::GraphT& g) {
            g.nodes[5]->attributes.AsPointwiseAttributes()->in_0_tensor_uid = 2;
        },
        [](data::GraphT& g) {
            g.nodes.back()->attributes.AsReductionAttributes()->in_tensor_uid = 13;
        },
        [](data::GraphT& g) {
            g.nodes.back()->attributes.AsReductionAttributes()->mode = data::ReductionMode::AVG;
        },
        [](data::GraphT& g) {
            g.nodes[1]->attributes.AsPointwiseAttributes()->relu_lower_clip = 0;
        },
        [](data::GraphT& g) { g.nodes[1]->compute_data_type = data::DataType::HALF; },
        [](data::GraphT& g) { g.nodes.pop_back(); },
        [](data::GraphT& g) { tensor(g, 11).virtual_ = false; },
        [](data::GraphT& g) { tensor(g, 10).data_type = data::DataType::FLOAT; },
        [](data::GraphT& g) { tensor(g, 2).dims[2] = 2; },
        [](data::GraphT& g) { tensor(g, 7).dims[1] = 1; },
        [](data::GraphT& g) { tensor(g, 6).strides[0] = 2; },
        [](data::GraphT& g) { tensor(g, 1).strides[0] = 0; },
        [](data::GraphT& g) { tensor(g, 1).dims[0] = std::numeric_limits<int64_t>::max(); },
        [](data::GraphT& g) { tensor(g, 1).ragged_offset_tensor_uid = 3; },
        [](data::GraphT& g) { tensor(g, 2).is_runtime_pass_by_value = true; },
        [](data::GraphT& g) { tensor(g, 2).value.Set(data::Float32Value(0.25f)); },
        [](data::GraphT& g) { g.is_override_shape_enabled = true; },
        [](data::GraphT& g) { g.tensors.erase(g.tensors.begin()); },
        [](data::GraphT& g) {
            // Rank 6 exceeds the documented rank 1-5 contract. Rebuild the whole graph at rank
            // 6 instead of mutating only X: every tensor (alpha, zero, dy/y/dx, the virtual
            // intermediates) is then consistently rank 6, so the per-tensor rank-bound check is
            // the only check that can decline it. Mutating X alone leaves its siblings at rank
            // 4, which an unrelated cross-tensor rank-consistency check (alpha vs. X) or a
            // sameDims check (X vs. Y/DY/DX/intermediates) would catch instead, without the
            // rank-bound check itself ever being exercised.
            Spec spec;
            spec.dims = {2, 3, 5, 7, 1, 1};
            g = makeGraph(spec);
        },
        [](data::GraphT& g) {
            // Empty dims (rank 0) is the bound's other decline condition; same rebuild-the-whole
            // -graph reasoning as above. `shared = true` keeps alpha's dims the same (empty)
            // length as every other tensor's: with the default per-channel alpha, deriving
            // alpha's dims from an empty `spec.dims` would index past its end.
            //
            // Unlike the rank-6 case, this one cannot isolate the bound's `empty()` sub-clause
            // specifically: packing a tensor whose `dims`/`strides` vectors were cleared (rather
            // than never set) round-trips through FlatBuffers as an absent (null) field, not a
            // present zero-length one, so the pre-existing `tensor->dims() == nullptr` guard on
            // the same `if` always declines it first (confirmed by instrumented reproduction).
            // That guard is unconditional on the data this object model can produce, so no
            // choice of which tensors to mutate changes it; this case still proves the engine
            // declines a rank-0 graph, just not that the `empty()` sub-clause itself is load-
            // bearing.
            Spec spec;
            spec.shared = true;
            spec.dims = {};
            g = makeGraph(spec);
        },
    };
    for(size_t i = 0; i < mutations.size(); ++i)
    {
        SCOPED_TRACE(i);
        auto graph = makeGraph();
        mutations[i](graph);
        EXPECT_FALSE(matches(graph));
    }
}

int64_t offset(size_t index, const data::TensorAttributesT& tensor)
{
    int64_t result = 0;
    for(size_t axis = tensor.dims.size(); axis-- > 0;)
    {
        const auto dim = static_cast<size_t>(tensor.dims[axis]);
        result += static_cast<int64_t>(index % dim) * tensor.strides[axis];
        index /= dim;
    }
    return result;
}

size_t span(const data::TensorAttributesT& tensor)
{
    int64_t result = 1;
    for(size_t axis = 0; axis < tensor.dims.size(); ++axis)
    {
        result += (tensor.dims[axis] - 1) * tensor.strides[axis];
    }
    return static_cast<size_t>(result);
}

template <typename T>
void checkDevice(Spec spec)
{
    if constexpr(std::is_same_v<T, float>)
    {
        spec.type = data::DataType::FLOAT;
    }
    else if constexpr(std::is_same_v<T, half>)
    {
        spec.type = data::DataType::HALF;
    }
    else
    {
        spec.type = data::DataType::BFLOAT16;
    }
    auto graph = makeGraph(spec);
    const auto elements = elementCount(spec.dims);
    size_t spatial = 1;
    for(size_t axis = 2; axis < spec.dims.size(); ++axis)
    {
        spatial *= static_cast<size_t>(spec.dims[axis]);
    }
    const auto channels = spec.dims.size() > 1 ? static_cast<size_t>(spec.dims[1]) : 1;
    const auto alphas = spec.shared ? 1 : channels;
    const auto& xTensor = tensor(graph, 1);
    const auto& alphaTensor = tensor(graph, 2);
    const auto& zeroTensor = tensor(graph, 3);
    std::vector<T> x(span(xTensor), T(0.0f));
    std::vector<T> alpha(span(alphaTensor), T(0.0f));
    std::vector<T> dy(span(xTensor), T(0.0f));
    constexpr std::array<float, 6> X_VALUES{-3.0f, -1.0f, 0.0f, 1.0f, 2.0f, -2.0f};
    constexpr std::array<float, 3> ALPHA_VALUES{-0.5f, 0.3f, 1.5f};
    for(size_t i = 0; i < elements; ++i)
    {
        x[static_cast<size_t>(offset(i, xTensor))] = T(X_VALUES[i % X_VALUES.size()]);
        dy[static_cast<size_t>(offset(i, xTensor))] = T(static_cast<float>(i % 7) * 0.25f - 0.75f);
    }
    for(size_t c = 0; c < alphas; ++c)
    {
        alpha[static_cast<size_t>(offset(c, alphaTensor))] = T(ALPHA_VALUES[c % 3]);
    }
    const DeviceBuffer<T> xBuffer(x.size(), x);
    const DeviceBuffer<T> alphaBuffer(alpha.size(), alpha);
    const DeviceBuffer<T> zeroBuffer(span(zeroTensor),
                                     std::vector<T>(span(zeroTensor), T(spec.zero)));
    const DeviceBuffer<T> dyBuffer(dy.size(), dy);
    const DeviceBuffer<T> yBuffer(x.size());
    const DeviceBuffer<T> dxBuffer(x.size());
    const DeviceBuffer<T> dalphaBuffer(alpha.size());
    std::vector<hipdnnPluginDeviceBuffer_t> buffers{{1, xBuffer.get()}, {2, alphaBuffer.get()}};
    if(!spec.bakedZero)
    {
        buffers.push_back({3, zeroBuffer.get()});
    }
    if(spec.direction != Direction::BACKWARD)
    {
        buffers.push_back({5, yBuffer.get()});
    }
    if(spec.direction != Direction::FORWARD)
    {
        buffers.push_back({4, dyBuffer.get()});
        buffers.push_back({6, dxBuffer.get()});
        buffers.push_back({7, dalphaBuffer.get()});
    }
    EngineRun run;
    ASSERT_NO_FATAL_FAILURE(executeThroughTheEngine(ENGINE, pack(graph), buffers, &run));
    EXPECT_EQ(run.workspaceBytes, 0U);
    const auto y = yBuffer.read();
    const auto dx = dxBuffer.read();
    const auto dalpha = dalphaBuffer.read();
    std::vector<float> expectedDalpha(alphas, 0.0f);
    for(size_t i = 0; i < elements; ++i)
    {
        const auto index = static_cast<size_t>(offset(i, xTensor));
        const auto channel = spec.shared ? 0 : (i / spatial) % channels;
        const auto value = static_cast<float>(x[index]);
        const auto grad = static_cast<float>(dy[index]);
        const auto slope
            = static_cast<float>(alpha[static_cast<size_t>(offset(channel, alphaTensor))]);
        if(spec.direction != Direction::BACKWARD)
        {
            EXPECT_EQ(static_cast<float>(y[index]),
                      value > spec.zero ? value : static_cast<float>(T(value * slope)))
                << i;
        }
        if(spec.direction != Direction::FORWARD)
        {
            EXPECT_EQ(static_cast<float>(dx[index]),
                      value > spec.zero ? grad : static_cast<float>(T(grad * slope)))
                << i;
            if(!(value > spec.zero))
            {
                expectedDalpha[channel] += static_cast<float>(T(grad * value));
            }
            // The unmasked branch (value > spec.zero) contributes exactly 0 to the alpha
            // gradient, independent of the comparator's own runtime value; expectedDalpha is
            // left unchanged there (it already starts at 0).
        }
    }
    if(spec.direction != Direction::FORWARD)
    {
        for(size_t c = 0; c < alphas; ++c)
        {
            // These dy*x terms are binary fractions, so reduction order is exact.
            EXPECT_EQ(static_cast<float>(dalpha[static_cast<size_t>(offset(c, alphaTensor))]),
                      static_cast<float>(T(expectedDalpha[c])));
        }
    }
}

template <typename T>
class TestHipMlopsPreluDevice : public ::testing::Test
{
};
using Types = ::testing::Types<float, half, hipdnn_data_sdk::types::bfloat16>;
TYPED_TEST_SUITE(TestHipMlopsPreluDevice, Types, );

TYPED_TEST(TestHipMlopsPreluDevice, SharedAndChannelAlphaForwardBackwardAndCombined)
{
    SKIP_IF_NO_DEVICES();
    for(const auto direction : {Direction::FORWARD, Direction::BACKWARD, Direction::BOTH})
    {
        for(const bool shared : {true, false})
        {
            for(const bool channelLast : {true, false})
            {
                SCOPED_TRACE(static_cast<int>(direction));
                SCOPED_TRACE(shared);
                SCOPED_TRACE(channelLast);
                checkDevice<TypeParam>({direction, shared, channelLast});
            }
        }
    }
}

TYPED_TEST(TestHipMlopsPreluDevice, RanksTwoThreeAndFive)
{
    SKIP_IF_NO_DEVICES();
    for(const auto& dims : {std::vector<int64_t>{2, 3},
                            std::vector<int64_t>{2, 3, 9},
                            std::vector<int64_t>{2, 3, 2, 5, 7}})
    {
        Spec spec;
        spec.dims = dims;
        checkDevice<TypeParam>(spec);
    }
    Spec vector;
    vector.shared = true;
    vector.dims = {513};
    checkDevice<TypeParam>(vector);
}

TYPED_TEST(TestHipMlopsPreluDevice, NonBakedNonzeroComparatorAppliesToEveryOutput)
{
    // README.md documents the comparator ("zero") operand as "a scalar device tensor ... or a
    // baked FLOAT zero": a non-baked device tensor may legitimately hold a nonzero runtime
    // value. Every other case in this file leaves it at 0, so this is the only case that
    // distinguishes the comparator's own runtime value from the literal 0 the alpha-gradient
    // reduction must use for its unmasked-branch contribution.
    SKIP_IF_NO_DEVICES();
    Spec spec;
    spec.direction = Direction::BOTH;
    spec.zero = 0.5f;
    checkDevice<TypeParam>(spec);
}

TEST(TestHipMlopsPreluDevice, BakedZeroNeedsNoDeviceBinding)
{
    SKIP_IF_NO_DEVICES();
    Spec spec;
    spec.bakedZero = true;
    checkDevice<float>(spec);
}

TEST(TestHipMlopsPreluDevice, ReusesThePlanAndCapturesBothLaunchesOnANonDefaultStream)
{
    SKIP_IF_NO_DEVICES();
    Spec spec;
    spec.shared = true;
    spec.dims = {1, 1, 1, 1};
    const GraphFixture fixture(pack(makeGraph(spec)), currentDeviceProperties());
    registerNativeIngestorSymbols();
    const auto kernels = loadedKernels(ENGINE);
    ASSERT_FALSE(kernels.empty());
    const auto* handler = hipdnn_plugin_sdk::ingestor::DispatchRegistry<Handle>::resolve(
        "hipkernel.prelu.dispatch");
    const auto prepared = handler->prepare(fixture.context(), {}, kernels.front());
    const DeviceBuffer<float> x(1, {-2.0f});
    const DeviceBuffer<float> alpha(1, {0.25f});
    const DeviceBuffer<float> zero(1, {0.0f});
    const DeviceBuffer<float> dy(1, {3.0f});
    const DeviceBuffer<float> y(1);
    const DeviceBuffer<float> dx(1);
    const DeviceBuffer<float> dalpha(1);
    // DeviceBuffer initializes on the default stream, which a nonblocking stream does not wait for.
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);
    const std::vector<hipdnnPluginDeviceBuffer_t> buffers{{1, x.get()},
                                                          {2, alpha.get()},
                                                          {3, zero.get()},
                                                          {4, dy.get()},
                                                          {5, y.get()},
                                                          {6, dx.get()},
                                                          {7, dalpha.get()}};
    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
    const hipdnn_data_sdk::utilities::ScopedResource<hipStream_t> streamGuard(
        stream, [](hipStream_t value) { EXPECT_EQ(hipStreamDestroy(value), hipSuccess); });
    Handle handle;
    handle.setStream(stream);
    const auto launch = [&] {
        handler->launch(
            handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr);
    };
    ASSERT_NO_THROW(launch());
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    EXPECT_EQ(y.read()[0], -0.5f);
    EXPECT_EQ(dx.read()[0], 0.75f);
    EXPECT_EQ(dalpha.read()[0], -6.0f);

    ASSERT_EQ(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), hipSuccess);
    EXPECT_NO_THROW(launch());
    hipGraph_t captured = nullptr;
    ASSERT_EQ(hipStreamEndCapture(stream, &captured), hipSuccess);
    const hipdnn_data_sdk::utilities::ScopedResource<hipGraph_t> graphGuard(
        captured, [](hipGraph_t value) { EXPECT_EQ(hipGraphDestroy(value), hipSuccess); });
    size_t nodes = 0;
    ASSERT_EQ(hipGraphGetNodes(captured, nullptr, &nodes), hipSuccess);
    EXPECT_EQ(nodes, 2U);
    hipGraphExec_t executable = nullptr;
    ASSERT_EQ(hipGraphInstantiate(&executable, captured, nullptr, nullptr, 0), hipSuccess);
    const hipdnn_data_sdk::utilities::ScopedResource<hipGraphExec_t> execGuard(
        executable,
        [](hipGraphExec_t value) { EXPECT_EQ(hipGraphExecDestroy(value), hipSuccess); });
    const float updatedAlpha = -0.5f;
    ASSERT_EQ(
        hipMemcpyAsync(alpha.get(), &updatedAlpha, sizeof(float), hipMemcpyHostToDevice, stream),
        hipSuccess);
    ASSERT_EQ(hipGraphLaunch(executable, stream), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    EXPECT_EQ(y.read()[0], 1.0f);
    EXPECT_EQ(dx.read()[0], -1.5f);
    EXPECT_EQ(dalpha.read()[0], -6.0f);
}
} // namespace
