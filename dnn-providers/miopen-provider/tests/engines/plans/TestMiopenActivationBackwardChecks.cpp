// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/MockGraph.hpp>

#include "engines/plans/MiopenActivationBackwardChecks.hpp"

namespace
{
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using data_objects::DataType;
using data_objects::PointwiseMode;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
using hipdnn_test_sdk::utilities::createPointwiseGraph;
using hipdnn_test_sdk::utilities::MockGraph;
using hipdnn_test_sdk::utilities::PointwiseGraphSpec;
using miopen_plugin::activation_backward_applicability::isSupported;

using Shape = std::vector<int64_t>;
constexpr int64_t DY = 1;
constexpr int64_t X = 3;
constexpr int64_t DX = 2;
constexpr std::array MODES{
    PointwiseMode::RELU_BWD, PointwiseMode::SIGMOID_BWD, PointwiseMode::TANH_BWD};
const Shape DIMS{2, 3, 4, 5};
const Shape NCHW{60, 20, 5, 1};
const Shape NHWC{60, 1, 15, 3};

PointwiseGraphSpec
    packed(const Shape& dims = DIMS, const Shape& strides = NCHW, DataType type = DataType::FLOAT)
{
    return PointwiseGraphSpec::binary(
        PointwiseMode::RELU_BWD, dims, strides, dims, strides, dims, strides, type);
}

bool supported(const flatbuffers::FlatBufferBuilder& builder)
{
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    EXPECT_TRUE(graph.isValid()) << "fixture must pass FlatBuffers verification";
    return isSupported(graph);
}

bool supported(const PointwiseGraphSpec& spec)
{
    return supported(createPointwiseGraph(spec));
}

// Serialize cases the binary fixture cannot express (e.g. absent dims and exact UID aliases).
struct TensorSpec
{
    int64_t uid;
    DataType type = DataType::FLOAT;
    std::optional<Shape> dims = DIMS;
    std::optional<Shape> strides = NCHW;
    bool isVirtual = false;
    bool literal = false;
    bool runtimePbv = false;
    flatbuffers::Optional<int64_t> raggedUid = flatbuffers::nullopt;
    int64_t alignment = 16;
};

struct RawGraphSpec
{
    std::array<TensorSpec, 3> tensors{{{DY}, {X}, {DX}}};
    PointwiseMode mode = PointwiseMode::RELU_BWD;
    int64_t dy = DY;
    int64_t x = X;
    int64_t dx = DX;
    unsigned int nodeCount = 1;
    bool reduction = false;
};

flatbuffers::FlatBufferBuilder buildRaw(const RawGraphSpec& spec)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    for(const auto& tensor : spec.tensors)
    {
        const auto value = tensor.literal
                               ? builder.CreateStruct(data_objects::Float32Value(1.f)).Union()
                               : flatbuffers::Offset<void>{};
        tensors.push_back(data_objects::CreateTensorAttributesDirect(
            builder,
            tensor.uid,
            nullptr,
            tensor.type,
            tensor.strides ? &*tensor.strides : nullptr,
            tensor.dims ? &*tensor.dims : nullptr,
            tensor.isVirtual,
            tensor.literal ? data_objects::TensorValue::Float32Value
                           : data_objects::TensorValue::NONE,
            value,
            tensor.runtimePbv,
            tensor.raggedUid,
            tensor.alignment));
    }
    // Use a distinct output for the second pointwise node, which consumes the first node's dx.
    constexpr int64_t EXTRA_OUTPUT = 4;
    if(spec.nodeCount == 2)
    {
        tensors.push_back(data_objects::CreateTensorAttributesDirect(
            builder, EXTRA_OUTPUT, nullptr, DataType::FLOAT, &NCHW, &DIMS));
    }

    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    for(unsigned int i = 0; i < spec.nodeCount; ++i)
    {
        const auto dy = i == 0 ? spec.dy : spec.dx;
        const auto dx = i == 0 ? spec.dx : EXTRA_OUTPUT;
        if(spec.reduction)
        {
            const auto attrs = data_objects::CreateReductionAttributes(
                builder, data_objects::ReductionMode::ADD, dy, dx);
            nodes.push_back(
                data_objects::CreateNodeDirect(builder,
                                               "reduction",
                                               DataType::FLOAT,
                                               data_objects::NodeAttributes::ReductionAttributes,
                                               attrs.Union()));
        }
        else
        {
            const auto attrs = data_objects::CreatePointwiseAttributes(builder,
                                                                       spec.mode,
                                                                       flatbuffers::nullopt,
                                                                       flatbuffers::nullopt,
                                                                       flatbuffers::nullopt,
                                                                       flatbuffers::nullopt,
                                                                       dy,
                                                                       spec.x,
                                                                       flatbuffers::nullopt,
                                                                       dx);
            nodes.push_back(
                data_objects::CreateNodeDirect(builder,
                                               i == 0 ? "backward" : "next",
                                               DataType::FLOAT,
                                               data_objects::NodeAttributes::PointwiseAttributes,
                                               attrs.Union()));
        }
    }

    builder.Finish(data_objects::CreateGraphDirect(builder,
                                                   "activation_backward",
                                                   DataType::FLOAT,
                                                   DataType::FLOAT,
                                                   DataType::FLOAT,
                                                   &tensors,
                                                   &nodes));
    return builder;
}

bool supported(const RawGraphSpec& spec)
{
    return supported(buildRaw(spec));
}
} // namespace

TEST(TestMiopenActivationBackwardChecks, DeclinesNodeCount)
{
    RawGraphSpec spec;
    ASSERT_TRUE(supported(spec));
    for(const auto count : {0u, 2u})
    {
        SCOPED_TRACE(count);
        spec.nodeCount = count;
        EXPECT_FALSE(supported(spec));

        // Assert the ordering separately: an empty graph must not even try to fetch a node.
        const MockGraph mockGraph;
        EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(count));
        EXPECT_CALL(mockGraph, hasOnlySupportedAttributes(::testing::_)).Times(0);
        EXPECT_CALL(mockGraph, getNode(::testing::_)).Times(0);
        EXPECT_CALL(mockGraph, getNodeWrapper(::testing::_)).Times(0);
        EXPECT_FALSE(isSupported(mockGraph));
    }
}

TEST(TestMiopenActivationBackwardChecks, DeclinesAttributeType)
{
    RawGraphSpec spec;
    ASSERT_TRUE(supported(spec));
    spec.reduction = true;
    EXPECT_FALSE(supported(spec));

    const MockGraph mockGraph;
    EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(1u));
    EXPECT_CALL(mockGraph, hasOnlySupportedAttributes(::testing::_))
        .WillOnce(::testing::Return(false));
    EXPECT_CALL(mockGraph, getNode(::testing::_)).Times(0);
    EXPECT_CALL(mockGraph, getNodeWrapper(::testing::_)).Times(0);
    EXPECT_FALSE(isSupported(mockGraph));
}

TEST(TestMiopenActivationBackwardChecks, DeclinesComputeType)
{
    auto spec = packed();
    ASSERT_TRUE(supported(spec));
    spec.computeDataType = DataType::HALF;
    EXPECT_FALSE(supported(spec));
}

TEST(TestMiopenActivationBackwardChecks, Modes)
{
    auto spec = packed();
    for(const auto type : {DataType::FLOAT, DataType::HALF})
    {
        SCOPED_TRACE(static_cast<int>(type));
        spec.ioDataType = type;
        for(const auto mode : MODES)
        {
            SCOPED_TRACE(data_objects::EnumNamePointwiseMode(mode));
            spec.mode = mode;
            EXPECT_TRUE(supported(spec));
        }
    }
    spec.ioDataType = DataType::FLOAT;
    for(const auto mode : {PointwiseMode::RELU_FWD,
                           PointwiseMode::ELU_BWD,
                           PointwiseMode::SOFTPLUS_BWD,
                           PointwiseMode::GELU_BWD,
                           PointwiseMode::GELU_APPROX_TANH_BWD})
    {
        SCOPED_TRACE(data_objects::EnumNamePointwiseMode(mode));
        spec.mode = mode;
        EXPECT_FALSE(supported(spec));
    }
}

TEST(TestMiopenActivationBackwardChecks, DeclinesInputs)
{
    const auto control = packed();
    ASSERT_TRUE(supported(control));
    auto spec = control;
    spec.secondInputDims.reset();
    EXPECT_FALSE(supported(spec)) << "missing in_1";
    spec = control;
    spec.thirdInputDims = DIMS;
    spec.thirdInputStrides = NCHW;
    EXPECT_FALSE(supported(spec)) << "present in_2";

    const RawGraphSpec rawControl;
    ASSERT_TRUE(supported(rawControl));
    for(const auto member : {&RawGraphSpec::dy, &RawGraphSpec::x, &RawGraphSpec::dx})
    {
        auto raw = rawControl;
        SCOPED_TRACE(raw.*member);
        raw.*member = 99;
        EXPECT_FALSE(supported(raw));
    }
}

TEST(TestMiopenActivationBackwardChecks, AcceptsExactInputAliases)
{
    for(const auto type : {DataType::FLOAT, DataType::HALF})
    {
        SCOPED_TRACE(static_cast<int>(type));
        for(const auto mode : MODES)
        {
            SCOPED_TRACE(data_objects::EnumNamePointwiseMode(mode));
            RawGraphSpec spec;
            spec.mode = mode;
            for(auto& tensor : spec.tensors)
            {
                tensor.type = type;
            }
            ASSERT_TRUE(supported(spec));
            for(const auto inputUid : {DY, X})
            {
                SCOPED_TRACE(inputUid);
                spec.dx = inputUid;
                EXPECT_TRUE(supported(spec));
            }
        }
    }
}

TEST(TestMiopenActivationBackwardChecks, DeclinesBadStorage)
{
    ASSERT_TRUE(supported(packed()));
    EXPECT_FALSE(supported(packed(DIMS, NCHW, DataType::BFLOAT16)));

    const RawGraphSpec control;
    ASSERT_TRUE(supported(control));
    for(size_t i = 0; i < control.tensors.size(); ++i)
    {
        SCOPED_TRACE(control.tensors[i].uid);
        auto spec = control;
        spec.tensors[i].type = DataType::HALF;
        EXPECT_FALSE(supported(spec)) << "mixed IO types";
        spec = control;
        spec.tensors[i].isVirtual = true;
        EXPECT_FALSE(supported(spec)) << "virtual";
        spec = control;
        spec.tensors[i].raggedUid = i == 0 ? X : DY;
        EXPECT_FALSE(supported(spec)) << "ragged offset UID";
        spec = control;
        spec.tensors[i].dims.reset();
        EXPECT_FALSE(supported(spec)) << "null dims";
        spec = control;
        spec.tensors[i].strides.reset();
        EXPECT_FALSE(supported(spec)) << "null strides";
        spec = control;
        spec.tensors[i].strides->pop_back();
        EXPECT_FALSE(supported(spec)) << "dims/strides length mismatch";

        // Scalar storage makes PBV the only incompatibility, not the tensor element count.
        auto scalar = control;
        for(auto& tensor : scalar.tensors)
        {
            tensor.dims = Shape{1};
            tensor.strides = Shape{1};
        }
        ASSERT_TRUE(supported(scalar));
        spec = scalar;
        spec.tensors[i].literal = true;
        EXPECT_FALSE(supported(spec)) << "literal PBV";
        spec = scalar;
        spec.tensors[i].runtimePbv = true;
        EXPECT_FALSE(supported(spec)) << "runtime PBV";
    }
}

TEST(TestMiopenActivationBackwardChecks, DeclinesUnsafeShapeOrLayout)
{
    ASSERT_TRUE(supported(packed({1}, {1})));
    // Use present but empty vectors, not missing vectors.
    EXPECT_FALSE(supported(packed({}, {}))) << "rank zero";
    ASSERT_TRUE(supported(packed()));
    EXPECT_FALSE(supported(packed({1, 2, 3, 4, 5}, {120, 60, 20, 5, 1}))) << "rank five";

    // Same count and same stride vectors; each tensor is independently packed.
    auto spec = packed({1, 3, 4}, {4, 4, 1});
    ASSERT_TRUE(supported(spec));
    spec.outputDims = {3, 1, 4};
    EXPECT_FALSE(supported(spec)) << "same-count unequal dx";

    spec = packed();
    spec.inputDims.front() = 1;
    EXPECT_FALSE(supported(spec)) << "broadcast dy";
    spec = packed();
    spec.secondInputDims->front() = 1;
    EXPECT_FALSE(supported(spec)) << "broadcast x";

    const auto singleton = packed({1, 3, 4, 5}, NCHW);
    ASSERT_TRUE(supported(singleton));
    for(const auto extent : {0, -1})
    {
        spec = singleton;
        spec.inputDims.front() = extent;
        spec.secondInputDims->front() = extent;
        spec.outputDims.front() = extent;
        EXPECT_FALSE(supported(spec)) << "extent " << extent;
    }

    const auto checkStrides = [](const PointwiseGraphSpec& control, size_t axis) {
        for(const auto member : {&PointwiseGraphSpec::inputStrides,
                                 &PointwiseGraphSpec::secondInputStrides,
                                 &PointwiseGraphSpec::outputStrides})
        {
            for(const auto stride : {0, -1})
            {
                auto changed = control;
                (*(changed.*member))[axis] = stride;
                EXPECT_FALSE(supported(changed)) << "axis " << axis << ", stride " << stride;
            }
        }
    };
    checkStrides(singleton, 0);
    // Change all live strides together so layout equality cannot mask the rejection.
    for(const auto stride : {0, -1})
    {
        EXPECT_FALSE(supported(packed(DIMS, {60, 20, 5, stride}))) << "live stride " << stride;
    }

    constexpr int64_t BELOW_LIMIT = 134217727;
    constexpr int64_t ABOVE_LIMIT = 134217729;
    const auto largeHalf = [](int64_t width) {
        return packed({1, 8, 2, width}, {16 * width, 2 * width, width, 1}, DataType::HALF);
    };
    ASSERT_TRUE(supported(largeHalf(BELOW_LIMIT)));
    EXPECT_FALSE(supported(largeHalf(ABOVE_LIMIT))) << "more than INT32_MAX elements";

    ASSERT_TRUE(supported(packed({4, 4}, {4, 1})));
    // Span == element count == 16, but offset 6 is repeated and other offsets are missing.
    EXPECT_FALSE(supported(packed({4, 4}, {2, 3}))) << "overlap despite matching span";
    EXPECT_FALSE(supported(packed({4, 4}, {8, 1}))) << "row padding";

    for(const auto member : {&PointwiseGraphSpec::inputStrides,
                             &PointwiseGraphSpec::secondInputStrides,
                             &PointwiseGraphSpec::outputStrides})
    {
        spec = packed();
        spec.*member = NHWC;
        EXPECT_FALSE(supported(spec)) << "one tensor in a different packed layout";
    }
}

TEST(TestMiopenActivationBackwardChecks, AcceptsPackedLayouts)
{
    EXPECT_TRUE(supported(packed()));
    EXPECT_TRUE(supported(packed(DIMS, NHWC)));
    EXPECT_TRUE(supported(packed({8}, {1})));
    EXPECT_TRUE(supported(packed({3, 4}, {1, 3})));
    EXPECT_TRUE(supported(packed({3, 4, 5}, {20, 5, 1})));

    auto spec = packed({2, 1, 4, 5}, {20, 20, 5, 1});
    ASSERT_TRUE(supported(spec));
    (*spec.inputStrides)[1] = 47;
    (*spec.secondInputStrides)[1] = 1;
    (*spec.outputStrides)[1] = 101;
    EXPECT_TRUE(supported(spec)) << "distinct positive singleton strides";
}

TEST(TestMiopenActivationBackwardChecks, Alignment)
{
    const RawGraphSpec control;
    ASSERT_TRUE(supported(control));
    for(size_t i = 0; i < control.tensors.size(); ++i)
    {
        SCOPED_TRACE(control.tensors[i].uid);
        for(const auto alignment : {4, 0, -16, 24})
        {
            auto spec = control;
            spec.tensors[i].alignment = alignment;
            EXPECT_FALSE(supported(spec)) << "alignment " << alignment;
        }
        auto spec = control;
        spec.tensors[i].alignment = 32;
        EXPECT_TRUE(supported(spec)) << "positive multiple of required alignment";
    }

    struct HalfCase
    {
        int64_t count;
        int64_t requiredAlignment;
    };
    for(const auto test : {HalfCase{8, 16}, HalfCase{4, 8}, HalfCase{6, 4}, HalfCase{5, 2}})
    {
        SCOPED_TRACE(test.count);
        auto spec = control;
        for(auto& tensor : spec.tensors)
        {
            tensor.type = DataType::HALF;
            tensor.dims = Shape{test.count};
            tensor.strides = Shape{1};
            tensor.alignment = test.requiredAlignment;
        }
        ASSERT_TRUE(supported(spec));
        for(auto& tensor : spec.tensors)
        {
            SCOPED_TRACE(tensor.uid);
            tensor.alignment = test.requiredAlignment / 2;
            EXPECT_FALSE(supported(spec));
            tensor.alignment = test.requiredAlignment;
        }
    }
}

TEST(TestMiopenActivationBackwardChecks, ReluParameters)
{
    const auto plain = packed();
    EXPECT_TRUE(supported(plain));

    auto clipped = plain;
    clipped.reluUpperClip = 6.f;
    EXPECT_TRUE(supported(clipped));
    auto clamp = clipped;
    clamp.reluLowerClip = -0.25f;
    EXPECT_TRUE(supported(clamp));
    auto lowerOnly = plain;
    lowerOnly.reluLowerClip = -0.25f;
    EXPECT_TRUE(supported(lowerOnly));
    auto leaky = plain;
    leaky.reluLowerClipSlope = 0.1f;
    EXPECT_TRUE(supported(leaky));
    leaky.reluLowerClip = 0.f;
    EXPECT_TRUE(supported(leaky));

    clipped.reluLowerClipSlope = 0.1f;
    EXPECT_FALSE(supported(clipped)) << "upper clip with nonzero slope";
    clamp.reluLowerClipSlope = 0.1f;
    EXPECT_FALSE(supported(clamp)) << "both clips with nonzero slope";
    leaky.reluLowerClip = -0.25f;
    EXPECT_FALSE(supported(leaky)) << "shifted leaky knee";

    for(const auto member : {&PointwiseGraphSpec::reluLowerClip,
                             &PointwiseGraphSpec::reluUpperClip,
                             &PointwiseGraphSpec::reluLowerClipSlope})
    {
        auto spec = plain;
        spec.*member = 0.5f;
        ASSERT_TRUE(supported(spec));
        for(const auto nonfinite : {std::numeric_limits<float>::infinity(),
                                    -std::numeric_limits<float>::infinity(),
                                    std::numeric_limits<float>::quiet_NaN()})
        {
            spec.*member = nonfinite;
            EXPECT_FALSE(supported(spec)) << "nonfinite ReLU attribute";
        }
    }
}
