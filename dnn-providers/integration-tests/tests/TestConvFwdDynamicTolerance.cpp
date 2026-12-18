// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesConv.hpp>

#include "harness/tolerance/ConvDynamicTolerance.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
namespace tol = hipdnn_integration_tests::tolerance;
namespace fb = hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::half;
using hipdnn_data_sdk::utilities::ITensor;
using hipdnn_data_sdk::utilities::Tensor;

namespace
{

constexpr int64_t Y_UID = 0;
constexpr int64_t W_UID = 1;
constexpr int64_t X_UID = 2;
constexpr int64_t SCALE_UID = 3;
constexpr int64_t OUT_UID = 4;
constexpr int64_t BIAS_UID = 5;
constexpr int64_t MUL_OUT_UID = 6;
constexpr int64_t Y2_UID = 7;
constexpr int64_t W2_UID = 8;
constexpr int64_t RAW_X_UID = 9;
constexpr int64_t MUL2_OUT_UID = 10;
constexpr int64_t ADD_OUT_UID = 11;
constexpr int64_t BRANCH_OUT_UID = 12;
constexpr int64_t CYCLE_A_UID = 13;
constexpr int64_t CYCLE_B_UID = 14;

// How a multiply is wired into the graph.
enum class Mul
{
    NONE,
    SCALE_SECOND, ///< MUL(y, scale), as the bundle generator emits it
    SCALE_FIRST, ///< MUL(scale, y)
    SQUARE, ///< MUL(y, y): not a scale
    UNRELATED, ///< MUL(scale, bias): neither operand comes from the convolution
    TWO_SCALES, ///< MUL(y, scale), then MUL(that, bias): two scales
};

// Nodes that read a tensor twice, tensors that meet again, or a third operand; each ends in the
// graph's output through a relu or directly.
enum class Wiring
{
    NONE,
    MUL_THEN_ADD_Y, ///< ADD(last, y) after a multiply: y is read by two nodes whose results meet
    ADD_Y_TWICE, ///< ADD(y, y)
    SELECT_IN2_PRODUCED, ///< z = ADD(y, bias); BINARY_SELECT(bias, bias, z): in_2 is produced
    SELECT_IN2_INPUT, ///< z = ADD(y, bias); BINARY_SELECT(z, bias, bias): in_2 is a graph input
    INDEPENDENT_ADD, ///< ADD(bias, bias): a result that does not depend on the convolution
    INDEPENDENT_MUL, ///< z = ADD(bias, bias); MUL(z, scale): a multiply that carries no convolution
};

struct GraphSpec
{
    std::vector<int64_t> wDims = {32, 8, 3, 3};
    DataType convCompute = DataType::FLOAT;
    bool withConv = true;
    bool secondConv = false; ///< a second convolution of the same x with its own weights
    bool convOutputVirtual = true; ///< as the bundle graphs have it, unless the conv result is read
    bool preConvRelu = false; ///< x is relu(raw x): x is not a graph input
    bool producedXIsVirtual = true; ///< with preConvRelu: false leaves x written but not virtual
    bool virtualXWithoutProducer = false; ///< x is virtual and no node writes it
    std::optional<float> bakedX; ///< x is a constant stored in the graph
    Mul mul = Mul::NONE;
    std::optional<float> bakedScale; ///< the scale is a constant stored in the graph
    bool withBias = false; ///< ADD(previous result, bias) after the multiply
    bool bakeScaleAsFloat32 = false; ///< a baked value of the wrong type for a half tensor
    DataType convOutputType = DataType::FLOAT; ///< the type of the convolution's result
    DataType intermediateType = DataType::FLOAT; ///< the type of the multiplies' results
    DataType pointwiseCompute = DataType::FLOAT; ///< the compute type of every pointwise node
    std::optional<DataType> addCompute; ///< the compute type of the bias add, when it differs
    DataType biasType = DataType::HALF; ///< the type of the bias, a graph input
    DataType outputType = DataType::HALF; ///< the type of the graph's output
    bool withRelu = false; ///< RELU_FWD after the bias add, as the Variant2 bundles have it
    bool branch
        = false; ///< a second output, ADD(y, bias): the convolution's result has two readers
    bool branchFirst = false; ///< with branch: that add is listed before the multiply
    bool reverseNodes = false; ///< the nodes are listed from the last to the first
    bool cycle = false; ///< two more nodes, each reading the other's result
    Wiring wiring = Wiring::NONE; ///< more nodes, after the multiply
    PointwiseMode biasMode = PointwiseMode::ADD; ///< the mode of the node that reads the bias
    PointwiseMode reluMode = PointwiseMode::RELU_FWD; ///< the mode of the activation node
    flatbuffers::Optional<float> reluSlope; ///< the lower-clip slope of the activation node
    flatbuffers::Optional<float> eluAlpha; ///< the alpha of the activation node
    bool otherNode = false; ///< a node that is neither the convolution nor pointwise
};

// x [2, 16, 8, 8], w as given, y [2, 32, 6, 6]; scale [1, 3, 1, 1].
fb::GraphWrapper buildGraph(flatbuffers::FlatBufferBuilder& b, const GraphSpec& spec)
{
    b.Clear();
    const std::vector<int64_t> xDims = {2, 16, 8, 8};
    const std::vector<int64_t> yDims = {2, 32, 6, 6};
    const std::vector<int64_t> scaleDims = {1, 3, 1, 1};
    const std::vector<int64_t> biasDims = {1, 32, 1, 1};
    const std::vector<int64_t> ones = {1, 1, 1, 1};

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    // Graph inputs and outputs are half. A tensor one node writes and another reads is float
    // unless a test says otherwise.
    const auto addTensor = [&](int64_t uid,
                               const char* name,
                               const std::vector<int64_t>& dims,
                               bool isVirtual,
                               DataType type = DataType::HALF) {
        tensors.push_back(
            CreateTensorAttributesDirect(b, uid, name, type, &ones, &dims, isVirtual));
    };
    addTensor(Y_UID, "y", yDims, spec.convOutputVirtual, spec.convOutputType);
    addTensor(W_UID, "w", spec.wDims, false);
    if(spec.bakedX.has_value())
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b,
                                         X_UID,
                                         "x",
                                         DataType::HALF,
                                         &ones,
                                         &ones,
                                         false,
                                         TensorValue::Float16Value,
                                         b.CreateStruct(Float16Value(*spec.bakedX)).Union()));
    }
    else
    {
        addTensor(X_UID,
                  "x",
                  xDims,
                  spec.preConvRelu ? spec.producedXIsVirtual : spec.virtualXWithoutProducer,
                  spec.preConvRelu || spec.virtualXWithoutProducer ? DataType::FLOAT
                                                                   : DataType::HALF);
    }
    if(spec.preConvRelu)
    {
        addTensor(RAW_X_UID, "raw_x", xDims, false);
    }
    if(spec.secondConv)
    {
        addTensor(Y2_UID, "y2", yDims, false);
        addTensor(W2_UID, "w2", spec.wDims, false);
    }
    if(spec.bakedScale.has_value())
    {
        const flatbuffers::Offset<void> value
            = spec.bakeScaleAsFloat32 ? b.CreateStruct(Float32Value(*spec.bakedScale)).Union()
                                      : b.CreateStruct(Float16Value(*spec.bakedScale)).Union();
        tensors.push_back(CreateTensorAttributesDirect(
            b,
            SCALE_UID,
            "scale",
            DataType::HALF,
            &ones,
            &scaleDims,
            false,
            spec.bakeScaleAsFloat32 ? TensorValue::Float32Value : TensorValue::Float16Value,
            value));
    }
    else
    {
        addTensor(SCALE_UID, "scale", scaleDims, false);
    }
    addTensor(OUT_UID, "out", yDims, false, spec.outputType);
    addTensor(BIAS_UID, "bias", biasDims, false, spec.biasType);
    addTensor(ADD_OUT_UID, "add_out", yDims, true, spec.intermediateType);
    addTensor(MUL_OUT_UID, "mul_out", yDims, true, spec.intermediateType);
    addTensor(MUL2_OUT_UID, "mul2_out", yDims, true, spec.intermediateType);
    addTensor(BRANCH_OUT_UID, "branch_out", yDims, false);
    addTensor(CYCLE_A_UID, "cycle_a", yDims, true, spec.intermediateType);
    addTensor(CYCLE_B_UID, "cycle_b", yDims, true, spec.intermediateType);

    std::vector<flatbuffers::Offset<Node>> nodes;
    const auto addPointwise = [&](PointwiseMode mode,
                                  int64_t in0,
                                  flatbuffers::Optional<int64_t> in1,
                                  int64_t out,
                                  std::optional<DataType> compute = std::nullopt,
                                  flatbuffers::Optional<int64_t> in2 = flatbuffers::nullopt,
                                  flatbuffers::Optional<float> slope = flatbuffers::nullopt,
                                  flatbuffers::Optional<float> alpha = flatbuffers::nullopt) {
        const auto pointwise = CreatePointwiseAttributes(b,
                                                         mode,
                                                         flatbuffers::nullopt,
                                                         flatbuffers::nullopt,
                                                         slope,
                                                         flatbuffers::nullopt,
                                                         in0,
                                                         in1,
                                                         in2,
                                                         out,
                                                         flatbuffers::nullopt,
                                                         alpha);
        nodes.push_back(CreateNodeDirect(b,
                                         "pointwise",
                                         compute.value_or(spec.pointwiseCompute),
                                         NodeAttributes::PointwiseAttributes,
                                         pointwise.Union()));
    };
    const auto addConv = [&](int64_t x, int64_t w, int64_t y) {
        const std::vector<int64_t> zeros = {0, 0};
        const std::vector<int64_t> unit = {1, 1};
        const auto conv = CreateConvolutionFwdAttributesDirect(
            b, x, w, y, &zeros, &zeros, &unit, &unit, ConvMode::CROSS_CORRELATION);
        nodes.push_back(CreateNodeDirect(
            b, "conv", spec.convCompute, NodeAttributes::ConvolutionFwdAttributes, conv.Union()));
    };

    if(spec.preConvRelu)
    {
        addPointwise(PointwiseMode::RELU_FWD, RAW_X_UID, flatbuffers::nullopt, X_UID);
    }
    if(spec.withConv)
    {
        addConv(X_UID, W_UID, Y_UID);
    }
    if(spec.secondConv)
    {
        addConv(X_UID, W2_UID, Y2_UID);
    }
    if(spec.branch && spec.branchFirst)
    {
        addPointwise(PointwiseMode::ADD, Y_UID, BIAS_UID, BRANCH_OUT_UID);
    }
    int64_t last = Y_UID;
    switch(spec.mul)
    {
    case Mul::NONE:
        break;
    case Mul::SCALE_SECOND:
        addPointwise(PointwiseMode::MUL, Y_UID, SCALE_UID, MUL_OUT_UID);
        last = MUL_OUT_UID;
        break;
    case Mul::SCALE_FIRST:
        addPointwise(PointwiseMode::MUL, SCALE_UID, Y_UID, MUL_OUT_UID);
        last = MUL_OUT_UID;
        break;
    case Mul::SQUARE:
        addPointwise(PointwiseMode::MUL, Y_UID, Y_UID, MUL_OUT_UID);
        last = MUL_OUT_UID;
        break;
    case Mul::UNRELATED:
        addPointwise(PointwiseMode::MUL, SCALE_UID, BIAS_UID, MUL_OUT_UID);
        last = MUL_OUT_UID;
        break;
    case Mul::TWO_SCALES:
        addPointwise(PointwiseMode::MUL, Y_UID, SCALE_UID, MUL_OUT_UID);
        addPointwise(PointwiseMode::MUL, MUL_OUT_UID, BIAS_UID, MUL2_OUT_UID);
        last = MUL2_OUT_UID;
        break;
    default:
        break;
    }
    if(spec.branch && !spec.branchFirst)
    {
        addPointwise(PointwiseMode::ADD, Y_UID, BIAS_UID, BRANCH_OUT_UID);
    }
    if(spec.cycle)
    {
        addPointwise(PointwiseMode::ADD, CYCLE_A_UID, BIAS_UID, CYCLE_B_UID);
        addPointwise(PointwiseMode::ADD, CYCLE_B_UID, BIAS_UID, CYCLE_A_UID);
    }
    switch(spec.wiring)
    {
    case Wiring::NONE:
        break;
    case Wiring::MUL_THEN_ADD_Y:
        addPointwise(PointwiseMode::ADD, last, Y_UID, ADD_OUT_UID);
        addPointwise(PointwiseMode::RELU_FWD, ADD_OUT_UID, flatbuffers::nullopt, OUT_UID);
        break;
    case Wiring::ADD_Y_TWICE:
        addPointwise(PointwiseMode::ADD, Y_UID, Y_UID, ADD_OUT_UID);
        addPointwise(PointwiseMode::RELU_FWD, ADD_OUT_UID, flatbuffers::nullopt, OUT_UID);
        break;
    case Wiring::SELECT_IN2_PRODUCED:
        addPointwise(PointwiseMode::ADD, Y_UID, BIAS_UID, ADD_OUT_UID);
        addPointwise(PointwiseMode::BINARY_SELECT,
                     BIAS_UID,
                     BIAS_UID,
                     MUL_OUT_UID,
                     std::nullopt,
                     ADD_OUT_UID);
        addPointwise(PointwiseMode::RELU_FWD, MUL_OUT_UID, flatbuffers::nullopt, OUT_UID);
        break;
    case Wiring::SELECT_IN2_INPUT:
        addPointwise(PointwiseMode::ADD, Y_UID, BIAS_UID, ADD_OUT_UID);
        addPointwise(
            PointwiseMode::BINARY_SELECT, ADD_OUT_UID, BIAS_UID, OUT_UID, std::nullopt, BIAS_UID);
        break;
    case Wiring::INDEPENDENT_ADD:
        addPointwise(PointwiseMode::ADD, BIAS_UID, BIAS_UID, ADD_OUT_UID);
        break;
    case Wiring::INDEPENDENT_MUL:
        addPointwise(PointwiseMode::ADD, BIAS_UID, BIAS_UID, ADD_OUT_UID);
        addPointwise(PointwiseMode::MUL, ADD_OUT_UID, SCALE_UID, MUL_OUT_UID);
        break;
    default:
        break;
    }
    if(spec.withBias)
    {
        const int64_t addOut = spec.withRelu ? ADD_OUT_UID : OUT_UID;
        addPointwise(spec.biasMode, last, BIAS_UID, addOut, spec.addCompute);
        if(spec.withRelu)
        {
            addPointwise(spec.reluMode,
                         ADD_OUT_UID,
                         flatbuffers::nullopt,
                         OUT_UID,
                         std::nullopt,
                         flatbuffers::nullopt,
                         spec.reluSlope,
                         spec.eluAlpha);
        }
    }
    if(spec.otherNode)
    {
        const auto matmul = CreateMatmulAttributes(b, X_UID, W_UID, OUT_UID);
        nodes.push_back(CreateNodeDirect(
            b, "other", DataType::FLOAT, NodeAttributes::MatmulAttributes, matmul.Union()));
    }

    if(spec.reverseNodes)
    {
        std::reverse(nodes.begin(), nodes.end());
    }
    const auto graph = CreateGraphDirect(
        b, "conv", DataType::FLOAT, DataType::HALF, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);
    return fb::GraphWrapper(b.GetBufferPointer(), b.GetSize());
}

template <typename T>
std::shared_ptr<ITensor> filledWith(const std::vector<int64_t>& dims,
                                    const std::vector<float>& cycle)
{
    auto t = std::make_shared<Tensor<T>>(dims);
    size_t i = 0;
    for(auto it = t->begin(); it != t->end(); ++it)
    {
        *static_cast<T*>(*it) = static_cast<T>(cycle[i++ % cycle.size()]);
    }
    return t;
}

std::shared_ptr<ITensor> filled(const std::vector<int64_t>& dims, float value)
{
    return filledWith<half>(dims, {value});
}

struct Inputs
{
    std::unordered_map<int64_t, std::shared_ptr<ITensor>> byUid;

    tol::InputMomentsLookup lookup() const
    {
        return [this](int64_t uid) -> std::optional<tol::InputMoments> {
            const auto it = byUid.find(uid);
            if(it == byUid.end())
            {
                return std::nullopt;
            }
            return tol::hostMoments(*it->second, DataType::HALF);
        };
    }
};

// x is 2.0 everywhere and w 0.5; the scale cycles through -3, 1, 2 (largest magnitude 3, root
// mean square 2.2, mean square 14/3), and the bias is small.
Inputs defaultInputs(const GraphSpec& spec)
{
    Inputs in;
    in.byUid[X_UID] = filled({2, 16, 8, 8}, 2.0f);
    in.byUid[RAW_X_UID] = filled({2, 16, 8, 8}, 2.0f);
    in.byUid[W_UID] = filled(spec.wDims, 0.5f);
    in.byUid[SCALE_UID] = filledWith<half>({1, 3, 1, 1}, {-3.0f, 1.0f, 2.0f});
    in.byUid[BIAS_UID] = filled({1, 32, 1, 1}, 0.01f);
    return in;
}

// The graph output a spec grades: the last result of the chain it describes.
int64_t gradedOutput(const GraphSpec& spec)
{
    if(spec.wiring != Wiring::NONE || spec.withBias)
    {
        return OUT_UID;
    }
    switch(spec.mul)
    {
    case Mul::NONE:
        return Y_UID;
    case Mul::TWO_SCALES:
        return MUL2_OUT_UID;
    default:
        return MUL_OUT_UID;
    }
}

// The error scale of the graph `spec` describes at `output`, given the statistics of `in`. The
// graph's one convolution is a forward one, so a scale of another direction fails the test.
std::optional<hipdnn_test_sdk::utilities::conv::ConvFpropErrorScale>
    errorScale(const GraphSpec& spec, const Inputs& in, int64_t output)
{
    using hipdnn_test_sdk::utilities::conv::ConvFpropErrorScale;
    flatbuffers::FlatBufferBuilder b;
    const auto scale = tol::convErrorScale(buildGraph(b, spec), in.lookup(), output);
    if(!scale.has_value())
    {
        return std::nullopt;
    }
    EXPECT_TRUE(std::holds_alternative<ConvFpropErrorScale>(*scale));
    return std::get<ConvFpropErrorScale>(*scale);
}

// The same at the output the spec grades.
std::optional<hipdnn_test_sdk::utilities::conv::ConvFpropErrorScale>
    errorScale(const GraphSpec& spec, const Inputs& in)
{
    return errorScale(spec, in, gradedOutput(spec));
}

// The same, with the default inputs of `spec`.
std::optional<hipdnn_test_sdk::utilities::conv::ConvFpropErrorScale>
    errorScale(const GraphSpec& spec)
{
    return errorScale(spec, defaultInputs(spec));
}

} // namespace

// ── Accumulation length ─────────────────────────────────────────────────────

// Grouped weights hold C/groups channels, so K is read from the weights, not the input.
TEST(TestConvFwdDynamicTolerance, AccumulationLengthIsWeightChannelsTimesFilterVolume)
{
    GraphSpec spec;
    spec.wDims = {32, 4, 3, 3};
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    EXPECT_EQ(scale->accumulationLength, 36u);
}

// 1D, 2D and 3D weights: every dimension after the first counts.
TEST(TestConvFwdDynamicTolerance, AccumulationLengthCoversEveryWeightRank)
{
    const std::vector<std::pair<std::vector<int64_t>, uint64_t>> cases
        = {{{32, 4, 3}, 12u}, {{32, 4, 3, 3}, 36u}, {{32, 4, 3, 3, 5}, 180u}};
    for(const auto& [wDims, expectedK] : cases)
    {
        GraphSpec spec;
        spec.wDims = wDims;
        const auto scale = errorScale(spec);
        ASSERT_TRUE(scale.has_value()) << "weight rank " << wDims.size();
        EXPECT_EQ(scale->accumulationLength, expectedK) << "weight rank " << wDims.size();
    }
}

TEST(TestConvFwdDynamicTolerance, WeightsWithoutAChannelDimensionAreNotModeled)
{
    GraphSpec spec;
    spec.wDims = {32};
    EXPECT_FALSE(errorScale(spec).has_value());
}

TEST(TestConvFwdDynamicTolerance, WeightsWithAZeroDimensionAreNotModeled)
{
    GraphSpec spec;
    spec.wDims = {32, 0, 3, 3};
    const auto in = defaultInputs(GraphSpec{}); // a tensor cannot have a zero dimension
    EXPECT_FALSE(errorScale(spec, in).has_value());
}

// ── Input statistics ────────────────────────────────────────────────────────

TEST(TestConvFwdDynamicTolerance, MeanSquaresComeFromTheInputValues)
{
    const GraphSpec spec;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    EXPECT_DOUBLE_EQ(scale->inputMeanSquare, 4.0);
    EXPECT_DOUBLE_EQ(scale->weightMeanSquare, 0.25);
    EXPECT_DOUBLE_EQ(scale->outputScale, 1.0);
}

TEST(TestConvFwdDynamicTolerance, MissingWeightsAreNotModeled)
{
    const GraphSpec spec;
    auto in = defaultInputs(spec);
    in.byUid.erase(W_UID);
    EXPECT_FALSE(errorScale(spec, in).has_value());
}

// x must be a graph input: when a pointwise node produces it (it is virtual), the recipe or blob
// for the raw input says nothing about what the convolution reads.
TEST(TestConvFwdDynamicTolerance, InputProducedByAnotherNodeIsNotModeled)
{
    GraphSpec spec;
    spec.preConvRelu = true;
    EXPECT_FALSE(errorScale(spec).has_value());
}

// Each of the two conditions that make x not a graph input rejects it on its own: an x that a
// node writes but that is not virtual, and a virtual x that no node writes.
TEST(TestConvFwdDynamicTolerance, InputThatANodeWritesButIsNotVirtualIsNotModeled)
{
    GraphSpec spec;
    spec.preConvRelu = true;
    spec.producedXIsVirtual = false;
    EXPECT_FALSE(errorScale(spec).has_value());
}

TEST(TestConvFwdDynamicTolerance, VirtualInputThatNoNodeWritesIsNotModeled)
{
    GraphSpec spec;
    spec.virtualXWithoutProducer = true;
    EXPECT_FALSE(errorScale(spec).has_value());
}

// A baked x is read from the graph, so its mean square is the square of its value, whatever the
// lookup holds for that uid; w, filled with 0.5, gives 0.25.
TEST(TestConvFwdDynamicTolerance, BakedInputGivesItsOwnMeanSquare)
{
    GraphSpec spec;
    spec.bakedX = 2.0f;
    auto in = defaultInputs(spec);
    in.byUid[X_UID] = filled({2, 16, 8, 8}, 7.0f);
    const auto scale = errorScale(spec, in);
    ASSERT_TRUE(scale.has_value());
    EXPECT_DOUBLE_EQ(scale->inputMeanSquare, 4.0);
    EXPECT_DOUBLE_EQ(scale->weightMeanSquare, 0.25);
}

// ── Graph shapes ────────────────────────────────────────────────────────────

TEST(TestConvFwdDynamicTolerance, GraphWithoutConvolutionIsNotModeled)
{
    GraphSpec spec;
    spec.withConv = false;
    spec.mul = Mul::SCALE_SECOND;
    EXPECT_FALSE(errorScale(spec).has_value());
}

TEST(TestConvFwdDynamicTolerance, SeveralConvolutionsAreNotModeled)
{
    GraphSpec spec;
    spec.secondConv = true;
    auto in = defaultInputs(spec);
    in.byUid[W2_UID] = filled(spec.wDims, 0.5f);
    EXPECT_FALSE(errorScale(spec, in).has_value());
}

// The model assumes float accumulation; a convolution computing in any other type falls back to
// the fixed default.
TEST(TestConvFwdDynamicTolerance, NonFloatAccumulatorIsNotModeled)
{
    for(const auto compute : {DataType::HALF, DataType::BFLOAT16, DataType::DOUBLE})
    {
        GraphSpec spec;
        spec.convCompute = compute;
        EXPECT_FALSE(errorScale(spec).has_value()) << EnumNameDataType(compute);
    }
}

// ── Rounding points ─────────────────────────────────────────────────────────

constexpr double HALF_EPS = 0.0009765625; // 2^-10
constexpr double BFLOAT16_EPS = 0.0078125; // 2^-7

// sqrt(K * mean(x^2) * mean(w^2)) for the default graph: K = 8 * 3 * 3, x = 2, w = 0.5.
const double SIGMA = std::sqrt(72.0);

// The statistics the default inputs give the bias: half(0.01) is a little below 0.01.
const double BIAS_RMS = static_cast<double>(static_cast<half>(0.01f));

// A convolution result that another node reads and that is kept in half or bfloat16 is rounded
// there, whether or not the tensor is virtual: bfloat16 results 1 and 1.0078125 differ by one
// step, and after adding -1 they are 0 and 0.0078125, which no relative term covers. The point
// sits at the size of the convolution's output, and an add passes the error on as it is.
TEST(TestConvFwdDynamicTolerance, ConvolutionResultReadByANodeAndStoredBelowFloatIsARoundingPoint)
{
    for(const bool isVirtual : {true, false})
    {
        for(const auto& [type, eps] :
            {std::pair{DataType::HALF, HALF_EPS}, std::pair{DataType::BFLOAT16, BFLOAT16_EPS}})
        {
            GraphSpec spec;
            spec.withBias = true;
            spec.convOutputVirtual = isVirtual;
            spec.convOutputType = type;
            const auto scale = errorScale(spec);
            SCOPED_TRACE(std::string(EnumNameDataType(type)) + (isVirtual ? " virtual" : ""));
            ASSERT_TRUE(scale.has_value());
            ASSERT_EQ(scale->roundingPoints.size(), 1u);
            EXPECT_DOUBLE_EQ(scale->roundingPoints[0].epsilon, eps);
            EXPECT_NEAR(scale->roundingPoints[0].magnitude, SIGMA, 1e-12);
            EXPECT_DOUBLE_EQ(scale->roundingPoints[0].slope, 1.0);
        }
    }
}

// float and double hold the result exactly as the model's float accumulation has it.
TEST(TestConvFwdDynamicTolerance, IntermediatesStoredInFloatOrDoubleAreNoRoundingPoint)
{
    for(const auto type : {DataType::FLOAT, DataType::DOUBLE})
    {
        GraphSpec spec;
        spec.withBias = true;
        spec.withRelu = true;
        spec.convOutputType = type;
        spec.intermediateType = type;
        const auto scale = errorScale(spec);
        ASSERT_TRUE(scale.has_value()) << EnumNameDataType(type);
        EXPECT_TRUE(scale->roundingPoints.empty()) << EnumNameDataType(type);
    }
}

// A convolution result that no node reads is the graph's output: rounded once, to the output
// type, which is the model's rtol.
TEST(TestConvFwdDynamicTolerance, ConvolutionResultNoNodeReadsIsNoRoundingPoint)
{
    for(const auto type : {DataType::HALF, DataType::BFLOAT16})
    {
        GraphSpec spec;
        spec.convOutputVirtual = false;
        spec.convOutputType = type;
        const auto scale = errorScale(spec);
        ASSERT_TRUE(scale.has_value()) << EnumNameDataType(type);
        EXPECT_TRUE(scale->roundingPoints.empty()) << EnumNameDataType(type);
    }
}

// The model knows the rounding of half, bfloat16, float and double. An intermediate of any other
// type, or of none, is outside it.
TEST(TestConvFwdDynamicTolerance, IntermediateOfAnUnknownTypeIsNotModeled)
{
    for(const auto type : {DataType::UNSET, DataType::INT32, DataType::UINT8, DataType::BOOLEAN})
    {
        GraphSpec convResult;
        convResult.withBias = true;
        convResult.convOutputType = type;
        EXPECT_FALSE(errorScale(convResult).has_value()) << EnumNameDataType(type);

        GraphSpec pointwiseResult;
        pointwiseResult.mul = Mul::SCALE_SECOND;
        pointwiseResult.withBias = true;
        pointwiseResult.intermediateType = type;
        EXPECT_FALSE(errorScale(pointwiseResult).has_value()) << EnumNameDataType(type);
    }
}

// A pointwise result stored below float that another node reads is a point at the size of that
// result: after a multiply the convolution's output is scaled by the largest magnitude of the
// scale (3).
TEST(TestConvFwdDynamicTolerance, PointwiseResultStoredBelowFloatIsARoundingPointAtItsOwnSize)
{
    GraphSpec spec;
    spec.mul = Mul::SCALE_SECOND;
    spec.withBias = true;
    spec.intermediateType = DataType::BFLOAT16;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    ASSERT_EQ(scale->roundingPoints.size(), 1u);
    EXPECT_DOUBLE_EQ(scale->roundingPoints[0].epsilon, BFLOAT16_EPS);
    EXPECT_NEAR(scale->roundingPoints[0].magnitude, 3.0 * SIGMA, 1e-12);
    EXPECT_DOUBLE_EQ(scale->roundingPoints[0].slope, 1.0);
}

// An error in the convolution's result is multiplied by the scale on its way to the output:
// the slope of a point before a multiply is the largest magnitude of the scale, and the slopes of
// several multiplies multiply.
TEST(TestConvFwdDynamicTolerance, SlopeOfARoundingPointIsTheProductOfTheScalesAfterIt)
{
    GraphSpec one;
    one.mul = Mul::SCALE_SECOND;
    one.convOutputType = DataType::BFLOAT16;
    const auto single = errorScale(one);
    ASSERT_TRUE(single.has_value());
    ASSERT_EQ(single->roundingPoints.size(), 1u);
    EXPECT_NEAR(single->roundingPoints[0].magnitude, SIGMA, 1e-12);
    EXPECT_DOUBLE_EQ(single->roundingPoints[0].slope, 3.0);

    GraphSpec two;
    two.mul = Mul::TWO_SCALES;
    two.convOutputType = DataType::BFLOAT16;
    const auto both = errorScale(two);
    ASSERT_TRUE(both.has_value());
    ASSERT_EQ(both->roundingPoints.size(), 1u);
    EXPECT_NEAR(both->roundingPoints[0].slope, 3.0 * BIAS_RMS, 1e-12);
}

// A bias add computed in bfloat16 over a float convolution result (the develop Variant2
// graph): the add converts the result to bfloat16 and rounds its own result to bfloat16. The
// bias is stored in bfloat16 already, so it takes no rounding. The first point is the
// convolution's output, the second is the output of the add: the bias adds in quadrature.
TEST(TestConvFwdDynamicTolerance, PointwiseComputingBelowFloatRoundsItsOperandsAndItsResult)
{
    GraphSpec spec;
    spec.withBias = true;
    spec.withRelu = true;
    spec.addCompute = DataType::BFLOAT16;
    spec.biasType = DataType::BFLOAT16;
    spec.outputType = DataType::BFLOAT16;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    ASSERT_EQ(scale->roundingPoints.size(), 2u);
    for(const auto& point : scale->roundingPoints)
    {
        EXPECT_DOUBLE_EQ(point.epsilon, BFLOAT16_EPS);
        EXPECT_DOUBLE_EQ(point.slope, 1.0);
    }
    EXPECT_NEAR(scale->roundingPoints[0].magnitude, SIGMA, 1e-12);
    EXPECT_NEAR(
        scale->roundingPoints[1].magnitude, std::sqrt(SIGMA * SIGMA + BIAS_RMS * BIAS_RMS), 1e-12);
}

// An operand stored as another type than the node computes in is converted, and rounded: the
// bias too, when it is stored in half and the add computes in bfloat16.
TEST(TestConvFwdDynamicTolerance, OperandStoredAsAnotherTypeThanTheComputeTypeIsRounded)
{
    GraphSpec spec;
    spec.withBias = true;
    spec.addCompute = DataType::BFLOAT16;
    spec.biasType = DataType::HALF;
    spec.outputType = DataType::BFLOAT16;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    // the convolution's result, the bias; the add's result is the graph output, stored in the
    // type the add computes in: that rounding is the model's rtol.
    ASSERT_EQ(scale->roundingPoints.size(), 2u);
    EXPECT_NEAR(scale->roundingPoints[0].magnitude, SIGMA, 1e-12);
    EXPECT_NEAR(scale->roundingPoints[1].magnitude, BIAS_RMS, 1e-12);
}

// The same type stored and computed is one rounding, not two: a bfloat16 graph throughout has
// a point at every intermediate and none for the nodes' own conversions.
TEST(TestConvFwdDynamicTolerance, StoredAndComputedInTheSameTypeIsOneRoundingPerIntermediate)
{
    GraphSpec spec;
    spec.withBias = true;
    spec.withRelu = true;
    spec.pointwiseCompute = DataType::BFLOAT16;
    spec.convOutputType = DataType::BFLOAT16;
    spec.intermediateType = DataType::BFLOAT16;
    spec.biasType = DataType::BFLOAT16;
    spec.outputType = DataType::BFLOAT16;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    ASSERT_EQ(scale->roundingPoints.size(), 2u);
    EXPECT_NEAR(scale->roundingPoints[0].magnitude, SIGMA, 1e-12);
    EXPECT_NEAR(
        scale->roundingPoints[1].magnitude, std::sqrt(SIGMA * SIGMA + BIAS_RMS * BIAS_RMS), 1e-12);
}

// A multiply that computes below float rounds the scale too when the scale is stored in another
// type, and an error in the scale reaches the output multiplied by the size of the
// convolution's result: that point's slope is the result's magnitude, not the scale's largest
// magnitude, whichever operand the scale is.
TEST(TestConvFwdDynamicTolerance, ScaleOfAMultiplyComputingBelowFloatIsRoundedWithTheResultAsSlope)
{
    const double scaleRms = std::sqrt(14.0 / 3.0);
    for(const auto order : {Mul::SCALE_SECOND, Mul::SCALE_FIRST})
    {
        GraphSpec spec;
        spec.mul = order;
        spec.pointwiseCompute = DataType::BFLOAT16;
        const auto scale = errorScale(spec);
        ASSERT_TRUE(scale.has_value());
        // the convolution's result and the scale, in the multiply's operand order, then the
        // product
        ASSERT_EQ(scale->roundingPoints.size(), 3u);
        const bool scaleFirst = order == Mul::SCALE_FIRST;
        const auto& result = scale->roundingPoints[scaleFirst ? 1 : 0];
        const auto& scaleOperand = scale->roundingPoints[scaleFirst ? 0 : 1];
        EXPECT_NEAR(result.magnitude, SIGMA, 1e-12);
        EXPECT_DOUBLE_EQ(result.slope, 3.0);
        EXPECT_NEAR(scaleOperand.magnitude, scaleRms, 1e-12);
        EXPECT_NEAR(scaleOperand.slope, SIGMA, 1e-12);
        EXPECT_NEAR(scale->roundingPoints[2].magnitude, 3.0 * SIGMA, 1e-12);
        EXPECT_DOUBLE_EQ(scale->roundingPoints[2].slope, 1.0);
    }
}

// A tensor that two nodes read has, for each output, the slope of the path that leads to it: the
// convolution's result feeds a multiply (slope 3) and an add (slope 1), in whichever order they
// are listed, and is a point of each output with that output's slope.
TEST(TestConvFwdDynamicTolerance, SlopeOfATensorTwoNodesReadIsThatOfTheOutputGraded)
{
    for(const bool branchFirst : {true, false})
    {
        GraphSpec spec;
        spec.mul = Mul::SCALE_SECOND;
        spec.convOutputType = DataType::BFLOAT16;
        spec.branch = true;
        spec.branchFirst = branchFirst;
        const auto in = defaultInputs(spec);
        const auto viaMultiply = errorScale(spec, in, MUL_OUT_UID);
        ASSERT_TRUE(viaMultiply.has_value()) << branchFirst;
        ASSERT_EQ(viaMultiply->roundingPoints.size(), 1u) << branchFirst;
        EXPECT_DOUBLE_EQ(viaMultiply->roundingPoints[0].slope, 3.0) << branchFirst;
        const auto viaAdd = errorScale(spec, in, BRANCH_OUT_UID);
        ASSERT_TRUE(viaAdd.has_value()) << branchFirst;
        ASSERT_EQ(viaAdd->roundingPoints.size(), 1u) << branchFirst;
        EXPECT_DOUBLE_EQ(viaAdd->roundingPoints[0].slope, 1.0) << branchFirst;
    }
}

// The order in which the graph lists its nodes does not matter: each node is walked once the
// tensors it reads have a magnitude.
TEST(TestConvFwdDynamicTolerance, NodesListedAgainstTheDependencyOrderGiveTheSameScale)
{
    GraphSpec spec;
    spec.withBias = true;
    spec.withRelu = true;
    spec.pointwiseCompute = DataType::BFLOAT16;
    spec.biasType = DataType::BFLOAT16;
    spec.outputType = DataType::BFLOAT16;
    const auto forward = errorScale(spec);
    spec.reverseNodes = true;
    const auto reversed = errorScale(spec);
    ASSERT_TRUE(forward.has_value());
    ASSERT_TRUE(reversed.has_value());
    ASSERT_EQ(forward->roundingPoints.size(), 3u);
    ASSERT_EQ(reversed->roundingPoints.size(), forward->roundingPoints.size());
    for(size_t i = 0; i < forward->roundingPoints.size(); ++i)
    {
        EXPECT_DOUBLE_EQ(reversed->roundingPoints[i].epsilon, forward->roundingPoints[i].epsilon);
        EXPECT_DOUBLE_EQ(reversed->roundingPoints[i].magnitude,
                         forward->roundingPoints[i].magnitude);
        EXPECT_DOUBLE_EQ(reversed->roundingPoints[i].slope, forward->roundingPoints[i].slope);
    }
    EXPECT_DOUBLE_EQ(reversed->outputScale, forward->outputScale);
}

// Nodes that read each other's results have no order to walk them in: the graph is outside the
// model.
TEST(TestConvFwdDynamicTolerance, NodesThatReadEachOthersResultsAreNotModeled)
{
    GraphSpec spec;
    EXPECT_TRUE(errorScale(spec).has_value());
    spec.cycle = true;
    EXPECT_FALSE(errorScale(spec).has_value());
}

// A node that computes below float and stores in a type with more bits than it computes in
// still rounds its result in the compute type, and the output of the graph is no exception: the
// rtol covers only the rounding to the stored type.
TEST(TestConvFwdDynamicTolerance, ResultOfANodeComputingBelowFloatIsRoundedEvenWhenStoredInFloat)
{
    GraphSpec spec;
    spec.withBias = true;
    spec.addCompute = DataType::HALF;
    spec.outputType = DataType::FLOAT;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    // the convolution's result (float to half) and the result of the add; the bias is half
    ASSERT_EQ(scale->roundingPoints.size(), 2u);
    for(const auto& point : scale->roundingPoints)
    {
        EXPECT_DOUBLE_EQ(point.epsilon, HALF_EPS);
    }
}

// A compute type the model does not know (an unset one included) leaves the graph outside it;
// double is as exact as float.
TEST(TestConvFwdDynamicTolerance, PointwiseComputeTypeTheModelDoesNotKnowIsNotModeled)
{
    for(const auto compute : {DataType::UNSET, DataType::INT32, DataType::UINT8})
    {
        GraphSpec spec;
        spec.mul = Mul::SCALE_SECOND;
        spec.withBias = true;
        spec.pointwiseCompute = compute;
        EXPECT_FALSE(errorScale(spec).has_value()) << EnumNameDataType(compute);
    }
    GraphSpec spec;
    spec.mul = Mul::SCALE_SECOND;
    spec.withBias = true;
    spec.pointwiseCompute = DataType::DOUBLE;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
}

// The statistics of an operand are asked for when a multiply or a point needs them, and not
// otherwise: a graph whose bias has none is modelled while no point depends on it, and is not
// once a point after the add does.
TEST(TestConvFwdDynamicTolerance, OperandWithoutStatisticsOnlyMattersToThePointsThatNeedIt)
{
    GraphSpec floatOnly;
    floatOnly.withBias = true;
    auto in = defaultInputs(floatOnly);
    in.byUid.erase(BIAS_UID);
    EXPECT_TRUE(errorScale(floatOnly, in).has_value());

    GraphSpec pointAfterTheAdd;
    pointAfterTheAdd.withBias = true;
    pointAfterTheAdd.withRelu = true;
    pointAfterTheAdd.intermediateType = DataType::BFLOAT16;
    EXPECT_TRUE(errorScale(pointAfterTheAdd).has_value());
    EXPECT_FALSE(errorScale(pointAfterTheAdd, in).has_value());

    // A point before the add does not look at the bias.
    GraphSpec pointBeforeTheAdd;
    pointBeforeTheAdd.withBias = true;
    pointBeforeTheAdd.convOutputType = DataType::BFLOAT16;
    EXPECT_TRUE(errorScale(pointBeforeTheAdd, in).has_value());
}

// ── Slopes and magnitudes of the walk ───────────────────────────────────────

namespace
{

void expectPoint(const hipdnn_test_sdk::utilities::conv::RoundingPoint& point,
                 double epsilon,
                 double magnitude,
                 double slope)
{
    EXPECT_DOUBLE_EQ(point.epsilon, epsilon);
    EXPECT_NEAR(point.magnitude, magnitude, 1e-12 * std::max(magnitude, 1.0));
    EXPECT_NEAR(point.slope, slope, 1e-12 * std::max(slope, 1.0));
}

// The root mean square of the scale the default inputs give: -3, 1, 2.
const double SCALE_RMS = std::sqrt(14.0 / 3.0);

} // namespace

// y is read by MUL(y, s) and by the ADD that follows it, and the two results meet again: an error
// in y travels both paths and the contributions add, 3 + 1 = 4, where the largest of the readers'
// slopes would give 3. The values add the same way: 3 sigma from the multiply and sigma from the
// other path make 4 sigma at the add, not sqrt(10) sigma.
TEST(TestConvFwdDynamicTolerance, TensorReadByTwoNodesWhoseResultsMeetAgainHasTheSumOfTheirSlopes)
{
    for(const bool reverseNodes : {false, true})
    {
        GraphSpec spec;
        spec.mul = Mul::SCALE_SECOND;
        spec.wiring = Wiring::MUL_THEN_ADD_Y;
        spec.convOutputType = DataType::BFLOAT16;
        spec.intermediateType = DataType::BFLOAT16;
        spec.reverseNodes = reverseNodes;
        SCOPED_TRACE(reverseNodes ? "reversed" : "listed in order");
        const auto scale = errorScale(spec);
        ASSERT_TRUE(scale.has_value());
        // y, the multiply's result and the add's result, in the order of their uids
        ASSERT_EQ(scale->roundingPoints.size(), 3u);
        expectPoint(scale->roundingPoints[0], BFLOAT16_EPS, SIGMA, 4.0);
        expectPoint(scale->roundingPoints[1], BFLOAT16_EPS, 3.0 * SIGMA, 1.0);
        expectPoint(scale->roundingPoints[2], BFLOAT16_EPS, 4.0 * SIGMA, 1.0);
    }
}

// A node that reads a tensor in both of its operands counts it twice: ADD(y, y) doubles an error
// in y and the value, where independent operands would give sqrt(2).
TEST(TestConvFwdDynamicTolerance, NodeThatReadsATensorTwiceCountsItTwice)
{
    GraphSpec spec;
    spec.wiring = Wiring::ADD_Y_TWICE;
    spec.convOutputType = DataType::BFLOAT16;
    spec.intermediateType = DataType::BFLOAT16;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    ASSERT_EQ(scale->roundingPoints.size(), 2u);
    expectPoint(scale->roundingPoints[0], BFLOAT16_EPS, SIGMA, 2.0);
    expectPoint(scale->roundingPoints[1], BFLOAT16_EPS, 2.0 * SIGMA, 1.0);
}

// A convolution result that a multiply reads as its second operand is read all the same: stored
// in bfloat16 it is a point, and the multiply's scale is its slope.
TEST(TestConvFwdDynamicTolerance, ConvolutionResultReadOnlyAsTheSecondOperandIsRead)
{
    GraphSpec spec;
    spec.mul = Mul::SCALE_FIRST;
    spec.convOutputType = DataType::BFLOAT16;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    ASSERT_EQ(scale->roundingPoints.size(), 1u);
    expectPoint(scale->roundingPoints[0], BFLOAT16_EPS, SIGMA, 3.0);
}

// Two multiplies computing in bfloat16. An error in a scale reaches the output multiplied by the
// size of the result it scales and by the scales after it: the first multiply's scale by the
// second scale (the bias, 0.0099) times sigma, the second multiply's scale (the bias again) by
// the size of the first result, 3 sigma, as the output has slope 1.
TEST(TestConvFwdDynamicTolerance, ScalesOfSeveralMultipliesAreRoundedWithTheSlopeAfterThem)
{
    GraphSpec spec;
    spec.mul = Mul::TWO_SCALES;
    spec.pointwiseCompute = DataType::BFLOAT16;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    const double second = BIAS_RMS;
    const auto& points = scale->roundingPoints;
    ASSERT_EQ(points.size(), 6u);
    expectPoint(points[0], BFLOAT16_EPS, SIGMA, 3.0 * second); // y into the first multiply
    expectPoint(points[1], BFLOAT16_EPS, SCALE_RMS, second * SIGMA); // the first scale
    expectPoint(points[2], BFLOAT16_EPS, 3.0 * SIGMA, second); // the first result
    expectPoint(points[3], BFLOAT16_EPS, 3.0 * SIGMA, second); // that result into the second
    expectPoint(points[4], BFLOAT16_EPS, BIAS_RMS, 3.0 * SIGMA); // the second scale
    expectPoint(points[5], BFLOAT16_EPS, 3.0 * SIGMA * second, 1.0); // the second result
}

// y goes to a multiply (slope 3) and to an add that is a second output (slope 1), both computing
// in bfloat16. Each output has the points of the nodes on the path to it and no other: the
// roundings of the add are no point of the multiply's output, and the multiply's are none of the
// add's.
TEST(TestConvFwdDynamicTolerance, OutputHasTheRoundingPointsOfItsOwnBranchOnly)
{
    GraphSpec spec;
    spec.mul = Mul::SCALE_SECOND;
    spec.branch = true;
    spec.pointwiseCompute = DataType::BFLOAT16;
    const auto in = defaultInputs(spec);

    const auto viaMultiply = errorScale(spec, in, MUL_OUT_UID);
    ASSERT_TRUE(viaMultiply.has_value());
    const auto& multiplied = viaMultiply->roundingPoints;
    ASSERT_EQ(multiplied.size(), 3u);
    expectPoint(multiplied[0], BFLOAT16_EPS, SIGMA, 3.0); // y into the multiply
    expectPoint(multiplied[1], BFLOAT16_EPS, SCALE_RMS, SIGMA); // the scale
    expectPoint(multiplied[2], BFLOAT16_EPS, 3.0 * SIGMA, 1.0); // the multiply's result

    const auto viaAdd = errorScale(spec, in, BRANCH_OUT_UID);
    ASSERT_TRUE(viaAdd.has_value());
    const auto& added = viaAdd->roundingPoints;
    ASSERT_EQ(added.size(), 3u);
    expectPoint(added[0], BFLOAT16_EPS, SIGMA, 1.0); // y into the add
    expectPoint(added[1], BFLOAT16_EPS, BIAS_RMS, 1.0); // the bias
    expectPoint(added[2], BFLOAT16_EPS, std::sqrt(SIGMA * SIGMA + BIAS_RMS * BIAS_RMS), 1.0);
}

// A graph input of a type the model does not know, read by a node computing below float, leaves
// the graph outside it: the node would convert and round it, and nothing says by how much.
TEST(TestConvFwdDynamicTolerance, GraphInputOfAnUnknownTypeIntoANodeComputingBelowFloatIsNotModeled)
{
    GraphSpec known;
    known.withBias = true;
    known.addCompute = DataType::BFLOAT16;
    EXPECT_TRUE(errorScale(known).has_value());
    for(const auto type : {DataType::UNSET, DataType::INT32, DataType::UINT8})
    {
        GraphSpec spec = known;
        spec.biasType = type;
        EXPECT_FALSE(errorScale(spec).has_value()) << EnumNameDataType(type);
    }
}

// A third operand is read like the other two. z = ADD(y, bias) is stored in bfloat16 and read only
// as the in_2 of BINARY_SELECT(bias, bias, z), whose result is stored in bfloat16 and read by a
// relu: z is a point (it is read, though only as in_2) at sqrt(sigma^2 + bias^2), and the result
// one at sqrt(z^2 + 2 bias^2), in whichever order the nodes are listed.
TEST(TestConvFwdDynamicTolerance, ThirdOperandIsReadForConsumptionAndMagnitude)
{
    for(const bool reverseNodes : {false, true})
    {
        GraphSpec spec;
        spec.wiring = Wiring::SELECT_IN2_PRODUCED;
        spec.intermediateType = DataType::BFLOAT16;
        spec.reverseNodes = reverseNodes;
        SCOPED_TRACE(reverseNodes ? "reversed" : "listed in order");
        const auto scale = errorScale(spec);
        ASSERT_TRUE(scale.has_value());
        // the select's result, then z, in the order of their uids
        ASSERT_EQ(scale->roundingPoints.size(), 2u);
        expectPoint(scale->roundingPoints[0],
                    BFLOAT16_EPS,
                    std::sqrt(SIGMA * SIGMA + 3.0 * BIAS_RMS * BIAS_RMS),
                    1.0);
        expectPoint(scale->roundingPoints[1],
                    BFLOAT16_EPS,
                    std::sqrt(SIGMA * SIGMA + BIAS_RMS * BIAS_RMS),
                    1.0);
    }
}

// The third operand of a node computing below float is converted and rounded like the others when
// it is a graph input stored in another type: BINARY_SELECT(z, bias, bias) in bfloat16 over a
// half bias has a point at each of the two bias operands.
TEST(TestConvFwdDynamicTolerance, ThirdOperandThatIsAGraphInputIsRoundedLikeTheOthers)
{
    GraphSpec spec;
    spec.wiring = Wiring::SELECT_IN2_INPUT;
    spec.pointwiseCompute = DataType::BFLOAT16;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    const double z = std::sqrt(SIGMA * SIGMA + BIAS_RMS * BIAS_RMS);
    const auto& points = scale->roundingPoints;
    // the add: y, bias, its result; the select: z, bias, bias (in_2), its result
    ASSERT_EQ(points.size(), 7u);
    expectPoint(points[0], BFLOAT16_EPS, SIGMA, 1.0);
    expectPoint(points[1], BFLOAT16_EPS, BIAS_RMS, 1.0);
    expectPoint(points[2], BFLOAT16_EPS, z, 1.0);
    expectPoint(points[3], BFLOAT16_EPS, z, 1.0);
    expectPoint(points[4], BFLOAT16_EPS, BIAS_RMS, 1.0);
    expectPoint(points[5], BFLOAT16_EPS, BIAS_RMS, 1.0);
    expectPoint(points[6], BFLOAT16_EPS, std::sqrt(SIGMA * SIGMA + 3.0 * BIAS_RMS * BIAS_RMS), 1.0);
}

// The statistics of an input are looked up when a multiply or a rounding point needs them, and
// not before: a float graph with a bias never asks for the bias (a golden blob would be scanned
// on the host for nothing), a point after the add does, and a point before it does not.
TEST(TestConvFwdDynamicTolerance, InputsAreLookedUpOnlyWhenSomethingNeedsThem)
{
    const auto lookedUp = [](const GraphSpec& spec) {
        std::set<int64_t> asked;
        const auto inputs = defaultInputs(spec);
        const auto lookup = [&](int64_t uid) {
            asked.insert(uid);
            return inputs.lookup()(uid);
        };
        flatbuffers::FlatBufferBuilder b;
        EXPECT_TRUE(
            tol::convErrorScale(buildGraph(b, spec), lookup, gradedOutput(spec)).has_value());
        return asked;
    };
    const std::set<int64_t> convolutionInputs = {X_UID, W_UID};

    GraphSpec floatOnly;
    floatOnly.withBias = true;
    floatOnly.withRelu = true;
    EXPECT_EQ(lookedUp(floatOnly), convolutionInputs);

    GraphSpec pointAfterTheAdd = floatOnly;
    pointAfterTheAdd.intermediateType = DataType::BFLOAT16;
    EXPECT_EQ(lookedUp(pointAfterTheAdd), (std::set<int64_t>{X_UID, W_UID, BIAS_UID}));

    GraphSpec pointBeforeTheAdd;
    pointBeforeTheAdd.withBias = true;
    pointBeforeTheAdd.convOutputType = DataType::BFLOAT16;
    EXPECT_EQ(lookedUp(pointBeforeTheAdd), convolutionInputs);

    GraphSpec multiply;
    multiply.mul = Mul::SCALE_SECOND;
    EXPECT_EQ(lookedUp(multiply), (std::set<int64_t>{X_UID, W_UID, SCALE_UID}));
}

// ── Fused pointwise nodes ───────────────────────────────────────────────────

// The scale cycles through -3, 1, 2: its largest magnitude (3) differs from its root mean
// square (2.2) and from its mean (0), so only the largest magnitude passes.
TEST(TestConvFwdDynamicTolerance, FusedMultiplyScalesTheOutputByItsLargestMagnitude)
{
    GraphSpec spec;
    spec.mul = Mul::SCALE_SECOND;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    EXPECT_DOUBLE_EQ(scale->outputScale, 3.0);
}

// MUL is commutative: the scale may be the first operand.
TEST(TestConvFwdDynamicTolerance, FusedMultiplyWithTheScaleFirstScalesToo)
{
    GraphSpec spec;
    spec.mul = Mul::SCALE_FIRST;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    EXPECT_DOUBLE_EQ(scale->outputScale, 3.0);
}

// The conv result may be a graph output as well (not virtual) and still is the convolution's
// operand of the multiply, not a scale.
TEST(TestConvFwdDynamicTolerance, FusedMultiplyOfANonVirtualConvolutionResultStillScales)
{
    GraphSpec spec;
    spec.mul = Mul::SCALE_SECOND;
    spec.convOutputVirtual = false;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    EXPECT_DOUBLE_EQ(scale->outputScale, 3.0);
}

// The conv-fwd test-plan Variant3 half and bfloat16 graphs bake the scale into the graph. The lookup does
// not know that tensor (the harness holds no recipe for it), so the value must come from the
// graph.
TEST(TestConvFwdDynamicTolerance, BakedScaleIsReadFromTheGraphNotTheLookup)
{
    GraphSpec spec;
    spec.mul = Mul::SCALE_SECOND;
    spec.bakedScale = 0.5f;
    auto in = defaultInputs(spec);
    in.byUid.erase(SCALE_UID);
    const auto scale = errorScale(spec, in);
    ASSERT_TRUE(scale.has_value());
    EXPECT_DOUBLE_EQ(scale->outputScale, 0.5);
}

TEST(TestConvFwdDynamicTolerance, BakedScaleAboveOneWidensAndANegativeOneCountsByMagnitude)
{
    for(const float baked : {4.0f, -2.0f})
    {
        GraphSpec spec;
        spec.mul = Mul::SCALE_SECOND;
        spec.bakedScale = baked;
        const auto scale = errorScale(spec);
        ASSERT_TRUE(scale.has_value());
        EXPECT_DOUBLE_EQ(scale->outputScale, std::abs(static_cast<double>(baked)));
    }
}

TEST(TestConvFwdDynamicTolerance, BakedScaleThatIsNotAFiniteNumberIsNotModeled)
{
    GraphSpec spec;
    spec.mul = Mul::SCALE_SECOND;
    spec.bakedScale = std::numeric_limits<float>::quiet_NaN();
    const auto in = defaultInputs(spec);
    EXPECT_FALSE(errorScale(spec, in).has_value());
}

// A baked value stored as a float32 constant in a half tensor does not describe that tensor.
TEST(TestConvFwdDynamicTolerance, BakedScaleOfTheWrongTypeIsNotModeled)
{
    GraphSpec spec;
    spec.mul = Mul::SCALE_SECOND;
    spec.bakedScale = 0.5f;
    spec.bakeScaleAsFloat32 = true;
    EXPECT_FALSE(errorScale(spec).has_value());
}

// A multiply whose scale the lookup cannot describe leaves the graph outside the model.
TEST(TestConvFwdDynamicTolerance, FusedMultiplyWithAnUnknownScaleIsNotModeled)
{
    GraphSpec spec;
    spec.mul = Mul::SCALE_SECOND;
    auto in = defaultInputs(spec);
    in.byUid.erase(SCALE_UID);
    EXPECT_FALSE(errorScale(spec, in).has_value());
}

// Squaring the result, or multiplying two unrelated tensors, is not a scale of the output.
TEST(TestConvFwdDynamicTolerance, MultiplyThatIsNotAScaleIsNotModeled)
{
    for(const Mul mul : {Mul::SQUARE, Mul::UNRELATED})
    {
        GraphSpec spec;
        spec.mul = mul;
        EXPECT_FALSE(errorScale(spec).has_value());
    }
}

// A bias add takes a graph input as its second operand too, but is no scale: the bias (0.01
// at most) must not shrink the tolerance, and the bias add after a multiply keeps the multiply's.
TEST(TestConvFwdDynamicTolerance, BiasAddLeavesTheOutputScaleAlone)
{
    GraphSpec spec;
    spec.withBias = true;
    const auto plain = errorScale(spec);
    ASSERT_TRUE(plain.has_value());
    EXPECT_DOUBLE_EQ(plain->outputScale, 1.0);

    GraphSpec scaled;
    scaled.mul = Mul::SCALE_SECOND;
    scaled.withBias = true;
    const auto both = errorScale(scaled);
    ASSERT_TRUE(both.has_value());
    EXPECT_DOUBLE_EQ(both->outputScale, 3.0);
}

// Scales multiply: two fused multiplies, by a tensor of magnitude 3 and by one of 0.01, scale the
// output by the product of their largest magnitudes.
TEST(TestConvFwdDynamicTolerance, SeveralFusedMultipliesScaleByTheProduct)
{
    GraphSpec spec;
    spec.mul = Mul::TWO_SCALES;
    const auto scale = errorScale(spec);
    ASSERT_TRUE(scale.has_value());
    EXPECT_NEAR(scale->outputScale, 3.0 * static_cast<double>(static_cast<half>(0.01f)), 1e-12);
}

// ── The scale of one output ─────────────────────────────────────────────────

// ADD(MUL(y, s), y): an error in y travels both paths, so the output is (s + 1) y, whatever the
// order the nodes are listed in. With s = 0.5 that is 1.5 y, not 0.5 y.
TEST(TestConvFwdDynamicTolerance, OutputScaleOfAReconvergentAddIsTheSumOfItsPaths)
{
    for(const bool reverseNodes : {false, true})
    {
        GraphSpec halved;
        halved.mul = Mul::SCALE_SECOND;
        halved.bakedScale = 0.5f;
        halved.wiring = Wiring::MUL_THEN_ADD_Y;
        halved.reverseNodes = reverseNodes;
        const auto small = errorScale(halved);
        ASSERT_TRUE(small.has_value()) << reverseNodes;
        EXPECT_DOUBLE_EQ(small->outputScale, 1.5) << reverseNodes;

        GraphSpec tripled;
        tripled.mul = Mul::SCALE_SECOND;
        tripled.wiring = Wiring::MUL_THEN_ADD_Y;
        tripled.reverseNodes = reverseNodes;
        const auto large = errorScale(tripled);
        ASSERT_TRUE(large.has_value()) << reverseNodes;
        EXPECT_DOUBLE_EQ(large->outputScale, 4.0) << reverseNodes;
    }
}

// A multiply on the branch of one output does not scale another: y goes to MUL(y, scale) and to
// ADD(y, bias), and each output has its own factor.
TEST(TestConvFwdDynamicTolerance, MultiplyOnTheBranchOfAnotherOutputDoesNotScaleThisOne)
{
    for(const bool branchFirst : {true, false})
    {
        GraphSpec spec;
        spec.mul = Mul::SCALE_SECOND;
        spec.branch = true;
        spec.branchFirst = branchFirst;
        const auto in = defaultInputs(spec);

        const auto multiplied = errorScale(spec, in, MUL_OUT_UID);
        ASSERT_TRUE(multiplied.has_value()) << branchFirst;
        EXPECT_DOUBLE_EQ(multiplied->outputScale, 3.0) << branchFirst;

        const auto added = errorScale(spec, in, BRANCH_OUT_UID);
        ASSERT_TRUE(added.has_value()) << branchFirst;
        EXPECT_DOUBLE_EQ(added->outputScale, 1.0) << branchFirst;

        const auto result = errorScale(spec, in, Y_UID);
        ASSERT_TRUE(result.has_value()) << branchFirst;
        EXPECT_DOUBLE_EQ(result->outputScale, 1.0) << branchFirst;
    }
}

// The output graded is a result of the graph: a tensor no node writes, one that is not in the
// graph, and a result that does not depend on the convolution have no scale.
TEST(TestConvFwdDynamicTolerance, OutputThatIsNoResultOfTheConvolutionIsNotModeled)
{
    GraphSpec spec;
    spec.withBias = true;
    const auto in = defaultInputs(spec);
    EXPECT_TRUE(errorScale(spec, in, OUT_UID).has_value());
    EXPECT_FALSE(errorScale(spec, in, BIAS_UID).has_value());
    EXPECT_FALSE(errorScale(spec, in, 9999).has_value());

    GraphSpec independent;
    independent.wiring = Wiring::INDEPENDENT_ADD;
    const auto inIndependent = defaultInputs(independent);
    EXPECT_TRUE(errorScale(independent, inIndependent, Y_UID).has_value());
    EXPECT_FALSE(errorScale(independent, inIndependent, ADD_OUT_UID).has_value());

    GraphSpec multiplied;
    multiplied.wiring = Wiring::INDEPENDENT_MUL;
    const auto inMultiplied = defaultInputs(multiplied);
    EXPECT_TRUE(errorScale(multiplied, inMultiplied, Y_UID).has_value());
    EXPECT_FALSE(errorScale(multiplied, inMultiplied, MUL_OUT_UID).has_value());
}

// The graded output's own storage is the model's rtol, not a point: y stored in bfloat16 and read
// by another output's add is a point of that output, and of no other.
TEST(TestConvFwdDynamicTolerance, GradedOutputIsNoRoundingPointOfItself)
{
    GraphSpec spec;
    spec.convOutputVirtual = false;
    spec.convOutputType = DataType::BFLOAT16;
    spec.branch = true;
    const auto in = defaultInputs(spec);

    const auto ofResult = errorScale(spec, in, Y_UID);
    ASSERT_TRUE(ofResult.has_value());
    EXPECT_TRUE(ofResult->roundingPoints.empty());

    const auto ofBranch = errorScale(spec, in, BRANCH_OUT_UID);
    ASSERT_TRUE(ofBranch.has_value());
    ASSERT_EQ(ofBranch->roundingPoints.size(), 1u);
    expectPoint(ofBranch->roundingPoints[0], BFLOAT16_EPS, SIGMA, 1.0);
}

// A tensor stored in bfloat16 that another output's branch reads is no point of this output: the
// multiply's result below feeds the output through the bias add only.
TEST(TestConvFwdDynamicTolerance, IntermediateThatDoesNotReachTheGradedOutputIsNoRoundingPoint)
{
    GraphSpec spec;
    spec.mul = Mul::SCALE_SECOND;
    spec.withBias = true;
    spec.branch = true;
    spec.intermediateType = DataType::BFLOAT16;
    const auto in = defaultInputs(spec);

    const auto viaMultiply = errorScale(spec, in, OUT_UID);
    ASSERT_TRUE(viaMultiply.has_value());
    ASSERT_EQ(viaMultiply->roundingPoints.size(), 1u);
    expectPoint(viaMultiply->roundingPoints[0], BFLOAT16_EPS, 3.0 * SIGMA, 1.0);

    const auto viaBranch = errorScale(spec, in, BRANCH_OUT_UID);
    ASSERT_TRUE(viaBranch.has_value());
    EXPECT_TRUE(viaBranch->roundingPoints.empty());
}

// Scales whose product overflows leave the output without a finite scale, which the tolerance
// function would throw on: the graph is outside the model.
TEST(TestConvFwdDynamicTolerance, ScalesThatOverflowTheOutputScaleAreNotModeled)
{
    GraphSpec spec;
    spec.mul = Mul::TWO_SCALES;
    const auto lookup = [](int64_t uid) -> std::optional<tol::InputMoments> {
        return tol::InputMoments{uid == X_UID || uid == W_UID ? 1.0 : 1e200,
                                 uid == X_UID || uid == W_UID ? 1.0 : 1e200,
                                 false};
    };
    flatbuffers::FlatBufferBuilder b;
    EXPECT_FALSE(tol::convErrorScale(buildGraph(b, spec), lookup, gradedOutput(spec)).has_value());
}

// ── Modes, nodes and fills outside the model ────────────────────────────────

// The modes whose slope the model takes as about 1 are modeled, wherever they sit: the bias node
// and the activation node.
TEST(TestConvFwdDynamicTolerance, PointwiseModesWithAKnownSlopeAreModeled)
{
    for(const auto mode : {PointwiseMode::ADD, PointwiseMode::SUB})
    {
        GraphSpec spec;
        spec.withBias = true;
        spec.biasMode = mode;
        EXPECT_TRUE(errorScale(spec).has_value()) << EnumNamePointwiseMode(mode);
    }
    for(const auto mode : {PointwiseMode::IDENTITY,
                           PointwiseMode::RELU_FWD,
                           PointwiseMode::SIGMOID_FWD,
                           PointwiseMode::TANH_FWD,
                           PointwiseMode::SOFTPLUS_FWD,
                           PointwiseMode::ELU_FWD,
                           PointwiseMode::SWISH_FWD,
                           PointwiseMode::GELU_FWD,
                           PointwiseMode::GELU_APPROX_TANH_FWD})
    {
        GraphSpec spec;
        spec.withBias = true;
        spec.withRelu = true;
        spec.reluMode = mode;
        EXPECT_TRUE(errorScale(spec).has_value()) << EnumNamePointwiseMode(mode);
    }
}

// Any other mode would be graded as if its slope were 1 whatever its parameters, so it leaves the
// model and the per-op default grades the graph.
TEST(TestConvFwdDynamicTolerance, PointwiseModeWithoutAKnownSlopeIsNotModeled)
{
    for(const auto mode : {PointwiseMode::DIV,
                           PointwiseMode::ADD_SQUARE,
                           PointwiseMode::MAX_OP,
                           PointwiseMode::MIN_OP,
                           PointwiseMode::CMP_GT})
    {
        GraphSpec spec;
        spec.withBias = true;
        spec.biasMode = mode;
        EXPECT_FALSE(errorScale(spec).has_value()) << EnumNamePointwiseMode(mode);
    }
    for(const auto mode : {PointwiseMode::RECIPROCAL,
                           PointwiseMode::SQRT,
                           PointwiseMode::RSQRT,
                           PointwiseMode::EXP,
                           PointwiseMode::LOG,
                           PointwiseMode::NEG,
                           PointwiseMode::ABS,
                           PointwiseMode::TAN,
                           PointwiseMode::RELU_BWD,
                           PointwiseMode::UNSET})
    {
        GraphSpec spec;
        spec.withBias = true;
        spec.withRelu = true;
        spec.reluMode = mode;
        EXPECT_FALSE(errorScale(spec).has_value()) << EnumNamePointwiseMode(mode);
    }
}

// A parameter that steepens an activation breaks the slope of about 1: a leaky relu whose slope
// exceeds 1 in magnitude, an elu whose alpha exceeds 1.
TEST(TestConvFwdDynamicTolerance, ParameterThatSteepensAnActivationIsNotModeled)
{
    for(const auto& [slope, modeled] : {std::pair{0.01f, true},
                                        std::pair{1.0f, true},
                                        std::pair{-1.0f, true},
                                        std::pair{2.0f, false},
                                        std::pair{-2.0f, false}})
    {
        GraphSpec spec;
        spec.withBias = true;
        spec.withRelu = true;
        spec.reluSlope = slope;
        EXPECT_EQ(errorScale(spec).has_value(), modeled) << slope;
    }
    for(const auto& [alpha, modeled] :
        {std::pair{0.5f, true}, std::pair{1.0f, true}, std::pair{2.0f, false}})
    {
        GraphSpec spec;
        spec.withBias = true;
        spec.withRelu = true;
        spec.reluMode = PointwiseMode::ELU_FWD;
        spec.eluAlpha = alpha;
        EXPECT_EQ(errorScale(spec).has_value(), modeled) << alpha;
    }
}

// A node that is neither the convolution nor pointwise is not skipped: the graph is outside the
// model.
TEST(TestConvFwdDynamicTolerance, NodeThatIsNeitherTheConvolutionNorPointwiseIsNotModeled)
{
    GraphSpec spec;
    spec.withBias = true;
    EXPECT_TRUE(errorScale(spec).has_value());
    spec.otherNode = true;
    EXPECT_FALSE(errorScale(spec).has_value());
}

// x and w that each hold one value sum products that round the same way at every step: the error
// grows as K, not as sqrt(K), and the model does not describe it. One constant input is not
// enough (the products still change sign with the other), and a value list is not constant.
TEST(TestConvFwdDynamicTolerance, FixedFillOfBothConvolutionInputsIsNotModeled)
{
    using hipdnn_integration_tests::FillRecipe;
    const auto modeled = [](const GraphSpec& spec, const FillRecipe& x, const FillRecipe& w) {
        flatbuffers::FlatBufferBuilder b;
        const auto lookup = [&](int64_t uid) -> std::optional<tol::InputMoments> {
            if(uid == X_UID)
            {
                return tol::recipeMoments(x);
            }
            return tol::recipeMoments(uid == W_UID ? w : FillRecipe::free(-1.0f, 1.0f));
        };
        return tol::convErrorScale(buildGraph(b, spec), lookup, gradedOutput(spec)).has_value();
    };
    const GraphSpec spec;
    const auto free = FillRecipe::free(-1.0f, 1.0f);
    const auto fixed = FillRecipe::fixed(0.5f);
    const auto list = FillRecipe::values(std::vector<int64_t>{3, -4});
    EXPECT_TRUE(modeled(spec, free, free));
    EXPECT_TRUE(modeled(spec, fixed, free));
    EXPECT_TRUE(modeled(spec, free, fixed));
    EXPECT_TRUE(modeled(spec, list, list));
    EXPECT_TRUE(modeled(spec, fixed, list));
    EXPECT_FALSE(modeled(spec, fixed, fixed));

    // A value baked into the graph is as constant as a FIXED fill.
    GraphSpec baked;
    baked.bakedX = 2.0f;
    EXPECT_TRUE(modeled(baked, free, free));
    EXPECT_FALSE(modeled(baked, free, fixed));
}

// ── Output dispatch ─────────────────────────────────────────────────────────

// The three types differ in atol (all three include the summation-order term, with c = 4 for
// float vs c = 1 for half and bfloat16, alongside half's minNormal of 2^-14 and bfloat16's and
// float's 2^-126) and in rtol (2^-9 for half, 2^-6 for bfloat16, and for float alone the
// summation-order term is added, giving 13 * 2^-22 at K = 144 and c = 4), so a swap of the
// dispatch shows in the values.
TEST(TestConvFwdDynamicTolerance, OutputTypeSelectsItsOwnTolerance)
{
    hipdnn_test_sdk::utilities::conv::ConvFpropErrorScale scale;
    scale.accumulationLength = 144;
    scale.inputMeanSquare = 1.0 / 3.0;
    scale.weightMeanSquare = 1.0 / 3.0;
    scale.outputScale = 2.0;

    const auto expectedHalf
        = hipdnn_test_sdk::utilities::conv::calculateConvFpropOutputTolerance<half>(scale);
    const auto expectedBfloat16
        = hipdnn_test_sdk::utilities::conv::calculateConvFpropOutputTolerance<bfloat16>(scale);
    const auto expectedFloat
        = hipdnn_test_sdk::utilities::conv::calculateConvFpropOutputTolerance<float>(scale);
    ASSERT_NE(expectedHalf.atol, expectedBfloat16.atol);
    ASSERT_NE(expectedHalf.rtol, expectedBfloat16.rtol);
    ASSERT_NE(expectedFloat.rtol, expectedBfloat16.rtol);
    ASSERT_NE(expectedFloat.atol, expectedBfloat16.atol);

    const auto halfTolerance = tol::convOutputTolerance(scale, DataType::HALF);
    ASSERT_TRUE(halfTolerance.has_value());
    EXPECT_DOUBLE_EQ(halfTolerance->atol, expectedHalf.atol);
    EXPECT_DOUBLE_EQ(halfTolerance->rtol, expectedHalf.rtol);

    const auto bfloat16Tolerance = tol::convOutputTolerance(scale, DataType::BFLOAT16);
    ASSERT_TRUE(bfloat16Tolerance.has_value());
    EXPECT_DOUBLE_EQ(bfloat16Tolerance->atol, expectedBfloat16.atol);
    EXPECT_DOUBLE_EQ(bfloat16Tolerance->rtol, expectedBfloat16.rtol);

    const auto floatTolerance = tol::convOutputTolerance(scale, DataType::FLOAT);
    ASSERT_TRUE(floatTolerance.has_value());
    EXPECT_DOUBLE_EQ(floatTolerance->atol, expectedFloat.atol);
    EXPECT_DOUBLE_EQ(floatTolerance->rtol, expectedFloat.rtol);
}

// The coefficients an engine sets reach the tolerance of the type they are passed with.
TEST(TestConvFwdDynamicTolerance, EngineCoefficientsReachTheToleranceOfTheirOutputType)
{
    hipdnn_test_sdk::utilities::conv::ConvFpropErrorScale scale;
    scale.accumulationLength = 144;
    scale.inputMeanSquare = 1.0 / 3.0;
    scale.weightMeanSquare = 1.0 / 3.0;
    hipdnn_test_sdk::utilities::conv::ConvToleranceCoefficients coefficients;
    coefficients.summationOrder = 11.0;

    const auto withDefault = tol::convOutputTolerance(scale, DataType::FLOAT);
    const auto withEngine = tol::convOutputTolerance(scale, DataType::FLOAT, coefficients);
    const auto expected
        = hipdnn_test_sdk::utilities::conv::calculateConvFpropOutputTolerance<float>(scale,
                                                                                     coefficients);
    ASSERT_TRUE(withDefault.has_value());
    ASSERT_TRUE(withEngine.has_value());
    EXPECT_DOUBLE_EQ(withEngine->atol, expected.atol);
    EXPECT_DOUBLE_EQ(withEngine->rtol, expected.rtol);
    EXPECT_GT(withEngine->atol, withDefault->atol);
}

TEST(TestConvFwdDynamicTolerance, OnlyHalfBfloat16AndFloatOutputsGetADynamicTolerance)
{
    hipdnn_test_sdk::utilities::conv::ConvFpropErrorScale scale;
    scale.accumulationLength = 144;
    scale.inputMeanSquare = 1.0 / 3.0;
    scale.weightMeanSquare = 1.0 / 3.0;
    EXPECT_FALSE(tol::convOutputTolerance(scale, DataType::DOUBLE).has_value());
    EXPECT_FALSE(tol::convOutputTolerance(scale, DataType::INT32).has_value());
}

// The harness asks hasDynamicToleranceFor() before it scans any input, and convOutputTolerance()
// answers for the same types: the two agree for every element type.
TEST(TestConvFwdDynamicTolerance, TheOutputTypePredicateAgreesWithTheToleranceFunction)
{
    hipdnn_test_sdk::utilities::conv::ConvFpropErrorScale scale;
    scale.accumulationLength = 144;
    scale.inputMeanSquare = 1.0 / 3.0;
    scale.weightMeanSquare = 1.0 / 3.0;
    for(const auto type : EnumValuesDataType())
    {
        EXPECT_EQ(tol::hasDynamicToleranceFor(type),
                  tol::convOutputTolerance(scale, type).has_value())
            << EnumNameDataType(type);
    }
    EXPECT_TRUE(tol::hasDynamicToleranceFor(DataType::HALF));
    EXPECT_TRUE(tol::hasDynamicToleranceFor(DataType::BFLOAT16));
    EXPECT_TRUE(tol::hasDynamicToleranceFor(DataType::FLOAT));
    EXPECT_FALSE(tol::hasDynamicToleranceFor(DataType::DOUBLE));
}

// ── Recipe and host moments ─────────────────────────────────────────────────

// Recipe-filled inputs are never read: their statistics come from the recipe.
TEST(TestConvFwdDynamicTolerance, RecipeMomentsOfAUniformDraw)
{
    const auto m = tol::recipeMoments(hipdnn_integration_tests::FillRecipe::free(-1.0f, 3.0f));
    EXPECT_DOUBLE_EQ(m.meanSquare, 7.0 / 3.0);
    EXPECT_DOUBLE_EQ(m.maxAbs, 3.0);
}

// The negative end is the larger one: the largest magnitude is |lo|, not |hi|.
TEST(TestConvFwdDynamicTolerance, RecipeMomentsOfADrawWithTheLargerNegativeEnd)
{
    const auto m = tol::recipeMoments(hipdnn_integration_tests::FillRecipe::free(-2.0f, 1.0f));
    EXPECT_DOUBLE_EQ(m.meanSquare, 1.0);
    EXPECT_DOUBLE_EQ(m.maxAbs, 2.0);
}

TEST(TestConvFwdDynamicTolerance, RecipeMomentsOfAFixedValue)
{
    const auto m = tol::recipeMoments(hipdnn_integration_tests::FillRecipe::fixed(-0.5f));
    EXPECT_DOUBLE_EQ(m.meanSquare, 0.25);
    EXPECT_DOUBLE_EQ(m.maxAbs, 0.5);
}

// A value list repeats over the elements, so its moments are the list's own: 3, -4 has mean
// square 12.5 and largest magnitude 4, not the default lo/hi of a free draw.
TEST(TestConvFwdDynamicTolerance, RecipeMomentsOfAValueList)
{
    const auto ints = tol::recipeMoments(
        hipdnn_integration_tests::FillRecipe::values(std::vector<int64_t>{3, -4}));
    EXPECT_DOUBLE_EQ(ints.meanSquare, 12.5);
    EXPECT_DOUBLE_EQ(ints.maxAbs, 4.0);

    const auto doubles = tol::recipeMoments(
        hipdnn_integration_tests::FillRecipe::values(std::vector<double>{0.5, -1.5}));
    EXPECT_DOUBLE_EQ(doubles.meanSquare, 1.25);
    EXPECT_DOUBLE_EQ(doubles.maxAbs, 1.5);
}

// A ramp 1, 2, 3, 4 has mean square 7.5 and largest magnitude 4: neither equals a constant's,
// and the packed linear walk must visit every element.
TEST(TestConvFwdDynamicTolerance, HostMomentsOfAPackedRampInEveryElementType)
{
    const std::vector<float> ramp = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<std::pair<std::shared_ptr<ITensor>, DataType>> tensors = {
        {filledWith<half>({8}, ramp), DataType::HALF},
        {filledWith<bfloat16>({8}, ramp), DataType::BFLOAT16},
        {filledWith<float>({8}, ramp), DataType::FLOAT},
        {filledWith<double>({8}, ramp), DataType::DOUBLE},
    };
    for(const auto& [tensor, dataType] : tensors)
    {
        const auto m = tol::hostMoments(*tensor, dataType);
        ASSERT_TRUE(m.has_value()) << EnumNameDataType(dataType);
        EXPECT_DOUBLE_EQ(m->meanSquare, 7.5) << EnumNameDataType(dataType);
        EXPECT_DOUBLE_EQ(m->maxAbs, 4.0) << EnumNameDataType(dataType);
    }
}

TEST(TestConvFwdDynamicTolerance, HostMomentsOfAnUnmodeledElementTypeAreAbsent)
{
    Tensor<int32_t> t({4});
    EXPECT_FALSE(tol::hostMoments(t, DataType::INT32).has_value());
}

// A NaN or an infinity has no finite statistic: the graph falls back to the default tolerance
// instead of throwing from the tolerance function.
TEST(TestConvFwdDynamicTolerance, HostMomentsOfDataWithANonFiniteValueAreAbsent)
{
    for(const float bad :
        {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
    {
        const auto tensor = filledWith<float>({4}, {1.0f, 2.0f, bad, 3.0f});
        EXPECT_FALSE(tol::hostMoments(*tensor, DataType::FLOAT).has_value());
    }
}

TEST(TestConvFwdDynamicTolerance, GraphWithANonFiniteInputIsNotModeled)
{
    const GraphSpec spec;
    auto in = defaultInputs(spec);
    in.byUid[X_UID]
        = filledWith<half>({2, 16, 8, 8}, {1.0f, std::numeric_limits<float>::quiet_NaN()});
    EXPECT_FALSE(errorScale(spec, in).has_value());
}

// A recipe's moments come from the lookup unchecked, so a fill of an infinity must be stopped
// before it reaches the tolerance function, which throws on it: the graph falls back to the
// default tolerance, as it does for a non-finite golden blob.
TEST(TestConvFwdDynamicTolerance, GraphWithANonFiniteRecipeIsNotModeled)
{
    using hipdnn_integration_tests::FillRecipe;
    constexpr float K_INFINITY = std::numeric_limits<float>::infinity();
    const std::vector<FillRecipe> bad = {FillRecipe::fixed(K_INFINITY),
                                         FillRecipe::free(-K_INFINITY, K_INFINITY),
                                         FillRecipe::free(0.0f, K_INFINITY)};
    for(const auto& badRecipe : bad)
    {
        for(const int64_t badUid : {X_UID, W_UID})
        {
            flatbuffers::FlatBufferBuilder b;
            const GraphSpec spec;
            const auto lookup = [&](int64_t uid) -> std::optional<tol::InputMoments> {
                return tol::recipeMoments(uid == badUid ? badRecipe
                                                        : FillRecipe::free(-1.0f, 1.0f));
            };
            EXPECT_FALSE(
                tol::convErrorScale(buildGraph(b, spec), lookup, gradedOutput(spec)).has_value())
                << "bad uid " << badUid;
        }
    }
}

// A strided tensor's buffer has gaps between rows; only the logical elements count.
TEST(TestConvFwdDynamicTolerance, HostMomentsSkipTheGapsOfAStridedTensor)
{
    Tensor<half> t({2, 3}, {4, 1});
    t.fillWithValue(static_cast<half>(10.0f));
    float next = 1.0f;
    for(auto it = t.begin(); it != t.end(); ++it)
    {
        *static_cast<half*>(*it) = static_cast<half>(next);
        next += 1.0f;
    }
    const auto m = tol::hostMoments(t, DataType::HALF);
    ASSERT_TRUE(m.has_value());
    EXPECT_DOUBLE_EQ(m->meanSquare, 91.0 / 6.0); // 1, 4, 9, 16, 25, 36
    EXPECT_DOUBLE_EQ(m->maxAbs, 6.0);
}

// ---- reduced-precision products (three-bf16, TF32-class engines) ----------------------

namespace
{

namespace conv = hipdnn_test_sdk::utilities::conv;
using hipdnn_frontend::NumericalNote;

// A float problem with the default fill (uniform on [-1, 1], mean square 1/3).
conv::ConvFpropErrorScale uniformScale(uint64_t accumulationLength)
{
    conv::ConvFpropErrorScale scale;
    scale.accumulationLength = accumulationLength;
    scale.inputMeanSquare = 1.0 / 3.0;
    scale.weightMeanSquare = 1.0 / 3.0;
    return scale;
}

conv::AbsRelTolerance floatTolerance(const conv::ConvFpropErrorScale& scale, double productError)
{
    conv::ConvToleranceCoefficients coefficients;
    coefficients.productRelativeError = productError;
    return *tol::convOutputTolerance(scale, DataType::FLOAT, coefficients);
}

bool graded(const conv::AbsRelTolerance& t, double reference, double result)
{
    return std::abs(result - reference) <= t.atol + t.rtol * std::abs(reference);
}

} // namespace

// A float-multiply engine keeps the float tolerance bit for bit: a zero product error adds
// nothing, so the TF32 rule cannot reach an exact engine through the arithmetic.
TEST(TestConvFwdDynamicTolerance, ZeroProductErrorIsTheFloatToleranceBitForBit)
{
    for(const uint64_t k : {1u, 27u, 288u, 576u, 4608u})
    {
        const auto scale = uniformScale(k);
        const auto plain = conv::calculateConvFpropOutputTolerance<float>(scale);
        const auto zero = floatTolerance(scale, 0.0);
        EXPECT_EQ(plain.atol, zero.atol) << "K " << k;
        EXPECT_EQ(plain.rtol, zero.rtol) << "K " << k;
    }
}

// The three-bf16 term is REDUCED_PRECISION_PRODUCT_MARGIN * 2^-16 * sigma on atol, with
// sigma = sqrt(K * mean(x^2) * mean(w^2)); rtol does not change.
TEST(TestConvFwdDynamicTolerance, ThreeBf16ProductsAddTheirTermToAtolOnly)
{
    const auto scale = uniformScale(576);
    const double sigma = std::sqrt(576.0 / 9.0);
    const auto exact = floatTolerance(scale, 0.0);
    const auto split = floatTolerance(scale, conv::THREE_BF16_PRODUCT_ERROR);
    EXPECT_EQ(conv::THREE_BF16_PRODUCT_ERROR, std::ldexp(1.0, -16));
    EXPECT_DOUBLE_EQ(split.atol - exact.atol,
                     conv::REDUCED_PRECISION_PRODUCT_MARGIN * std::ldexp(1.0, -16) * sigma);
    EXPECT_EQ(split.rtol, exact.rtol);
}

TEST(TestConvFwdDynamicTolerance, NegativeOrNotFiniteProductErrorIsRejected)
{
    const auto scale = uniformScale(9);
    for(const double bad :
        {-1e-6, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        conv::ConvToleranceCoefficients coefficients;
        coefficients.productRelativeError = bad;
        EXPECT_THROW(conv::calculateConvFpropOutputTolerance<float>(scale, coefficients),
                     std::invalid_argument);
    }
}

// cuDNN's meaning: on a float output, TENSOR_CORE (a TF32-class engine: xf32 or the three-bf16
// split) selects the TF32-class term, and so does DOWN_CONVERT_INPUTS. An engine stating neither
// is graded as a float multiplier, and a 16-bit output is graded by its own rounding.
TEST(TestConvFwdDynamicTolerance, TensorCoreOrDownConvertedInputsOnAFloatOutputGradeTf32Products)
{
    EXPECT_EQ(tol::TF32_PRODUCT_ERROR, std::ldexp(1.0, -10));
    EXPECT_EQ(tol::productRelativeErrorFor({}, DataType::FLOAT), 0.0);
    EXPECT_EQ(tol::productRelativeErrorFor(
                  {NumericalNote::NONDETERMINISTIC, NumericalNote::WINOGRAD}, DataType::FLOAT),
              0.0);
    EXPECT_EQ(tol::productRelativeErrorFor({NumericalNote::TENSOR_CORE}, DataType::FLOAT),
              tol::TF32_PRODUCT_ERROR);
    EXPECT_EQ(tol::productRelativeErrorFor({NumericalNote::DOWN_CONVERT_INPUTS}, DataType::FLOAT),
              tol::TF32_PRODUCT_ERROR);
    EXPECT_EQ(
        tol::productRelativeErrorFor(
            {NumericalNote::TENSOR_CORE, NumericalNote::DOWN_CONVERT_INPUTS}, DataType::FLOAT),
        tol::TF32_PRODUCT_ERROR);
    for(const auto type : {DataType::HALF, DataType::BFLOAT16})
    {
        EXPECT_EQ(tol::productRelativeErrorFor({NumericalNote::TENSOR_CORE}, type), 0.0);
        EXPECT_EQ(tol::productRelativeErrorFor({NumericalNote::DOWN_CONVERT_INPUTS}, type), 0.0);
    }
}

// The worst default-fill elements of the gfx942 xf32 forward plans (jitkc:conv_igemm_fwd_tf32, TF32
// multiplies on gfx942) on plain float convolutions: the graph's accumulation length and the
// (reference, result) pair the harness printed. Each fails the float tolerance a plan without a
// TF32-class note keeps, passes the TF32-class tolerance, and fails it moved three times as far off.
TEST(TestConvFwdDynamicTolerance, TheXf32EngineWorstElementsPassTheTf32ToleranceOnly)
{
    struct Observed
    {
        const char* graph;
        uint64_t accumulationLength;
        double reference;
        double result;
    };
    const std::vector<Observed> observed = {
        {"2-D 1x1, C 128", 128, 4.852413, 4.85823},
        {"3-D 3x3x3, C 16", 432, 5.141034, 5.130497},
        {"3-D 3x3x3, C 16, odd extents", 432, 8.766207, 8.755888},
        {"2-D 1x1, C 256", 256, -2.063216, -2.071112},
        {"3-D 3x3x3, C 16, batch 64", 432, -6.45103, -6.461289},
    };
    for(const auto& o : observed)
    {
        const auto scale = uniformScale(o.accumulationLength);
        const auto exact = floatTolerance(
            scale, tol::productRelativeErrorFor({NumericalNote::WINOGRAD}, DataType::FLOAT));
        const auto tf32 = floatTolerance(
            scale, tol::productRelativeErrorFor({NumericalNote::TENSOR_CORE}, DataType::FLOAT));
        EXPECT_FALSE(graded(exact, o.reference, o.result)) << o.graph << ": no TF32-class note";
        EXPECT_TRUE(graded(tf32, o.reference, o.result)) << o.graph;
        const double far = o.reference + 3.0 * (o.result - o.reference);
        EXPECT_FALSE(graded(tf32, o.reference, far)) << o.graph << ": three times as far off";
    }
}

// The worst element of the five wide-group float graphs the TF32 grouped engine
// (jitkc:conv_group_fwd_tf32) failed at the float tolerance, on gfx1201 and on gfx90a: the graph's
// accumulation length (C/g * 3 * 3, default fill) and the (reference, result) pair the harness
// printed (the engine splits its operands into three bf16 parts). Each fails the float tolerance,
// as it did, and passes the TF32-class one its TENSOR_CORE note selects; the same element moved
// three times as far off as that atol fails it.
TEST(TestConvFwdDynamicTolerance, TheTf32GroupedEngineWorstElementsPassTheTf32ToleranceOnly)
{
    struct Observed
    {
        const char* graph;
        uint64_t accumulationLength;
        double reference;
        double result;
    };
    const std::vector<Observed> observed = {
        // gfx1201
        {"l7 g2 cf", 576, 1.726485e+01, 1.726465e+01},
        {"l7 g2 cl", 576, -1.609353e+01, -1.609374e+01},
        {"l24 g4 cf", 288, -1.365042e+01, -1.365054e+01},
        {"l24 g4 cl", 288, 9.589476e+00, 9.589357e+00},
        {"e11 f16chan g2 cf", 288, -7.676546e+00, -7.676659e+00},
        // gfx90a
        {"l7 g2 cf", 576, -1.266745e+01, -1.266731e+01},
        {"l7 g2 cl", 576, 1.237037e+01, 1.237052e+01},
        {"l24 g4 cf", 288, -5.514600e+00, -5.514503e+00},
        {"l24 g4 cl", 288, -1.145356e+01, -1.145346e+01},
        {"e11 f16chan g2 cf", 288, 7.678770e+00, 7.678875e+00},
    };
    for(const auto& o : observed)
    {
        const auto scale = uniformScale(o.accumulationLength);
        const auto exact = floatTolerance(scale, 0.0);
        const auto split = floatTolerance(
            scale, tol::productRelativeErrorFor({NumericalNote::TENSOR_CORE}, DataType::FLOAT));
        EXPECT_FALSE(graded(exact, o.reference, o.result)) << o.graph;
        EXPECT_TRUE(graded(split, o.reference, o.result)) << o.graph;
        // Within atol alone, with no help from rtol.
        EXPECT_LE(std::abs(o.result - o.reference), split.atol) << o.graph;
        const double corrupted = o.reference + 3.0 * split.atol;
        EXPECT_FALSE(graded(split, o.reference, corrupted)) << o.graph;
    }
}

// ---- reduced-precision products on backward outputs --------------------------------------

namespace
{

enum class BwdKind
{
    DATA,
    WEIGHTS
};

// One backward convolution, all float: dx from dy and w, or dw from x and dy.
flatbuffers::FlatBufferBuilder buildBwdGraph(BwdKind kind,
                                             const std::vector<int64_t>& xDims,
                                             const std::vector<int64_t>& wDims,
                                             const std::vector<int64_t>& yDims,
                                             int64_t stride = 1)
{
    const auto packed = [](const std::vector<int64_t>& dims) {
        std::vector<int64_t> strides(dims.size(), 1);
        for(size_t i = dims.size() - 1; i > 0; --i)
        {
            strides[i - 1] = strides[i] * dims[i];
        }
        return strides;
    };
    const auto xs = packed(xDims);
    const auto ws = packed(wDims);
    const auto ys = packed(yDims);
    const std::vector<int64_t> pad(xDims.size() - 2, 1);
    const std::vector<int64_t> unit(xDims.size() - 2, 1);
    const std::vector<int64_t> strides(xDims.size() - 2, stride);
    flatbuffers::FlatBufferBuilder b;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b, X_UID, "x", DataType::FLOAT, &xs, &xDims));
    tensors.push_back(CreateTensorAttributesDirect(b, W_UID, "w", DataType::FLOAT, &ws, &wDims));
    tensors.push_back(CreateTensorAttributesDirect(b, Y_UID, "y", DataType::FLOAT, &ys, &yDims));
    std::vector<flatbuffers::Offset<Node>> nodes;
    if(kind == BwdKind::DATA)
    {
        const auto conv = CreateConvolutionBwdAttributesDirect(
            b, Y_UID, W_UID, X_UID, &pad, &pad, &strides, &unit, ConvMode::CROSS_CORRELATION);
        nodes.push_back(CreateNodeDirect(
            b, "bwd", DataType::FLOAT, NodeAttributes::ConvolutionBwdAttributes, conv.Union()));
    }
    else
    {
        const auto conv = CreateConvolutionWrwAttributesDirect(
            b, X_UID, Y_UID, W_UID, &pad, &pad, &strides, &unit, ConvMode::CROSS_CORRELATION);
        nodes.push_back(CreateNodeDirect(
            b, "wrw", DataType::FLOAT, NodeAttributes::ConvolutionWrwAttributes, conv.Union()));
    }
    b.Finish(CreateGraphDirect(
        b, "bwd", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));
    return b;
}

std::optional<tol::InputMoments> uniformMoments(int64_t /*uid*/)
{
    return tol::recipeMoments(hipdnn_integration_tests::FillRecipe::free(-1.0f, 1.0f));
}

} // namespace

TEST(TestConvFwdDynamicTolerance, BackwardProductSigmaUsesEachDirectionsReductionLength)
{
    // dx: L = K / G * R * S = 32 * 9.
    const auto dx = buildBwdGraph(BwdKind::DATA, {2, 4, 16, 16}, {32, 4, 3, 3}, {2, 32, 16, 16});
    const fb::GraphWrapper dxGraph(dx.GetBufferPointer(), dx.GetSize());
    const auto dxSigma = tol::convBwdProductSigma(dxGraph, uniformMoments, X_UID);
    ASSERT_TRUE(dxSigma.has_value());
    EXPECT_NEAR(*dxSigma, std::sqrt(288.0 / 9.0), 1e-12);
    EXPECT_FALSE(tol::convBwdProductSigma(dxGraph, uniformMoments, Y_UID).has_value())
        << "not the output the node writes";

    // dw: L = N * P * Q = 2 * 16 * 16.
    const auto dw = buildBwdGraph(BwdKind::WEIGHTS, {2, 4, 16, 16}, {32, 4, 3, 3}, {2, 32, 16, 16});
    const fb::GraphWrapper dwGraph(dw.GetBufferPointer(), dw.GetSize());
    const auto dwSigma = tol::convBwdProductSigma(dwGraph, uniformMoments, W_UID);
    ASSERT_TRUE(dwSigma.has_value());
    EXPECT_NEAR(*dwSigma, std::sqrt(512.0 / 9.0), 1e-12);
}

// The four fp32 narrow-stem backward-data graphs the TF32 direct engine
// (jitkc:conv_direct_bwd_tf32) failed at the float default (atol = rtol = 8.5e-6) on gfx90a: the
// worst element of each, against the default with and without the TF32-class term its TENSOR_CORE
// note selects.
TEST(TestConvFwdDynamicTolerance, TheTf32DirectBackwardWorstElementsPassWithTheProductTerm)
{
    struct Observed
    {
        const char* graph;
        std::vector<int64_t> x, w, y;
        double reference;
        double result;
    };
    const std::vector<Observed> observed = {
        {"3x3s1 c4k32 nchw", {1, 4, 16, 16}, {32, 4, 3, 3}, {1, 32, 16, 16}, 6.069368, 6.069288},
        {"3x3x3 c1k16 ncdhw",
         {1, 1, 8, 8, 8},
         {16, 1, 3, 3, 3},
         {1, 16, 8, 8, 8},
         -4.580403,
         -4.580476},
    };
    constexpr double DEFAULT_TOLERANCE = 8.5e-6;
    for(const auto& o : observed)
    {
        const auto graph = buildBwdGraph(BwdKind::DATA, o.x, o.w, o.y);
        const fb::GraphWrapper wrapper(graph.GetBufferPointer(), graph.GetSize());
        const auto sigma = tol::convBwdProductSigma(wrapper, uniformMoments, X_UID);
        ASSERT_TRUE(sigma.has_value()) << o.graph;
        const double diff = std::abs(o.result - o.reference);
        const double plain = DEFAULT_TOLERANCE + DEFAULT_TOLERANCE * std::abs(o.reference);
        const double term
            = hipdnn_test_sdk::utilities::conv::REDUCED_PRECISION_PRODUCT_MARGIN
              * tol::productRelativeErrorFor({NumericalNote::TENSOR_CORE}, DataType::FLOAT)
              * *sigma;
        EXPECT_GT(diff, plain) << o.graph << ": fails the float default, as it did";
        EXPECT_LE(diff, DEFAULT_TOLERANCE + term) << o.graph << ": within atol alone";
        // The term is a bound, not a pass: three of it off the reference fails.
        EXPECT_GT(3.0 * (DEFAULT_TOLERANCE + term),
                  DEFAULT_TOLERANCE + term + DEFAULT_TOLERANCE * std::abs(o.reference))
            << o.graph;
    }
}

// ---------------------------------------------------------------------------
// Winograd engines (NumericalNote::WINOGRAD)
// ---------------------------------------------------------------------------

namespace
{

conv::AbsRelTolerance winogradTolerance(const conv::ConvFpropErrorScale& scale,
                                        DataType outputType,
                                        double winogradError)
{
    conv::ConvToleranceCoefficients coefficients;
    coefficients.winogradError = winogradError;
    return *tol::convOutputTolerance(scale, outputType, coefficients);
}

/// max over the output positions i of S_i = sum_a A_ai^2 (sum_p G_ap^2) (sum_p B_pa^2), from the
/// 1-D transform matrices (rows of A^T, G and B^T).
double maxS(const std::vector<std::vector<double>>& at,
            const std::vector<std::vector<double>>& g,
            const std::vector<std::vector<double>>& bt)
{
    double best = 0.0;
    for(const auto& row : at)
    {
        double s = 0.0;
        for(size_t a = 0; a < row.size(); ++a)
        {
            double gs = 0.0;
            for(const double v : g[a])
            {
                gs += v * v;
            }
            double bs = 0.0;
            for(const double v : bt[a])
            {
                bs += v * v;
            }
            s += row[a] * row[a] * gs * bs;
        }
        best = std::max(best, s);
    }
    return best;
}

} // namespace

// The growth constants follow from the hip kernel provider's transform matrices (its Winograd
// engines' F(2,3), F(3,2) and F(4,3), in the jitkc port's wino module).
TEST(TestConvFwdDynamicTolerance, WinogradGrowthFollowsFromTheTransformMatrices)
{
    const std::vector<std::vector<double>> bt4
        = {{1, 0, -1, 0}, {0, 1, 1, 0}, {0, -1, 1, 0}, {0, 1, 0, -1}};
    const double f23 = maxS({{1, 1, 1, 0}, {0, 1, -1, -1}},
                            {{1, 0, 0}, {0.5, 0.5, 0.5}, {0.5, -0.5, 0.5}, {0, 0, 1}},
                            bt4);
    const double f32 = maxS({{1, 1, 1, 0}, {0, 1, -1, 0}, {0, 1, 1, 1}},
                            {{1, 0}, {0.5, 0.5}, {0.5, -0.5}, {0, -1}},
                            bt4);
    const double s = -1.0 / 6.0;
    const double f43
        = maxS({{1, 1, 1, 1, 1, 0}, {0, 1, -1, 2, -2, 0}, {0, 1, 1, 4, 4, 0}, {0, 1, -1, 8, -8, 1}},
               {{0.25, 0, 0},
                {s, s, s},
                {s, -s, s},
                {1.0 / 24, 1.0 / 12, 1.0 / 6},
                {1.0 / 24, -1.0 / 12, 1.0 / 6},
                {0, 0, 1}},
               {{4, 0, -5, 0, 1, 0},
                {0, -4, -4, 1, 1, 0},
                {0, 4, -4, -1, 1, 0},
                {0, -2, -1, 2, 1, 0},
                {0, 2, -1, -2, 1, 0},
                {0, 4, 0, -5, 0, 1}});
    EXPECT_NEAR(tol::WINOGRAD_F23_GROWTH, tol::winogradGrowth(f23, 3.0), 1e-12);
    EXPECT_NEAR(tol::WINOGRAD_F32_GROWTH, tol::winogradGrowth(f32, 2.0), 1e-12);
    EXPECT_NEAR(tol::WINOGRAD_F43_GROWTH, tol::winogradGrowth(f43, 3.0), 1e-12);
}

// Only WINOGRAD selects a growth; the tile note picks the form; a 13x13 tile is not modeled.
TEST(TestConvFwdDynamicTolerance, OnlyAWinogradEngineGetsTheWinogradGrowth)
{
    EXPECT_FALSE(tol::winogradGrowthFor({}).has_value());
    EXPECT_FALSE(tol::winogradGrowthFor({NumericalNote::WINOGRAD_TILE_4x4}).has_value())
        << "a tile note alone is not a Winograd engine";
    EXPECT_FALSE(tol::winogradGrowthFor({NumericalNote::DOWN_CONVERT_INPUTS}).has_value());
    EXPECT_EQ(tol::winogradGrowthFor({NumericalNote::WINOGRAD, NumericalNote::WINOGRAD_TILE_4x4}),
              tol::WINOGRAD_F32_GROWTH);
    EXPECT_EQ(tol::winogradGrowthFor({NumericalNote::WINOGRAD, NumericalNote::WINOGRAD_TILE_6x6}),
              tol::WINOGRAD_F43_GROWTH);
    EXPECT_EQ(tol::winogradGrowthFor({NumericalNote::WINOGRAD}), tol::WINOGRAD_F43_GROWTH);
    EXPECT_FALSE(
        tol::winogradGrowthFor({NumericalNote::WINOGRAD, NumericalNote::WINOGRAD_TILE_13x13})
            .has_value());
}

TEST(TestConvFwdDynamicTolerance, WinogradErrorIsGrowthTimesOperandRoundingAndChannelSum)
{
    const std::vector<NumericalNote> f43
        = {NumericalNote::WINOGRAD, NumericalNote::WINOGRAD_TILE_6x6};
    const std::vector<NumericalNote> tile4
        = {NumericalNote::WINOGRAD, NumericalNote::WINOGRAD_TILE_4x4};
    const double u32 = std::ldexp(1.0, -24);
    const double share = tol::WINOGRAD_INTERNAL_MARGIN / conv::WINOGRAD_MARGIN;
    const double f43Internal = share * tol::WINOGRAD_F43_INTERNAL * u32;
    EXPECT_DOUBLE_EQ(tol::winogradErrorFor(f43, DataType::FLOAT, 16),
                     tol::WINOGRAD_F43_GROWTH * (u32 + 4.0 * u32) + f43Internal);
    EXPECT_DOUBLE_EQ(tol::winogradErrorFor(f43, DataType::BFLOAT16, 16),
                     tol::WINOGRAD_F43_GROWTH * (std::ldexp(1.0, -8) + 4.0 * u32) + f43Internal);
    EXPECT_DOUBLE_EQ(tol::winogradErrorFor(f43, DataType::HALF, 16),
                     tol::WINOGRAD_F43_GROWTH * (std::ldexp(1.0, -11) + 4.0 * u32) + f43Internal);
    EXPECT_DOUBLE_EQ(tol::winogradErrorFor(tile4, DataType::FLOAT, 1),
                     tol::WINOGRAD_F32_GROWTH * 2.0 * u32
                         + share * tol::WINOGRAD_TILE4_INTERNAL * u32);
    EXPECT_EQ(tol::winogradErrorFor({}, DataType::FLOAT, 16), 0.0);
    EXPECT_EQ(tol::winogradErrorFor(f43, DataType::FLOAT, std::nullopt), 0.0);
    EXPECT_EQ(tol::winogradErrorFor(f43, DataType::DOUBLE, 16), 0.0);
}

TEST(TestConvFwdDynamicTolerance, WinogradChannelsAreAGroupsReductionChannelsTimesThePhases)
{
    flatbuffers::FlatBufferBuilder b;
    const GraphSpec spec; // x [2, 16, 8, 8], w [32, 8, 3, 3]: 2 groups of 8 input channels
    const auto fwd = buildGraph(b, spec);
    EXPECT_EQ(tol::winogradChannels(fwd, OUT_UID), 8);

    // dx of 2 groups: K / G = 32 / 2; at stride 2 the four phase sub-filters.
    const auto dx = buildBwdGraph(BwdKind::DATA, {2, 8, 16, 16}, {32, 4, 3, 3}, {2, 32, 16, 16});
    const fb::GraphWrapper dxGraph(dx.GetBufferPointer(), dx.GetSize());
    EXPECT_EQ(tol::winogradChannels(dxGraph, X_UID), 16);
    EXPECT_FALSE(tol::winogradChannels(dxGraph, Y_UID).has_value());
    const auto dx2 = buildBwdGraph(BwdKind::DATA, {2, 8, 16, 16}, {32, 4, 3, 3}, {2, 32, 8, 8}, 2);
    const fb::GraphWrapper dx2Graph(dx2.GetBufferPointer(), dx2.GetSize());
    EXPECT_EQ(tol::winogradChannels(dx2Graph, X_UID), 64);

    const auto dw = buildBwdGraph(BwdKind::WEIGHTS, {2, 4, 16, 16}, {32, 4, 3, 3}, {2, 32, 16, 16});
    const fb::GraphWrapper dwGraph(dw.GetBufferPointer(), dw.GetSize());
    EXPECT_FALSE(tol::winogradChannels(dwGraph, W_UID).has_value()) << "backward weights";
}

TEST(TestConvFwdDynamicTolerance, WinogradTermGoesToAtolOnlyAndZeroIsBitForBit)
{
    const auto scale = uniformScale(576);
    const double sigma = std::sqrt(576.0 / 9.0);
    for(const auto type : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
    {
        const auto plain = *tol::convOutputTolerance(scale, type);
        const auto zero = winogradTolerance(scale, type, 0.0);
        EXPECT_EQ(plain.atol, zero.atol);
        EXPECT_EQ(plain.rtol, zero.rtol);
        const auto wino = winogradTolerance(scale, type, 1e-3);
        EXPECT_DOUBLE_EQ(wino.atol - plain.atol, conv::WINOGRAD_MARGIN * 1e-3 * sigma);
        EXPECT_EQ(wino.rtol, plain.rtol);
    }
    for(const double bad :
        {-1e-6, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        conv::ConvToleranceCoefficients coefficients;
        coefficients.winogradError = bad;
        EXPECT_THROW(conv::calculateConvFpropOutputTolerance<float>(scale, coefficients),
                     std::invalid_argument);
    }
}

// The largest error over sigma of an emulation of the engines' transforms in their f32 operation
// order (operands rounded to the I/O type, f32 channel sums; default fill, about 10^4 outputs a
// case; tolerances.md), scaled by 1.29 to a few million outputs (the Gaussian tail): each is within
// the Winograd term with a headroom of at least 1.5, the term alone.
TEST(TestConvFwdDynamicTolerance, EmulatedWinogradWorstErrorsAreWithinTheTerm)
{
    struct Emulated
    {
        const char* form;
        NumericalNote tile;
        DataType type;
        int64_t channels;
        double maxOverSigma;
    };
    const auto t4 = NumericalNote::WINOGRAD_TILE_4x4;
    const auto t6 = NumericalNote::WINOGRAD_TILE_6x6;
    const std::vector<Emulated> emulated = {
        {"F(2,3)", t4, DataType::FLOAT, 8, 5.446e-7},
        {"F(2,3)", t4, DataType::FLOAT, 128, 1.501e-6},
        {"F(2,3)", t4, DataType::HALF, 32, 2.049e-3},
        {"F(2,3)", t4, DataType::BFLOAT16, 8, 1.916e-2},
        {"F(3,2)", t4, DataType::FLOAT, 32, 1.248e-6},
        {"F(3,2)", t4, DataType::HALF, 8, 2.574e-3},
        {"F(3,2)", t4, DataType::BFLOAT16, 8, 2.323e-2},
        {"F(4,3)", t6, DataType::FLOAT, 8, 9.700e-6},
        {"F(4,3)", t6, DataType::FLOAT, 128, 2.354e-5},
        {"F(4,3)", t6, DataType::HALF, 32, 3.161e-2},
        {"F(4,3)", t6, DataType::BFLOAT16, 8, 2.740e-1},
    };
    constexpr double MILLIONS_OF_OUTPUTS = 1.29;
    constexpr double HEADROOM = 1.5;
    for(const auto& e : emulated)
    {
        const double w
            = tol::winogradErrorFor({NumericalNote::WINOGRAD, e.tile}, e.type, e.channels);
        EXPECT_LE(HEADROOM * MILLIONS_OF_OUTPUTS * e.maxOverSigma, conv::WINOGRAD_MARGIN * w)
            << e.form << " channels " << e.channels;
    }
}

// The f32 F(2,3) element the Winograd engine missed by 1.18 times the float tolerance: whatever
// the channel count, the term at least half again the float atol on the same sigma.
TEST(TestConvFwdDynamicTolerance, TheWinogradTermWidensTheFloatAtolByHalfAtLeast)
{
    for(const int64_t c : {1, 4, 16, 64, 256, 1024, 4096})
    {
        const auto scale = uniformScale(static_cast<uint64_t>(9 * c));
        const auto plain = *tol::convOutputTolerance(scale, DataType::FLOAT);
        const auto wino = winogradTolerance(
            scale,
            DataType::FLOAT,
            tol::winogradErrorFor(
                {NumericalNote::WINOGRAD, NumericalNote::WINOGRAD_TILE_4x4}, DataType::FLOAT, c));
        EXPECT_GE(wino.atol, 1.5 * plain.atol) << "C " << c;
    }
}

// The backward-weights growths follow from the hip kernel provider's F(3,r) matrices (F(r,3)'s by
// duality, the jitkc port's k5.wrw): rows of G^T (dW taps), A (dy transform) and B^T (x transform).
TEST(TestConvFwdDynamicTolerance, WinogradWrwGrowthFollowsFromTheTransformMatrices)
{
    const double f32 = maxS({{1, 0.5, 0.5, 0}, {0, 0.5, -0.5, 0}, {0, 0.5, 0.5, 1}},
                            {{1, 0}, {1, 1}, {1, -1}, {0, -1}},
                            {{1, 0, -1, 0}, {0, 1, 1, 0}, {0, -1, 1, 0}, {0, 1, 0, -1}});
    const double f34 = maxS({{1, 1.0 / 3, -1.0 / 3, -16.0 / 15, 1.0 / 15, 0},
                             {0, 1.0 / 3, 1.0 / 3, -8.0 / 15, -2.0 / 15, 0},
                             {0, 1.0 / 3, -1.0 / 3, -4.0 / 15, 4.0 / 15, 1}},
                            {{1, 0, 0, 0},
                             {1, 1, 1, 1},
                             {1, -1, 1, -1},
                             {1, 0.5, 0.25, 0.125},
                             {1, -2, 4, -8},
                             {0, 0, 0, 1}},
                            {{1, -1.5, -2, 1.5, 1, 0},
                             {0, -1, 0.5, 2.5, 1, 0},
                             {0, 1, -2.5, 0.5, 1, 0},
                             {0, -2, -1, 2, 1, 0},
                             {0, 0.5, -1, -0.5, 1, 0},
                             {0, 1, -1.5, -2, 1.5, 1}});
    const double a = 2.0 / 9;
    const double f36 = maxS({{1, -a, -a, 1.0 / 90, 1.0 / 90, 32.0 / 45, 32.0 / 45, 0},
                             {0, -a, a, 1.0 / 45, -1.0 / 45, 16.0 / 45, -16.0 / 45, 0},
                             {0, -a, -a, 2.0 / 45, 2.0 / 45, 8.0 / 45, 8.0 / 45, 1}},
                            {{1, 0, 0, 0, 0, 0},
                             {1, 1, 1, 1, 1, 1},
                             {1, -1, 1, -1, 1, -1},
                             {1, 2, 4, 8, 16, 32},
                             {1, -2, 4, -8, 16, -32},
                             {1, 0.5, 0.25, 0.125, 0.0625, 0.03125},
                             {1, -0.5, 0.25, -0.125, 0.0625, -0.03125},
                             {0, 0, 0, 0, 0, 1}},
                            {{1, 0, -5.25, 0, 5.25, 0, -1, 0},
                             {0, 1, 1, -4.25, -4.25, 1, 1, 0},
                             {0, -1, 1, 4.25, -4.25, -1, 1, 0},
                             {0, 0.5, 0.25, -2.5, -1.25, 2, 1, 0},
                             {0, -0.5, 0.25, 2.5, -1.25, -2, 1, 0},
                             {0, 2, 4, -2.5, -5, 0.5, 1, 0},
                             {0, -2, 4, 2.5, -5, -0.5, 1, 0},
                             {0, -1, 0, 5.25, 0, -5.25, 0, 1}});
    EXPECT_NEAR(tol::WINOGRAD_WRW_F32.growth, tol::winogradGrowth(f32, 2.0), 1e-12);
    EXPECT_NEAR(tol::WINOGRAD_WRW_F34.growth, tol::winogradGrowth(f34, 4.0), 1e-12);
    EXPECT_NEAR(tol::WINOGRAD_WRW_F36.growth, tol::winogradGrowth(f36, 6.0), 1e-12);
    EXPECT_DOUBLE_EQ(tol::WINOGRAD_WRW_F32.growth, tol::WINOGRAD_F32_GROWTH);
}

// A dw output takes the backward-weights term: the smallest stated form on operands of the I/O
// type, or the largest on float operands, whichever is larger, over the tiles of each form.
TEST(TestConvFwdDynamicTolerance, WinogradWrwErrorIsTheSmallerTileOnIoOperandsOrTheLargerOnFloat)
{
    const double u32 = std::ldexp(1.0, -24);
    const double share = tol::WINOGRAD_INTERNAL_MARGIN / conv::WINOGRAD_MARGIN;
    const auto term = [&](const tol::WinogradWrwForm& form, double tiles, double uOperand) {
        return form.growth * (uOperand + std::sqrt(tiles) * u32) + share * form.internal * u32;
    };
    const std::vector<int64_t> dy = {2, 32, 16, 16}; // F(3,2): 2 * 8 * 8 tiles; F(3,4): 2 * 4 * 4
    const std::vector<NumericalNote> both = {NumericalNote::WINOGRAD,
                                             NumericalNote::WINOGRAD_TILE_4x4,
                                             NumericalNote::WINOGRAD_TILE_6x6};
    EXPECT_DOUBLE_EQ(tol::winogradWrwErrorFor(both, DataType::HALF, dy),
                     term(tol::WINOGRAD_WRW_F32, 128.0, std::ldexp(1.0, -11)));
    EXPECT_DOUBLE_EQ(tol::winogradWrwErrorFor(both, DataType::BFLOAT16, dy),
                     term(tol::WINOGRAD_WRW_F32, 128.0, std::ldexp(1.0, -8)));
    EXPECT_DOUBLE_EQ(tol::winogradWrwErrorFor(both, DataType::FLOAT, dy),
                     term(tol::WINOGRAD_WRW_F34, 32.0, u32));
    EXPECT_DOUBLE_EQ(
        tol::winogradWrwErrorFor(
            {NumericalNote::WINOGRAD, NumericalNote::WINOGRAD_TILE_4x4}, DataType::FLOAT, dy),
        term(tol::WINOGRAD_WRW_F32, 128.0, u32));
    // WINOGRAD alone: F(3,6), the largest modeled; ceil(16 / 6) = 3 tiles a side.
    EXPECT_DOUBLE_EQ(tol::winogradWrwErrorFor({NumericalNote::WINOGRAD}, DataType::HALF, dy),
                     term(tol::WINOGRAD_WRW_F36, 18.0, std::ldexp(1.0, -11)));
    EXPECT_EQ(tol::winogradWrwErrorFor({}, DataType::HALF, dy), 0.0);
    EXPECT_EQ(
        tol::winogradWrwErrorFor(
            {NumericalNote::WINOGRAD, NumericalNote::WINOGRAD_TILE_13x13}, DataType::HALF, dy),
        0.0);
    EXPECT_EQ(tol::winogradWrwErrorFor(both, DataType::HALF, std::nullopt), 0.0);
    EXPECT_EQ(tol::winogradWrwErrorFor(both, DataType::DOUBLE, dy), 0.0);

    // noteTermsFor gives it to the dw of a backward-weights graph, and the dx term to a dx.
    const auto dw = buildBwdGraph(BwdKind::WEIGHTS, {2, 4, 16, 16}, {32, 4, 3, 3}, {2, 32, 16, 16});
    const fb::GraphWrapper dwGraph(dw.GetBufferPointer(), dw.GetSize());
    EXPECT_EQ(tol::winogradWrwDy(dwGraph, W_UID), dy);
    EXPECT_FALSE(tol::winogradWrwDy(dwGraph, X_UID).has_value());
    EXPECT_EQ(tol::noteTermsFor(both, DataType::HALF, dwGraph, W_UID).winogradError,
              tol::winogradWrwErrorFor(both, DataType::HALF, dy));
    const auto dx = buildBwdGraph(BwdKind::DATA, {2, 8, 16, 16}, {32, 4, 3, 3}, {2, 32, 16, 16});
    const fb::GraphWrapper dxGraph(dx.GetBufferPointer(), dx.GetSize());
    EXPECT_FALSE(tol::winogradWrwDy(dxGraph, X_UID).has_value());
    EXPECT_EQ(tol::noteTermsFor(both, DataType::HALF, dxGraph, X_UID).winogradError,
              tol::winogradErrorFor(both, DataType::HALF, 16));
}

// The jitkc Winograd backward-weights engine's half misses on gfx1201 (WMMA, F(3,2) on half
// operands; tolerances.md): each need, in eps * sigma0 beyond the default, against the term's
// WINOGRAD_MARGIN * w with a headroom of at least 3.5.
TEST(TestConvFwdDynamicTolerance, TheWinogradWrwHalfMissesPassWithTheTerm)
{
    struct Miss
    {
        std::vector<int64_t> dy;
        double need;
    };
    const std::vector<Miss> misses = {{{1, 1, 14, 14}, 1.28},
                                      {{2, 16, 16, 16}, 1.40},
                                      {{2, 16, 14, 14}, 1.52},
                                      {{2, 16, 13, 11}, 1.67}};
    const std::vector<NumericalNote> notes = {NumericalNote::WINOGRAD,
                                              NumericalNote::WINOGRAD_TILE_4x4,
                                              NumericalNote::WINOGRAD_TILE_6x6};
    for(const auto& m : misses)
    {
        const double allowance = conv::WINOGRAD_MARGIN
                                 * tol::winogradWrwErrorFor(notes, DataType::HALF, m.dy)
                                 / std::ldexp(1.0, -10);
        EXPECT_GE(allowance, 3.5 * m.need) << m.dy[0] << "x" << m.dy[1];
    }
}

// ---------------------------------------------------------------------------
// FFT engines (NumericalNote::FFT) and the note classes together
// ---------------------------------------------------------------------------

TEST(TestConvFwdDynamicTolerance, FftErrorIsTheFftModelOnTheLargestTransform)
{
    const double u32 = std::ldexp(1.0, -24);
    flatbuffers::FlatBufferBuilder b;
    const GraphSpec spec; // x [2, 16, 8, 8]: 64 x 64 points
    const auto fwd = buildGraph(b, spec);
    EXPECT_EQ(tol::fftErrorFor({}, fwd), 0.0);
    EXPECT_EQ(tol::fftErrorFor({NumericalNote::WINOGRAD}, fwd), 0.0);
    EXPECT_DOUBLE_EQ(tol::fftErrorFor({NumericalNote::FFT}, fwd),
                     tol::FFT_ERROR_COEFFICIENT * 12.0 * u32);

    // A row (height 1, no padding along it): a 1-D transform of 64 points.
    const auto row = buildBwdGraph(BwdKind::DATA, {2, 4, 1, 32}, {8, 4, 1, 3}, {2, 8, 1, 32});
    const fb::GraphWrapper rowGraph(row.GetBufferPointer(), row.GetSize());
    EXPECT_DOUBLE_EQ(tol::fftErrorFor({NumericalNote::FFT}, rowGraph),
                     tol::FFT_ERROR_COEFFICIENT * 6.0 * u32);
    const auto dw = buildBwdGraph(BwdKind::WEIGHTS, {2, 4, 16, 16}, {32, 4, 3, 3}, {2, 32, 16, 16});
    const fb::GraphWrapper dwGraph(dw.GetBufferPointer(), dw.GetSize());
    EXPECT_DOUBLE_EQ(tol::fftErrorFor({NumericalNote::FFT}, dwGraph),
                     tol::FFT_ERROR_COEFFICIENT * 12.0 * u32);
}

// Each note selects its own class and nothing else; no note leaves every term 0.
TEST(TestConvFwdDynamicTolerance, EachNoteClassSetsOnlyItsOwnTerm)
{
    const auto dx = buildBwdGraph(BwdKind::DATA, {2, 8, 16, 16}, {32, 4, 3, 3}, {2, 32, 16, 16});
    const fb::GraphWrapper g(dx.GetBufferPointer(), dx.GetSize());
    const auto none = tol::noteTermsFor({}, DataType::FLOAT, g, X_UID);
    EXPECT_EQ(none.productRelativeError, 0.0);
    EXPECT_EQ(none.winogradError, 0.0);
    EXPECT_EQ(none.fftError, 0.0);
    EXPECT_FALSE(none.onSigma());

    const auto fft = tol::noteTermsFor({NumericalNote::FFT}, DataType::FLOAT, g, X_UID);
    EXPECT_GT(fft.fftError, 0.0);
    EXPECT_FALSE(fft.onSigma());

    const auto wino = tol::noteTermsFor(
        {NumericalNote::WINOGRAD, NumericalNote::WINOGRAD_TILE_4x4}, DataType::HALF, g, X_UID);
    EXPECT_EQ(wino.winogradError,
              tol::winogradErrorFor(
                  {NumericalNote::WINOGRAD, NumericalNote::WINOGRAD_TILE_4x4}, DataType::HALF, 16));
    EXPECT_EQ(wino.fftError, 0.0);
    EXPECT_EQ(wino.productRelativeError, 0.0);
    EXPECT_TRUE(wino.onSigma());

    const auto tf32 = tol::noteTermsFor({NumericalNote::TENSOR_CORE}, DataType::FLOAT, g, X_UID);
    EXPECT_EQ(tf32.productRelativeError, tol::TF32_PRODUCT_ERROR);
    EXPECT_TRUE(tf32.onSigma());
    EXPECT_EQ(tf32.winogradError, 0.0);
    EXPECT_EQ(tf32.fftError, 0.0);
}

// The FFT engine's float forward misses with the admission floor off: up to 1e-6 against an atol
// of 7.2e-7 on outputs up to 0.98. With the FFT term on that largest magnitude each passes.
TEST(TestConvFwdDynamicTolerance, TheFftEnginesFloatMissesPassWithTheFftTerm)
{
    flatbuffers::FlatBufferBuilder b;
    const GraphSpec spec;
    const auto fwd = buildGraph(b, spec);
    constexpr double ATOL = 7.2e-7;
    constexpr double MAX_REF = 0.98;
    const double term = tol::fftErrorFor({NumericalNote::FFT}, fwd) * MAX_REF;
    for(const double diff : {7.6e-7, 1e-6})
    {
        EXPECT_GT(diff, ATOL);
        EXPECT_LE(diff, ATOL + term);
    }
}

// The F(4,3) f32 depthwise elements past the Winograd term without the transforms' internal rounding on
// gfx90a: the jitkc Winograd engine (jitkc:conv_winograd_fwd_f43) built without contraction, and the HIP
// original on the same inputs. One channel a group, 3x3 filter (K = 9), default fill, so sigma = 1. Each
// fails the term without the internal rounding (atol 2.52e-5), passes with it, and fails again moved three
// times as far off.
TEST(TestConvFwdDynamicTolerance, TheF43DepthwiseWorstElementsPassWithTheInternalRounding)
{
    struct Observed
    {
        double reference;
        double result;
    };
    const std::vector<Observed> observed
        = {// the port, uncontracted (the last two the original too)
           {3.415326e-01, 3.415656e-01},
           {-5.079636e-03, -5.109310e-03},
           {7.869383e-01, 7.869655e-01},
           {4.297596e-01, 4.297336e-01},
           // the HIP original
           {3.415326e-01, 3.415585e-01},
           {-5.079636e-03, -5.106926e-03}};
    const std::vector<NumericalNote> f43
        = {NumericalNote::WINOGRAD, NumericalNote::WINOGRAD_TILE_6x6};
    const auto scale = uniformScale(9);
    const double u32 = std::ldexp(1.0, -24);
    const double without = tol::WINOGRAD_F43_GROWTH * 2.0 * u32;
    const auto old = winogradTolerance(scale, DataType::FLOAT, without);
    const auto now
        = winogradTolerance(scale, DataType::FLOAT, tol::winogradErrorFor(f43, DataType::FLOAT, 1));
    for(const auto& o : observed)
    {
        EXPECT_FALSE(graded(old, o.reference, o.result)) << o.reference << ": failed, as it did";
        EXPECT_TRUE(graded(now, o.reference, o.result)) << o.reference;
        const double far = o.reference + 3.0 * (o.result - o.reference);
        EXPECT_FALSE(graded(now, o.reference, far)) << o.reference << ": three times as far off";
    }
}

// A plan without WINOGRAD gets no Winograd term at all, internal rounding included: its tolerance is the
// float one bit for bit.
TEST(TestConvFwdDynamicTolerance, NonWinogradPlansGetNoInternalRoundingTerm)
{
    for(const auto& notes :
        std::vector<std::vector<NumericalNote>>{{},
                                                {NumericalNote::TENSOR_CORE},
                                                {NumericalNote::DOWN_CONVERT_INPUTS},
                                                {NumericalNote::FFT},
                                                {NumericalNote::WINOGRAD_TILE_6x6}})
    {
        EXPECT_EQ(tol::winogradErrorFor(notes, DataType::FLOAT, 1), 0.0);
        const auto scale = uniformScale(9);
        const auto plain = *tol::convOutputTolerance(scale, DataType::FLOAT);
        const auto wino = winogradTolerance(
            scale, DataType::FLOAT, tol::winogradErrorFor(notes, DataType::FLOAT, 1));
        EXPECT_EQ(plain.atol, wino.atol);
        EXPECT_EQ(plain.rtol, wino.rtol);
    }
}
