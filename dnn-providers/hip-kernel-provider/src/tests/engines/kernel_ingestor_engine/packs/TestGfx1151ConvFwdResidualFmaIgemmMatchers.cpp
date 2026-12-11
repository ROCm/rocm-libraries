// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>

#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvFwdResidualFmaIgemmLaunchValues.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGfx1151ConvFwdResidualFmaIgemmMatchers.cpp
 * @brief Host-only checks of `hipkernel:Gfx1151ConvFwdResidualFmaIgemm`: the convolution
 *        graphs ending in a residual ADD its matcher accepts and refuses, the tokens it binds,
 *        the one kernel its kernel matcher admits per graph, and its saved launch values. The
 *        device cases are IntegrationGpuGfx1151ConvFwdResidualFmaIgemm.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using hip_kernel_provider::kernel_ingestor_engine::gfx1151_conv::Activation;
using hip_kernel_provider::kernel_ingestor_engine::gfx1151_conv::ActivationMode;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::SavedLaunchInputs;
using hipdnn_plugin_sdk::ingestor::tryGetBoundInt;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

constexpr PackSymbols GFX1151_CONV_FWD_RESIDUAL_FMA_IGEMM{
    "hipkernel:Gfx1151ConvFwdResidualFmaIgemm",
    "hipkernel.gfx1151_conv_fwd_residual_fma_igemm.graph_match",
    "",
    "hipkernel.gfx1151_conv_fwd_residual_fma_igemm.kernel_match",
    "hipkernel.gfx1151_conv_fwd_residual_fma_igemm.score",
    "hipkernel.gfx1151_conv_fwd_residual_fma_igemm.dispatch",
    "conv_fwd_residual.x.uid",
    "conv_fwd_residual.w.uid",
    "conv_fwd_residual.y.uid"};

constexpr int64_t X_UID = 1;
constexpr int64_t W_UID = 2;
constexpr int64_t B_UID = 3;
constexpr int64_t R_UID = 4;
constexpr int64_t R2_UID = 5;
constexpr int64_t Y_UID = 6;
// Intermediates: the convolution output, then one per step but the last.
constexpr int64_t CONV_OUT_UID = 10;
// The output of a second reader of the first step's output.
constexpr int64_t EXTRA_UID = 30;

/// One pointwise step after the convolution.
enum class Step
{
    BIAS,
    RESIDUAL,
    ACTIVATION,
};

/// One conv + residual graph. Spatial vectors have one entry per spatial dimension, outermost
/// first. The defaults are a 2-D NCHW fp32 conv followed by ADD(bias), ADD(residual) and a ReLU,
/// with fp32 intermediates and a residual of the output's shape, which the engine serves.
struct GraphSpec
{
    data_objects::DataType dtype = data_objects::DataType::FLOAT;
    bool channelsLast = false;
    int64_t n = 2;
    int64_t c = 8;
    int64_t k = 32;
    int64_t groups = 1;
    std::vector<int64_t> in{9, 11};
    std::vector<int64_t> filter{3, 3};
    std::vector<int64_t> prePad{1, 1};
    std::vector<int64_t> postPad{1, 1};
    std::vector<int64_t> stride{1, 1};
    std::vector<int64_t> dilation{1, 1};

    std::vector<Step> steps{Step::BIAS, Step::RESIDUAL, Step::ACTIVATION};
    data_objects::DataType convCompute = data_objects::DataType::FLOAT;
    data_objects::DataType activationCompute = data_objects::DataType::FLOAT;
    data_objects::PointwiseMode activation = data_objects::PointwiseMode::RELU_FWD;
    data_objects::PointwiseMode addMode = data_objects::PointwiseMode::ADD;
    /// ADD(operand, previous) rather than ADD(previous, operand).
    bool operandFirst = false;
    /// The dtype of the intermediates; FLOAT unless set.
    std::optional<data_objects::DataType> intermediateDtype;
    /// The intermediate also stored: 0 the convolution output, i the output of the i-th step.
    std::optional<size_t> storedIntermediate;
    /// A second node reads the first step's output.
    bool extraReader = false;
    std::optional<std::vector<int64_t>> residualDims;
    std::optional<data_objects::DataType> residualDtype;
    bool residualOtherLayout = false;
    bool residualVirtual = false;
    /// The residual has the output's dims but a batch stride twice the packed one.
    bool residualNotPacked = false;
    bool overrideShapes = false;
};

/// Strides of @p dims (NC-spatial order) packed channels-first or channels-last.
std::vector<int64_t> packedStrides(const std::vector<int64_t>& dims, bool channelsLast)
{
    std::vector<int64_t> strides(dims.size(), 1);
    if(!channelsLast)
    {
        for(size_t i = dims.size() - 1; i-- > 0;)
        {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        return strides;
    }
    int64_t expected = dims[1];
    for(size_t i = dims.size(); i-- > 2;)
    {
        strides[i] = expected;
        expected *= dims[i];
    }
    strides[0] = expected;
    return strides;
}

std::vector<int64_t> outputDims(const GraphSpec& spec)
{
    std::vector<int64_t> dims{spec.n, spec.k};
    for(size_t i = 0; i < spec.in.size(); ++i)
    {
        dims.push_back((spec.in[i] + spec.prePad[i] + spec.postPad[i]
                        - spec.dilation[i] * (spec.filter[i] - 1) - 1)
                           / spec.stride[i]
                       + 1);
    }
    return dims;
}

flatbuffers::FlatBufferBuilder buildGraph(const GraphSpec& spec)
{
    std::vector<int64_t> xDims{spec.n, spec.c};
    xDims.insert(xDims.end(), spec.in.begin(), spec.in.end());
    std::vector<int64_t> wDims{spec.k, spec.c / spec.groups};
    wDims.insert(wDims.end(), spec.filter.begin(), spec.filter.end());
    const auto yDims = outputDims(spec);
    std::vector<int64_t> bDims(yDims.size(), 1);
    bDims[1] = spec.k;
    const auto rDims = spec.residualDims.value_or(yDims);

    const auto xStrides = packedStrides(xDims, spec.channelsLast);
    const auto wStrides = packedStrides(wDims, spec.channelsLast);
    const auto yStrides = packedStrides(yDims, spec.channelsLast);
    const auto bStrides = packedStrides(bDims, spec.channelsLast);
    auto rStrides = packedStrides(rDims, spec.channelsLast != spec.residualOtherLayout);
    if(spec.residualNotPacked)
    {
        rStrides[0] *= 2;
    }
    const auto intermediate = spec.intermediateDtype.value_or(data_objects::DataType::FLOAT);
    const auto rDtype = spec.residualDtype.value_or(spec.dtype);

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, X_UID, nullptr, spec.dtype, &xStrides, &xDims));
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, W_UID, nullptr, spec.dtype, &wStrides, &wDims));
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, B_UID, nullptr, spec.dtype, &bStrides, &bDims));
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, R_UID, nullptr, rDtype, &rStrides, &rDims, spec.residualVirtual));
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, R2_UID, nullptr, rDtype, &rStrides, &rDims));
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, Y_UID, nullptr, spec.dtype, &yStrides, &yDims));
    for(size_t i = 0; i < spec.steps.size(); ++i)
    {
        const bool stored = spec.storedIntermediate == i;
        tensors.push_back(
            data_objects::CreateTensorAttributesDirect(builder,
                                                       CONV_OUT_UID + static_cast<int64_t>(i),
                                                       nullptr,
                                                       stored ? spec.dtype : intermediate,
                                                       &yStrides,
                                                       &yDims,
                                                       !stored));
    }
    if(spec.extraReader)
    {
        tensors.push_back(data_objects::CreateTensorAttributesDirect(
            builder, EXTRA_UID, nullptr, spec.dtype, &yStrides, &yDims));
    }

    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    const auto conv = data_objects::CreateConvolutionFwdAttributesDirect(
        builder,
        X_UID,
        W_UID,
        CONV_OUT_UID,
        &spec.prePad,
        &spec.postPad,
        &spec.stride,
        &spec.dilation,
        data_objects::ConvMode::CROSS_CORRELATION);
    nodes.push_back(
        data_objects::CreateNodeDirect(builder,
                                       "conv_fwd",
                                       spec.convCompute,
                                       data_objects::NodeAttributes::ConvolutionFwdAttributes,
                                       conv.Union()));
    bool firstResidual = true;
    for(size_t i = 0; i < spec.steps.size(); ++i)
    {
        const int64_t in = CONV_OUT_UID + static_cast<int64_t>(i);
        const int64_t out = i + 1 == spec.steps.size() ? Y_UID : in + 1;
        data_objects::PointwiseAttributesBuilder attributes(builder);
        data_objects::DataType compute = data_objects::DataType::FLOAT;
        if(spec.steps[i] == Step::ACTIVATION)
        {
            attributes.add_operation(spec.activation);
            attributes.add_in_0_tensor_uid(in);
            compute = spec.activationCompute;
        }
        else
        {
            int64_t operand = B_UID;
            if(spec.steps[i] == Step::RESIDUAL)
            {
                operand = firstResidual ? R_UID : R2_UID;
                firstResidual = false;
            }
            attributes.add_operation(spec.addMode);
            attributes.add_in_0_tensor_uid(spec.operandFirst ? operand : in);
            attributes.add_in_1_tensor_uid(spec.operandFirst ? in : operand);
        }
        attributes.add_out_0_tensor_uid(out);
        const auto node = attributes.Finish();
        nodes.push_back(
            data_objects::CreateNodeDirect(builder,
                                           ("pointwise" + std::to_string(i)).c_str(),
                                           compute,
                                           data_objects::NodeAttributes::PointwiseAttributes,
                                           node.Union()));
    }
    if(spec.extraReader)
    {
        data_objects::PointwiseAttributesBuilder attributes(builder);
        attributes.add_operation(data_objects::PointwiseMode::RELU_FWD);
        attributes.add_in_0_tensor_uid(CONV_OUT_UID + 1);
        attributes.add_out_0_tensor_uid(EXTRA_UID);
        const auto node = attributes.Finish();
        nodes.push_back(
            data_objects::CreateNodeDirect(builder,
                                           "extra_reader",
                                           data_objects::DataType::FLOAT,
                                           data_objects::NodeAttributes::PointwiseAttributes,
                                           node.Union()));
    }

    const auto name = builder.CreateString("gfx1151_conv_fwd_residual_fma_igemm_test");
    const auto tensorsVector = builder.CreateVector(tensors);
    const auto nodesVector = builder.CreateVector(nodes);
    data_objects::GraphBuilder graphBuilder(builder);
    graphBuilder.add_name(name);
    graphBuilder.add_tensors(tensorsVector);
    graphBuilder.add_nodes(nodesVector);
    graphBuilder.add_is_override_shape_enabled(spec.overrideShapes);
    builder.Finish(graphBuilder.Finish());
    return builder;
}

bool matches(const GraphSpec& spec)
{
    const GraphFixture fixture(buildGraph(spec));
    return matchesGraph(GFX1151_CONV_FWD_RESIDUAL_FMA_IGEMM, fixture.context()).has_value();
}

GraphSpec withSteps(std::vector<Step> steps, GraphSpec spec = {})
{
    spec.steps = std::move(steps);
    return spec;
}

/// A 3-D variant of @p spec: depth 4 in front, a 3x3x3 filter, unit depth stride, dilation
/// and padding 1.
GraphSpec threeD(GraphSpec spec)
{
    spec.in.insert(spec.in.begin(), 4);
    spec.filter.insert(spec.filter.begin(), 3);
    spec.prePad.insert(spec.prePad.begin(), 1);
    spec.postPad.insert(spec.postPad.begin(), 1);
    spec.stride.insert(spec.stride.begin(), 1);
    spec.dilation.insert(spec.dilation.begin(), 1);
    return spec;
}

KernelDefinition fmaKernel(const std::string& dtype, bool channelsLast, int64_t tileN)
{
    KernelDefinition kernel;
    kernel.metadata
        = {{"dtype", dtype}, {"channels_last", int64_t{channelsLast ? 1 : 0}}, {"tile_n", tileN}};
    return kernel;
}

/// The test device with @p multiprocessors.
hipdnn_plugin_sdk::ingestor::DeviceProperties deviceOf(int multiprocessors)
{
    auto properties = testDeviceProperties();
    properties.multiProcessorCount = multiprocessors;
    return properties;
}

/// Whether the kernel matcher admits @p kernel for @p spec on a device of
/// @p multiprocessors, 0 for a count that is not resolved.
bool admits(const GraphSpec& spec, const KernelDefinition& kernel, int multiprocessors = 0)
{
    const GraphFixture fixture(buildGraph(spec), deviceOf(multiprocessors));
    return matchesKernel(GFX1151_CONV_FWD_RESIDUAL_FMA_IGEMM, fixture.context(), kernel);
}

// ---------------------------------------------------------------------------
// Graph matcher
// ---------------------------------------------------------------------------

TEST(TestGfx1151ConvFwdResidualFmaIgemmGraphMatcher, AcceptsEveryChain)
{
    using S = Step;
    for(const auto& steps : std::vector<std::vector<Step>>{{S::RESIDUAL},
                                                           {S::BIAS, S::RESIDUAL},
                                                           {S::RESIDUAL, S::ACTIVATION},
                                                           {S::BIAS, S::RESIDUAL, S::ACTIVATION},
                                                           {S::ACTIVATION, S::RESIDUAL},
                                                           {S::BIAS, S::ACTIVATION, S::RESIDUAL}})
    {
        EXPECT_TRUE(matches(withSteps(steps))) << steps.size() << " steps";
        GraphSpec operandFirst = withSteps(steps);
        operandFirst.operandFirst = true;
        EXPECT_TRUE(matches(operandFirst)) << steps.size() << " steps, operands first";
    }
}

TEST(TestGfx1151ConvFwdResidualFmaIgemmGraphMatcher, AcceptsEveryServedShape)
{
    GraphSpec nhwc;
    nhwc.channelsLast = true;
    GraphSpec grouped;
    grouped.c = 32;
    grouped.k = 64;
    grouped.groups = 2;
    GraphSpec half;
    half.dtype = data_objects::DataType::HALF;
    GraphSpec halfIntermediates = half;
    halfIntermediates.intermediateDtype = data_objects::DataType::HALF;
    GraphSpec bfloat;
    bfloat.dtype = data_objects::DataType::BFLOAT16;
    GraphSpec geluTanh = withSteps({Step::ACTIVATION, Step::RESIDUAL});
    geluTanh.activation = data_objects::PointwiseMode::GELU_APPROX_TANH_FWD;
    GraphSpec elu;
    elu.activation = data_objects::PointwiseMode::ELU_FWD;
    GraphSpec gelu;
    gelu.activation = data_objects::PointwiseMode::GELU_FWD;

    EXPECT_TRUE(matches(nhwc));
    EXPECT_TRUE(matches(grouped));
    EXPECT_TRUE(matches(half));
    EXPECT_TRUE(matches(halfIntermediates)) << "intermediates in the data dtype";
    EXPECT_TRUE(matches(bfloat));
    EXPECT_TRUE(matches(geluTanh));
    EXPECT_TRUE(matches(elu));
    EXPECT_TRUE(matches(gelu));
    EXPECT_TRUE(matches(threeD(GraphSpec{})));
    EXPECT_TRUE(matches(threeD(nhwc)));
}

TEST(TestGfx1151ConvFwdResidualFmaIgemmGraphMatcher, RefusesWhatItCannotServe)
{
    EXPECT_FALSE(matches(withSteps({Step::BIAS, Step::ACTIVATION}))) << "no residual";

    GraphSpec overrideShapes;
    overrideShapes.overrideShapes = true;
    EXPECT_FALSE(matches(overrideShapes)) << "override shapes";

    GraphSpec unserved;
    unserved.activation = data_objects::PointwiseMode::EXP;
    EXPECT_FALSE(matches(unserved)) << "a pointwise mode the kernels do not apply";

    EXPECT_FALSE(matches(withSteps({}))) << "the conv node alone";
    EXPECT_FALSE(matches(withSteps({Step::RESIDUAL, Step::BIAS}))) << "a bias after the residual";
    EXPECT_FALSE(matches(withSteps({Step::RESIDUAL, Step::ACTIVATION, Step::RESIDUAL})))
        << "two residuals";
    EXPECT_FALSE(matches(withSteps({Step::ACTIVATION, Step::RESIDUAL, Step::ACTIVATION})))
        << "two activations";

    GraphSpec broadcast = withSteps({Step::RESIDUAL});
    broadcast.residualDims = std::vector<int64_t>{2, 32, 1, 1};
    EXPECT_FALSE(matches(broadcast)) << "a residual of another shape";

    GraphSpec otherLayout;
    otherLayout.residualOtherLayout = true;
    EXPECT_FALSE(matches(otherLayout)) << "a residual of another layout";

    GraphSpec notPacked;
    notPacked.residualNotPacked = true;
    EXPECT_FALSE(matches(notPacked)) << "a residual of the output's dims but other strides";

    GraphSpec otherDtype;
    otherDtype.residualDtype = data_objects::DataType::HALF;
    EXPECT_FALSE(matches(otherDtype)) << "a residual of another dtype";

    GraphSpec virtualResidual;
    virtualResidual.residualVirtual = true;
    EXPECT_FALSE(matches(virtualResidual)) << "a virtual residual";

    // The default chain: conv -> ADD(bias) -> ADD(residual) -> ReLU.
    for(size_t i = 0; i < 3; ++i)
    {
        GraphSpec stored;
        stored.storedIntermediate = i;
        EXPECT_FALSE(matches(stored)) << "stored intermediate " << i;
    }

    GraphSpec extraReader;
    extraReader.extraReader = true;
    EXPECT_FALSE(matches(extraReader)) << "an intermediate read by another node too";

    GraphSpec mul;
    mul.addMode = data_objects::PointwiseMode::MUL;
    EXPECT_FALSE(matches(mul)) << "MUL instead of ADD";

    GraphSpec halfCompute;
    halfCompute.convCompute = data_objects::DataType::HALF;
    EXPECT_FALSE(matches(halfCompute)) << "half convolution compute type";

    GraphSpec halfActivation;
    halfActivation.activationCompute = data_objects::DataType::HALF;
    EXPECT_FALSE(matches(halfActivation)) << "half activation compute type";

    GraphSpec exp;
    exp.activation = data_objects::PointwiseMode::EXP;
    EXPECT_FALSE(matches(exp)) << "an activation the kernel does not apply";

    GraphSpec depthwise;
    depthwise.groups = 8;
    depthwise.k = 8;
    EXPECT_FALSE(matches(depthwise)) << "depthwise";
}

TEST(TestGfx1151ConvFwdResidualFmaIgemmBinding, BindsTheOperandsTheBiasTheResidualAndTheFlops)
{
    const GraphFixture fixture(buildGraph(GraphSpec{}));
    const auto bound = matchesGraph(GFX1151_CONV_FWD_RESIDUAL_FMA_IGEMM, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tryGetBoundInt(*bound, GFX1151_CONV_FWD_RESIDUAL_FMA_IGEMM.inputAToken), X_UID);
    EXPECT_EQ(tryGetBoundInt(*bound, GFX1151_CONV_FWD_RESIDUAL_FMA_IGEMM.inputBToken), W_UID);
    EXPECT_EQ(tryGetBoundInt(*bound, GFX1151_CONV_FWD_RESIDUAL_FMA_IGEMM.outputToken), Y_UID);
    EXPECT_EQ(tryGetBoundInt(*bound, "conv_fwd_residual.b.uid"), B_UID);
    EXPECT_EQ(tryGetBoundInt(*bound, "conv_fwd_residual.r.uid"), R_UID);
    // 2 x N x K x (H x W out) x (C / groups) x taps; padding 1 keeps the output size.
    EXPECT_EQ(tryGetBoundInt(*bound, "conv_fwd_residual.flops"),
              int64_t{2} * 2 * 32 * 9 * 11 * 8 * 9);

    const GraphFixture noBias(buildGraph(withSteps({Step::ACTIVATION, Step::RESIDUAL})));
    const auto boundNoBias = matchesGraph(GFX1151_CONV_FWD_RESIDUAL_FMA_IGEMM, noBias.context());
    ASSERT_TRUE(boundNoBias.has_value());
    EXPECT_FALSE(tryGetBoundInt(*boundNoBias, "conv_fwd_residual.b.uid").has_value());
    EXPECT_EQ(tryGetBoundInt(*boundNoBias, "conv_fwd_residual.r.uid"), R_UID);
}

// ---------------------------------------------------------------------------
// Kernel matcher
// ---------------------------------------------------------------------------

TEST(TestGfx1151ConvFwdResidualFmaIgemmKernelMatcher, AdmitsOnlyTheGraphsDtypeLayoutAndTile)
{
    const GraphSpec spec; // fp32, channels-first, 32 output channels: tile 32.

    EXPECT_TRUE(admits(spec, fmaKernel("FLOAT", false, 32)));
    EXPECT_FALSE(admits(spec, fmaKernel("HALF", false, 32)));
    EXPECT_FALSE(admits(spec, fmaKernel("FLOAT", true, 32)));
    EXPECT_FALSE(admits(spec, fmaKernel("FLOAT", false, 64)));

    GraphSpec nhwcHalf;
    nhwcHalf.channelsLast = true;
    nhwcHalf.dtype = data_objects::DataType::HALF;
    nhwcHalf.k = 100;
    nhwcHalf.n = 16; // 13 output tiles: tiles 32 and 64 take more workgroups than 20.
    EXPECT_TRUE(admits(nhwcHalf, fmaKernel("HALF", true, 128), 20));
    EXPECT_FALSE(admits(nhwcHalf, fmaKernel("HALF", true, 64), 20));

    // One output tile takes 4 workgroups of tile 32, which a device of 20 multiprocessors
    // narrows to. A count that is not resolved leaves the tile that holds the channels.
    nhwcHalf.n = 1;
    EXPECT_TRUE(admits(nhwcHalf, fmaKernel("HALF", true, 32), 20));
    EXPECT_FALSE(admits(nhwcHalf, fmaKernel("HALF", true, 128), 20));
    EXPECT_TRUE(admits(nhwcHalf, fmaKernel("HALF", true, 128)));
    EXPECT_FALSE(admits(nhwcHalf, fmaKernel("HALF", true, 32)));

    EXPECT_FALSE(admits(withSteps({Step::BIAS, Step::ACTIVATION}), fmaKernel("FLOAT", false, 32)))
        << "a graph the graph matcher refuses";
}

// ---------------------------------------------------------------------------
// Saved launch values
// ---------------------------------------------------------------------------

/// A problem whose every field differs, so a value read into the wrong field shows.
hip_kernel_provider::kernel_ingestor_engine::gfx1151_conv::ConvProblem distinctProblem()
{
    hip_kernel_provider::kernel_ingestor_engine::gfx1151_conv::ConvProblem problem;
    problem.n = 3;
    problem.c = 12;
    problem.k = 40;
    problem.groups = 4;
    problem.in = {5, 17, 19};
    problem.filter = {3, 5, 7};
    problem.out = {2, 9, 10};
    problem.pad = {1, 2, 3};
    problem.stride = {2, 2, 2};
    problem.dilation = {1, 2, 3};
    return problem;
}

/// A clamped leaky ReLU whose three parameters differ.
Activation distinctActivation()
{
    return Activation{ActivationMode::RELU, 0.25F, 6.0F, 0.125F};
}

Gfx1151ConvFwdResidualFmaIgemmBinding distinctBinding()
{
    Gfx1151ConvFwdResidualFmaIgemmBinding binding;
    binding.x = 21;
    binding.w = 22;
    binding.b = 24;
    binding.r = 25;
    binding.y = 23;
    return binding;
}

SavedLaunchInputs savedValid(bool residualAfterActivation = true,
                             const Gfx1151ConvFwdResidualFmaIgemmBinding& binding
                             = distinctBinding())
{
    return SavedLaunchInputs{
        std::string(GFX1151_CONV_FWD_RESIDUAL_FMA_IGEMM_DISPATCH_SYMBOL_V1),
        gfx1151ConvFwdResidualFmaIgemmLaunchValues(
            binding, distinctProblem(), 32, distinctActivation(), residualAfterActivation)};
}

TEST(TestGfx1151ConvFwdResidualFmaIgemmLaunchValues, RoundTripThroughTheirValues)
{
    const auto read = readGfx1151ConvFwdResidualFmaIgemmLaunchInputs(savedValid());
    const auto expected = distinctProblem();

    EXPECT_EQ(read.binding.x, 21);
    EXPECT_EQ(read.binding.w, 22);
    EXPECT_EQ(read.binding.b, 24);
    EXPECT_EQ(read.binding.r, 25);
    EXPECT_EQ(read.binding.y, 23);
    EXPECT_EQ(read.problem.n, expected.n);
    EXPECT_EQ(read.problem.c, expected.c);
    EXPECT_EQ(read.problem.k, expected.k);
    EXPECT_EQ(read.problem.groups, expected.groups);
    EXPECT_EQ(read.problem.in, expected.in);
    EXPECT_EQ(read.problem.filter, expected.filter);
    EXPECT_EQ(read.problem.out, expected.out);
    EXPECT_EQ(read.problem.pad, expected.pad);
    EXPECT_EQ(read.problem.stride, expected.stride);
    EXPECT_EQ(read.problem.dilation, expected.dilation);
    EXPECT_EQ(read.tileN, 32);
    EXPECT_EQ(read.activation.mode, ActivationMode::RELU);
    EXPECT_EQ(read.activation.p0, 0.25F);
    EXPECT_EQ(read.activation.p1, 6.0F);
    EXPECT_EQ(read.activation.p2, 0.125F);
    EXPECT_TRUE(read.residualAfterActivation);

    EXPECT_FALSE(
        readGfx1151ConvFwdResidualFmaIgemmLaunchInputs(savedValid(false)).residualAfterActivation);
}

TEST(TestGfx1151ConvFwdResidualFmaIgemmLaunchValues, RoundTripWithoutABias)
{
    auto binding = distinctBinding();
    binding.b.reset();
    const auto saved = savedValid(true, binding);
    EXPECT_EQ(saved.values.count("b.uid"), 0U);
    EXPECT_EQ(saved.values.size(), 32U);

    const auto read = readGfx1151ConvFwdResidualFmaIgemmLaunchInputs(saved);
    EXPECT_FALSE(read.binding.b.has_value());
    EXPECT_EQ(read.binding.r, 25);
}

// A saved launch is read with the tile it was saved with: the device it is restored on
// does not choose another.
TEST(TestGfx1151ConvFwdResidualFmaIgemmLaunchValues, KeepTheSavedTile)
{
    for(const int64_t tile : {32, 64, 128})
    {
        const SavedLaunchInputs saved{
            std::string(GFX1151_CONV_FWD_RESIDUAL_FMA_IGEMM_DISPATCH_SYMBOL_V1),
            gfx1151ConvFwdResidualFmaIgemmLaunchValues(
                distinctBinding(), distinctProblem(), tile, distinctActivation(), true)};
        EXPECT_EQ(readGfx1151ConvFwdResidualFmaIgemmLaunchInputs(saved).tileN, tile);
    }
}

TEST(TestGfx1151ConvFwdResidualFmaIgemmLaunchValues, SavesTheV1ValueNames)
{
    const auto values = savedValid().values;
    for(const auto* name : {"x.uid",
                            "w.uid",
                            "b.uid",
                            "r.uid",
                            "y.uid",
                            "n",
                            "c",
                            "k",
                            "groups",
                            "in_d",
                            "in_h",
                            "in_w",
                            "filter_d",
                            "filter_h",
                            "filter_w",
                            "out_d",
                            "out_h",
                            "out_w",
                            "pad_d",
                            "pad_h",
                            "pad_w",
                            "stride_d",
                            "stride_h",
                            "stride_w",
                            "dilation_d",
                            "dilation_h",
                            "dilation_w",
                            "tile_n",
                            "activation",
                            "activation.p0",
                            "activation.p1",
                            "activation.p2",
                            "residual_after_activation"})
    {
        EXPECT_EQ(values.count(name), 1U) << name;
    }
    EXPECT_EQ(values.size(), 33U);
    EXPECT_EQ(std::get<std::string>(values.at("activation")), "RELU_FWD");
}

TEST(TestGfx1151ConvFwdResidualFmaIgemmLaunchValues, RefusesMalformedValues)
{
    const auto refused = [](const SavedLaunchInputs& inputs, const char* what) {
        EXPECT_THROW(readGfx1151ConvFwdResidualFmaIgemmLaunchInputs(inputs),
                     hipdnn_plugin_sdk::HipdnnPluginException)
            << what;
    };

    auto biasActContract = savedValid();
    biasActContract.dispatchSymbol = "hipkernel.gfx1151_conv_fwd_bias_act_fma_igemm.dispatch.v1";
    refused(biasActContract, "the conv + bias + activation engine's contract");

    auto missingResidual = savedValid();
    missingResidual.values.erase("r.uid");
    refused(missingResidual, "no residual uid");

    auto missingOrder = savedValid();
    missingOrder.values.erase("residual_after_activation");
    refused(missingOrder, "no residual order");

    auto badOrder = savedValid();
    badOrder.values["residual_after_activation"] = int64_t{2};
    refused(badOrder, "a residual order other than 0 or 1");

    auto exp = savedValid();
    exp.values["activation"] = std::string("EXP");
    refused(exp, "an activation the kernel does not apply");

    auto extra = savedValid();
    extra.values["tile_m"] = int64_t{128};
    refused(extra, "a value outside the contract");

    // The kernel is built with the tiles 32, 64 and 128.
    auto unbuiltTile = savedValid();
    unbuiltTile.values["tile_n"] = int64_t{48};
    refused(unbuiltTile, "a channel tile no kernel is built with");

    auto zeroExtent = savedValid();
    zeroExtent.values["in_w"] = int64_t{0};
    refused(zeroExtent, "a zero extent");
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
