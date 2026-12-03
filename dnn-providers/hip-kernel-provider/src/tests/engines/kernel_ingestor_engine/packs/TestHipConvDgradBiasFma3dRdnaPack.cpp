// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_bwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>

#include "engines/kernel_ingestor_engine/packs/HipConvDgradBiasFma3dRdnaLaunchValues.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestHipConvDgradBiasFma3dRdnaPack.cpp
 * @brief Host-only checks of `hipkernel:hip_conv_dgrad_bias_fma_3d_rdna`: the conv_dgrad + bias
 *        graphs its matcher accepts and refuses, the tokens it binds, the one kernel its kernel
 *        matcher admits per graph, and its saved launch values. The device cases are
 *        IntegrationGpuHipConvDgradBiasFma3dRdna.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using hip_kernel_provider::kernel_ingestor_engine::conv_rdna::ConvProblem;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::SavedLaunchInputs;
using hipdnn_plugin_sdk::ingestor::tryGetBoundInt;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

// In the forward view the matcher binds the stored dx (the ADD output) as x and dy as y.
constexpr PackSymbols HIP_CONV_DGRAD_BIAS_FMA_3D_RDNA{
    "hipkernel:hip_conv_dgrad_bias_fma_3d_rdna",
    "hipkernel.hip_conv_dgrad_bias_fma_3d_rdna.graph_match",
    "",
    "hipkernel.hip_conv_dgrad_bias_fma_3d_rdna.kernel_match",
    "hipkernel.hip_conv_dgrad_bias_fma_3d_rdna.score",
    "hipkernel.hip_conv_dgrad_bias_fma_3d_rdna.dispatch",
    "conv_dgrad_bias_fma_3d.y.uid",
    "conv_dgrad_bias_fma_3d.w.uid",
    "conv_dgrad_bias_fma_3d.x.uid"};

constexpr int64_t DY_UID = 1;
constexpr int64_t W_UID = 2;
constexpr int64_t DGRAD_OUT_UID = 3;
constexpr int64_t B_UID = 4;
constexpr int64_t DX_UID = 5;
constexpr int64_t RELU_OUT_UID = 6;

/// One conv_dgrad + bias graph in the forward view: dx is (n, c, in), w is
/// (k, c / groups, filter), dy is (n, k, out). Spatial vectors have one entry per spatial
/// dimension, outermost first. The defaults are an NCDHW fp32 3 x 3 x 3 stride 2 problem with 64
/// dx and 32 dy channels, an fp32 conv_dgrad output and a (1, C, 1, 1, 1) bias, which the engine
/// serves.
struct GraphSpec
{
    data_objects::DataType dtype = data_objects::DataType::FLOAT;
    data_objects::DataType computeType = data_objects::DataType::FLOAT;
    bool channelsLast = false;
    int64_t n = 2;
    int64_t c = 64;
    int64_t k = 32;
    int64_t groups = 1;
    std::vector<int64_t> in{6, 14, 16};
    std::vector<int64_t> filter{3, 3, 3};
    std::vector<int64_t> prePad{1, 1, 1};
    std::vector<int64_t> postPad{1, 1, 1};
    std::vector<int64_t> stride{2, 2, 2};
    std::vector<int64_t> dilation{1, 1, 1};

    /// The conv_dgrad output's dtype; FLOAT unless set.
    std::optional<data_objects::DataType> dgradOutDtype;
    bool dgradOutVirtual = true;
    std::optional<data_objects::DataType> biasDtype;
    /// The bias shape; (1, C, 1, 1, 1) unless set.
    std::optional<std::vector<int64_t>> biasDims;
    /// The bias strides doubled: its channels two elements apart.
    bool biasStrided = false;
    bool biasVirtual = false;
    /// A conv_fprop node in place of the conv_dgrad one.
    bool forwardConv = false;
    bool biasFirst = false;
    data_objects::PointwiseMode mode = data_objects::PointwiseMode::ADD;
    /// The ADD reads dy instead of the conv_dgrad output.
    bool addReadsDy = false;
    /// The conv_dgrad node alone: the unfused engine's graph.
    bool dgradOnly = false;
    /// A relu after the ADD.
    bool reluAfter = false;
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

std::vector<int64_t> dyDimsOf(const GraphSpec& spec)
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

std::vector<int64_t> dxDimsOf(const GraphSpec& spec)
{
    std::vector<int64_t> dims{spec.n, spec.c};
    dims.insert(dims.end(), spec.in.begin(), spec.in.end());
    return dims;
}

flatbuffers::Offset<data_objects::PointwiseAttributes>
    pointwise(flatbuffers::FlatBufferBuilder& builder,
              data_objects::PointwiseMode mode,
              int64_t in0,
              std::optional<int64_t> in1,
              int64_t out)
{
    data_objects::PointwiseAttributesBuilder attributes(builder);
    attributes.add_operation(mode);
    attributes.add_in_0_tensor_uid(in0);
    if(in1.has_value())
    {
        attributes.add_in_1_tensor_uid(*in1);
    }
    attributes.add_out_0_tensor_uid(out);
    return attributes.Finish();
}

flatbuffers::FlatBufferBuilder buildGraph(const GraphSpec& spec)
{
    const auto dxDims = dxDimsOf(spec);
    std::vector<int64_t> wDims{spec.k, spec.c / spec.groups};
    wDims.insert(wDims.end(), spec.filter.begin(), spec.filter.end());
    const auto dyDims = dyDimsOf(spec);
    std::vector<int64_t> defaultBias(dxDims.size(), 1);
    defaultBias[1] = spec.c;
    const auto bDims = spec.biasDims.value_or(defaultBias);

    const auto dxStrides = packedStrides(dxDims, spec.channelsLast);
    const auto wStrides = packedStrides(wDims, spec.channelsLast);
    const auto dyStrides = packedStrides(dyDims, spec.channelsLast);
    auto bStrides = packedStrides(bDims, spec.channelsLast);
    if(spec.biasStrided)
    {
        for(auto& stride : bStrides)
        {
            stride *= 2;
        }
    }

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, DY_UID, nullptr, spec.dtype, &dyStrides, &dyDims));
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, W_UID, nullptr, spec.dtype, &wStrides, &wDims));
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder,
        DGRAD_OUT_UID,
        nullptr,
        spec.dgradOutDtype.value_or(data_objects::DataType::FLOAT),
        &dxStrides,
        &dxDims,
        spec.dgradOutVirtual && !spec.dgradOnly));
    tensors.push_back(
        data_objects::CreateTensorAttributesDirect(builder,
                                                   B_UID,
                                                   nullptr,
                                                   spec.biasDtype.value_or(spec.dtype),
                                                   &bStrides,
                                                   &bDims,
                                                   spec.biasVirtual));
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, DX_UID, nullptr, spec.dtype, &dxStrides, &dxDims, spec.reluAfter));
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, RELU_OUT_UID, nullptr, spec.dtype, &dxStrides, &dxDims));

    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    const auto dgrad = data_objects::CreateConvolutionBwdAttributesDirect(
        builder,
        DY_UID,
        W_UID,
        DGRAD_OUT_UID,
        &spec.prePad,
        &spec.postPad,
        &spec.stride,
        &spec.dilation,
        data_objects::ConvMode::CROSS_CORRELATION);
    if(spec.forwardConv)
    {
        const auto fprop = data_objects::CreateConvolutionFwdAttributesDirect(
            builder,
            DY_UID,
            W_UID,
            DGRAD_OUT_UID,
            &spec.prePad,
            &spec.postPad,
            &spec.stride,
            &spec.dilation,
            data_objects::ConvMode::CROSS_CORRELATION);
        nodes.push_back(
            data_objects::CreateNodeDirect(builder,
                                           "conv_fprop",
                                           spec.computeType,
                                           data_objects::NodeAttributes::ConvolutionFwdAttributes,
                                           fprop.Union()));
    }
    else
    {
        nodes.push_back(
            data_objects::CreateNodeDirect(builder,
                                           "conv_dgrad",
                                           spec.computeType,
                                           data_objects::NodeAttributes::ConvolutionBwdAttributes,
                                           dgrad.Union()));
    }
    if(!spec.dgradOnly)
    {
        const int64_t dgradSide = spec.addReadsDy ? DY_UID : DGRAD_OUT_UID;
        const auto add = spec.biasFirst ? pointwise(builder, spec.mode, B_UID, dgradSide, DX_UID)
                                        : pointwise(builder, spec.mode, dgradSide, B_UID, DX_UID);
        nodes.push_back(
            data_objects::CreateNodeDirect(builder,
                                           "bias",
                                           data_objects::DataType::FLOAT,
                                           data_objects::NodeAttributes::PointwiseAttributes,
                                           add.Union()));
    }
    if(spec.reluAfter)
    {
        const auto relu = pointwise(
            builder, data_objects::PointwiseMode::RELU_FWD, DX_UID, std::nullopt, RELU_OUT_UID);
        nodes.push_back(
            data_objects::CreateNodeDirect(builder,
                                           "relu",
                                           data_objects::DataType::FLOAT,
                                           data_objects::NodeAttributes::PointwiseAttributes,
                                           relu.Union()));
    }

    const auto name = builder.CreateString("hip_conv_dgrad_bias_fma_3d_rdna_test");
    const auto tensorsVector = builder.CreateVector(tensors);
    const auto nodesVector = builder.CreateVector(nodes);
    data_objects::GraphBuilder graphBuilder(builder);
    graphBuilder.add_name(name);
    graphBuilder.add_tensors(tensorsVector);
    graphBuilder.add_nodes(nodesVector);
    builder.Finish(graphBuilder.Finish());
    return builder;
}

bool matches(const GraphSpec& spec)
{
    const GraphFixture fixture(buildGraph(spec));
    return matchesGraph(HIP_CONV_DGRAD_BIAS_FMA_3D_RDNA, fixture.context()).has_value();
}

KernelDefinition kernelOf(const std::string& dtype,
                          const std::string& layout,
                          int64_t tileN,
                          const std::string& family = "dgrad_fma_igemm")
{
    KernelDefinition kernel;
    kernel.metadata
        = {{"kernel_family", family}, {"dtype", dtype}, {"layout", layout}, {"tile_n", tileN}};
    return kernel;
}

bool admits(const GraphSpec& spec, const KernelDefinition& kernel)
{
    const GraphFixture fixture(buildGraph(spec));
    return matchesKernel(HIP_CONV_DGRAD_BIAS_FMA_3D_RDNA, fixture.context(), kernel);
}

// ---------------------------------------------------------------------------
// Graph matcher
// ---------------------------------------------------------------------------

TEST(TestHipConvDgradBiasFma3dRdnaGraphMatcher, AcceptsEveryServedShape)
{
    GraphSpec ndhwc;
    ndhwc.channelsLast = true;
    GraphSpec grouped;
    grouped.groups = 8;
    grouped.k = 64;
    GraphSpec biasFirst;
    biasFirst.biasFirst = true;
    GraphSpec half;
    half.dtype = data_objects::DataType::HALF;
    GraphSpec halfDgradOut = half;
    halfDgradOut.dgradOutDtype = data_objects::DataType::HALF;
    GraphSpec bfloat;
    bfloat.dtype = data_objects::DataType::BFLOAT16;
    GraphSpec dilated;
    dilated.dilation = {2, 3, 1};
    dilated.stride = {1, 1, 1};
    GraphSpec unequalStrides;
    unequalStrides.stride = {3, 1, 2};
    GraphSpec depthOne;
    depthOne.in = {1, 14, 16};
    depthOne.filter = {1, 3, 3};
    depthOne.prePad = {0, 1, 1};
    depthOne.postPad = {0, 1, 1};
    depthOne.stride = {1, 2, 2};

    EXPECT_TRUE(matches(GraphSpec{}));
    EXPECT_TRUE(matches(ndhwc));
    EXPECT_TRUE(matches(grouped)) << "8 dx channels per group";
    EXPECT_TRUE(matches(biasFirst)) << "ADD(bias, conv_dgrad)";
    EXPECT_TRUE(matches(half)) << "fp32 conv_dgrad output";
    EXPECT_TRUE(matches(halfDgradOut)) << "conv_dgrad output in the data dtype";
    EXPECT_TRUE(matches(bfloat));
    EXPECT_TRUE(matches(dilated));
    EXPECT_TRUE(matches(unequalStrides));
    EXPECT_TRUE(matches(depthOne)) << "rank 5 with depth 1";
}

TEST(TestHipConvDgradBiasFma3dRdnaGraphMatcher, RefusesWhatItCannotServe)
{
    GraphSpec halfCompute;
    halfCompute.dtype = data_objects::DataType::HALF;
    halfCompute.computeType = data_objects::DataType::HALF;
    EXPECT_FALSE(matches(halfCompute)) << "half compute type";

    GraphSpec depthwise;
    depthwise.groups = 64;
    depthwise.k = 64;
    EXPECT_FALSE(matches(depthwise)) << "depthwise";

    GraphSpec twoD;
    twoD.in = {14, 16};
    twoD.filter = {3, 3};
    twoD.prePad = {1, 1};
    twoD.postPad = {1, 1};
    twoD.stride = {2, 2};
    twoD.dilation = {1, 1};
    EXPECT_FALSE(matches(twoD)) << "rank 4";

    GraphSpec mul;
    mul.mode = data_objects::PointwiseMode::MUL;
    EXPECT_FALSE(matches(mul)) << "MUL instead of ADD";

    GraphSpec fullTensor;
    fullTensor.biasDims = dxDimsOf(fullTensor);
    EXPECT_FALSE(matches(fullTensor)) << "an ADD of a full tensor";

    GraphSpec dyChannels;
    dyChannels.biasDims = std::vector<int64_t>{1, 32, 1, 1, 1};
    EXPECT_FALSE(matches(dyChannels)) << "a bias of the dy channel count";

    GraphSpec rank4Bias;
    rank4Bias.biasDims = std::vector<int64_t>{1, 64, 1, 1};
    EXPECT_FALSE(matches(rank4Bias)) << "a bias of rank 4";

    GraphSpec wrongBiasDtype;
    wrongBiasDtype.dtype = data_objects::DataType::HALF;
    wrongBiasDtype.biasDtype = data_objects::DataType::FLOAT;
    EXPECT_FALSE(matches(wrongBiasDtype)) << "a bias of another dtype";

    GraphSpec stridedBias;
    stridedBias.biasStrided = true;
    EXPECT_FALSE(matches(stridedBias)) << "a bias whose channels are not contiguous";

    GraphSpec virtualBias;
    virtualBias.biasVirtual = true;
    EXPECT_FALSE(matches(virtualBias)) << "a virtual bias";

    GraphSpec forward;
    forward.forwardConv = true;
    EXPECT_FALSE(matches(forward)) << "conv_fprop -> ADD(bias)";

    GraphSpec otherDgradOutDtype;
    otherDgradOutDtype.dtype = data_objects::DataType::HALF;
    otherDgradOutDtype.dgradOutDtype = data_objects::DataType::BFLOAT16;
    EXPECT_FALSE(matches(otherDgradOutDtype)) << "a conv_dgrad output of a third dtype";

    GraphSpec storedDgradOut;
    storedDgradOut.dgradOutVirtual = false;
    EXPECT_FALSE(matches(storedDgradOut)) << "a conv_dgrad output that is stored too";

    GraphSpec addReadsDy;
    addReadsDy.addReadsDy = true;
    EXPECT_FALSE(matches(addReadsDy)) << "an ADD that does not read the conv_dgrad output";

    GraphSpec dgradOnly;
    dgradOnly.dgradOnly = true;
    EXPECT_FALSE(matches(dgradOnly)) << "the conv_dgrad node alone";

    GraphSpec reluAfter;
    reluAfter.reluAfter = true;
    EXPECT_FALSE(matches(reluAfter)) << "conv_dgrad + bias + relu";
}

TEST(TestHipConvDgradBiasFma3dRdnaBinding, BindsTheOperandsTheBiasAndTheFlops)
{
    const GraphSpec spec;
    const GraphFixture fixture(buildGraph(spec));
    const auto bound = matchesGraph(HIP_CONV_DGRAD_BIAS_FMA_3D_RDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tryGetBoundInt(*bound, HIP_CONV_DGRAD_BIAS_FMA_3D_RDNA.inputAToken), DY_UID);
    EXPECT_EQ(tryGetBoundInt(*bound, HIP_CONV_DGRAD_BIAS_FMA_3D_RDNA.inputBToken), W_UID);
    EXPECT_EQ(tryGetBoundInt(*bound, HIP_CONV_DGRAD_BIAS_FMA_3D_RDNA.outputToken), DX_UID)
        << "the ADD output, not the virtual conv_dgrad output";
    EXPECT_EQ(tryGetBoundInt(*bound, "conv_dgrad_bias_fma_3d.b.uid"), B_UID);
    // 2 x N x K x (dy positions) x (C / groups) x taps; dy is 3 x 7 x 8.
    EXPECT_EQ(tryGetBoundInt(*bound, "conv_dgrad_bias_fma_3d.flops"),
              int64_t{2} * 2 * 32 * 3 * 7 * 8 * 64 * 27);
}

// ---------------------------------------------------------------------------
// Kernel matcher
// ---------------------------------------------------------------------------

TEST(TestHipConvDgradBiasFma3dRdnaKernelMatcher, AdmitsTheVariantOfTheUnfusedEngine)
{
    const GraphSpec spec; // NCDHW fp32, 64 dx channels: tile 64.
    EXPECT_TRUE(admits(spec, kernelOf("FLOAT", "CHANNELS_FIRST", 64)));
    EXPECT_FALSE(admits(spec, kernelOf("FLOAT", "CHANNELS_FIRST", 128))) << "another tile";
    EXPECT_FALSE(admits(spec, kernelOf("HALF", "CHANNELS_FIRST", 64))) << "another dtype";
    EXPECT_FALSE(admits(spec, kernelOf("FLOAT", "CHANNELS_LAST", 64))) << "another layout";
    EXPECT_FALSE(admits(spec, kernelOf("FLOAT", "CHANNELS_FIRST", 64, "fma_igemm")))
        << "another family";

    GraphSpec ndhwc;
    ndhwc.channelsLast = true;
    ndhwc.dtype = data_objects::DataType::BFLOAT16;
    ndhwc.c = 200;
    EXPECT_TRUE(admits(ndhwc, kernelOf("BFLOAT16", "CHANNELS_LAST", 128)));

    GraphSpec dgradOnly;
    dgradOnly.dgradOnly = true;
    EXPECT_FALSE(admits(dgradOnly, kernelOf("FLOAT", "CHANNELS_FIRST", 64)))
        << "a graph the graph matcher refuses";
}

// ---------------------------------------------------------------------------
// Saved launch values
// ---------------------------------------------------------------------------

/// A problem whose every field differs, so a value read into the wrong field shows.
ConvProblem distinctProblem()
{
    ConvProblem problem;
    problem.spatialRank = 3;
    problem.n = 21;
    problem.c = 48;
    problem.k = 36;
    problem.groups = 12;
    problem.in = {17, 23, 29};
    problem.filter = {2, 3, 5};
    problem.out = {10, 11, 13};
    problem.pad = {1, 4, 6};
    problem.stride = {14, 15, 7};
    problem.dilation = {19, 8, 9};
    return problem;
}

SavedLaunchInputs savedValid()
{
    return SavedLaunchInputs{
        std::string(HIP_CONV_DGRAD_BIAS_FMA_3D_RDNA_DISPATCH_SYMBOL_V1),
        hipConvDgradBiasFma3dRdnaLaunchValues({21, 22, 23, 24}, distinctProblem())};
}

TEST(TestHipConvDgradBiasFma3dRdnaLaunchValues, RoundTripThroughTheirValues)
{
    const auto read = readHipConvDgradBiasFma3dRdnaLaunchInputs(savedValid());
    const auto expected = distinctProblem();

    EXPECT_EQ(read.binding.dy, 21);
    EXPECT_EQ(read.binding.w, 22);
    EXPECT_EQ(read.binding.b, 23);
    EXPECT_EQ(read.binding.dx, 24);
    EXPECT_EQ(read.problem.spatialRank, 3);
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
}

TEST(TestHipConvDgradBiasFma3dRdnaLaunchValues, SavesTheV1ValueNames)
{
    const auto values = savedValid().values;
    for(const auto* name :
        {"dy.uid",   "w.uid",    "b.uid",      "dx.uid",     "n",         "c",        "k",
         "groups",   "in_d",     "in_h",       "in_w",       "filter_d",  "filter_h", "filter_w",
         "out_d",    "out_h",    "out_w",      "pad_d",      "pad_h",     "pad_w",    "stride_d",
         "stride_h", "stride_w", "dilation_d", "dilation_h", "dilation_w"})
    {
        EXPECT_EQ(values.count(name), 1U) << name;
    }
    EXPECT_EQ(values.size(), 26U);
}

TEST(TestHipConvDgradBiasFma3dRdnaLaunchValues, RefusesMalformedValues)
{
    const auto refused = [](const SavedLaunchInputs& inputs, const char* what) {
        EXPECT_THROW(readHipConvDgradBiasFma3dRdnaLaunchInputs(inputs),
                     hipdnn_plugin_sdk::HipdnnPluginException)
            << what;
    };

    auto unfusedContract = savedValid();
    unfusedContract.dispatchSymbol = "hipkernel.hip_conv_dgrad_fma_3d_rdna.dispatch.v1";
    refused(unfusedContract, "the unfused engine's contract");

    auto missingBias = savedValid();
    missingBias.values.erase("b.uid");
    refused(missingBias, "no bias uid");

    auto extra = savedValid();
    extra.values["in_x"] = int64_t{1};
    refused(extra, "a value outside the contract");

    auto notMultiple = savedValid();
    notMultiple.values["groups"] = int64_t{5};
    refused(notMultiple, "channels not a multiple of the group count");

    auto zeroStride = savedValid();
    zeroStride.values["stride_w"] = int64_t{0};
    refused(zeroStride, "stride 0");

    auto manyGroups = savedValid();
    manyGroups.values["groups"] = int64_t{70000};
    manyGroups.values["c"] = int64_t{70000} * 2;
    manyGroups.values["k"] = int64_t{70000};
    refused(manyGroups, "a grid y beyond 65535");

    auto wrappingStrides = savedValid();
    for(const auto* name : {"stride_d", "stride_h", "stride_w"})
    {
        wrappingStrides.values[name] = int64_t{1} << 21;
    }
    refused(wrappingStrides, "strides whose product wraps int64");

    auto hugeFilter = savedValid();
    for(const auto* name : {"filter_d", "filter_h", "filter_w"})
    {
        hugeFilter.values[name] = int64_t{2000};
    }
    refused(hugeFilter, "more taps x K iterations than the kernel counts in int");
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
