// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HKP_TEST_CONV_FWD_RESIDUAL_FMA_IGEMM)

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/attributes/ConvolutionFpropAttributes.hpp>
#include <hipdnn_frontend/attributes/PointwiseAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_test_sdk/utilities/ScopedTestCacheDir.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"
#include "IngestorIntegrationSupport.hpp"

// ---- hipkernel:ConvFwdResidualFmaIgemm on the GPU ----
//
// Each case pins the engine, builds a conv-forward node followed by a chain of pointwise nodes
// that ends in or contains a residual ADD (a tensor of the output's shape, dtype and layout),
// runs it on the device and checks it against the CPU reference graph executor. The chains are
// conv -> ADD(residual) [-> activation] and conv -> ADD(bias) -> ADD(residual) [-> activation]
// (the residual before the activation), and conv -> [ADD(bias) ->] activation -> ADD(residual)
// (after it); every ADD in either operand order. The shape cases are the conv + bias engine's
// suite (1-D, 2-D and 3-D, both packed layouts, stride, padding, dilation, groups, every channel
// tile and every dtype), each with one chain and activation in turn; the sweep cases run every
// chain in every dtype and layout on one graph. 16-bit graphs carry their intermediates in the
// data dtype: the CPU reference has no ADD of an fp32 and a 16-bit operand into a 16-bit output,
// which a chain ending in the residual ADD would otherwise need. Chains
// with a residual of another shape, layout or dtype, a bias after the residual, two residuals,
// no residual, and convolutions the conv + bias engine declines must be declined.

namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;

namespace
{

constexpr const char* ENGINE_NAME = "hipkernel:ConvFwdResidualFmaIgemm";

// The targets the bundle declares in configs/conv_fwd_residual_fma_igemm.yaml;
// the engine is not offered on any other device.
constexpr std::array<std::string_view, 10> SERVED_TARGETS{"gfx1030",
                                                          "gfx1031",
                                                          "gfx1032",
                                                          "gfx1033",
                                                          "gfx1034",
                                                          "gfx1035",
                                                          "gfx1036",
                                                          "gfx1100",
                                                          "gfx1151",
                                                          "gfx1201"};

constexpr int64_t X_UID = 1;
constexpr int64_t W_UID = 2;
constexpr int64_t Y_UID = 3;
constexpr int64_t B_UID = 4;
constexpr int64_t R_UID = 5;
constexpr int64_t R2_UID = 6;

/// A forward activation and the attributes the graph sets on it; unset ones keep the
/// reference's defaults.
struct ActivationSpec
{
    const char* name;
    PointwiseMode mode;
    std::optional<float> reluUpperClip;
    std::optional<float> reluLowerClipSlope;
    std::optional<float> swishBeta;
};

const std::vector<ActivationSpec>& activations()
{
    // clang-format off
    static const std::vector<ActivationSpec> s_activations{
        // name          mode                                upper  slope  swish
        {"Relu",         PointwiseMode::RELU_FWD,             {},    {},    {}},
        {"Relu6",        PointwiseMode::RELU_FWD,             6.0F,  {},    {}},
        {"LeakyRelu",    PointwiseMode::RELU_FWD,             {},    0.1F,  {}},
        {"Sigmoid",      PointwiseMode::SIGMOID_FWD,          {},    {},    {}},
        {"Gelu",         PointwiseMode::GELU_FWD,             {},    {},    {}},
        {"SwishBeta1p5", PointwiseMode::SWISH_FWD,            {},    {},    1.5F},
        {"Tanh",         PointwiseMode::TANH_FWD,             {},    {},    {}},
    };
    // clang-format on
    return s_activations;
}

/// One pointwise step after the convolution.
enum class Step
{
    BIAS,
    RESIDUAL,
    ACTIVATION,
};

/// A chain of steps and its name.
struct Chain
{
    const char* name;
    std::vector<Step> steps;
};

const std::vector<Chain>& chains()
{
    static const std::vector<Chain> s_chains{
        {"ResidualAct", {Step::RESIDUAL, Step::ACTIVATION}},
        {"BiasResidualAct", {Step::BIAS, Step::RESIDUAL, Step::ACTIVATION}},
        {"ActResidual", {Step::ACTIVATION, Step::RESIDUAL}},
        {"BiasActResidual", {Step::BIAS, Step::ACTIVATION, Step::RESIDUAL}},
        {"Residual", {Step::RESIDUAL}},
        {"BiasResidual", {Step::BIAS, Step::RESIDUAL}},
    };
    return s_chains;
}

/// Spatial vectors have one entry per spatial dimension, outermost first.
struct ResidualCase
{
    std::string name;
    DataType dtype;
    bool channelsLast;
    int64_t n, c, k, groups;
    std::vector<int64_t> in, filter, prePad, postPad, stride, dilation;
    /// ADD(bias / residual, previous) rather than ADD(previous, bias / residual).
    bool operandFirst;
    std::vector<Step> steps;
    ActivationSpec activation;
};

std::ostream& operator<<(std::ostream& os, const ResidualCase& residualCase)
{
    return os << residualCase.name;
}

bool hasStep(const ResidualCase& residualCase, Step step)
{
    return std::find(residualCase.steps.begin(), residualCase.steps.end(), step)
           != residualCase.steps.end();
}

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
    strides[1] = 1;
    for(size_t i = dims.size(); i-- > 2;)
    {
        strides[i] = expected;
        expected *= dims[i];
    }
    strides[0] = expected;
    return strides;
}

std::vector<int64_t> concat(std::vector<int64_t> head, const std::vector<int64_t>& tail)
{
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
}

std::vector<int64_t> outputDims(const ResidualCase& residualCase)
{
    std::vector<int64_t> yDims{residualCase.n, residualCase.k};
    for(size_t i = 0; i < residualCase.in.size(); ++i)
    {
        const int64_t span = residualCase.in[i] + residualCase.prePad[i] + residualCase.postPad[i]
                             - residualCase.dilation[i] * (residualCase.filter[i] - 1) - 1;
        yDims.push_back(span / residualCase.stride[i] + 1);
    }
    return yDims;
}

PointwiseAttributes activationAttributes(const ActivationSpec& spec)
{
    PointwiseAttributes attributes;
    attributes.set_name("activation").set_mode(spec.mode).set_compute_data_type(DataType::FLOAT);
    if(spec.reluUpperClip)
    {
        attributes.set_relu_upper_clip(*spec.reluUpperClip);
    }
    if(spec.reluLowerClipSlope)
    {
        attributes.set_relu_lower_clip_slope(*spec.reluLowerClipSlope);
    }
    if(spec.swishBeta)
    {
        attributes.set_swish_beta(*spec.swishBeta);
    }
    return attributes;
}

/// How a decline case alters the graph of buildGraph.
struct Alteration
{
    /// The residual's dims; the output's unless set.
    std::optional<std::vector<int64_t>> residualDims;
    /// The residual in the other layout from the output's.
    bool residualOtherLayout = false;
    std::optional<DataType> residualDtype;
};

/// @p yOut receives the output tensor for a caller-registered validator. A step list with two
/// RESIDUAL steps reads a second residual for the second one.
std::shared_ptr<Graph> buildGraph(const ResidualCase& residualCase,
                                  std::shared_ptr<TensorAttributes>* yOut = nullptr,
                                  const Alteration& alteration = {})
{
    auto graph = std::make_shared<Graph>();
    graph->set_name(residualCase.name)
        .set_io_data_type(residualCase.dtype)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    // hipDNN carries no group attribute: groups = x channels / w channels.
    const auto xDims = concat({residualCase.n, residualCase.c}, residualCase.in);
    const auto wDims
        = concat({residualCase.k, residualCase.c / residualCase.groups}, residualCase.filter);
    const auto yDims = outputDims(residualCase);
    std::vector<int64_t> bDims(residualCase.in.size() + 2, 1);
    bDims[1] = residualCase.k;

    const auto tensor = [](int64_t uid,
                           const char* name,
                           const std::vector<int64_t>& dims,
                           bool channelsLast,
                           DataType dtype) {
        auto t = std::make_shared<TensorAttributes>();
        t->set_uid(uid)
            .set_name(name)
            .set_dim(dims)
            .set_stride(packedStrides(dims, channelsLast))
            .set_data_type(dtype);
        return t;
    };
    const auto x = tensor(X_UID, "X", xDims, residualCase.channelsLast, residualCase.dtype);
    const auto w = tensor(W_UID, "W", wDims, residualCase.channelsLast, residualCase.dtype);
    const auto b = tensor(B_UID, "B", bDims, residualCase.channelsLast, residualCase.dtype);
    const auto residualDims = alteration.residualDims.value_or(yDims);
    const bool residualChannelsLast = residualCase.channelsLast != alteration.residualOtherLayout;
    const auto residualDtype = alteration.residualDtype.value_or(residualCase.dtype);
    const auto r = tensor(R_UID, "R", residualDims, residualChannelsLast, residualDtype);
    const auto r2 = tensor(R2_UID, "R2", residualDims, residualChannelsLast, residualDtype);

    ConvFpropAttributes convAttrs;
    convAttrs.set_name("conv_fwd")
        .set_pre_padding(residualCase.prePad)
        .set_post_padding(residualCase.postPad)
        .set_stride(residualCase.stride)
        .set_dilation(residualCase.dilation)
        .set_convolution_mode(ConvolutionMode::CROSS_CORRELATION);
    auto current = graph->conv_fprop(x, w, convAttrs);
    std::vector<std::shared_ptr<TensorAttributes>> intermediates{current};

    bool firstResidual = true;
    for(const auto step : residualCase.steps)
    {
        if(step == Step::ACTIVATION)
        {
            current = graph->pointwise(current, activationAttributes(residualCase.activation));
        }
        else
        {
            auto operand = b;
            if(step == Step::RESIDUAL)
            {
                operand = firstResidual ? r : r2;
                firstResidual = false;
            }
            PointwiseAttributes addAttrs;
            addAttrs.set_name(step == Step::BIAS ? "bias" : "residual")
                .set_mode(PointwiseMode::ADD)
                .set_compute_data_type(DataType::FLOAT);
            current = residualCase.operandFirst ? graph->pointwise(operand, current, addAttrs)
                                                : graph->pointwise(current, operand, addAttrs);
        }
        intermediates.push_back(current);
    }
    intermediates.pop_back();
    for(const auto& intermediate : intermediates)
    {
        // The frontend leaves the dims of pointwise outputs to inference; pin them with the
        // case layout.
        intermediate->set_dim(yDims).set_stride(packedStrides(yDims, residualCase.channelsLast));
        // See the file comment: 16-bit intermediates for the reference.
        if(residualCase.dtype != DataType::FLOAT)
        {
            intermediate->set_data_type(residualCase.dtype);
        }
    }
    current->set_uid(Y_UID).set_name("Y").set_output(true).set_data_type(residualCase.dtype);
    current->set_dim(yDims).set_stride(packedStrides(yDims, residualCase.channelsLast));
    if(yOut != nullptr)
    {
        *yOut = current;
    }
    return graph;
}

/// FLOAT: each output is a (C / groups) x filter-taps sum plus the bias and the residual,
/// accumulated in float on both sides but in a different order, and an activation whose slope is
/// at most 1.13 (GELU) and whose fp32 evaluation differs by a few epsilons between the device and
/// the host libraries; 2 x (terms + 4) epsilons covers both.
float floatToleranceEpsilons(const ResidualCase& residualCase)
{
    int64_t taps = 1;
    for(const auto extent : residualCase.filter)
    {
        taps *= extent;
    }
    const int64_t terms = residualCase.c / residualCase.groups * taps + 2;
    return 2.0F * static_cast<float>(terms + 4);
}

/// HALF / BFLOAT16: the 16-bit tolerances of the unfused engine's suite, plus what the
/// reference's extra roundings cost. The reference rounds up to three data-dtype intermediates to
/// 16 bits (see the file comment) and the kernel keeps them in fp32, which moves the result by up
/// to 2^-p of each (p is 11 for HALF and 8 for BFLOAT16; the inputs and the residual in [-1, 1],
/// activation slope at most 1.13); 3 x 2^-p is added to the absolute tolerance.
float halfAbsoluteTolerance(const ResidualCase& residualCase)
{
    return 0.001F + 3.0F * (residualCase.dtype == DataType::HALF ? 1.0F / 2048 : 1.0F / 256);
}
float halfRelativeTolerance(DataType dtype)
{
    return dtype == DataType::HALF ? 0.002F : 0.016F;
}

const std::vector<ResidualCase>& cases()
{
    static const std::vector<ResidualCase> s_cases = [] {
        constexpr auto F32 = DataType::FLOAT;
        constexpr auto F16 = DataType::HALF;
        constexpr auto BF16 = DataType::BFLOAT16;
        // The conv + bias engine's shapes.
        // clang-format off
        const std::vector<ResidualCase> shapes{
            // name                 dtype NHWC  n   c    k  g   in            filter     prePad     postPad    stride     dilation   operandFirst
            {"F32Pad1",             F32, false, 2,  8,  16, 1, {14, 14},     {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    false, {}, {}},
            {"F32Stride2Pad1",      F32, false, 2,  8,  16, 1, {15, 17},     {3, 3},    {1, 1},    {1, 1},    {2, 2},    {1, 1},    true,  {}, {}},
            {"F32Dilation2",        F32, false, 1,  4,   8, 1, {16, 16},     {3, 3},    {2, 2},    {2, 2},    {1, 1},    {2, 2},    false, {}, {}},
            {"F32AsymPad1x5",       F32, false, 1,  4,   4, 1, {10, 20},     {1, 5},    {0, 2},    {0, 1},    {1, 2},    {1, 1},    true,  {}, {}},
            {"F32TileN64C40",       F32, false, 2, 40,  48, 1, {26, 26},     {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    false, {}, {}},
            {"F32TileN128K200",     F32, false, 1, 64, 200, 1, {26, 26},     {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    true,  {}, {}},
            {"F32Groups2K96",       F32, false, 2, 48, 192, 2, {9, 11},      {3, 3},    {1, 1},    {1, 1},    {2, 1},    {1, 1},    false, {}, {}},
            {"F32Conv1dNclDil3",    F32, false, 2, 32,  32, 1, {300},        {7},       {9},       {9},       {1},       {3},       true,  {}, {}},
            {"F16Conv1dNlcStride2", F16, true,  1, 24,  48, 1, {301},        {5},       {2},       {1},       {2},       {1},       false, {}, {}},
            {"F32NhwcGroups2S2",    F32, true,  1, 64, 128, 2, {16, 16},     {3, 3},    {1, 1},    {1, 1},    {2, 2},    {1, 1},    true,  {}, {}},
            {"F32Conv3dS2Dil2",     F32, false, 2,  8,  24, 1, {9, 11, 13},  {3, 3, 3}, {2, 1, 2}, {2, 1, 2}, {2, 1, 2}, {2, 1, 2}, false, {}, {}},
            {"F32Ndhwc3dGroups2",   F32, true,  1, 32,  64, 2, {5, 9, 9},    {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 2, 2}, {1, 1, 1}, true,  {}, {}},
            {"F16Groups8K128",      F16, false, 1, 64, 128, 8, {16, 16},     {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    false, {}, {}},
            {"F16NhwcTileN128",     F16, true,  1, 48, 160, 1, {28, 28},     {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    true,  {}, {}},
            {"Bf16Pointwise1x1",    BF16, false, 4, 16,  32, 1, {7, 7},      {1, 1},    {0, 0},    {0, 0},    {1, 1},    {1, 1},    false, {}, {}},
            {"Bf16NdhwcConv3d",     BF16, true,  1, 24,  48, 1, {4, 8, 8},   {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, true,  {}, {}},
            {"F32TileN64K200",      F32, false, 1, 24, 200, 1, {19, 19},     {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    true,  {}, {}},
            {"F32NhwcTileN64",      F32, true,  1, 24,  56, 1, {36, 36},     {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    true,  {}, {}},
            {"F16NhwcTileN64",      F16, true,  1, 16,  64, 1, {36, 36},     {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    true,  {}, {}},
            {"Bf16NhwcTileN64",     BF16, true,  1, 24,  48, 1, {36, 36},    {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    true,  {}, {}},
            {"F32NhwcTileN128K96",  F32, true,  2, 48,  96, 1, {28, 28},     {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    false, {}, {}},
            {"F16TileN64C40",       F16, false, 2, 40,  48, 1, {26, 26},     {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    true,  {}, {}},
            {"F16TileN128C72",      F16, false, 1, 72, 160, 1, {28, 28},     {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    false, {}, {}},
            {"Bf16TileN64C40",      BF16, false, 2, 40,  48, 1, {26, 26},    {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    true,  {}, {}},
            {"Bf16NhwcTileN128",    BF16, true,  1, 48, 160, 1, {28, 28},    {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    false, {}, {}},
            {"Bf16TileN128C72",     BF16, false, 1, 72, 160, 1, {28, 28},    {3, 3},    {1, 1},    {1, 1},    {1, 1},    {1, 1},    true,  {}, {}},
        };
        // clang-format on
        const auto& acts = activations();
        const auto& allChains = chains();
        std::vector<ResidualCase> all;
        // Each shape with the next chain and activation in turn.
        for(size_t i = 0; i < shapes.size(); ++i)
        {
            auto shaped = shapes[i];
            const auto& chain = allChains[i % allChains.size()];
            shaped.steps = chain.steps;
            shaped.activation = acts[i % acts.size()];
            shaped.name += chain.name;
            if(hasStep(shaped, Step::ACTIVATION))
            {
                shaped.name += shaped.activation.name;
            }
            all.push_back(shaped);
        }
        // Every chain in every dtype and layout on one graph, with ReLU. The operand order flips
        // with the layout and again with the dtype, so each chain and layout runs both orders.
        const auto& sweepShape = shapes[0]; // F32Pad1
        for(const auto& chain : allChains)
        {
            bool flip = false;
            for(const auto& [dtype, prefix] : {std::pair{F32, "SweepF32"},
                                               std::pair{F16, "SweepF16"},
                                               std::pair{BF16, "SweepBf16"}})
            {
                for(const bool channelsLast : {false, true})
                {
                    auto swept = sweepShape;
                    swept.dtype = dtype;
                    swept.channelsLast = channelsLast;
                    swept.operandFirst = channelsLast != flip;
                    swept.steps = chain.steps;
                    swept.activation = acts[0];
                    swept.name
                        = std::string(prefix) + (channelsLast ? "Nhwc" : "Nchw") + chain.name;
                    all.push_back(swept);
                }
                flip = !flip;
            }
        }
        return all;
    }();
    return s_cases;
}

} // namespace

class IntegrationGpuConvFwdResidualFmaIgemm
    : public test_utilities::IntegrationGraphVerificationHarness<float, ResidualCase>
{
protected:
    void SetUp() override
    {
        test_utilities::IntegrationGraphVerificationHarness<float, ResidualCase>::SetUp();
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDeviceProperties(&properties, _deviceId), hipSuccess);
        const std::string_view arch = properties.gcnArchName;
        const bool served = std::any_of(
            SERVED_TARGETS.begin(), SERVED_TARGETS.end(), [arch](std::string_view target) {
                return hipdnn_plugin_sdk::archMatches(
                    arch, target, hipdnn_plugin_sdk::ArchMatchMode::PREFIX);
            });
        if(!served)
        {
            GTEST_SKIP() << ENGINE_NAME << " is not packaged for " << arch;
        }
    }

    hipdnn_test_sdk::utilities::ScopedTestCacheDir _cacheDir{
        "conv-fwd-residual-fma-igemm", hipdnn_test_sdk::utilities::ScopedTestCacheDir::Scope::TEST};

    static int64_t engineId()
    {
        return hipdnn_data_sdk::utilities::engineNameToId(ENGINE_NAME);
    }
};

TEST_P(IntegrationGpuConvFwdResidualFmaIgemm, MatchesTheCpuReference)
{
    const auto& residualCase = GetParam();
    std::shared_ptr<TensorAttributes> y;
    const auto graph = buildGraph(residualCase, &y);
    graph->set_preferred_engine_id_ext(engineId());

    auto result = graph->build_operation_graph(_handle);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    result = graph->create_execution_plans();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    result = graph->check_support();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    result = graph->build_plans();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

    int64_t servingEngineId = 0;
    ASSERT_EQ(graph->get_execution_plan_engine_id(servingEngineId).code, ErrorCode::OK);
    ASSERT_EQ(servingEngineId, engineId());

    test_utilities::GraphVerificationContext context(*graph);
    if(residualCase.dtype == DataType::FLOAT)
    {
        registerValidatorsForOutputs(context, floatToleranceEpsilons(residualCase));
    }
    else
    {
        registerValidator(context,
                          y,
                          halfAbsoluteTolerance(residualCase),
                          halfRelativeTolerance(residualCase.dtype));
    }
    verifyBuiltGraph(context, 0);
}

INSTANTIATE_TEST_SUITE_P(,
                         IntegrationGpuConvFwdResidualFmaIgemm,
                         ::testing::ValuesIn(cases()),
                         [](const ::testing::TestParamInfo<ResidualCase>& info) {
                             return info.param.name;
                         });

namespace
{

int64_t elementCount(const std::vector<int64_t>& dims)
{
    int64_t count = 1;
    for(const auto extent : dims)
    {
        count *= extent;
    }
    return count;
}

/// @p count elements of @p dtype with small, exactly representable values.
std::vector<uint8_t> patternBytes(DataType dtype, int64_t count, int seed)
{
    const size_t elementSize = dtype == DataType::FLOAT ? 4 : 2;
    std::vector<uint8_t> bytes(static_cast<size_t>(count) * elementSize);
    for(int64_t i = 0; i < count; ++i)
    {
        const float value = static_cast<float>((i * 7 + seed) % 9 - 4) * 0.25F;
        uint8_t* slot = bytes.data() + static_cast<size_t>(i) * elementSize;
        if(dtype == DataType::FLOAT)
        {
            std::memcpy(slot, &value, 4);
        }
        else if(dtype == DataType::HALF)
        {
            const auto half = static_cast<_Float16>(value);
            std::memcpy(slot, &half, 2);
        }
        else
        {
            uint32_t bits = 0;
            std::memcpy(&bits, &value, 4);
            const auto upper = static_cast<uint16_t>(bits >> 16);
            std::memcpy(slot, &upper, 2);
        }
    }
    return bytes;
}

/// Device copies of x, w, the bias and the residual and a y buffer for one case, freed on
/// destruction.
class CaseBuffers
{
public:
    explicit CaseBuffers(const ResidualCase& residualCase)
        : _withBias(hasStep(residualCase, Step::BIAS))
    {
        const auto xDims = concat({residualCase.n, residualCase.c}, residualCase.in);
        const auto wDims
            = concat({residualCase.k, residualCase.c / residualCase.groups}, residualCase.filter);
        const size_t elementSize = residualCase.dtype == DataType::FLOAT ? 4 : 2;
        const int64_t yCount = elementCount(outputDims(residualCase));
        const auto x = patternBytes(residualCase.dtype, elementCount(xDims), 1);
        const auto w = patternBytes(residualCase.dtype, elementCount(wDims), 5);
        const auto b = patternBytes(residualCase.dtype, residualCase.k, 3);
        const auto r = patternBytes(residualCase.dtype, yCount, 7);
        _yBytes = static_cast<size_t>(yCount) * elementSize;
        EXPECT_EQ(hipMalloc(&_x, x.size()), hipSuccess);
        EXPECT_EQ(hipMalloc(&_w, w.size()), hipSuccess);
        EXPECT_EQ(hipMalloc(&_b, b.size()), hipSuccess);
        EXPECT_EQ(hipMalloc(&_r, r.size()), hipSuccess);
        EXPECT_EQ(hipMalloc(&_y, _yBytes), hipSuccess);
        EXPECT_EQ(hipMemcpy(_x, x.data(), x.size(), hipMemcpyHostToDevice), hipSuccess);
        EXPECT_EQ(hipMemcpy(_w, w.data(), w.size(), hipMemcpyHostToDevice), hipSuccess);
        EXPECT_EQ(hipMemcpy(_b, b.data(), b.size(), hipMemcpyHostToDevice), hipSuccess);
        EXPECT_EQ(hipMemcpy(_r, r.data(), r.size(), hipMemcpyHostToDevice), hipSuccess);
    }
    ~CaseBuffers()
    {
        (void)hipFree(_x);
        (void)hipFree(_w);
        (void)hipFree(_b);
        (void)hipFree(_r);
        (void)hipFree(_y);
    }
    CaseBuffers(const CaseBuffers&) = delete;
    CaseBuffers& operator=(const CaseBuffers&) = delete;

    std::unordered_map<int64_t, void*> variantPack() const
    {
        std::unordered_map<int64_t, void*> pack{{X_UID, _x}, {W_UID, _w}, {R_UID, _r}, {Y_UID, _y}};
        if(_withBias)
        {
            pack[B_UID] = _b;
        }
        return pack;
    }

    /// Clears y, runs @p graph, and returns y's bytes.
    std::vector<uint8_t> run(Graph& graph, hipdnnHandle_t handle, hipStream_t stream)
    {
        EXPECT_EQ(hipMemset(_y, 0xff, _yBytes), hipSuccess);
        auto pack = variantPack();
        const auto result = graph.execute(handle, pack, nullptr);
        EXPECT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        EXPECT_EQ(hipStreamSynchronize(stream), hipSuccess);
        std::vector<uint8_t> y(_yBytes);
        EXPECT_EQ(hipMemcpy(y.data(), _y, _yBytes, hipMemcpyDeviceToHost), hipSuccess);
        return y;
    }

private:
    bool _withBias;
    void* _x = nullptr;
    void* _w = nullptr;
    void* _b = nullptr;
    void* _r = nullptr;
    void* _y = nullptr;
    size_t _yBytes = 0;
};

/// The cases a saved plan must reproduce: the kernel shapes (2-D NCHW, 3-D, NHWC / NDHWC
/// 16-bit) and channel tiles, the residual before and after the activation, with and without
/// the bias.
bool savesThisCase(const ResidualCase& residualCase)
{
    return residualCase.name == "F32Groups2K96ResidualActTanh"
           || residualCase.name == "F32Conv3dS2Dil2Residual"
           || residualCase.name == "F16Conv1dNlcStride2ActResidualRelu6"
           || residualCase.name == "Bf16NdhwcConv3dBiasActResidualRelu6"
           || residualCase.name == "SweepF16NhwcBiasResidualAct"
           || residualCase.name == "F32TileN64K200Residual"
           || residualCase.name == "F16NhwcTileN128BiasResidualActTanh";
}

/// Whether the engine is among those offered for @p graph.
bool offered(Graph& graph, hipdnnHandle_t handle, int64_t engine)
{
    EXPECT_EQ(graph.build_operation_graph(handle).code, ErrorCode::OK);
    // No engine at all may serve it, which the frontend reports as an error; either way the
    // question is only whether this one is offered.
    std::vector<int64_t> engines;
    graph.get_ranked_engine_ids(engines);
    return std::find(engines.begin(), engines.end(), engine) != engines.end();
}

} // namespace

// A name that no case carries would drop a saved-plan check without a failure.
TEST(IntegrationGpuConvFwdResidualFmaIgemmSavedPlans, EveryNamedCaseExists)
{
    EXPECT_EQ(std::count_if(cases().begin(), cases().end(), savesThisCase), 7);
}

// The engine reports plan serialization, and a plan saved in either form, loaded into a fresh
// handle, launches the same kernel on the same geometry with the same epilogue: its output is
// bit-identical to the output of the plan it was saved from.
TEST_P(IntegrationGpuConvFwdResidualFmaIgemm, SavedPlanReproducesTheOutput)
{
    const auto& residualCase = GetParam();
    if(!savesThisCase(residualCase))
    {
        GTEST_SKIP() << "saved plans are checked on seven representative graphs";
    }
    CaseBuffers buffers(residualCase);

    for(const auto form : {SaveForm::PLAN_ONLY, SaveForm::GRAPH_AND_PLAN})
    {
        SCOPED_TRACE(form == SaveForm::PLAN_ONLY ? "plan only" : "graph and plan");

        std::vector<uint8_t> bytes;
        std::vector<uint8_t> expected;
        {
            const auto graph = buildGraph(residualCase);
            graph->set_preferred_engine_id_ext(engineId());
            auto result = graph->build(_handle);
            ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

            std::vector<BehaviorNote> notes;
            result = graph->get_behavior_notes_for_engine(engineId(), notes);
            ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
            ASSERT_NE(std::find(notes.begin(),
                                notes.end(),
                                BehaviorNote::SUPPORTS_EXECUTION_PLAN_SERIALIZATION),
                      notes.end());

            expected = buffers.run(*graph, _handle, _stream);
            auto [saved, error] = detail::saveInForm(*graph, form);
            ASSERT_EQ(error.code, ErrorCode::OK) << error.err_msg;
            bytes = std::move(saved);
        }

        ASSERT_NO_FATAL_FAILURE(detail::replaceHandleWithAFreshOne(_handle, _stream));

        Graph loaded;
        const auto result = detail::loadInForm(loaded, _handle, bytes, form);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        int64_t servingEngineId = 0;
        ASSERT_EQ(loaded.get_execution_plan_engine_id(servingEngineId).code, ErrorCode::OK);
        EXPECT_EQ(servingEngineId, engineId());

        const auto actual = buffers.run(loaded, _handle, _stream);
        EXPECT_TRUE(actual == expected) << "the loaded plan's output differs";
    }
}

// A residual of another shape, layout or dtype, a bias after the residual, two residuals, a chain
// without a residual, and a convolution the conv + bias engine declines are left to other
// engines (a stored intermediate is covered by the host tests).
TEST_P(IntegrationGpuConvFwdResidualFmaIgemm, DeclinesWhatItDoesNotServe)
{
    const auto& base = GetParam();
    if(base.name != "SweepF32NchwBiasResidualAct")
    {
        GTEST_SKIP() << "one representative graph is enough";
    }
    const auto declined = [this](const ResidualCase& residualCase, const Alteration& alteration) {
        return !offered(*buildGraph(residualCase, nullptr, alteration), _handle, engineId());
    };

    Alteration broadcast;
    broadcast.residualDims = std::vector<int64_t>{1, base.k, 1, 1};
    EXPECT_TRUE(declined(base, broadcast)) << "a per-channel residual after the bias";

    Alteration otherLayout;
    otherLayout.residualOtherLayout = true;
    EXPECT_TRUE(declined(base, otherLayout)) << "a channels-last residual";

    Alteration otherDtype;
    otherDtype.residualDtype = DataType::HALF;
    EXPECT_TRUE(declined(base, otherDtype)) << "a residual of another dtype";

    ResidualCase biasAfter = base;
    biasAfter.steps = {Step::RESIDUAL, Step::BIAS, Step::ACTIVATION};
    EXPECT_TRUE(declined(biasAfter, {})) << "a bias after the residual";

    ResidualCase twoResiduals = base;
    twoResiduals.steps = {Step::RESIDUAL, Step::ACTIVATION, Step::RESIDUAL};
    EXPECT_TRUE(declined(twoResiduals, {})) << "two residuals";

    ResidualCase noResidual = base;
    noResidual.steps = {Step::BIAS, Step::ACTIVATION};
    EXPECT_TRUE(declined(noResidual, {})) << "conv + bias + activation";

    ResidualCase depthwise = base;
    depthwise.groups = depthwise.c;
    depthwise.k = depthwise.c;
    EXPECT_TRUE(declined(depthwise, {})) << "depthwise";
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HKP_TEST_CONV_FWD_RESIDUAL_FMA_IGEMM
