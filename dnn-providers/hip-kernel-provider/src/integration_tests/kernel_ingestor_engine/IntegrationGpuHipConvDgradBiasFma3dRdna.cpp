// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HKP_TEST_HIP_CONV_DGRAD_BIAS_FMA_3D_RDNA)

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/attributes/ConvolutionDgradAttributes.hpp>
#include <hipdnn_frontend/attributes/ConvolutionFpropAttributes.hpp>
#include <hipdnn_frontend/attributes/PointwiseAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_test_sdk/utilities/ScopedTestCacheDir.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"
#include "IngestorIntegrationSupport.hpp"

// ---- hipkernel:hip_conv_dgrad_bias_fma_3d_rdna on the GPU ----
//
// Each case pins the engine, builds a 3-D conv_dgrad node whose virtual output feeds a pointwise
// ADD with a per-dx-channel bias (a biased ConvTranspose3d), runs it on the device and checks the
// ADD output against the CPU reference graph executor. The cases are the unfused engine's suite
// (every variant, the stride phases over depth, height and width including phases no tap
// reaches, dilation, pre-paddings other than the post-padding, groups, few dx channels, several
// blocks per phase, depth 1 and a depth shorter than its stride), with the bias in either ADD
// operand. Depthwise, 1-D and 2-D conv_dgrad, the conv_dgrad node alone and an ADD of a full
// tensor must be declined.

namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;

namespace
{

constexpr const char* ENGINE_NAME = "hipkernel:hip_conv_dgrad_bias_fma_3d_rdna";

// The targets the bundle declares in configs/hip_conv_dgrad_bias_fma_3d_rdna.yaml;
// the engine is not offered on any other device.
constexpr std::array<std::string_view, 10> RDNA_TARGETS{"gfx1100",
                                                        "gfx1101",
                                                        "gfx1102",
                                                        "gfx1103",
                                                        "gfx1150",
                                                        "gfx1151",
                                                        "gfx1152",
                                                        "gfx1153",
                                                        "gfx1200",
                                                        "gfx1201"};

constexpr int64_t DY_UID = 1;
constexpr int64_t W_UID = 2;
constexpr int64_t DX_UID = 3;
constexpr int64_t B_UID = 4;

/// A conv_dgrad problem in the forward view: dx is (n, c, in), w is (k, c / groups, filter),
/// dy is (n, k, out). Spatial vectors have one entry per spatial dimension, outermost first.
struct ConvCase
{
    std::string name;
    DataType dtype;
    bool channelsLast;
    int64_t n, c, k, groups;
    std::vector<int64_t> in, filter, prePad, postPad, stride, dilation;
    /// ADD(bias, conv_dgrad) rather than ADD(conv_dgrad, bias).
    bool biasFirst;
};

std::ostream& operator<<(std::ostream& os, const ConvCase& convCase)
{
    return os << convCase.name;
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

std::vector<int64_t> dxDims(const ConvCase& convCase)
{
    return concat({convCase.n, convCase.c}, convCase.in);
}

std::vector<int64_t> wDims(const ConvCase& convCase)
{
    return concat({convCase.k, convCase.c / convCase.groups}, convCase.filter);
}

std::vector<int64_t> dyDims(const ConvCase& convCase)
{
    std::vector<int64_t> dims{convCase.n, convCase.k};
    for(size_t i = 0; i < convCase.in.size(); ++i)
    {
        const int64_t span = convCase.in[i] + convCase.prePad[i] + convCase.postPad[i]
                             - convCase.dilation[i] * (convCase.filter[i] - 1) - 1;
        dims.push_back(span / convCase.stride[i] + 1);
    }
    return dims;
}

std::shared_ptr<TensorAttributes> tensor(int64_t uid,
                                         const char* name,
                                         const std::vector<int64_t>& dims,
                                         const ConvCase& convCase)
{
    auto t = std::make_shared<TensorAttributes>();
    t->set_uid(uid)
        .set_name(name)
        .set_dim(dims)
        .set_stride(packedStrides(dims, convCase.channelsLast))
        .set_data_type(convCase.dtype);
    return t;
}

/// The bias: (1, C, 1, 1), or the full dx shape when @p fullTensor.
std::vector<int64_t> biasDims(const ConvCase& convCase, bool fullTensor)
{
    if(fullTensor)
    {
        return dxDims(convCase);
    }
    std::vector<int64_t> dims(convCase.in.size() + 2, 1);
    dims[1] = convCase.c;
    return dims;
}

/// @p dxOut receives the ADD output (the stored dx) for a caller-registered validator. Without
/// @p withBias the graph is the conv_dgrad node alone; @p fullTensorAdd adds a tensor of dx's
/// shape instead of a bias.
std::shared_ptr<Graph> buildGraph(const ConvCase& convCase,
                                  std::shared_ptr<TensorAttributes>* dxOut = nullptr,
                                  bool withBias = true,
                                  bool fullTensorAdd = false)
{
    auto graph = std::make_shared<Graph>();
    graph->set_name(convCase.name)
        .set_io_data_type(convCase.dtype)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    // hipDNN carries no group attribute: groups = dx channels / w channels.
    const auto dy = tensor(DY_UID, "DY", dyDims(convCase), convCase);
    const auto w = tensor(W_UID, "W", wDims(convCase), convCase);

    ConvDgradAttributes attrs;
    attrs.set_name("conv_dgrad")
        .set_pre_padding(convCase.prePad)
        .set_post_padding(convCase.postPad)
        .set_stride(convCase.stride)
        .set_dilation(convCase.dilation)
        .set_convolution_mode(ConvolutionMode::CROSS_CORRELATION);

    auto dx = graph->conv_dgrad(dy, w, attrs);
    const auto dims = dxDims(convCase);
    if(withBias)
    {
        // conv_dgrad cannot infer dx's dims, so the virtual conv_dgrad output gets them too.
        dx->set_dim(dims).set_stride(packedStrides(dims, convCase.channelsLast));
        // The CPU reference has no ADD of a FLOAT and a 16-bit operand into a 16-bit output, so
        // 16-bit cases carry the conv_dgrad output in the data dtype. The engine serves either
        // form and keeps the sum in fp32 regardless.
        if(convCase.dtype != DataType::FLOAT)
        {
            dx->set_data_type(convCase.dtype);
        }
        const auto b = tensor(B_UID, "B", biasDims(convCase, fullTensorAdd), convCase);
        PointwiseAttributes addAttrs;
        addAttrs.set_name("bias")
            .set_mode(PointwiseMode::ADD)
            .set_compute_data_type(DataType::FLOAT);
        dx = convCase.biasFirst ? graph->pointwise(b, dx, addAttrs)
                                : graph->pointwise(dx, b, addAttrs);
    }
    // infer_properties_node() derives channels-first strides; pin dx to the case layout.
    dx->set_uid(DX_UID)
        .set_name("DX")
        .set_dim(dims)
        .set_stride(packedStrides(dims, convCase.channelsLast))
        .set_output(true)
        .set_data_type(convCase.dtype);
    if(dxOut != nullptr)
    {
        *dxOut = dx;
    }
    return graph;
}

/// FLOAT: each dx element sums at most filter taps x dy channels per group products plus the
/// bias, accumulated in float on both sides but in a different order, so the budget is that
/// many float epsilons.
float floatToleranceEpsilons(const ConvCase& convCase)
{
    int64_t terms = convCase.k / convCase.groups;
    for(const auto extent : convCase.filter)
    {
        terms *= extent;
    }
    return static_cast<float>(terms + 1);
}

/// HALF / BFLOAT16: the 16-bit tolerances of the unfused engine's suite, plus what the
/// reference's extra rounding costs. The reference rounds the conv_dgrad output to 16 bits
/// before the ADD (see buildGraph) and the kernel does not, which moves the result by up to
/// 2^-p of |conv_dgrad| = |dx - bias| <= |dx| + 1 (bias in [-1, 1]); p is 11 for HALF and 8 for
/// BFLOAT16. The |dx| part is within the relative tolerance; the 2^-p part is added to the
/// absolute one, where a near-zero sum of a large conv_dgrad output and its bias needs it.
float halfAbsoluteTolerance(DataType dtype)
{
    return 0.001F + (dtype == DataType::HALF ? 1.0F / 2048 : 1.0F / 256);
}
float halfRelativeTolerance(DataType dtype)
{
    return dtype == DataType::HALF ? 0.002F : 0.016F;
}

const std::vector<ConvCase>& cases()
{
    constexpr auto F32 = DataType::FLOAT;
    constexpr auto F16 = DataType::HALF;
    constexpr auto BF16 = DataType::BFLOAT16;
    // clang-format off
    static const std::vector<ConvCase> s_cases{
        // name                 dtype NDHWC n   c    k    g    in           filter     prePad     postPad    stride     dilation   biasFirst
        // Every variant: dtype x layout x tile (32 up to 32 dx channels per group, 64 up to 64).
        {"F32NcdhwT32",             F32, false, 2, 24, 40, 1, {5, 9, 11}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, false},
        {"F32NcdhwT64K4S2",         F32, false, 1, 40, 48, 1, {8, 12, 10}, {4, 4, 4}, {1, 1, 1}, {1, 1, 1}, {2, 2, 2}, {1, 1, 1}, false},
        {"F32NcdhwT128K3S2",        F32, false, 1, 96, 33, 1, {7, 9, 11}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {2, 2, 2}, {1, 1, 1}, true},
        {"F32NdhwcT32",             F32, true, 1, 32, 24, 1, {6, 8, 9}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, false},
        {"F32NdhwcT64S2",           F32, true, 2, 64, 24, 1, {7, 9, 8}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {2, 2, 2}, {1, 1, 1}, false},
        {"F32NdhwcT128K1",          F32, true, 1, 160, 72, 1, {4, 6, 7}, {1, 1, 1}, {0, 0, 0}, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, true},
        {"F16NcdhwT32S3x2x1",       F16, false, 1, 24, 20, 1, {9, 10, 8}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {3, 2, 1}, {1, 1, 1}, false},
        {"F16NcdhwT64Dil2",         F16, false, 1, 48, 32, 1, {7, 9, 10}, {3, 3, 3}, {2, 2, 2}, {2, 2, 2}, {1, 1, 1}, {2, 2, 2}, false},
        {"F16NcdhwT128K4S2",        F16, false, 1, 128, 48, 1, {6, 8, 8}, {4, 4, 4}, {1, 1, 1}, {1, 1, 1}, {2, 2, 2}, {1, 1, 1}, true},
        {"F16NdhwcT32Groups2",      F16, true, 2, 64, 64, 2, {4, 6, 6}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, false},
        {"F16NdhwcT64K2S4",         F16, true, 1, 64, 40, 1, {7, 9, 10}, {2, 2, 2}, {0, 0, 0}, {0, 0, 0}, {4, 4, 4}, {1, 1, 1}, false},
        {"F16NdhwcT128",            F16, true, 1, 160, 48, 1, {5, 7, 8}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {2, 2, 2}, {1, 1, 1}, true},
        {"Bf16NcdhwT32Groups4",     BF16, false, 1, 128, 64, 4, {5, 6, 5}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {2, 2, 2}, {1, 1, 1}, false},
        {"Bf16NcdhwT64S2Dil2",      BF16, false, 1, 64, 16, 1, {7, 9, 9}, {3, 3, 3}, {2, 2, 1}, {2, 2, 1}, {2, 2, 2}, {2, 2, 1}, false},
        {"Bf16NcdhwT128PrePad",     BF16, false, 1, 144, 32, 1, {6, 8, 9}, {3, 3, 3}, {2, 0, 1}, {0, 2, 1}, {2, 2, 2}, {1, 1, 1}, true},
        {"Bf16NdhwcT32K5S2",        BF16, true, 1, 16, 24, 1, {7, 9, 9}, {5, 5, 5}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {1, 1, 1}, false},
        {"Bf16NdhwcT64Groups2",     BF16, true, 1, 128, 32, 2, {4, 6, 7}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, false},
        {"Bf16NdhwcT128K4S2",       BF16, true, 2, 256, 48, 1, {4, 8, 8}, {4, 4, 4}, {1, 1, 1}, {1, 1, 1}, {2, 2, 2}, {1, 1, 1}, true},
        // Narrow groups, a single dx channel, several blocks per phase, a long dy-channel loop.
        {"F32Groups8C8",            F32, false, 1, 64, 32, 8, {5, 6, 7}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, false},
        {"F16NdhwcGroups16C2S2",    F16, true, 2, 32, 48, 16, {4, 6, 7}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {2, 2, 2}, {1, 1, 1}, false},
        {"F32C1S2",                 F32, false, 1, 1, 32, 1, {6, 8, 9}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {2, 2, 2}, {1, 1, 1}, true},
        {"F32BlocksPerPhase",       F32, false, 2, 32, 16, 1, {8, 24, 24}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {2, 2, 2}, {1, 1, 1}, false},
        {"F32K150",                 F32, false, 1, 32, 150, 1, {4, 5, 6}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, false},
        // ConvTranspose3d(k 3, stride 2, padding 1, output_padding 1): pre-padding 1, post 0.
        {"F16OutputPaddingK3S2",    F16, false, 1, 48, 64, 1, {8, 12, 12}, {3, 3, 3}, {1, 1, 1}, {0, 0, 0}, {2, 2, 2}, {1, 1, 1}, true},
        // A pointwise filter at stride 2: seven of the eight phases have no tap.
        {"F32K1S2",                 F32, false, 1, 32, 32, 1, {7, 7, 7}, {1, 1, 1}, {0, 0, 0}, {0, 0, 0}, {2, 2, 2}, {1, 1, 1}, false},
        // Depth 1, depth shorter than its stride (an empty depth phase); strides and dilation
        // along depth.
        {"F32DepthOne",             F32, false, 1, 32, 24, 1, {1, 10, 12}, {1, 3, 3}, {0, 1, 1}, {0, 1, 1}, {1, 2, 2}, {1, 1, 1}, false},
        {"F32UnequalStrides",       F32, false, 1, 24, 16, 1, {9, 7, 8}, {3, 2, 3}, {1, 0, 1}, {1, 0, 1}, {3, 1, 2}, {1, 1, 1}, true},
        {"F32DepthShorterThanStride", F32, false, 1, 32, 16, 1, {1, 9, 10}, {1, 3, 3}, {0, 1, 1}, {0, 1, 1}, {2, 2, 2}, {1, 1, 1}, false},
        {"F32DepthStride2Dil2",     F32, false, 1, 16, 16, 1, {10, 6, 7}, {3, 3, 3}, {2, 1, 1}, {2, 1, 1}, {2, 1, 1}, {2, 1, 1}, false},
    };
    // clang-format on
    return s_cases;
}

} // namespace

class IntegrationGpuHipConvDgradBiasFma3dRdna
    : public test_utilities::IntegrationGraphVerificationHarness<float, ConvCase>
{
protected:
    void SetUp() override
    {
        test_utilities::IntegrationGraphVerificationHarness<float, ConvCase>::SetUp();
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDeviceProperties(&properties, _deviceId), hipSuccess);
        const std::string_view arch = properties.gcnArchName;
        const bool rdna = std::any_of(
            RDNA_TARGETS.begin(), RDNA_TARGETS.end(), [arch](std::string_view target) {
                return hipdnn_plugin_sdk::archMatches(
                    arch, target, hipdnn_plugin_sdk::ArchMatchMode::PREFIX);
            });
        if(!rdna)
        {
            GTEST_SKIP() << ENGINE_NAME << " ships for the gfx11 and gfx12 RDNA targets only, not "
                         << arch;
        }
    }

    hipdnn_test_sdk::utilities::ScopedTestCacheDir _cacheDir{
        "hip-conv-dgrad-bias-fma-3d-rdna",
        hipdnn_test_sdk::utilities::ScopedTestCacheDir::Scope::TEST};

    static int64_t engineId()
    {
        return hipdnn_data_sdk::utilities::engineNameToId(ENGINE_NAME);
    }
};

TEST_P(IntegrationGpuHipConvDgradBiasFma3dRdna, MatchesTheCpuReference)
{
    const auto& convCase = GetParam();
    std::shared_ptr<TensorAttributes> dx;
    const auto graph = buildGraph(convCase, &dx);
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
    if(convCase.dtype == DataType::FLOAT)
    {
        registerValidatorsForOutputs(context, floatToleranceEpsilons(convCase));
    }
    else
    {
        registerValidator(context,
                          dx,
                          halfAbsoluteTolerance(convCase.dtype),
                          halfRelativeTolerance(convCase.dtype));
    }
    verifyBuiltGraph(context, 0);
}

INSTANTIATE_TEST_SUITE_P(,
                         IntegrationGpuHipConvDgradBiasFma3dRdna,
                         ::testing::ValuesIn(cases()),
                         [](const ::testing::TestParamInfo<ConvCase>& info) {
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

/// Device copies of dy, w and the bias and a dx buffer for one case, freed on destruction.
class CaseBuffers
{
public:
    explicit CaseBuffers(const ConvCase& convCase)
    {
        const auto dy = patternBytes(convCase.dtype, elementCount(dyDims(convCase)), 1);
        const auto w = patternBytes(convCase.dtype, elementCount(wDims(convCase)), 5);
        const auto b = patternBytes(convCase.dtype, convCase.c, 3);
        _dxBytes = static_cast<size_t>(elementCount(dxDims(convCase)))
                   * (convCase.dtype == DataType::FLOAT ? 4 : 2);
        EXPECT_EQ(hipMalloc(&_dy, dy.size()), hipSuccess);
        EXPECT_EQ(hipMalloc(&_w, w.size()), hipSuccess);
        EXPECT_EQ(hipMalloc(&_b, b.size()), hipSuccess);
        EXPECT_EQ(hipMalloc(&_dx, _dxBytes), hipSuccess);
        EXPECT_EQ(hipMemcpy(_dy, dy.data(), dy.size(), hipMemcpyHostToDevice), hipSuccess);
        EXPECT_EQ(hipMemcpy(_w, w.data(), w.size(), hipMemcpyHostToDevice), hipSuccess);
        EXPECT_EQ(hipMemcpy(_b, b.data(), b.size(), hipMemcpyHostToDevice), hipSuccess);
    }
    ~CaseBuffers()
    {
        (void)hipFree(_dy);
        (void)hipFree(_w);
        (void)hipFree(_b);
        (void)hipFree(_dx);
    }
    CaseBuffers(const CaseBuffers&) = delete;
    CaseBuffers& operator=(const CaseBuffers&) = delete;

    std::unordered_map<int64_t, void*> variantPack() const
    {
        return {{DY_UID, _dy}, {W_UID, _w}, {B_UID, _b}, {DX_UID, _dx}};
    }

    /// Fills dx with a pattern, runs @p graph, and returns dx's bytes.
    std::vector<uint8_t> run(Graph& graph, hipdnnHandle_t handle, hipStream_t stream)
    {
        EXPECT_EQ(hipMemset(_dx, 0xff, _dxBytes), hipSuccess);
        auto pack = variantPack();
        const auto result = graph.execute(handle, pack, nullptr);
        EXPECT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        EXPECT_EQ(hipStreamSynchronize(stream), hipSuccess);
        std::vector<uint8_t> dx(_dxBytes);
        EXPECT_EQ(hipMemcpy(dx.data(), _dx, _dxBytes, hipMemcpyDeviceToHost), hipSuccess);
        return dx;
    }

private:
    void* _dy = nullptr;
    void* _w = nullptr;
    void* _b = nullptr;
    void* _dx = nullptr;
    size_t _dxBytes = 0;
};

/// The cases a saved plan must reproduce: each layout, a 32-bit and a 16-bit dtype, and a stride
/// wider than the filter (phases with no tap), and unequal per-axis values (a swapped axis
/// shows).
bool savesThisCase(const ConvCase& convCase)
{
    return convCase.name == "F32NcdhwT64K4S2" || convCase.name == "Bf16NdhwcT128K4S2"
           || convCase.name == "F16NdhwcT64K2S4" || convCase.name == "F32UnequalStrides";
}

} // namespace

// The engine reports plan serialization, and a plan saved in either form, loaded into a fresh
// handle, launches the same kernel on the same geometry: its output is bit-identical to the
// output of the plan it was saved from.
TEST_P(IntegrationGpuHipConvDgradBiasFma3dRdna, SavedPlanReproducesTheOutput)
{
    const auto& convCase = GetParam();
    if(!savesThisCase(convCase))
    {
        GTEST_SKIP() << "saved plans are checked on four representative graphs";
    }
    CaseBuffers buffers(convCase);

    for(const auto form : {SaveForm::PLAN_ONLY, SaveForm::GRAPH_AND_PLAN})
    {
        SCOPED_TRACE(form == SaveForm::PLAN_ONLY ? "plan only" : "graph and plan");

        std::vector<uint8_t> bytes;
        std::vector<uint8_t> expected;
        {
            const auto graph = buildGraph(convCase);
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

// Depthwise (one dx channel per group), 1-D and 2-D conv_dgrad, the conv_dgrad node alone, an ADD
// of a full tensor and the conv_fprop of the same problem are left to other engines.
TEST_P(IntegrationGpuHipConvDgradBiasFma3dRdna, DeclinesWhatItDoesNotServe)
{
    const auto& base = GetParam();
    if(base.name != "F32NcdhwT32")
    {
        GTEST_SKIP() << "one representative graph is enough";
    }
    const auto offered = [this](Graph& graph) {
        EXPECT_EQ(graph.build_operation_graph(_handle).code, ErrorCode::OK);
        // No engine at all may serve it, which the frontend reports as an error; either way
        // the question is only whether this one is offered.
        std::vector<int64_t> engines;
        graph.get_ranked_engine_ids(engines);
        return std::find(engines.begin(), engines.end(), engineId()) != engines.end();
    };

    EXPECT_FALSE(offered(*buildGraph(base, nullptr, /*withBias=*/false)))
        << "the conv_dgrad node alone";
    EXPECT_FALSE(offered(*buildGraph(base, nullptr, /*withBias=*/true, /*fullTensorAdd=*/true)))
        << "an ADD of a full tensor";

    ConvCase depthwise = base;
    depthwise.name = "F32Depthwise";
    depthwise.k = base.c;
    depthwise.groups = base.c;
    EXPECT_FALSE(offered(*buildGraph(depthwise))) << "depthwise conv_dgrad";

    ConvCase multiplier = base;
    multiplier.name = "F32DepthwiseMultiplier2";
    multiplier.k = 2 * base.c;
    multiplier.groups = base.c;
    EXPECT_FALSE(offered(*buildGraph(multiplier))) << "one dx channel per group, two dy";

    ConvCase twoD = base;
    twoD.name = "F32Dgrad2d";
    twoD.in = {14, 16};
    twoD.filter = {3, 3};
    twoD.prePad = {1, 1};
    twoD.postPad = {1, 1};
    twoD.stride = {2, 2};
    twoD.dilation = {1, 1};
    EXPECT_FALSE(offered(*buildGraph(twoD))) << "2-D conv_dgrad";

    ConvCase oneD = base;
    oneD.name = "F32Dgrad1d";
    oneD.in = {406};
    oneD.filter = {8};
    oneD.prePad = {0};
    oneD.postPad = {0};
    oneD.stride = {4};
    oneD.dilation = {1};
    EXPECT_FALSE(offered(*buildGraph(oneD))) << "1-D conv_dgrad";

    // The same problem as a forward convolution.
    const auto forward = std::make_shared<Graph>();
    forward->set_name("F32Fprop3d")
        .set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    const auto x = tensor(DY_UID, "X", dxDims(base), base);
    const auto w = tensor(W_UID, "W", wDims(base), base);
    ConvFpropAttributes fprop;
    fprop.set_name("conv_fwd")
        .set_pre_padding(base.prePad)
        .set_post_padding(base.postPad)
        .set_stride(base.stride)
        .set_dilation(base.dilation)
        .set_convolution_mode(ConvolutionMode::CROSS_CORRELATION);
    const auto y = forward->conv_fprop(x, w, fprop);
    y->set_uid(DX_UID).set_name("Y").set_output(true).set_data_type(DataType::FLOAT);
    EXPECT_FALSE(offered(*forward)) << "conv_fprop";
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HKP_TEST_HIP_CONV_DGRAD_BIAS_FMA_3D_RDNA
