// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/DeviceUnits.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvIgemmPlan.cpp
 * @brief jitkc:conv_igemm_{fwd,bwd} through their multi-launch plans on the device: activations
 *        and filters the configs do not read in place (packed channels-first, padded channel rows,
 *        a K C R S filter, convolution mode) staged into the workspace; backward data on the
 *        staged [g][tap][c][k] filter (wdirect 0), which also serves odd output channels per
 *        group in 16 bits; split-K plans (fp32 partials, the fixed-order reduce into the
 *        output's own strides). Each case runs every config of a fixed set the engine admits,
 *        through its match, prepare (JIT) and launch with the workspace the plan asks for, against
 *        hipDNN's CPU reference in f32, f16 and bf16; at least one config must run, and a case
 *        meant to split must run a split plan. Each run is relaunched and must reproduce its bits.
 *
 * The JIT compile runs in jitkc-worker: without JITKC_WORKER_PATH the cases skip when it cannot be
 * found; with it set, a failed compile fails the case.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_tree_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using jitkc_conv::ConvDirection;

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

std::string igemmName(ConvDirection direction)
{
    return direction == ConvDirection::FORWARD ? "conv_igemm_fwd" : "conv_igemm_bwd";
}

/// The engine of each direction, by the symbols its descriptor names. PackSymbols holds views,
/// so the names live in static storage.
PackSymbols igemmPack(ConvDirection direction)
{
    static const std::array<std::array<std::string, 5>, 2> s_symbols = [] {
        std::array<std::array<std::string, 5>, 2> symbols{};
        for(size_t i = 0; i < 2; ++i)
        {
            const auto name
                = igemmName(i == 0 ? ConvDirection::FORWARD : ConvDirection::BACKWARD_DATA);
            symbols.at(i) = {"jitkc:" + name,
                             "jitkc." + name + ".graph_match",
                             "jitkc." + name + ".kernel_match",
                             "jitkc." + name + ".score",
                             "jitkc." + name + ".dispatch"};
        }
        return symbols;
    }();
    const auto& sym = s_symbols.at(direction == ConvDirection::FORWARD ? 0 : 1);
    return {sym[0],
            sym[1],
            "",
            sym[2],
            sym[3],
            sym[4],
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

/// One config: atom, tile, the K1b knobs (backward data's filter form, split-K) and the halo.
struct Config
{
    std::string atom;
    int64_t bm, bn, bk, wm, wn, vec;
    int64_t wdirect = 0;
    int64_t split = 0;
    int64_t pack = 0;
    int64_t flex = 0;
    int64_t patch = 0;
    int64_t fuse = 0;
    int64_t cf = 0;
    int64_t cfx = 0;
    int64_t halo = 0;
};

/// Configs per atom family, each with the staged and in-place filter (backward data) and with and
/// without split-K; each case runs those the engine admits on the device.
std::vector<Config> configsFor(DataType dataType)
{
    std::vector<Config> base;
    if(dataType == DataType::FLOAT)
    {
        base = {{"mfma32", 128, 128, 16, 2, 2, 4},
                {"mfma16", 64, 64, 16, 2, 2, 1},
                {"fma", 64, 64, 16, 0, 0, 1},
                {"fma", 128, 128, 16, 0, 0, 4}};
    }
    else
    {
        base = {{"mfma32", 128, 128, 32, 2, 2, 8},
                {"mfma16", 64, 64, 16, 2, 2, 1},
                {"mfma32x16", 128, 128, 64, 2, 2, 8},
                {"wmma", 128, 64, 32, 2, 4, 8},
                {"wmma", 64, 64, 16, 2, 2, 1},
                {"fma", 64, 64, 16, 0, 0, 1}};
    }
    // The flex tiles (xcd order on): register-staged (gfx942).
    if(dataType == DataType::FLOAT)
    {
        base.push_back({"mfma16", 256, 128, 32, 4, 2, 4, 0, 0, 0, 1});
    }
    else
    {
        base.push_back({"mfma16", 256, 128, 64, 4, 2, 8, 0, 0, 0, 1});
        base.push_back({"mfma16", 256, 256, 32, 4, 2, 8, 0, 0, 0, 1});
        // The LDS-DMA flex tile (gfx950).
        base.push_back({"mfma16x32", 256, 128, 64, 4, 2, 8, 0, 0, 0, 1});
        base.push_back({"mfma16x32", 256, 192, 64, 4, 2, 8, 0, 0, 0, 1});
        base.push_back({"mfma16x32", 256, 256, 64, 4, 2, 8, 0, 0, 0, 1});
    }
    std::vector<Config> configs;
    for(const auto& b : base)
    {
        // The patch-view twin of each plain tile (served only on patch convolutions).
        if(b.flex == 0)
        {
            Config p = b;
            p.patch = 1;
            for(const int64_t wdirect : {0, 1})
            {
                p.wdirect = wdirect;
                configs.push_back(p);
            }
            Config c2i = b; // col2im (backward data, the filter in place)
            c2i.patch = 3;
            c2i.wdirect = 1;
            configs.push_back(c2i);
            Config ocf = b; // the channels-first output in place (channels-first cases)
            ocf.cf = 1;
            configs.push_back(ocf);
            ocf.patch = 1; // and from the patch view (forward)
            configs.push_back(ocf);
            Config icf = b; // the channels-first input read in place (1-D and pointwise cases)
            icf.cfx = 1;
            if(b.atom == "fma")
            {
                configs.push_back(icf); // the FMA tile's output staged (cf 0)
            }
            else
            {
                icf.cf = 1;
                for(const int64_t halo : {1, 2})
                {
                    icf.halo = halo;
                    configs.push_back(icf);
                }
            }
            for(const int64_t fuse : {2, 4}) // group fusion (backward data: the filter in place)
            {
                Config f = b;
                f.fuse = fuse;
                f.wdirect = 1;
                configs.push_back(f);
            }
        }
        for(const int64_t wdirect : {0, 1})
        {
            for(const int64_t split : {0, 1})
            {
                Config c = b;
                c.wdirect = wdirect;
                c.split = split;
                configs.push_back(c);
            }
        }
    }
    // The patch tile (16-bit; served only on patch convolutions), with either filter form.
    if(dataType != DataType::FLOAT)
    {
        for(Config p : std::vector<Config>{{"mfma16", 128, 128, 32, 2, 2, 8},
                                           {"mfma16", 64, 64, 32, 2, 2, 4},
                                           {"mfma16x32", 64, 128, 64, 2, 2, 8},
                                           {"wmma", 128, 128, 32, 2, 4, 8}})
        {
            p.patch = 2;
            for(const int64_t wdirect : {0, 1})
            {
                p.wdirect = wdirect;
                configs.push_back(p);
            }
        }
    }
    return configs;
}

/// The auxiliaries field `jitkc hipdnn` writes into each UKD (descriptor hipdnn.auxiliaries).
const char* const IGEMM_AUXILIARIES
    = R"({"conv_igemm_col2im": "conv_igemm_col2im.jitkcd.json", )"
      R"("conv_igemm_expand": "conv_igemm_expand.jitkcd.json", )"
      R"("conv_copy_strided": )"
      R"("../../../common/kernels/conv_copy_strided/conv_copy_strided.jitkcd.json", )"
      R"("conv_transpose": "../../../common/kernels/conv_transpose/conv_transpose.jitkcd.json", )"
      R"("conv_split_reduce": )"
      R"("../../../common/kernels/conv_split_reduce/conv_split_reduce.jitkcd.json"})";

/// A `jitkc` UKD of the direction's descriptor in the jitkc source tree, or nullopt when this
/// binary runs without the tree beside it.
std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition>
    igemmKernel(ConvDirection direction, DataType dataType, const Config& c)
{
#ifdef HKP_JITKC_ENGINES_DIR
    const auto name = igemmName(direction);
    const bool forward = direction == ConvDirection::FORWARD;
    const std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                            / "igemm" / "kernels" / "conv_igemm";
    if(std::filesystem::is_regular_file(directory / (name + ".jitkcd.json")))
    {
        hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
        const std::string dtype(jitkc_conv::jitkcDataTypeName(dataType));
        kernel.name = name + "." + dtype + "." + c.atom + "." + std::to_string(c.bm) + "x"
                      + std::to_string(c.bn) + "x" + std::to_string(c.bk) + ".v"
                      + std::to_string(c.vec) + (forward ? "" : ".wd" + std::to_string(c.wdirect))
                      + ".split" + std::to_string(c.split) + ".flex" + std::to_string(c.flex)
                      + ".patch" + std::to_string(c.patch) + ".fuse" + std::to_string(c.fuse)
                      + ".cf" + std::to_string(c.cf) + ".cfx" + std::to_string(c.cfx) + ".halo"
                      + std::to_string(c.halo);
        kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
        kernel.source.sourceFile = name + ".jitkcd.json";
        kernel.metadata = {{"dir", std::string(forward ? "fwd" : "bwd")},
                           {"dtype", dtype},
                           {"atom", c.atom},
                           {"bm", c.bm},
                           {"bn", c.bn},
                           {"bk", c.bk},
                           {"wm", c.wm},
                           {"wn", c.wn},
                           {"vec", c.vec},
                           {"xcd", int64_t{c.flex != 0 ? 1 : 0}},
                           {"halo", c.halo},
                           {"swz", int64_t{0}},
                           {"dma", int64_t{0}},
                           {"pack", c.pack},
                           {"split", c.split},
                           {"flex", c.flex},
                           {"patch", c.patch},
                           {"fuse", c.fuse},
                           {"cf", c.cf},
                           {"cfx", c.cfx}};
        if(!forward)
        {
            kernel.metadata.emplace("wdirect", c.wdirect);
        }
        kernel.metadata.emplace(jitkc_conv::AUXILIARIES_FIELD, std::string(IGEMM_AUXILIARIES));
        kernel.originDirectory = directory;
        kernel.treeRoot = convTreeRoot(directory);
        return kernel;
    }
#endif
    (void)direction;
    (void)dataType;
    (void)c;
    return std::nullopt;
}

template <typename T>
float storageEpsilon()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return 1.2e-7f;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return 9.8e-4f;
    }
    else
    {
        return 7.9e-3f;
    }
}

template <typename T>
DataType dataTypeOf()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return DataType::FLOAT;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return DataType::HALF;
    }
    else
    {
        return DataType::BFLOAT16;
    }
}

/// How a case lays out its tensors on top of the shape (forward roles).
enum class Layout
{
    NCHW, // everything packed channels-first (x, y; filter K C R S)
    NHWC_KCRS, // channels-last activations, a K C R S filter
    PADDED_ROWS, // channels-last x (forward) / y (backward data) with 8 padding elements a pixel
    NHWC, // everything channels-last
};

struct DeviceCase
{
    std::string name;
    ConvShape shape;
    Layout layout = Layout::NHWC;
    /// The case under-fills every device, so a split config must run a split plan wherever the
    /// reduction is deep enough for the device's split-K policy (splitExpected).
    bool splits = false;
};

/// Whether an under-filled case must run a split plan in @p direction on @p arch: the analytic
/// split-K plan (igemmSplitPlanFor, the original's splitPlanFor policy 0) keeps at least 2 k-steps
/// a split on gfx9, 8 on gfx1250 and 64 on WGP-reporting RDNA (gfx10-gfx12 but gfx1250), whose
/// partial store costs about 50 k-steps of a 128-row tile: the original measured shorter splits
/// slower on gfx1100 and gfx1201. A 2-way split needs twice that over the shallowest tile of the
/// set (16 deep), counted in filter taps per stride phase (backward data runs one phase a grid z)
/// times the reduction's depth: forward C/g, backward data K/g. So on RDNA the deep-K backward
/// case splits and the deep-C cases split forward only.
bool splitExpected(const DeviceCase& c, ConvDirection direction, std::string_view arch)
{
    if(!c.splits)
    {
        return false;
    }
    const bool forward = direction == ConvDirection::FORWARD;
    const auto& s = c.shape;
    int64_t taps = 1;
    int64_t phases = 1;
    for(size_t a = 0; a < s.filter.size(); ++a)
    {
        taps *= s.filter[a];
        phases *= forward ? 1 : s.stride[a];
    }
    constexpr int64_t SHALLOWEST_BK = 16;
    const int64_t reduction = (forward ? s.c : s.k) / s.groups;
    const int64_t steps
        = (taps + phases - 1) / phases * ((reduction + SHALLOWEST_BK - 1) / SHALLOWEST_BK);
    int64_t minStepsPerSplit = 2;
    if(hipdnn_plugin_sdk::stripArchFeatures(arch) == "gfx1250")
    {
        minStepsPerSplit = 8;
    }
    else if(device_units::reportsWorkgroupProcessors(arch))
    {
        minStepsPerSplit = 64;
    }
    return steps >= 2 * minStepsPerSplit;
}

ConvShape dense(int64_t c,
                int64_t k,
                std::vector<int64_t> input,
                std::vector<int64_t> filter,
                const std::vector<int64_t>& pad)
{
    ConvShape shape;
    shape.n = 2;
    shape.c = c;
    shape.k = k;
    shape.input = std::move(input);
    shape.filter = std::move(filter);
    shape.prePadding = pad;
    shape.postPadding = pad;
    shape.stride.assign(shape.input.size(), 1);
    shape.dilation.assign(shape.input.size(), 1);
    shape.channelsLast = true;
    return shape;
}

std::vector<DeviceCase> deviceCases()
{
    std::vector<DeviceCase> cases;
    cases.push_back({"Nchw3x3", dense(24, 40, {13, 11}, {3, 3}, {1, 1}), Layout::NCHW});
    auto grouped = dense(32, 48, {12, 13}, {3, 3}, {1, 1});
    grouped.groups = 4;
    grouped.stride = {2, 2};
    cases.push_back({"NchwGroupedStride2", grouped, Layout::NCHW});
    cases.push_back({"Ncdhw3x3x3", dense(16, 24, {5, 6, 7}, {3, 3, 3}, {1, 1, 1}), Layout::NCHW});
    auto oneD = dense(16, 16, {50}, {4}, {1});
    oneD.stride = {2};
    cases.push_back({"Ncl1dK4Stride2", oneD, Layout::NCHW});
    auto sameD = dense(32, 32, {77}, {5}, {4});
    sameD.dilation = {2};
    cases.push_back({"Ncl1dSameK5Dilated", sameD, Layout::NCHW});
    cases.push_back({"Nchw1x1", dense(32, 48, {9, 7}, {1, 1}, {0, 0}), Layout::NCHW});
    cases.push_back({"NhwcKcrsFilter", dense(24, 40, {13, 11}, {3, 3}, {1, 1}), Layout::NHWC_KCRS});
    cases.push_back({"NhwcPaddedRows", dense(16, 24, {9, 7}, {3, 3}, {1, 1}), Layout::PADDED_ROWS});
    auto conv = dense(16, 24, {12, 13}, {5, 3}, {2, 1});
    conv.mode = ConvMode::CONVOLUTION;
    conv.stride = {1, 2};
    cases.push_back({"NhwcConvolutionMode", conv, Layout::NHWC});
    auto convNchw = dense(8, 16, {4, 5, 6}, {3, 2, 3}, {1, 0, 1});
    convNchw.mode = ConvMode::CONVOLUTION;
    cases.push_back({"NcdhwConvolutionMode", convNchw, Layout::NCHW});
    // Backward data over 3 output channels a group: odd for the in-place filter's 16-bit pairs.
    auto odd = dense(8, 6, {9, 10}, {3, 3}, {1, 1});
    odd.groups = 2;
    cases.push_back({"NhwcOddOutputChannelsPerGroup", odd, Layout::NHWC});
    // Few output positions over a deep reduction: every device's grid is under-filled.
    auto deep = dense(512, 64, {7, 7}, {3, 3}, {1, 1});
    deep.n = 1;
    cases.push_back({"NhwcDeepReductionSplits", deep, Layout::NHWC, true});
    auto deepNchw = dense(256, 96, {6, 5}, {3, 3}, {1, 1});
    deepNchw.n = 1;
    cases.push_back({"NchwDeepReductionSplits", deepNchw, Layout::NCHW, true});
    auto deep3d = dense(128, 64, {3, 4, 4}, {3, 3, 3}, {1, 1, 1});
    deep3d.n = 1;
    deep3d.stride = {2, 2, 2};
    cases.push_back({"Ndhwc3dStride2Splits", deep3d, Layout::NHWC, true});
    // A deep K for backward data: its reduction keeps the 64 k-steps a split RDNA needs.
    auto deepK = dense(64, 512, {7, 7}, {3, 3}, {1, 1});
    deepK.n = 1;
    cases.push_back({"NhwcDeepOutputChannelsSplits", deepK, Layout::NHWC, true});
    // Patch convolutions: the patch view (forward folds the width, backward data scatters T R S C
    // columns), channels-last and channels-first.
    auto rgb = dense(3, 16, {16, 12}, {4, 4}, {0, 0});
    rgb.stride = {4, 4};
    cases.push_back({"NhwcPatch4x4Rgb", rgb, Layout::NHWC});
    auto p2 = dense(16, 24, {8, 10}, {2, 2}, {0, 0});
    p2.stride = {2, 2};
    cases.push_back({"NchwPatch2x2", p2, Layout::NCHW});
    auto p3 = dense(8, 16, {4, 6, 6}, {2, 2, 2}, {0, 0, 0});
    p3.stride = {2, 2, 2};
    cases.push_back({"NdhwcPatch2x2x2", p3, Layout::NHWC});
    // Col2im's regime: "valid" 3x3x3 over a map a few positions wide, both layouts.
    cases.push_back(
        {"NdhwcValidSmallMapCol2im", dense(16, 24, {4, 5, 4}, {3, 3, 3}, {0, 0, 0}), Layout::NHWC});
    cases.push_back(
        {"NcdhwValidSmallMapCol2im", dense(16, 24, {4, 5, 4}, {3, 3, 3}, {0, 0, 0}), Layout::NCHW});
    return cases;
}

/// The spec of a case: the shape's channels-last graph with the case's layout applied.
ConvGraphSpec caseSpec(const DeviceCase& c, ConvDirection direction)
{
    auto shape = c.shape;
    shape.channelsLast = c.layout != Layout::NCHW;
    auto spec = specFor(shape, direction);
    spec.mode = shape.mode;
    if(c.layout == Layout::NHWC_KCRS)
    {
        spec.w.strides = packedStrides(spec.w.dims, false);
    }
    if(c.layout == Layout::PADDED_ROWS)
    {
        auto& t = direction == ConvDirection::FORWARD ? spec.x : spec.y;
        const int64_t row = t.dims[1] + 8;
        t.strides = {t.dims[2] * t.dims[3] * row, 1, t.dims[3] * row, row};
    }
    return spec;
}

template <typename T>
void runCase(const DeviceCase& c, ConvDirection direction)
{
    auto shape = c.shape;
    shape.dataType = dataTypeOf<T>();
    auto dc = c;
    dc.shape = shape;
    const auto spec = caseSpec(dc, direction);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto pack = igemmPack(direction);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the engine refused a case it should serve";

    const bool forward = direction == ConvDirection::FORWARD;
    Tensor<T> x(spec.x.dims, spec.x.strides);
    Tensor<T> w(spec.w.dims, spec.w.strides);
    Tensor<T> y(spec.y.dims, spec.y.strides);
    constexpr unsigned int SEED = 4321;
    (forward ? x : y).fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    Tensor<T>& written = forward ? y : x;

    // Convolution mode: the reference correlates with the reflected filter.
    Tensor<T> wRef(spec.w.dims, spec.w.strides);
    {
        const auto& dims = spec.w.dims;
        std::vector<int64_t> at(dims.size(), 0);
        bool more = true;
        while(more)
        {
            auto from = at;
            if(shape.mode == ConvMode::CONVOLUTION)
            {
                for(size_t a = 2; a < dims.size(); ++a)
                {
                    from[a] = dims[a] - 1 - at[a];
                }
            }
            wRef.setHostValue(w.getHostValue(from), at);
            more = false;
            for(size_t a = dims.size(); a-- > 0;)
            {
                if(++at[a] < dims[a])
                {
                    more = true;
                    break;
                }
                at[a] = 0;
            }
        }
    }
    Tensor<T> reference(written.dims(), written.strides());
    if(forward)
    {
        CpuFpReferenceConvolution::fprop(
            x, wRef, reference, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    }
    else
    {
        CpuFpReferenceConvolution::dgrad(
            reference, wRef, y, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    }
    int64_t taps = 1;
    for(const auto f : shape.filter)
    {
        taps *= f;
    }
    const int64_t reduction = taps * (forward ? shape.c : shape.k) / shape.groups;
    const float accumulationBound = 2e-6f * static_cast<float>(reduction);

    const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
        hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{Y_UID, y.rawDeviceData()}};
    const Handle handle;
    const auto& handler = dispatchHandler(pack);
    int ran = 0;
    int ranSplit = 0;
    for(const auto& config : configsFor(shape.dataType))
    {
        if(forward && ((config.wdirect != 0 && config.fuse == 0) || config.patch == 3))
        {
            continue; // forward has no filter form knob and no col2im form
        }
        const auto kernel = igemmKernel(direction, shape.dataType, config);
        if(!kernel.has_value())
        {
            GTEST_SKIP() << "the jitkc source tree is not beside this binary";
        }
        if(!matchesKernel(pack, fixture.context(), *kernel, *bound))
        {
            continue;
        }
        SCOPED_TRACE(kernel->name);
        std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
        try
        {
            prepared = handler.prepare(fixture.context(), *bound, *kernel);
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            if(e.getStatus() == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE
               && std::getenv("JITKC_WORKER_PATH") == nullptr)
            {
                GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH): " << e.what();
            }
            ADD_FAILURE() << "prepare: " << e.what();
            continue;
        }
        const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, *kernel);
        void* workspace = nullptr;
        if(workspaceBytes > 0)
        {
            ASSERT_EQ(hipMalloc(&workspace, workspaceBytes), hipSuccess);
        }
        written.fillWithSentinelValue();
        (void)written.rawDeviceData();
        const auto launch = [&] {
            handler.launch(handle,
                           *prepared,
                           buffers.data(),
                           static_cast<uint32_t>(buffers.size()),
                           workspace);
        };
        launch();
        ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
        EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
            launch, handle.getStream(), written, nullptr, 0));
        written.markDeviceModified();
        // Bring the host copies up to date through non-const access: getHostValue() is a const
        // read, which refuses a tensor whose device copy is newer.
        static_cast<void>(written.rawHostData());
        static_cast<void>(reference.rawHostData());
        int64_t mismatches = 0;
        const auto& dims = written.dims();
        std::vector<int64_t> at(dims.size(), 0);
        bool more = true;
        while(more)
        {
            const auto got = static_cast<float>(written.getHostValue(at));
            const auto want = static_cast<float>(reference.getHostValue(at));
            const float tolerance
                = accumulationBound + 2.0f * storageEpsilon<T>() * (std::fabs(want) + 1e-3f);
            if(!(std::fabs(got - want) <= tolerance) && ++mismatches <= 5)
            {
                ADD_FAILURE() << "at element " << written.getIndex(at) << ": got " << got
                              << ", want " << want;
            }
            more = false;
            for(size_t a = dims.size(); a-- > 0;)
            {
                if(++at[a] < dims[a])
                {
                    more = true;
                    break;
                }
                at[a] = 0;
            }
        }
        EXPECT_EQ(mismatches, 0);
        if(workspace != nullptr)
        {
            (void)hipFree(workspace);
        }
        ++ran;
        ranSplit += config.split != 0 ? 1 : 0;
    }
    EXPECT_GT(ran, 0) << "no config of the set served the case";
    if(splitExpected(c, direction, fixture.deviceProperties().gcnArchName))
    {
        EXPECT_GT(ranSplit, 0) << "no split plan ran on an under-filled case";
    }
}

class TestGpuJitkcConvIgemmPlan
    : public ::testing::TestWithParam<std::tuple<DeviceCase, ConvDirection>>
{
};

TEST_P(TestGpuJitkcConvIgemmPlan, Float)
{
    SKIP_IF_NO_DEVICES();
    runCase<float>(std::get<0>(GetParam()), std::get<1>(GetParam()));
}

TEST_P(TestGpuJitkcConvIgemmPlan, Half)
{
    SKIP_IF_NO_DEVICES();
    runCase<Half>(std::get<0>(GetParam()), std::get<1>(GetParam()));
}

TEST_P(TestGpuJitkcConvIgemmPlan, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCase<BFloat16>(std::get<0>(GetParam()), std::get<1>(GetParam()));
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvIgemmPlan,
                         ::testing::Combine(::testing::ValuesIn(deviceCases()),
                                            ::testing::Values(ConvDirection::FORWARD,
                                                              ConvDirection::BACKWARD_DATA)),
                         [](const auto& info) {
                             return std::get<0>(info.param).name
                                    + (std::get<1>(info.param) == ConvDirection::FORWARD ? "_FWD"
                                                                                         : "_BWD");
                         });

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
