// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvWinogradNd.cpp
 * @brief jitkc:conv_winograd_nd_fwd on a gfx1250 device, through the engine's own match, prepare
 *        (a JIT compile of the descriptor in the jitkc source tree, every launch of the plan) and
 *        launch with the workspace the plan asks for, against an independent FP64 direct
 *        convolution. Port of the hip kernel provider's TestGpuConvWinogradNd.cpp: anisotropic and
 *        high dilations, NCHW and NHWC input with the output in the other layout, both conv modes,
 *        reductions across the GEMM's 16-deep steps and row blocks past 64 and 128, several chunks
 *        (a chunk that starts inside an image), every config of the catalog. Each config runs twice
 *        at the same filter address with new filter contents and another input binding, and each
 *        run is relaunched and must reproduce its bits. Tolerance: the original's F(2,3) FP32 bound,
 *        1e-5 times the largest sum of |products| among the outputs of the residue tile's reach.
 *        Other devices skip.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using jitkc_conv::ConvDirection;

PackSymbols ndPack()
{
    return {"jitkc:conv_winograd_nd_fwd",
            "jitkc.conv_winograd_nd_fwd.graph_match",
            "",
            "jitkc.conv_winograd_nd_fwd.kernel_match",
            "jitkc.conv_winograd_nd_fwd.score",
            "jitkc.conv_winograd_nd_fwd.dispatch",
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition> ndKernel(int64_t bm, int64_t chunk)
{
#ifdef HKP_JITKC_ENGINES_DIR
    const std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                            / "winograd_nd" / "kernels" / "conv_winograd_nd";
    if(std::filesystem::is_regular_file(directory / "conv_winograd_nd_fwd.jitkcd.json"))
    {
        hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
        kernel.name
            = "conv_winograd_nd_fwd.f32.m" + std::to_string(bm) + ".chunk" + std::to_string(chunk);
        kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
        kernel.source.sourceFile = "conv_winograd_nd_fwd.jitkcd.json";
        kernel.metadata = {{"dtype", std::string("f32")}, {"gemm_bm", bm}, {"chunk", chunk}};
        kernel.originDirectory = directory;
        kernel.treeRoot = directory.parent_path();
        return kernel;
    }
#endif
    (void)bm;
    (void)chunk;
    return std::nullopt;
}

int64_t offsetOf(const jitkc_conv::Strides& s, int64_t n, int64_t c, int64_t h, int64_t w)
{
    return n * s[0] + c * s[1] + h * s[3] + w * s[4];
}

/// FP64 direct convolution (and, with @p magnitude, the sum of |products|) in y's layout.
std::vector<double> direct(
    const jitkc_conv::ConvProblem& p, const float* x, const float* w, size_t ySpan, bool magnitude)
{
    std::vector<double> result(ySpan, 0.0);
    const int64_t cg = p.c / p.groups;
    const int64_t kg = p.k / p.groups;
    for(int64_t n = 0; n < p.n; ++n)
    {
        for(int64_t k = 0; k < p.k; ++k)
        {
            for(int64_t oh = 0; oh < p.out[1]; ++oh)
            {
                for(int64_t ow = 0; ow < p.out[2]; ++ow)
                {
                    double sum = 0.0;
                    for(int64_t c = 0; c < cg; ++c)
                    {
                        for(int64_t r = 0; r < 3; ++r)
                        {
                            const int64_t h = oh - p.prePadding[1] + r * p.dilation[1];
                            if(h < 0 || h >= p.in[1])
                            {
                                continue;
                            }
                            for(int64_t s = 0; s < 3; ++s)
                            {
                                const int64_t v = ow - p.prePadding[2] + s * p.dilation[2];
                                if(v < 0 || v >= p.in[2])
                                {
                                    continue;
                                }
                                const int64_t tr = p.flipFilter ? 2 - r : r;
                                const int64_t ts = p.flipFilter ? 2 - s : s;
                                const double product
                                    = static_cast<double>(
                                          x[offsetOf(p.xStrides, n, (k / kg) * cg + c, h, v)])
                                      * static_cast<double>(w[offsetOf(p.wStrides, k, c, tr, ts)]);
                                sum += magnitude ? std::fabs(product) : product;
                            }
                        }
                    }
                    result[static_cast<size_t>(offsetOf(p.yStrides, n, k, oh, ow))] = sum;
                }
            }
        }
    }
    return result;
}

struct NdCase
{
    int64_t n;
    bool channelsLast;
    bool reflect;
    int64_t dilationH;
    int64_t dilationW;
    int64_t channelsPerGroup;
    int64_t outputsPerGroup;
};

void runNd(const NdCase& c)
{
    const auto device = currentDeviceProperties();
    if(hipdnn_plugin_sdk::stripArchFeatures(device.gcnArchName) != "gfx1250")
    {
        GTEST_SKIP() << "jitkc:conv_winograd_nd_fwd runs on gfx1250 only";
    }
    ConvShape shape;
    shape.n = c.n;
    shape.c = 2 * c.channelsPerGroup;
    shape.k = 2 * c.outputsPerGroup;
    shape.groups = 2;
    shape.channelsLast = c.channelsLast;
    shape.dataType = DataType::FLOAT;
    shape.input = {13, 17};
    shape.filter = {3, 3};
    shape.dilation = {c.dilationH, c.dilationW};
    shape.stride = {1, 1};
    shape.prePadding = {c.dilationH + 1, c.dilationW - 1};
    shape.postPadding = {c.dilationH - 1, c.dilationW + 1};
    shape.mode = c.reflect ? ConvMode::CONVOLUTION : ConvMode::CROSS_CORRELATION;
    SCOPED_TRACE(::testing::Message()
                 << "N " << c.n << " C/g " << c.channelsPerGroup << " K/g " << c.outputsPerGroup
                 << " channelsLast " << c.channelsLast << " reflected filter " << c.reflect
                 << " dilation " << c.dilationH << "x" << c.dilationW);
    auto spec = specFor(shape, ConvDirection::FORWARD);
    // Deliberately mix the output's layout with the input's.
    spec.y.strides = packedStrides(spec.y.dims, !c.channelsLast);
    const GraphFixture fixture(buildGraph(spec), device);
    const auto pack = ndPack();
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the engine refused a case it should serve";
    const auto problem = jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());

    Tensor<float> x(spec.x.dims, spec.x.strides);
    Tensor<float> otherX(spec.x.dims, spec.x.strides);
    Tensor<float> w(spec.w.dims, spec.w.strides);
    Tensor<float> y(spec.y.dims, spec.y.strides);
    x.fillTensorWithRandomValues(-1.0f, 1.0f, 7123);
    otherX.fillTensorWithRandomValues(-1.0f, 1.0f, 5171);
    const size_t ySpan = y.elementSpace();
    const Handle handle;
    const auto& handler = dispatchHandler(pack);
    int ran = 0;
    for(const int64_t bm : {int64_t{64}, int64_t{128}})
    {
        for(const int64_t chunk : {int64_t{256}, int64_t{4096}})
        {
            const auto kernel = ndKernel(bm, chunk);
            if(!kernel.has_value())
            {
                GTEST_SKIP() << "the jitkc source tree is not beside this binary";
            }
            SCOPED_TRACE(kernel->name);
            ASSERT_TRUE(matchesKernel(pack, fixture.context(), *kernel, *bound));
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
            const size_t workspaceBytes
                = handler.workspaceBytes(fixture.context(), *bound, *kernel);
            ASSERT_GT(workspaceBytes, 0u);
            void* workspace = nullptr;
            ASSERT_EQ(hipMalloc(&workspace, workspaceBytes), hipSuccess);
            // Twice at the same filter address with other contents, the second on another input.
            for(int repeat = 0; repeat < 2; ++repeat)
            {
                auto& input = repeat != 0 ? otherX : x;
                w.fillTensorWithRandomValues(-1.0f, 1.0f, 9213u + static_cast<unsigned>(repeat));
                const auto* xHost = static_cast<const float*>(input.rawHostData());
                const auto* wHost = static_cast<const float*>(w.rawHostData());
                const auto ref = direct(*problem, xHost, wHost, ySpan, false);
                const auto magnitude = direct(*problem, xHost, wHost, ySpan, true);
                y.fillWithSentinelValue();
                const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
                    hipdnnPluginDeviceBuffer_t{X_UID, input.rawDeviceData()},
                    hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
                    hipdnnPluginDeviceBuffer_t{Y_UID, y.rawDeviceData()}};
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
                    launch, handle.getStream(), y, workspace, workspaceBytes));
                y.markDeviceModified();
                const auto* actual = static_cast<const float*>(y.rawHostData());
                const auto& p = *problem;
                int64_t mismatches = 0;
                for(int64_t n = 0; n < p.n; ++n)
                {
                    for(int64_t k = 0; k < p.k; ++k)
                    {
                        for(int64_t h = 0; h < p.out[1]; ++h)
                        {
                            for(int64_t v = 0; v < p.out[2]; ++v)
                            {
                                const auto i
                                    = static_cast<size_t>(offsetOf(p.yStrides, n, k, h, v));
                                double scale = 0.0;
                                for(int64_t dy = -1; dy <= 1; ++dy)
                                {
                                    for(int64_t dx = -1; dx <= 1; ++dx)
                                    {
                                        const int64_t hh = h + dy * p.dilation[1];
                                        const int64_t vv = v + dx * p.dilation[2];
                                        if(hh >= 0 && hh < p.out[1] && vv >= 0 && vv < p.out[2])
                                        {
                                            scale = std::max(scale,
                                                             magnitude[static_cast<size_t>(offsetOf(
                                                                 p.yStrides, n, k, hh, vv))]);
                                        }
                                    }
                                }
                                const double tolerance
                                    = 1e-5 * scale + 2.0 * 1.2e-7 * std::fabs(ref[i]) + 1e-6;
                                const double got = static_cast<double>(actual[i]);
                                if(!(std::fabs(got - ref[i]) <= tolerance) && ++mismatches <= 5)
                                {
                                    ADD_FAILURE()
                                        << "repeat " << repeat << " at n" << n << " k" << k << " h"
                                        << h << " w" << v << ": got " << got << ", want " << ref[i];
                                }
                            }
                        }
                    }
                }
                EXPECT_EQ(mismatches, 0);
            }
            (void)hipFree(workspace);
            ++ran;
        }
    }
    EXPECT_EQ(ran, 4) << "every config of the catalog serves these cases";
}

TEST(TestGpuJitkcConvWinogradNd, AnisotropicAndHighDilationResidues)
{
    SKIP_IF_NO_DEVICES();
    for(const auto& dilation : {std::array<int64_t, 2>{2, 4},
                                std::array<int64_t, 2>{4, 2},
                                std::array<int64_t, 2>{6, 12},
                                std::array<int64_t, 2>{24, 36}})
    {
        for(const bool last : {false, true})
        {
            for(const bool reflect : {false, true})
            {
                runNd({1, last, reflect, dilation[0], dilation[1], 3, 5});
                if(::testing::Test::IsSkipped())
                {
                    return;
                }
            }
        }
    }
}

TEST(TestGpuJitkcConvWinogradNd, NchwMultipleReductionAndOutputRowTails)
{
    SKIP_IF_NO_DEVICES();
    // C/g = 17 crosses the 16-deep step; K/g = 65 crosses BM 64. Three images of 96 tiles: the
    // 256-tile chunk ends inside the third image and the second chunk starts there (r0 64).
    runNd({3, false, false, 2, 4, 17, 65});
}

TEST(TestGpuJitkcConvWinogradNd, NhwcMultipleReductionAndOutputRowTailsConvolution)
{
    SKIP_IF_NO_DEVICES();
    // Three 16-deep steps and rows past both BM 64 and BM 128, mixed output layout, reflected
    // filters. Four images of 80 tiles: with chunk 256 the second chunk starts in the fourth (r0 16).
    runNd({4, true, true, 4, 2, 33, 129});
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
