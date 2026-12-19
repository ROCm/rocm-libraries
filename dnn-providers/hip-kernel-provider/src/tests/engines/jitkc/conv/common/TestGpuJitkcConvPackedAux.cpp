// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>

#include "PackedKernelSource.hpp"
#include "TestDescriptorRoot.hpp"
#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvPackedAux.cpp
 * @brief A pre-pass engine run from a packed descriptor tree: the test-only engine
 *        test:conv_test_copy (src/tests/engines/jitkc/test/conv_test_copy/) declares the naive
 *        forward descriptor as its auxiliary; `jitkc hipdnn` bundles it under jitkc_aux/ and names it on
 *        every UKD, and the packer ships it in the fixture root (hkp_add_jitkc_test_fixtures). The
 *        engine's plan runs the auxiliary (the convolution) into a carved workspace region, then
 *        the UKD's own kernel copies the region to y. Nothing is read from the source tree.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using jitkc_conv::ConvOperand;
using jitkc_conv::ConvProblem;

constexpr int64_t PAD_BYTES = 100;

/// The fixture's engine: the naive forward convolution as an auxiliary pre-pass into "mid",
/// then the UKD's copy kernel from "mid" to y. y is packed, so "mid" (laid out with y's strides)
/// is a packed copy of it.
struct PrepassCopy
{
    static constexpr std::string_view ENGINE = "test:conv_test_copy";
    static constexpr jitkc_conv::ConvDirection DIRECTION = jitkc_conv::ConvDirection::FORWARD;

    static std::string admits(const ConvProblem& /*problem*/,
                              const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/)
    {
        return {};
    }

    static double score(const ConvProblem& /*problem*/,
                        const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
                        const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }

    static jitkc_conv::ConvPlan
        plan(const ConvProblem& problem,
             const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
             const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/)
    {
        jitkc_conv::ConvPlan plan;
        plan.workspace = {{"pad", PAD_BYTES}, {"mid", problem.writtenElements * 4}};
        jitkc_conv::ConvLaunch conv;
        conv.label = "conv";
        conv.auxiliary = "conv_naive_fwd";
        conv.knobs = {{"dtype", std::string("f32")}};
        conv.pointers = {{"x", ConvOperand::X, {}}, {"w", ConvOperand::W, {}}, {"y", {}, "mid"}};
        jitkc_conv::ConvLaunch copy;
        copy.label = "copy";
        copy.pointers = {{"x", {}, "mid"}, {"y", ConvOperand::Y, {}}};
        plan.launches = {conv, copy};
        return plan;
    }
};

struct DeviceWorkspace
{
    explicit DeviceWorkspace(size_t bytes)
    {
        if(hipMalloc(&pointer, bytes) != hipSuccess)
        {
            pointer = nullptr;
        }
    }
    ~DeviceWorkspace()
    {
        if(pointer != nullptr)
        {
            static_cast<void>(hipFree(pointer));
        }
    }
    DeviceWorkspace(const DeviceWorkspace&) = delete;
    DeviceWorkspace& operator=(const DeviceWorkspace&) = delete;
    DeviceWorkspace(DeviceWorkspace&&) = delete;
    DeviceWorkspace& operator=(DeviceWorkspace&&) = delete;

    void* pointer = nullptr;
};

TEST(TestGpuJitkcConvPackedAux, APrePassShipsAndRunsFromThePackedTree)
{
#ifndef HIPKERNELPROVIDER_JITKC_FIXTURES_RELDIR
    GTEST_SKIP() << "this configuration packs no jitkc test fixtures";
#else
    const auto properties = currentDeviceProperties();
    const std::string arch(hipdnn_plugin_sdk::stripArchFeatures(properties.gcnArchName));
    const auto root
        = hip_kernel_provider::testing::descriptorSetRoot(HIPKERNELPROVIDER_JITKC_FIXTURES_RELDIR)
          / arch;
    ASSERT_TRUE(std::filesystem::is_directory(root))
        << "the jitkc fixture root holds nothing for " << arch << ": " << root;
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    ASSERT_NO_FATAL_FAILURE(hip_kernel_provider::testing::readPackedKernelDefinition(
        root, "conv_test_copy.kdp.json", kernel));
    ASSERT_EQ(kernel.getStringMetadata("dtype"), "f32");
    ASSERT_EQ(kernel.getStringMetadata(jitkc_conv::AUXILIARIES_FIELD),
              R"({"conv_naive_fwd":"jitkc_aux/conv_naive_fwd/conv_naive_fwd.jitkcd.json"})");
    // The auxiliary's bundle shipped beside the KDP.
    for(const char* file : {"jitkc_aux/conv_naive_fwd/conv_naive_fwd.jitkcd.json",
                            "jitkc_aux/conv_naive_fwd/conv_naive_fwd.jitkc"})
    {
        EXPECT_TRUE(std::filesystem::is_regular_file(kernel.originDirectory / file)) << file;
    }

    ConvShape shape;
    shape.prePadding = {1, 1};
    shape.postPadding = {0, 1};
    const auto spec = specFor(shape, jitkc_conv::ConvDirection::FORWARD);
    const GraphFixture fixture(buildGraph(spec), properties);
    const auto bound = jitkc_conv::graphMatches<PrepassCopy>(fixture.context());
    ASSERT_TRUE(bound.has_value());
    ASSERT_TRUE(jitkc_conv::kernelMatches<PrepassCopy>(fixture.context(), *bound, kernel));
    const jitkc_conv::DispatchHandler<PrepassCopy> handler;
    const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
    try
    {
        prepared = handler.prepare(fixture.context(), *bound, kernel);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        if(e.getStatus() == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE
           && std::getenv("JITKC_WORKER_PATH") == nullptr)
        {
            GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH): " << e.what();
        }
        FAIL() << "prepare: " << e.what();
    }
    ASSERT_NE(prepared, nullptr);

    Tensor<float> x(spec.x.dims, spec.x.strides);
    Tensor<float> w(spec.w.dims, spec.w.strides);
    Tensor<float> y(spec.y.dims, spec.y.strides);
    x.fillTensorWithRandomValues(-1.0f, 1.0f, 99);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, 100);
    y.fillWithSentinelValue();
    DeviceWorkspace workspace(workspaceBytes);
    ASSERT_NE(workspace.pointer, nullptr);
    constexpr int FILL = 0x3c;
    ASSERT_EQ(hipMemset(workspace.pointer, FILL, workspaceBytes), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
        hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{Y_UID, y.rawDeviceData()}};
    const Handle handle;
    const auto launch = [&] {
        handler.launch(handle,
                       *prepared,
                       buffers.data(),
                       static_cast<uint32_t>(buffers.size()),
                       workspace.pointer);
    };
    launch();
    ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
    std::vector<unsigned char> bytes(256);
    ASSERT_EQ(hipMemcpy(bytes.data(), workspace.pointer, bytes.size(), hipMemcpyDeviceToHost),
              hipSuccess);
    for(size_t i = 0; i < bytes.size(); ++i)
    {
        ASSERT_EQ(bytes.at(i), FILL) << "workspace byte " << i << " before the carved region";
    }
    EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
        launch, handle.getStream(), y, workspace.pointer, workspaceBytes));
    y.markDeviceModified();

    Tensor<float> expected(spec.y.dims, spec.y.strides);
    CpuFpReferenceConvolution::fprop(
        x, w, expected, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    const auto* actual = static_cast<const float*>(y.rawHostData());
    const auto* reference = static_cast<const float*>(expected.rawHostData());
    int64_t mismatches = 0;
    for(size_t i = 0; i < y.elementSpace(); ++i)
    {
        if(std::fabs(actual[i] - reference[i]) > 1e-5f * (1.0f + std::fabs(reference[i])))
        {
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0);
#endif
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
