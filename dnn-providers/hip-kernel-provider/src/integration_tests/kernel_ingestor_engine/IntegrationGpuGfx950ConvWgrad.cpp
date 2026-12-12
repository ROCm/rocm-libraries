// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HKP_TEST_GFX950_CONV_WGRAD_AOT)

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_frontend/attributes/ConvolutionWgradAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_frontend/knob/KnobSetting.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>

#include <hipdnn_data_sdk/types.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"

/// @file IntegrationGpuGfx950ConvWgrad.cpp
/// hipkernel:Gfx950ConvWgradAot end to end on the GPU: builds a backward-filter (wgrad)
/// graph through the hipDNN frontend, pins a plan on this engine with explicit knobs (so
/// the heuristic's own ranking cannot hide a wrong pick), executes it, and checks the
/// result against CpuReferenceGraphExecutor (ConvolutionWrwAttributes is already wired
/// into it -- no hand-written reference is needed). Three shapes exercise the engine's
/// three structurally distinct plan shapes: a single-stage implicit-GEMM kernel writing
/// dW directly, a folded direct depthwise pipeline (a kernel that stores partial slots
/// into a scratch workspace, then direct_wgrad_fold sums them into dW), and a two-stage
/// implicit-GEMM pipeline (an f32-atomic-add kernel into a scratch workspace, then
/// direct_wgrad_reduce folds its replicas and casts into dW). The workspace is poisoned
/// with a nonzero pattern before every execute, so a plan that forgot to zero or fully
/// overwrite its scratch before reading it back fails instead of passing by accident on a
/// freshly allocated (and incidentally zero) buffer. Two more implicit-GEMM cases cover a
/// grouped problem and an atomic-epilogue catalog row the split-K resolver launches at
/// degree 1, which must zero dW before it accumulates. A dense direct_wgrad_tiled case
/// covers the fp32-dW mode: the kernel atomic-adds fp32 into a zeroed workspace and the
/// one-replica direct_wgrad_reduce casts it into dW. The last case captures execute()
/// into a HIP graph and replays it, which the UED's supports_graph_capture note rests on.
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hip_kernel_provider::test_utilities;

namespace
{

constexpr const char* ENGINE_NAME = "hipkernel:Gfx950ConvWgradAot";
constexpr const char* ARCH = "gfx950";

constexpr const char* KERNEL_FAMILY_KNOB = "kernel_family";
constexpr const char* SPLIT_K_KNOB = "split_k";
constexpr const char* TWO_STAGE_KNOB = "two_stage";
constexpr const char* DW16_KNOB = "dw16";
constexpr const char* ONE_SPLIT_KNOB = "one_split";
constexpr int64_t IMPLICIT_GEMM_FAMILY = 0;
constexpr int64_t DIRECT_FAMILY = 1;

constexpr int64_t DY_UID = 1;
constexpr int64_t X_UID = 2;
constexpr int64_t DW_UID = 3;

/// The workspace poison byte: neither a valid fp16/bf16 zero nor a quiet pattern a stray
/// add would leave alone.
constexpr unsigned char WORKSPACE_POISON = 0xAA;

struct WgradProblem
{
    int64_t n = 2;
    int64_t c = 32;
    int64_t k = 32;
    int64_t hi = 14;
    int64_t wi = 14;
    int64_t y = 3;
    int64_t x = 3;
    int64_t strideH = 1;
    int64_t strideW = 1;
    int64_t padH = 1;
    int64_t padW = 1;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
    // hipDNN carries no group attribute: groups = X's channels / dW dims[1].
    int64_t groups = 1;

    int64_t cpg() const
    {
        return c / groups;
    }
    int64_t ho() const
    {
        return (hi + 2 * padH - dilationH * (y - 1) - 1) / strideH + 1;
    }
    int64_t wo() const
    {
        return (wi + 2 * padW - dilationW * (x - 1) - 1) / strideW + 1;
    }
    /// dW[k,c,r,s] sums one term per (n, output pixel): the tolerance budget a K-term sum
    /// needs, in epsilons.
    float termCount() const
    {
        return static_cast<float>(n * ho() * wo());
    }
};

/// @p alignment is each tensor's declared byte alignment; anything but 16 makes the graph
/// need graph schema 1.3.0.
std::shared_ptr<Graph>
    buildWgradGraph(DataType dtype, const WgradProblem& problem, int64_t alignment = 16)
{
    auto graph = std::make_shared<Graph>();
    graph->set_name("gfx950_conv_wgrad")
        .set_io_data_type(dtype)
        .set_intermediate_data_type(dtype)
        .set_compute_data_type(DataType::FLOAT);

    const auto ho = problem.ho();
    const auto wo = problem.wo();
    // dY [N, K, Ho, Wo] stored NHWK.
    const auto dy = std::make_shared<TensorAttributes>();
    dy->set_uid(DY_UID)
        .set_name("DY")
        .set_dim({problem.n, problem.k, ho, wo})
        .set_stride({problem.k * ho * wo, 1, wo * problem.k, problem.k})
        .set_data_type(dtype)
        .set_alignment(alignment);
    // X [N, C, Hi, Wi] stored NHWC.
    const auto x = std::make_shared<TensorAttributes>();
    x->set_uid(X_UID)
        .set_name("X")
        .set_dim({problem.n, problem.c, problem.hi, problem.wi})
        .set_stride({problem.c * problem.hi * problem.wi, 1, problem.wi * problem.c, problem.c})
        .set_data_type(dtype)
        .set_alignment(alignment);

    ConvWgradAttributes attributes;
    attributes.set_name("gfx950_conv_wgrad")
        .set_padding({problem.padH, problem.padW})
        .set_stride({problem.strideH, problem.strideW})
        .set_dilation({problem.dilationH, problem.dilationW});
    const auto dw = graph->conv_wgrad(dy, x, attributes);
    // dW [K, C/groups, Y, X] stored KYXC over the group's channels.
    const auto cpg = problem.cpg();
    dw->set_uid(DW_UID)
        .set_name("DW")
        .set_dim({problem.k, cpg, problem.y, problem.x})
        .set_stride({cpg * problem.y * problem.x, 1, problem.x * cpg, cpg})
        .set_output(true)
        .set_data_type(dtype)
        .set_alignment(alignment);
    return graph;
}

/// A dense shape whose only direct candidates are direct_wgrad_tiled (cpg a multiple of 8,
/// no group): the folded families bake a depthwise or small per-group channel count.
WgradProblem denseTiledProblem()
{
    WgradProblem problem;
    problem.c = 64;
    problem.k = 64;
    problem.hi = 32;
    problem.wi = 32;
    return problem;
}

} // namespace

class IntegrationGpuGfx950ConvWgrad
    : public IntegrationGraphVerificationHarness<hipdnn_data_sdk::types::half, int>
{
protected:
    using Base = IntegrationGraphVerificationHarness<hipdnn_data_sdk::types::half, int>;

    void SetUp() override
    {
        Base::SetUp();
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDeviceProperties(&properties, _deviceId), hipSuccess);
        if(!hipdnn_plugin_sdk::archMatches(
               properties.gcnArchName, ARCH, hipdnn_plugin_sdk::ArchMatchMode::PREFIX))
        {
            GTEST_SKIP() << "The packaged convolution family requires " << ARCH;
        }
    }

    static int64_t engineId()
    {
        return hipdnn_data_sdk::utilities::engineNameToId(ENGINE_NAME);
    }

    /// Fills the workspace with a nonzero pattern before every execute, so a plan that
    /// reads its scratch before fully overwriting or zeroing it (the two-stage reduce's
    /// atomic-add stage, the folded direct variants' fold stage) fails instead of
    /// passing by accident on a freshly allocated buffer that happens to start at zero.
    void prepareWorkspace(void* workspace, size_t bytes) override
    {
        if(bytes > 0)
        {
            ASSERT_EQ(hipMemsetAsync(workspace, WORKSPACE_POISON, bytes, _stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
        }
    }

    /// Runs the built plan once directly (computing the CPU reference), then captures one
    /// execute() into a HIP graph and replays it twice. Before every replay the outputs are
    /// sentinel-filled and the workspace poisoned, so a replay that skips its own zero-fill
    /// (an atomic epilogue onto dW, a two-stage workspace) or writes outside the captured
    /// stream fails. hipStreamCaptureModeThreadLocal makes execute() fail if it calls a
    /// capture-unsafe API (a blocking copy, an allocation) on this thread.
    void verifyCapturedExecute(Graph& graph, GraphVerificationContext& context, unsigned int seed)
    {
        VerificationRun run;
        ASSERT_NO_FATAL_FAILURE(prepareVerification(context, seed, run));
        ASSERT_NO_FATAL_FAILURE(executeAndValidate(run, graph, _handle));

        int64_t workspaceSize = 0;
        auto result = graph.get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        const hipdnn_data_sdk::utilities::Workspace workspace(static_cast<size_t>(workspaceSize));

        run.gpuBundle.sentinelFillOutputTensors();
        auto variantPack = run.gpuBundle.toDeviceVariantPack();
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);

        hipGraph_t captured = nullptr;
        ASSERT_EQ(hipStreamBeginCapture(_stream, hipStreamCaptureModeThreadLocal), hipSuccess);
        result = graph.execute(_handle, variantPack, workspace.get());
        ASSERT_EQ(hipStreamEndCapture(_stream, &captured), hipSuccess);
        ASSERT_EQ(result.code, ErrorCode::OK) << "execute under capture: " << result.err_msg;
        ASSERT_NE(captured, nullptr);
        hipGraphExec_t replay = nullptr;
        ASSERT_EQ(hipGraphInstantiate(&replay, captured, nullptr, nullptr, 0), hipSuccess);

        for(int pass = 0; pass < 2; ++pass)
        {
            run.gpuBundle.sentinelFillOutputTensors();
            variantPack = run.gpuBundle.toDeviceVariantPack();
            ASSERT_NO_FATAL_FAILURE(
                prepareWorkspace(workspace.get(), static_cast<size_t>(workspaceSize)));
            ASSERT_EQ(hipGraphLaunch(replay, _stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
            for(const auto& output : run.outputs)
            {
                const auto& gpuTensor = run.gpuBundle.tensors.at(output.uid);
                gpuTensor->markDeviceModified();
                EXPECT_TRUE(
                    output.validator->allClose(*run.cpuBundle.tensors.at(output.uid), *gpuTensor))
                    << "graph replay " << pass << " mismatch in tensor " << output.name;
            }
        }
        EXPECT_EQ(hipGraphExecDestroy(replay), hipSuccess);
        EXPECT_EQ(hipGraphDestroy(captured), hipSuccess);
    }
};

TEST_P(IntegrationGpuGfx950ConvWgrad, DenseImplicitGemmSingleStageMatchesCpuReference)
{
    const WgradProblem problem;
    const auto graph = buildWgradGraph(DataType::HALF, problem);
    // split_k=1 pins the plain write-once epilogue, so this case proves the implicit-GEMM
    // kernel itself, independent of the atomic/reduce machinery the other two cases cover.
    const std::vector<KnobSetting> knobs{KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                                         KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
                                         KnobSetting(SPLIT_K_KNOB, int64_t{1})};
    ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), knobs));

    GraphVerificationContext context(*graph);
    registerValidatorsForOutputs(context, problem.termCount());
    verifyBuiltGraph(context, /*seed=*/0);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, DepthwiseFoldedDirectMatchesCpuReference)
{
    WgradProblem problem;
    problem.c = 16;
    problem.k = 16;
    problem.groups = 16;
    problem.hi = 16;
    problem.wi = 16;
    problem.y = 3;
    problem.x = 3;
    problem.strideH = 2;
    problem.strideW = 2;
    problem.padH = 1;
    problem.padW = 1;
    const auto graph = buildWgradGraph(DataType::HALF, problem);
    // Every direct family admissible for a depthwise (cpg=kpg=1) shape other than
    // direct_wgrad_tiled (which needs cpg a multiple of 8, impossible at cpg=1) is a folded
    // variant (isFoldedVariant): it stores one partial slot per partition into a scratch
    // workspace, and direct_wgrad_fold sums them into dW. Pinning only kernel_family and
    // letting the scorer pick among the depthwise-admissible candidates still proves that
    // two-kernel pipeline end to end, without needing direct_variant's ordinal encoding.
    const std::vector<KnobSetting> knobs{KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY)};
    ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), knobs));

    GraphVerificationContext context(*graph);
    registerValidatorsForOutputs(context, problem.termCount());
    verifyBuiltGraph(context, /*seed=*/1);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, TwoStageReduceMatchesCpuReferenceOverAPoisonedWorkspace)
{
    const WgradProblem problem;
    const auto graph = buildWgradGraph(DataType::HALF, problem);
    // two_stage=1: an f32-atomic-add implicit-GEMM kernel accumulates partials into the
    // scratch workspace (which SetUp's prepareWorkspace() poisons beforehand), then
    // direct_wgrad_reduce folds the ws_replicas slabs and casts the result into dW. This is
    // the single most safety-critical path this engine adds -- a missing zero-fill before
    // the atomic-add stage would corrupt every output here.
    const std::vector<KnobSetting> knobs{KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                                         KnobSetting(TWO_STAGE_KNOB, int64_t{1})};
    ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), knobs));

    GraphVerificationContext context(*graph);
    registerValidatorsForOutputs(context, problem.termCount());
    verifyBuiltGraph(context, /*seed=*/2);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, GroupedImplicitGemmMatchesCpuReference)
{
    WgradProblem problem;
    problem.c = 64;
    problem.k = 64;
    problem.groups = 4;
    const auto graph = buildWgradGraph(DataType::HALF, problem);
    // A grouped (cpg=kpg=16) shape on the single-stage implicit-GEMM kernel: proves the
    // per-group offsets of implicitGemmKernargs, which the dense cases leave at zero.
    const std::vector<KnobSetting> knobs{KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                                         KnobSetting(TWO_STAGE_KNOB, int64_t{0})};
    ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), knobs));

    GraphVerificationContext context(*graph);
    registerValidatorsForOutputs(context, problem.termCount());
    verifyBuiltGraph(context, /*seed=*/3);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, AtomicEpilogueInstanceAtDegreeOneOverwritesDw)
{
    WgradProblem problem;
    problem.c = 256;
    problem.k = 256;
    const auto graph = buildWgradGraph(DataType::HALF, problem);
    // split_k=2 pins a catalog row compiled with the atomic epilogue. On this shape (a short
    // N*Ho*Wo reduction into a wide dW) the split-K resolver launches it at degree 1 for
    // every catalog tile, so the kernel atomic-adds a single pass into dW. dW starts out
    // holding the harness's random data, so the plan must zero it first: without that the
    // result is the reference plus the stale contents.
    const std::vector<KnobSetting> knobs{KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                                         KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
                                         KnobSetting(SPLIT_K_KNOB, int64_t{2})};
    ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), knobs));

    GraphVerificationContext context(*graph);
    registerValidatorsForOutputs(context, problem.termCount());
    verifyBuiltGraph(context, /*seed=*/4);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, TiledFp32DwCastMatchesCpuReferenceOverAPoisonedWorkspace)
{
    const auto problem = denseTiledProblem();
    const auto graph = buildWgradGraph(DataType::HALF, problem);
    // dw16=0, one_split=0: a direct_wgrad_tiled kernel f32-atomic-adds its splits into the
    // scratch workspace (poisoned beforehand, so a missing zero-fill corrupts every output),
    // then direct_wgrad_reduce at one replica casts it into the native-width dW.
    const std::vector<KnobSetting> knobs{KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
                                         KnobSetting(DW16_KNOB, int64_t{0}),
                                         KnobSetting(ONE_SPLIT_KNOB, int64_t{0})};
    ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), knobs));

    GraphVerificationContext context(*graph);
    registerValidatorsForOutputs(context, problem.termCount());
    verifyBuiltGraph(context, /*seed=*/9);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, GraphCaptureReplayMatchesCpuReference)
{
    // One plan of each shape whose execute() does more than a single launch: a zero-fill
    // of dW before an atomic epilogue, a two-stage workspace zero-fill plus reduce, and a
    // folded direct pipeline over a workspace, and an fp32-dW tiled kernel's workspace
    // zero-fill plus cast.
    WgradProblem wide;
    wide.c = 256;
    wide.k = 256;
    WgradProblem depthwise;
    depthwise.c = 16;
    depthwise.k = 16;
    depthwise.groups = 16;
    depthwise.hi = 16;
    depthwise.wi = 16;
    depthwise.strideH = 2;
    depthwise.strideW = 2;
    struct Case
    {
        const char* name;
        WgradProblem problem;
        std::vector<KnobSetting> knobs;
    };
    const std::array<Case, 4> cases{{
        {"atomic epilogue",
         wide,
         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
          KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
          KnobSetting(SPLIT_K_KNOB, int64_t{2})}},
        {"two-stage reduce",
         WgradProblem{},
         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
          KnobSetting(TWO_STAGE_KNOB, int64_t{1})}},
        {"folded direct", depthwise, {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY)}},
        {"fp32-dW tiled cast",
         denseTiledProblem(),
         {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
          KnobSetting(DW16_KNOB, int64_t{0}),
          KnobSetting(ONE_SPLIT_KNOB, int64_t{0})}},
    }};
    unsigned int seed = 5;
    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.name);
        const auto graph = buildWgradGraph(DataType::HALF, testCase.problem);
        ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), testCase.knobs));
        GraphVerificationContext context(*graph);
        registerValidatorsForOutputs(context, testCase.problem.termCount());
        ASSERT_NO_FATAL_FAILURE(verifyCapturedExecute(*graph, context, seed++));
    }
}

// The device cases run once each, not per parameter: a one-value instantiation under the
// Standard prefix keeps them out of the quick tier.
INSTANTIATE_TEST_SUITE_P(Standard, IntegrationGpuGfx950ConvWgrad, ::testing::Values(0));

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HKP_TEST_GFX950_CONV_WGRAD_AOT
