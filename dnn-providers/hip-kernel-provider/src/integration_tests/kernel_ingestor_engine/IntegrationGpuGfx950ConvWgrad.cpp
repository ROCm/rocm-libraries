// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HKP_TEST_GFX950_CONV_WGRAD_AOT)

#include <cstdint>
#include <cstddef>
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
/// freshly allocated (and incidentally zero) buffer.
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

} // namespace

class IntegrationGpuGfx950ConvWgrad : public IntegrationGraphVerificationHarness<hipdnn_data_sdk::types::half, int>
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
};

TEST_F(IntegrationGpuGfx950ConvWgrad, DenseImplicitGemmSingleStageMatchesCpuReference)
{
    const WgradProblem problem;
    auto graph = buildWgradGraph(DataType::HALF, problem);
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

TEST_F(IntegrationGpuGfx950ConvWgrad, DepthwiseFoldedDirectMatchesCpuReference)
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
    auto graph = buildWgradGraph(DataType::HALF, problem);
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

TEST_F(IntegrationGpuGfx950ConvWgrad, TwoStageReduceMatchesCpuReferenceOverAPoisonedWorkspace)
{
    const WgradProblem problem;
    auto graph = buildWgradGraph(DataType::HALF, problem);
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

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HKP_TEST_GFX950_CONV_WGRAD_AOT
