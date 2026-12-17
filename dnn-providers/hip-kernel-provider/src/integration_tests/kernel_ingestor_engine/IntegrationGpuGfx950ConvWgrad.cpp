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
#include <hipdnn_data_sdk/utilities/Workspace.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"

/// @file IntegrationGpuGfx950ConvWgrad.cpp
/// hipkernel:Gfx950ConvWgradAot end to end on the GPU: builds a backward-filter (wgrad)
/// graph through the hipDNN frontend, pins a plan on this engine with explicit knobs (so
/// the heuristic's own ranking cannot hide a wrong pick), executes it, and checks the
/// result against CpuReferenceGraphExecutor (ConvolutionWrwAttributes is already wired
/// into it -- no hand-written reference is needed). Every case runs once per packaged
/// dtype (fp16 and bf16).
///
/// The cases cover each plan shape the engine builds: a single-stage implicit-GEMM kernel
/// writing dW directly; a two-stage implicit-GEMM pipeline (an f32-atomic-add kernel into
/// a scratch workspace, then direct_wgrad_reduce folds its replicas and casts into dW); a
/// grouped implicit-GEMM problem; an atomic-epilogue catalog row the split-K resolver
/// launches at degree 1, which must zero dW before it accumulates; the folded direct
/// pipelines (a kernel that stores partial slots into a scratch workspace, then
/// direct_wgrad_fold sums them into dW) for a depthwise shape and, on a grouped shape with
/// eight channels per group, for the gather and grouped-MFMA families; and
/// direct_wgrad_tiled in each mode the catalog ships -- dw16 (the kernel stores the
/// native-width dW itself) and the two wide-dW modes (the kernel adds, or with one_split
/// stores, fp32 into a zeroed workspace, and the one-replica direct_wgrad_reduce casts it
/// into dW). The last case captures execute() into a HIP graph and replays it, which the
/// UED's supports_graph_capture note rests on.
///
/// Every case runs its plan twice. The first run uses the harness's own buffers, with the
/// workspace poisoned before the execute, so a plan that forgot to zero or fully overwrite
/// its scratch fails instead of passing on a freshly allocated (and incidentally zero)
/// buffer. The second run binds dW and the workspace to buffers of their exact size plus a
/// trailing guard region, all filled with a poison pattern, and checks the result again and
/// that no guard byte changed: a kernel writing past the end of either buffer (an fp32 store
/// into the 2-byte dW, say) fails there.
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
/// Only direct_wgrad_gather instances carry gather_grouped=1, and only
/// direct_wgrad_grouped_mfma ones a nonzero wave_q4, so each knob pins its family.
constexpr const char* GATHER_GROUPED_KNOB = "gather_grouped";
constexpr const char* WAVE_Q4_KNOB = "wave_q4";
/// The engine's 16-bit atomic opt-out: 1 only on single-stage split-K instances (the packed
/// 16-bit atomic into dW); a pin of 0 keeps every other instance, helpers included.
constexpr const char* ATOMIC_16BIT_KNOB = "atomic_16bit_split_k";
constexpr int64_t IMPLICIT_GEMM_FAMILY = 0;
constexpr int64_t DIRECT_FAMILY = 1;

constexpr int64_t DY_UID = 1;
constexpr int64_t X_UID = 2;
constexpr int64_t DW_UID = 3;

/// The poison byte of workspaces, guarded dW buffers and guard regions. Repeated, it reads
/// as a large finite value at every width the engine's buffers hold (fp32 0x7B7B7B7B,
/// fp16/bf16 0x7B7B), so a plan that accumulates onto it instead of zeroing first, or
/// leaves part of dW unwritten, fails the comparison. (A pattern such as 0xAA reads as a
/// tiny fp32 or bf16 value and would hide a missing zero-fill.)
constexpr unsigned char POISON = 0x7B;
/// Bytes of guard after each guarded buffer.
constexpr size_t GUARD_BYTES = 4096;

/// A device buffer of @p bytes followed by GUARD_BYTES of guard, all poisoned.
class GuardedDeviceBuffer
{
public:
    GuardedDeviceBuffer(size_t bytes, hipStream_t stream)
        : _bytes(bytes)
        , _storage(bytes + GUARD_BYTES)
    {
        EXPECT_EQ(hipMemsetAsync(_storage.get(), POISON, bytes + GUARD_BYTES, stream), hipSuccess);
        EXPECT_EQ(hipStreamSynchronize(stream), hipSuccess);
    }

    void* get() const
    {
        return _storage.get();
    }

    /// How many guard bytes no longer hold the poison byte.
    size_t corruptedGuardBytes() const
    {
        std::vector<unsigned char> guard(GUARD_BYTES);
        EXPECT_EQ(hipMemcpy(guard.data(),
                            static_cast<const char*>(_storage.get()) + _bytes,
                            GUARD_BYTES,
                            hipMemcpyDeviceToHost),
                  hipSuccess);
        size_t corrupted = 0;
        for(const auto byte : guard)
        {
            corrupted += byte != POISON ? 1 : 0;
        }
        return corrupted;
    }

private:
    size_t _bytes;
    hipdnn_data_sdk::utilities::Workspace<> _storage;
};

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

/// A depthwise (cpg=kpg=1) stride-2 shape: its direct candidates are the folded depthwise
/// families.
WgradProblem depthwiseProblem()
{
    WgradProblem problem;
    problem.c = 16;
    problem.k = 16;
    problem.groups = 16;
    problem.hi = 16;
    problem.wi = 16;
    problem.strideH = 2;
    problem.strideW = 2;
    return problem;
}

/// A grouped shape with eight channels per group (cpg=kpg=8), which the gather and
/// grouped-MFMA folded families serve: their fold sums KH*KW*cpg taps per output.
WgradProblem grouped8Problem()
{
    WgradProblem problem;
    problem.c = 64;
    problem.k = 64;
    problem.groups = 8;
    return problem;
}

/// A wide dW (C=K=256) on a short reduction, where the split-K resolver launches the
/// atomic-epilogue catalog rows at degree 1.
WgradProblem wideProblem()
{
    WgradProblem problem;
    problem.c = 256;
    problem.k = 256;
    return problem;
}

/// A long N*Ho*Wo reduction into a narrow dW, where the split-K resolver splits an implicit
/// instance deeply (single-stage at the packed 16-bit atomic, or two-stage).
WgradProblem longReductionProblem()
{
    WgradProblem problem;
    problem.n = 32;
    problem.hi = 28;
    problem.wi = 28;
    problem.c = 16;
    problem.k = 16;
    return problem;
}

std::string dtypeName(const ::testing::TestParamInfo<DataType>& info)
{
    return info.param == DataType::BFLOAT16 ? "Bfp16" : "Fp16";
}

} // namespace

class IntegrationGpuGfx950ConvWgrad
    : public IntegrationGraphVerificationHarness<hipdnn_data_sdk::types::half, DataType>
{
protected:
    using Base = IntegrationGraphVerificationHarness<hipdnn_data_sdk::types::half, DataType>;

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

    static DataType dtype()
    {
        return GetParam();
    }

    /// Registers the dW validator for @p problem at this case's dtype. The harness counts
    /// tolerance in epsilons of its fp16 element type; bf16 keeps 3 fewer mantissa bits, so
    /// the same K-term budget is 8 times as many fp16 epsilons.
    void registerValidators(GraphVerificationContext& context, const WgradProblem& problem)
    {
        const float scale = dtype() == DataType::BFLOAT16 ? 8.0f : 1.0f;
        registerValidatorsForOutputs(context, problem.termCount() * scale);
    }

    /// Fills the workspace with a nonzero pattern before every execute, so a plan that
    /// reads its scratch before fully overwriting or zeroing it (the two-stage reduce's
    /// atomic-add stage, the folded direct variants' fold stage, the wide-dW tiled cast)
    /// fails instead of passing by accident on a freshly allocated buffer that happens to
    /// start at zero.
    void prepareWorkspace(void* workspace, size_t bytes) override
    {
        if(bytes > 0)
        {
            ASSERT_EQ(hipMemsetAsync(workspace, POISON, bytes, _stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
        }
    }

    /// Builds @p problem's graph at this case's dtype, pins its plan on this engine with
    /// @p knobs, runs it through the harness (checking dW against the CPU reference), then
    /// runs it again over guarded buffers (executeGuarded).
    void verifyPinned(const WgradProblem& problem,
                      const std::vector<KnobSetting>& knobs,
                      unsigned int seed)
    {
        const auto graph = buildWgradGraph(dtype(), problem);
        ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), knobs));
        GraphVerificationContext context(*graph);
        registerValidators(context, problem);
        VerificationRun run;
        ASSERT_NO_FATAL_FAILURE(prepareVerification(context, seed, run));
        ASSERT_NO_FATAL_FAILURE(executeAndValidate(run, *graph, _handle));
        ASSERT_NO_FATAL_FAILURE(executeGuarded(*graph, run));
    }

    /// Runs the built plan with dW and the workspace bound to buffers of their exact size
    /// followed by a guard region, every byte poisoned, then checks dW against the run's
    /// reference and that neither guard region changed.
    void executeGuarded(Graph& graph, VerificationRun& run)
    {
        int64_t workspaceSize = 0;
        auto result = graph.get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        const GuardedDeviceBuffer workspace(static_cast<size_t>(workspaceSize), _stream);

        auto& dwTensor = run.gpuBundle.getTensor(DW_UID);
        const size_t dwBytes = dwTensor.elementSpace() * dwTensor.elementSize();
        const GuardedDeviceBuffer dw(dwBytes, _stream);

        auto variantPack = run.gpuBundle.toDeviceVariantPack();
        variantPack[DW_UID] = dw.get();
        result = graph.execute(_handle, variantPack, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);

        EXPECT_EQ(workspace.corruptedGuardBytes(), 0U)
            << "a step wrote past the end of the " << workspaceSize << "-byte workspace";
        EXPECT_EQ(dw.corruptedGuardBytes(), 0U)
            << "a step wrote past the end of the " << dwBytes << "-byte dW";

        ASSERT_EQ(hipMemcpy(dwTensor.rawDeviceData(), dw.get(), dwBytes, hipMemcpyDeviceToDevice),
                  hipSuccess);
        dwTensor.markDeviceModified();
        for(const auto& output : run.outputs)
        {
            EXPECT_TRUE(output.validator->allClose(*run.cpuBundle.tensors.at(output.uid),
                                                   *run.gpuBundle.tensors.at(output.uid)))
                << "guarded run mismatch in tensor " << output.name;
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
    // split_k=1 pins the plain write-once epilogue, so this case proves the implicit-GEMM
    // kernel itself, independent of the atomic/reduce machinery the other cases cover.
    verifyPinned(WgradProblem{},
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
                  KnobSetting(SPLIT_K_KNOB, int64_t{1})},
                 /*seed=*/0);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, DepthwiseFoldedDirectMatchesCpuReference)
{
    // Every direct family admissible for a depthwise (cpg=kpg=1) shape other than
    // direct_wgrad_tiled (which needs cpg a multiple of 8, impossible at cpg=1) is a folded
    // variant (isFoldedVariant): it stores one partial slot per partition into a scratch
    // workspace, and direct_wgrad_fold sums them into dW. Pinning only kernel_family and
    // letting the scorer pick among the depthwise-admissible candidates still proves that
    // two-kernel pipeline end to end, without needing direct_variant's ordinal encoding.
    verifyPinned(depthwiseProblem(), {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY)}, /*seed=*/1);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, GroupedGatherFoldMatchesCpuReference)
{
    // direct_wgrad_gather on cpg=8: its fold sums KH*KW*cpg taps per output, the per-channel
    // tap count a depthwise shape never exercises.
    verifyPinned(grouped8Problem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
                  KnobSetting(GATHER_GROUPED_KNOB, int64_t{1})},
                 /*seed=*/10);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, GroupedMfmaFoldMatchesCpuReference)
{
    // direct_wgrad_grouped_mfma on cpg=kpg=8, the other folded family whose fold taps scale
    // with cpg.
    verifyPinned(
        grouped8Problem(),
        {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY), KnobSetting(WAVE_Q4_KNOB, int64_t{1})},
        /*seed=*/11);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, TwoStageReduceMatchesCpuReferenceOverAPoisonedWorkspace)
{
    // two_stage=1: an f32-atomic-add implicit-GEMM kernel accumulates partials into the
    // scratch workspace (poisoned beforehand), then direct_wgrad_reduce folds the
    // ws_replicas slabs and casts the result into dW. A missing zero-fill before the
    // atomic-add stage would corrupt every output here.
    verifyPinned(WgradProblem{},
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{1})},
                 /*seed=*/2);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, GroupedImplicitGemmMatchesCpuReference)
{
    // A grouped (cpg=kpg=16) shape on the single-stage implicit-GEMM kernel: proves the
    // per-group offsets of implicitGemmKernargs, which the dense cases leave at zero.
    WgradProblem problem;
    problem.c = 64;
    problem.k = 64;
    problem.groups = 4;
    verifyPinned(problem,
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{0})},
                 /*seed=*/3);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, AtomicEpilogueInstanceAtDegreeOneOverwritesDw)
{
    // split_k=2 pins a catalog row compiled with the atomic epilogue. On this shape (a short
    // N*Ho*Wo reduction into a wide dW) the split-K resolver launches it at degree 1 for
    // every catalog tile, so the kernel atomic-adds a single pass into dW. dW starts out
    // holding the harness's random data (or, in the guarded run, the poison pattern), so the
    // plan must zero it first: without that the result is the reference plus the stale
    // contents.
    verifyPinned(wideProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
                  KnobSetting(SPLIT_K_KNOB, int64_t{2})},
                 /*seed=*/4);
}

// The provider's only 16-bit atomic opt-out is an engine-config pin of atomic_16bit_split_k=0.
// Through the SDK's knob filter it leaves no single-stage split-K instance: a pin that asks
// for one as well finds no plan. Positive control first: the same request pinning the knob
// to 1 builds a plan, so the refusal is the knob's value, not a misspelt knob or a request
// the engine refuses anyway.
TEST_P(IntegrationGpuGfx950ConvWgrad, Atomic16BitPinLeavesNoSingleStageSplitKInstance)
{
    const auto plan = [&](int64_t atomic16Bit) {
        const auto graph = buildWgradGraph(dtype(), longReductionProblem());
        auto result = graph->build_operation_graph(_handle);
        if(result.code != ErrorCode::OK)
        {
            return result;
        }
        result = graph->create_execution_plan_ext(
            engineId(),
            {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
             KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
             KnobSetting(SPLIT_K_KNOB, int64_t{2}),
             KnobSetting(ATOMIC_16BIT_KNOB, atomic16Bit)});
        if(result.code == ErrorCode::OK)
        {
            result = graph->check_support();
        }
        if(result.code == ErrorCode::OK)
        {
            result = graph->build_plans();
        }
        return result;
    };
    const auto allowed = plan(1);
    ASSERT_EQ(allowed.code, ErrorCode::OK)
        << "control: no single-stage split-K plan even with atomic_16bit_split_k=1: "
        << allowed.err_msg;
    EXPECT_NE(plan(0).code, ErrorCode::OK)
        << "a single-stage split-K instance survived atomic_16bit_split_k=0";
}

// Under the same pin the implicit-GEMM family still serves a long reduction (two-stage or
// unsplit only, as the filter leaves nothing else), and a two-stage plan still finds its
// Stage 2 reduce helper (which states 0): dW matches the CPU reference.
TEST_P(IntegrationGpuGfx950ConvWgrad, Atomic16BitPinKeepsTwoStageAndItsHelper)
{
    verifyPinned(longReductionProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(ATOMIC_16BIT_KNOB, int64_t{0})},
                 /*seed=*/7);
    verifyPinned(longReductionProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{1}),
                  KnobSetting(ATOMIC_16BIT_KNOB, int64_t{0})},
                 /*seed=*/8);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, TiledDw16StoresNativeDwMatchesCpuReference)
{
    // dw16=1 (with one_split, the only combination the catalog ships): the kernel stores
    // the native-width dW whole, with no workspace and no cast.
    verifyPinned(denseTiledProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
                  KnobSetting(DW16_KNOB, int64_t{1}),
                  KnobSetting(ONE_SPLIT_KNOB, int64_t{1})},
                 /*seed=*/12);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, TiledWideDwCastMatchesCpuReferenceOverAPoisonedWorkspace)
{
    // dw16=0, one_split=0: a direct_wgrad_tiled kernel f32-atomic-adds its splits into the
    // scratch workspace (poisoned beforehand, so a missing zero-fill corrupts every output),
    // then direct_wgrad_reduce at one replica casts it into the native-width dW.
    verifyPinned(denseTiledProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
                  KnobSetting(DW16_KNOB, int64_t{0}),
                  KnobSetting(ONE_SPLIT_KNOB, int64_t{0})},
                 /*seed=*/9);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, TiledOneSplitWideDwCastMatchesCpuReference)
{
    // dw16=0, one_split=1: the kernel stores (rather than adds) fp32 into the workspace in
    // one split, then the one-replica reduce casts it into dW.
    verifyPinned(denseTiledProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
                  KnobSetting(DW16_KNOB, int64_t{0}),
                  KnobSetting(ONE_SPLIT_KNOB, int64_t{1})},
                 /*seed=*/13);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, GraphCaptureReplayMatchesCpuReference)
{
    // One plan of each shape whose execute() does more than a single launch: a zero-fill
    // of dW before an atomic epilogue, a two-stage workspace zero-fill plus reduce, a
    // folded direct pipeline over a workspace, and a wide-dW tiled kernel's workspace
    // zero-fill plus cast.
    struct Case
    {
        const char* name;
        WgradProblem problem;
        std::vector<KnobSetting> knobs;
    };
    const std::array<Case, 4> cases{{
        {"atomic epilogue",
         wideProblem(),
         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
          KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
          KnobSetting(SPLIT_K_KNOB, int64_t{2})}},
        {"two-stage reduce",
         WgradProblem{},
         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
          KnobSetting(TWO_STAGE_KNOB, int64_t{1})}},
        {"folded direct", depthwiseProblem(), {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY)}},
        {"wide-dW tiled cast",
         denseTiledProblem(),
         {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
          KnobSetting(DW16_KNOB, int64_t{0}),
          KnobSetting(ONE_SPLIT_KNOB, int64_t{0})}},
    }};
    unsigned int seed = 5;
    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.name);
        const auto graph = buildWgradGraph(dtype(), testCase.problem);
        ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), testCase.knobs));
        GraphVerificationContext context(*graph);
        registerValidators(context, testCase.problem);
        ASSERT_NO_FATAL_FAILURE(verifyCapturedExecute(*graph, context, seed++));
    }
}

// Each case runs once per packaged dtype, under the Standard prefix, which keeps the device
// cases out of the quick tier.
INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx950ConvWgrad,
                         ::testing::Values(DataType::HALF, DataType::BFLOAT16),
                         dtypeName);

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HKP_TEST_GFX950_CONV_WGRAD_AOT
