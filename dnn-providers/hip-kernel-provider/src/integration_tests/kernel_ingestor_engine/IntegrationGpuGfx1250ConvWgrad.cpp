// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HKP_TEST_GFX1250_CONV_WGRAD_AOT)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_frontend/attributes/ConvolutionWgradAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_frontend/knob/KnobSetting.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"
#include "ScopedPluginLogCapture.hpp"

/// @file IntegrationGpuGfx1250ConvWgrad.cpp
/// hipkernel:Gfx1250ConvWgradAot end to end on the GPU, as IntegrationGpuGfx950ConvWgrad.cpp
/// for gfx950: builds a backward-filter (wgrad) graph through the hipDNN frontend, pins a
/// plan on this engine with explicit knobs, executes it, and checks dW against
/// CpuReferenceGraphExecutor, once per packaged dtype (fp16 and bf16).
///
/// The implicit-GEMM cases cover each plan shape: a single-stage kernel writing dW once,
/// the packed 16-bit atomic split-K (dW zeroed, then the split adds), and a two-stage
/// pipeline (an f32-atomic workspace, then direct_wgrad_reduce folds its replicas into dW).
/// The direct cases pin every direct family the shipped catalog holds, through the
/// direct_variant knob, on a graph built from the family's own baked capability: the
/// families adding fp32 into a zeroed workspace that the reduce helper folds into the 16-bit
/// dW (direct_wgrad, small_c, small_k, the depthwise FMA and WMMA kernels at their replica
/// count, and the dense WMMA kernel at one), and the folded ones (dw_cols, grouped WMMA)
/// whose fold sums their partial slots into dW. Every case runs twice, the second time
/// over guarded, poisoned dW and workspace buffers.
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hip_kernel_provider::test_utilities;

namespace
{

constexpr const char* ENGINE_NAME = "hipkernel:Gfx1250ConvWgradAot";
constexpr const char* ARCH = "gfx1250";
/// The shipped bundle's descriptor files are named after this prefix.
constexpr const char* DESCRIPTOR_PREFIX = "gfx1250_conv_wgrad_aot";
/// The knob that forces a kernel family: the direct_variant KMD field.
constexpr const char* FAMILY_KNOB = "direct_variant";

constexpr const char* KERNEL_FAMILY_KNOB = "kernel_family";
constexpr const char* SPLIT_K_KNOB = "split_k";
constexpr const char* TWO_STAGE_KNOB = "two_stage";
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
    /// The number of terms each dW[k,c,r,s] sums: one per (n, output pixel).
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
    graph->set_name("gfx1250_conv_wgrad")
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
    attributes.set_name("gfx1250_conv_wgrad")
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

/// A depthwise (cpg=kpg=1) 3x3 shape at 64 channels: the depthwise direct families serve it.
WgradProblem depthwiseProblem()
{
    WgradProblem problem;
    problem.c = 64;
    problem.k = 64;
    problem.groups = 64;
    problem.hi = 32;
    problem.wi = 32;
    return problem;
}

/// A wide dW (C=K=256) on a short reduction, where the split-K resolver launches the
/// atomic-epilogue catalog rows at degree 1: N*Ho*Wo = 98 terms is under two K slices at
/// either dtype's slice floor (64 for fp16, 256 for bf16).
WgradProblem wideProblem()
{
    WgradProblem problem;
    problem.c = 256;
    problem.k = 256;
    problem.hi = 7;
    problem.wi = 7;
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

/// One direct kernel of the shipped bundle: its family, dtype and baked capability.
struct DirectKernel
{
    std::string family;
    std::string dtype;
    int64_t filterH = 0;
    int64_t filterW = 0;
    int64_t stride = 1;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t cpg = 0; ///< 0: taken at run time.
    int64_t kpg = 0;
    int64_t channels = 0; ///< direct_wgrad_dw_cols' baked channel count.
};

/// The shipped bundle under HIPDNN_DESCRIPTOR_RUNTIME_DIR, read once: every direct kernel,
/// and the ordinal the engine gives each direct_variant value (the sorted distinct values
/// over the whole catalog, helpers and implicit GEMM's "none" included).
struct ShippedCatalog
{
    std::vector<DirectKernel> direct;
    std::map<std::string, int64_t> familyOrdinals;
};

const ShippedCatalog& shippedCatalog()
{
    static const ShippedCatalog s_catalog = [] {
        ShippedCatalog catalog;
        const std::filesystem::path root
            = hipdnn_data_sdk::utilities::getEnv("HIPDNN_DESCRIPTOR_RUNTIME_DIR");
        std::error_code error;
        if(root.empty() || !std::filesystem::is_directory(root, error))
        {
            return catalog;
        }
        const std::string prefix = std::string(DESCRIPTOR_PREFIX) + "_";
        const std::string suffix = ".kdp.json";
        std::set<std::string> families;
        std::vector<std::filesystem::path> shards;
        for(auto it = std::filesystem::recursive_directory_iterator(root, error);
            !error && it != std::filesystem::recursive_directory_iterator();
            it.increment(error))
        {
            const auto name = it->path().filename().string();
            if(name.size() > prefix.size() + suffix.size() && name.rfind(prefix, 0) == 0
               && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
            {
                shards.push_back(it->path());
            }
        }
        std::sort(shards.begin(), shards.end());
        for(const auto& shard : shards)
        {
            std::ifstream stream(shard);
            const auto document = nlohmann::json::parse(stream);
            for(const auto& kernel : document.at("kernelDescriptors"))
            {
                const auto& metadata = kernel.at("metadata");
                const auto field = [&](const char* name, int64_t fallback) {
                    return metadata.contains(name) ? metadata.at(name).get<int64_t>() : fallback;
                };
                const auto family = metadata.contains(FAMILY_KNOB)
                                        ? metadata.at(FAMILY_KNOB).get<std::string>()
                                        : std::string("none");
                families.insert(family);
                if(field("kernel_family", 0) != DIRECT_FAMILY)
                {
                    continue;
                }
                catalog.direct.push_back(DirectKernel{family,
                                                      metadata.at("dtype").get<std::string>(),
                                                      field("filter_h", 0),
                                                      field("filter_w", 0),
                                                      field("stride_h", 1),
                                                      field("pad_h", 0),
                                                      field("pad_w", 0),
                                                      field("cpg", 0),
                                                      field("kpg", 0),
                                                      field("channels", 0)});
            }
        }
        int64_t ordinal = 0;
        for(const auto& family : families)
        {
            catalog.familyOrdinals[family] = ordinal++;
        }
        return catalog;
    }();
    return s_catalog;
}

/// Graphs on @p kernel's own baked capability, smallest first, for the case to try until
/// the engine builds a plan for one: the runtime channel counts 64, a depthwise family at
/// 64 channels (dw_cols at its baked count), and spatial extents that keep the strips and
/// vector loads of the depthwise and small-channel kernels whole.
std::vector<WgradProblem> problemsFor(const DirectKernel& kernel)
{
    std::vector<WgradProblem> out;
    for(const int64_t hw : {32, 64, 16, 66, 34})
    {
        WgradProblem problem;
        problem.n = 2;
        problem.hi = hw;
        problem.wi = hw;
        problem.y = kernel.filterH;
        problem.x = kernel.filterW;
        problem.strideH = kernel.stride;
        problem.strideW = kernel.stride;
        problem.padH = kernel.padH;
        problem.padW = kernel.padW;
        const bool depthwise = kernel.cpg == 1 && kernel.kpg == 1;
        if(depthwise)
        {
            problem.groups = kernel.channels != 0 ? kernel.channels : 64;
            problem.c = problem.groups;
            problem.k = problem.groups;
        }
        else
        {
            const auto cpg = kernel.cpg != 0 ? kernel.cpg : 64;
            const auto kpg = kernel.kpg != 0 ? kernel.kpg : 64;
            // The grouped WMMA family takes cpg == kpg in (4, 8) over several groups.
            problem.groups = kernel.family == "direct_wgrad_grouped_wmma" ? 4 : 1;
            problem.c = cpg * problem.groups;
            problem.k = kpg * problem.groups;
        }
        out.push_back(problem);
    }
    return out;
}

std::string dtypeName(const ::testing::TestParamInfo<DataType>& info)
{
    return info.param == DataType::BFLOAT16 ? "Bfp16" : "Fp16";
}

} // namespace

class IntegrationGpuGfx1250ConvWgrad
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

    /// Registers the dW validator for @p problem at this case's dtype. Inputs are U(-1, 1),
    /// so a dW element sums termCount() terms of zero mean and its magnitude grows like
    /// sqrt(termCount()). The error budget is a few output epsilons at that magnitude
    /// (absolute: the fp32 sum or fp32 workspace rounded once to dW, or up to the capped
    /// split-K degree of packed 16-bit atomic adds, each rounding at the running sum's
    /// magnitude) plus two epsilons of the element itself. A dW left at zero, or missing a
    /// split or a reduce, is off by the element's own magnitude and fails.
    void registerValidators(GraphVerificationContext& context, const WgradProblem& problem)
    {
        const float epsilon = dtype() == DataType::BFLOAT16 ? 0x1p-7f : 0x1p-10f;
        registerValidatorsForOutputs(
            context, 8.0f * epsilon * std::sqrt(problem.termCount()), 2.0f * epsilon);
    }

    /// Tries @p problem's graph at this case's dtype with @p knobs; the error text, empty
    /// when a plan was built.
    std::string tryBuild(Graph& graph, const std::vector<KnobSetting>& knobs)
    {
        auto result = graph.build_operation_graph(_handle);
        if(result.code == ErrorCode::OK)
        {
            result = graph.create_execution_plan_ext(engineId(), knobs);
        }
        if(result.code == ErrorCode::OK)
        {
            result = graph.check_support();
        }
        if(result.code == ErrorCode::OK)
        {
            result = graph.build_plans();
        }
        return result.code == ErrorCode::OK ? std::string() : result.err_msg;
    }

    /// Fills the workspace with a nonzero pattern before every execute, so a plan that
    /// reads its scratch before fully overwriting or zeroing it (the two-stage reduce's
    /// atomic-add stage, the folded direct variants' fold stage, a direct family's fp32 workspace)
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

TEST_P(IntegrationGpuGfx1250ConvWgrad, DenseImplicitGemmSingleStageMatchesCpuReference)
{
    // split_k=1 pins the plain write-once epilogue.
    verifyPinned(WgradProblem{},
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
                  KnobSetting(SPLIT_K_KNOB, int64_t{1})},
                 /*seed=*/0);
}

TEST_P(IntegrationGpuGfx1250ConvWgrad, PackedAtomicSplitKMatchesCpuReference)
{
    // split_k=2: a binary with the WMMA packed 16-bit atomic epilogue, on a long reduction the
    // resolver splits (dW zeroed first, then every split adds into it).
    verifyPinned(longReductionProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
                  KnobSetting(SPLIT_K_KNOB, int64_t{2})},
                 /*seed=*/1);
}

TEST_P(IntegrationGpuGfx1250ConvWgrad, TwoStageReduceMatchesCpuReferenceOverAPoisonedWorkspace)
{
    verifyPinned(longReductionProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{1})},
                 /*seed=*/2);
}

TEST_P(IntegrationGpuGfx1250ConvWgrad, GroupedImplicitGemmMatchesCpuReference)
{
    WgradProblem problem;
    problem.c = 64;
    problem.k = 64;
    problem.groups = 4;
    verifyPinned(problem, {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY)}, /*seed=*/3);
}

TEST_P(IntegrationGpuGfx1250ConvWgrad, AtomicEpilogueInstanceAtDegreeOneOverwritesDw)
{
    // A catalog row compiled with the atomic epilogue, on a wide dW over a short reduction:
    // where the resolver launches it unsplit, the plan must still zero dW first.
    verifyPinned(wideProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
                  KnobSetting(SPLIT_K_KNOB, int64_t{2})},
                 /*seed=*/4);
}

TEST_P(IntegrationGpuGfx1250ConvWgrad, Atomic16BitPinLeavesNoSingleStageSplitKInstance)
{
    const auto plan = [&](int64_t atomic16Bit) {
        const auto graph = buildWgradGraph(dtype(), longReductionProblem());
        return tryBuild(*graph,
                        {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                         KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
                         KnobSetting(SPLIT_K_KNOB, int64_t{2}),
                         KnobSetting(ATOMIC_16BIT_KNOB, atomic16Bit)});
    };
    const auto allowed = plan(1);
    ASSERT_TRUE(allowed.empty()) << "control: no single-stage split-K plan even with "
                                    "atomic_16bit_split_k=1: "
                                 << allowed;
    EXPECT_FALSE(plan(0).empty()) << "a single-stage split-K instance survived "
                                     "atomic_16bit_split_k=0";
}

TEST_P(IntegrationGpuGfx1250ConvWgrad, Atomic16BitPinKeepsTwoStageAndItsHelper)
{
    verifyPinned(longReductionProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{1}),
                  KnobSetting(ATOMIC_16BIT_KNOB, int64_t{0})},
                 /*seed=*/5);
}

// Every direct family the shipped catalog holds, pinned through direct_variant on a graph
// of one of its kernels' own baked capability: its plan (fp32 workspace + reduce, or partial
// slots + fold) runs end to end against the CPU reference, twice.
TEST_P(IntegrationGpuGfx1250ConvWgrad, EveryDirectFamilyMatchesCpuReference)
{
    const auto& catalog = shippedCatalog();
    // The suite is compiled only where the product ships this engine, so a missing bundle is
    // a packaging failure, not a reason to skip.
    ASSERT_FALSE(catalog.direct.empty())
        << "HIPDNN_DESCRIPTOR_RUNTIME_DIR holds no shipped " << ENGINE_NAME << " bundle";
    const std::string wanted = dtype() == DataType::BFLOAT16 ? "bf16" : "fp16";
    std::set<std::string> families;
    for(const auto& kernel : catalog.direct)
    {
        if(kernel.dtype == wanted)
        {
            families.insert(kernel.family);
        }
    }
    ASSERT_FALSE(families.empty()) << "no shipped direct " << wanted << " kernel";
    unsigned int seed = 20;
    for(const auto& family : families)
    {
        SCOPED_TRACE(family);
        const KnobSetting pin(FAMILY_KNOB, catalog.familyOrdinals.at(family));
        std::optional<WgradProblem> served;
        std::string lastError;
        for(const auto& kernel : catalog.direct)
        {
            if(kernel.family != family || kernel.dtype != wanted || served)
            {
                continue;
            }
            for(const auto& problem : problemsFor(kernel))
            {
                const auto graph = buildWgradGraph(dtype(), problem);
                lastError = tryBuild(*graph, {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY), pin});
                if(lastError.empty())
                {
                    served = problem;
                    break;
                }
            }
        }
        ASSERT_TRUE(served) << "no graph on the family's own capabilities built a plan: "
                            << lastError;
        verifyPinned(*served, {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY), pin}, seed++);
    }
}

TEST_P(IntegrationGpuGfx1250ConvWgrad, GraphCaptureReplayMatchesCpuReference)
{
    struct Case
    {
        const char* name;
        WgradProblem problem;
        std::vector<KnobSetting> knobs;
    };
    const std::array<Case, 3> cases{{
        {"atomic epilogue",
         wideProblem(),
         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
          KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
          KnobSetting(SPLIT_K_KNOB, int64_t{2})}},
        {"two-stage reduce",
         longReductionProblem(),
         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
          KnobSetting(TWO_STAGE_KNOB, int64_t{1})}},
        {"direct", depthwiseProblem(), {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY)}},
    }};
    unsigned int seed = 40;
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

TEST_P(IntegrationGpuGfx1250ConvWgrad, TheTrainedRankerOrdersAnUnpinnedPlan)
{
    // The UED binds a trained ranker under the default key, so with benchmarking off the
    // engine's pick is the model's. A model that cannot score a candidate logs an ERROR and
    // ranks the catalog by priority (decided_by=declared_order), which dW alone would accept.
    const ScopedPluginLogCapture capture(this);
    const auto& recorder = capture.recorder();
    verifyPinned(WgradProblem{},
                 {KnobSetting(hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME, int64_t{0})},
                 /*seed=*/7);
    EXPECT_TRUE(recorder.hasLogContaining("decided_by=model"))
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_ERROR), 0U)
        << recorder.getRecordedLogsAsString();
}

// Each case runs once per packaged dtype, under the Standard prefix, which keeps the device
// cases out of the quick tier.
INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx1250ConvWgrad,
                         ::testing::Values(DataType::HALF, DataType::BFLOAT16),
                         dtypeName);

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HKP_TEST_GFX1250_CONV_WGRAD_AOT
