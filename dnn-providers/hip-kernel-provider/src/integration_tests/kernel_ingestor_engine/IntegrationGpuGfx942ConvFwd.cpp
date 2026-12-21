// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HKP_TEST_GFX942_CONV_FWD_AOT)

#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "IntegrationGpuConvDgradAot.hpp"
#include "IntegrationGpuConvFwdAot.hpp"

// ---- hipkernel:Gfx942ConvFwdAot: the shipped forward catalog on the GPU ----
//
// The engine ships the gfx942 forward instance list
// (IngestorGenerator/configs/gfx942_conv_fwd_aot_{fp16,bf16}.instances.json): per dtype
// implicit-GEMM instances over the mem, compv3 and compv4 pipelines, group-merged depthwise
// ones (merge degrees 4 and 16), and the std, spatial, tiled, col, grouped, grouped-halo
// (those two in fp16 only), non-grouped (16x16x16 and 32x32x8 MFMA atoms) and split-C
// non-grouped direct kernels. Each is built once against
// rocKE's probe problem and matched to a graph by capability. The suites are
// IntegrationGpuConvFwdAot.hpp's: per graph and dtype the shipped-catalog trio, and per
// dtype a walk that runs every shipped instance on a graph it is selected for.

namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

using namespace conv_fwd_aot_test;

namespace
{

constexpr FwdAotTarget GFX942_TARGET{"hipkernel:Gfx942ConvFwdAot",
                                     "gfx942",
                                     "gfx942_conv_fwd_aot",
                                     "gfx942-conv",
                                     "gfx942_conv_fwd"};

/// One graph and how many instances of each family the engine selects for it, as
/// gfx942_conv_fwd_aot_runtime_candidates in convolution_forward.py counts them over
/// gfx942_conv_fwd_aot_{fp16,bf16}.instances.json: the direct count per dtype, then the
/// implicit-GEMM count per dtype (the lists differ: only fp16 ships direct grouped and
/// grouped-halo kernels). A dtype that selects nothing for a graph is not run on it; every
/// graph selects some instance in one dtype at least. Selected is the engine's candidate list
/// (the graph's widest vector widths, or every serving instance when none bakes them;
/// every direct and group-merged instance that serves), not its serving set.
/// test_make_conv_aot_config.py recomputes this table from the lists and checks that
/// together the graphs select every instance of both: keep one row per line.
struct AotGraph
{
    std::string name;
    ConvProblem problem;
    size_t directFp16;
    size_t directBf16;
    size_t implicitFp16;
    size_t implicitBf16;
};

// Dense graphs whose channel counts pick each width combination the catalog ships, grouped
// and pointwise ones, group-merged depthwise (G divisible by 4, 8, 16 and 32 or not), the
// depthwise filters of the tiled, spatial and col kernels ("valid" padding too), the
// non-grouped kernels' output widths, dilations and strides, the split-C kernels' deep
// channel runs, and the grouped-halo kernels.
// clang-format off
const std::vector<AotGraph>& gfx942AotGraphs()
{
    static const std::vector<AotGraph> s_graphs{
        {"Smoke", {2, 32, 32, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1}, 13, 13, 60, 60},
        {"Pointwise", {1, 32, 64, 8, 8, 1, 1, 1, 1, 0, 0, 1, 1, 1}, 0, 0, 60, 60},
        {"GroupedPointwiseG4", {2, 32, 32, 8, 8, 1, 1, 1, 1, 0, 0, 1, 1, 4}, 0, 0, 60, 60},
        {"Strided", {2, 32, 64, 17, 19, 3, 3, 2, 2, 1, 1, 1, 1, 1}, 1, 1, 60, 60},
        {"Nonsquare", {2, 32, 64, 11, 17, 3, 5, 1, 2, 1, 2, 1, 1, 1}, 0, 0, 60, 60},
        {"C3K16", {2, 3, 16, 15, 15, 3, 3, 1, 1, 1, 1, 1, 1, 1}, 0, 0, 14, 14},
        {"C6K16", {2, 6, 16, 13, 13, 3, 3, 1, 1, 1, 1, 1, 1, 1}, 0, 0, 15, 15},
        {"C12K24", {2, 12, 24, 13, 13, 3, 3, 1, 1, 1, 1, 1, 1, 1}, 0, 0, 6, 6},
        {"C64K3", {2, 64, 3, 11, 11, 3, 3, 1, 1, 1, 1, 1, 1, 1}, 0, 0, 7, 7},
        {"C64K12", {2, 64, 12, 11, 11, 3, 3, 1, 1, 1, 1, 1, 1, 1}, 0, 0, 5, 5},
        {"GroupedG2", {2, 64, 64, 13, 13, 3, 3, 1, 1, 1, 1, 1, 1, 2}, 6, 6, 60, 60},
        {"GroupedG8Cpg8", {2, 64, 64, 13, 15, 3, 3, 1, 1, 1, 1, 1, 1, 8}, 11, 11, 60, 60},
        {"GroupedG32Cpg4", {1, 128, 128, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 32}, 5, 5, 1, 1},
        {"Depthwise", {2, 32, 32, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 32}, 21, 21, 10, 10},
        {"DepthwiseG64", {2, 64, 64, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 64}, 19, 19, 10, 10},
        {"DepthwiseG48Strided5x5", {1, 48, 48, 23, 19, 5, 5, 2, 2, 2, 2, 1, 1, 48}, 10, 10, 10, 10},
        {"DepthwiseG24", {2, 24, 24, 13, 13, 3, 3, 1, 1, 1, 1, 1, 1, 24}, 21, 21, 8, 8},
        {"DepthwiseG96", {3, 96, 96, 20, 24, 3, 3, 1, 1, 1, 1, 1, 1, 96}, 19, 19, 10, 10},
        {"DepthwiseG5Strided", {3, 5, 5, 12, 12, 3, 3, 2, 2, 1, 1, 1, 1, 5}, 16, 16, 1, 1},
        {"DepthwiseG5Filter5", {2, 5, 5, 13, 13, 5, 5, 1, 1, 2, 2, 1, 1, 5}, 12, 12, 1, 1},
        {"DepthwiseG5Filter7", {2, 5, 5, 15, 15, 7, 7, 1, 1, 3, 3, 1, 1, 5}, 11, 11, 1, 1},
        {"DepthwiseG5Filter11", {1, 5, 5, 21, 21, 11, 11, 1, 1, 5, 5, 1, 1, 5}, 1, 1, 1, 1},
        {"DepthwiseG64Pad0", {2, 64, 64, 12, 12, 3, 3, 1, 1, 0, 0, 1, 1, 64}, 0, 0, 10, 10},
        {"NongroupedWo192", {1, 32, 32, 3, 192, 3, 3, 1, 1, 1, 1, 1, 1, 1}, 21, 21, 60, 60},
        {"NongroupedWo96Dilated4x4", {1, 64, 64, 10, 96, 3, 3, 1, 1, 4, 4, 4, 4, 1}, 1, 1, 60, 60},
        {"NongroupedWo96Dilated3x1", {1, 64, 64, 9, 96, 3, 3, 1, 1, 1, 1, 3, 1, 1}, 0, 0, 60, 60},
        {"NongroupedWo96Dilated1x2", {1, 64, 64, 5, 96, 3, 3, 1, 1, 2, 2, 1, 2, 1}, 0, 0, 60, 60},
        {"NongroupedWo96Dilated1x4", {1, 32, 32, 9, 96, 3, 3, 1, 1, 4, 4, 1, 4, 1}, 0, 0, 60, 60},
        {"NongroupedWo64Dilated2x2", {1, 64, 64, 12, 64, 3, 3, 1, 1, 2, 2, 2, 2, 1}, 4, 4, 60, 60},
        {"NongroupedWo191Strided", {1, 64, 64, 13, 191, 3, 3, 2, 2, 1, 1, 1, 1, 1}, 2, 2, 60, 60},
        {"NongroupedC16K32Wo80", {2, 16, 32, 3, 80, 3, 3, 1, 1, 1, 1, 1, 1, 1}, 11, 11, 60, 60},
        {"GroupedG8Cpg16", {2, 128, 128, 13, 15, 3, 3, 1, 1, 1, 1, 1, 1, 8}, 11, 11, 60, 60},
        {"GroupedG4Cpg16Odd", {1, 64, 64, 9, 17, 3, 3, 1, 1, 1, 1, 1, 1, 4}, 7, 7, 60, 60},
        {"NongroupedC64K32Wo48", {1, 64, 32, 9, 48, 3, 3, 1, 1, 1, 1, 1, 1, 1}, 22, 22, 60, 60},
        {"NongroupedC128K64Wo16", {2, 128, 64, 7, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1}, 24, 24, 60, 60},
        {"NongroupedSplitCC1024", {1, 1024, 32, 8, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1}, 42, 42, 60, 60},
        {"NongroupedSplitCC512Strided", {1, 512, 32, 15, 31, 3, 3, 2, 2, 1, 1, 1, 1, 1}, 9, 9, 60, 60},
        {"GroupedHaloG8Cpg32", {1, 256, 512, 8, 32, 3, 3, 1, 1, 1, 1, 1, 1, 8}, 19, 19, 60, 60},
        {"GroupedHaloG4Cpg16Strided", {1, 64, 128, 7, 31, 3, 3, 2, 2, 1, 1, 1, 1, 4}, 7, 7, 60, 60},
        {"GroupedHaloG2Cpg64", {1, 128, 64, 8, 16, 3, 3, 1, 1, 1, 1, 1, 1, 2}, 7, 7, 60, 60},
        {"DepthwiseG8Filter7", {1, 8, 8, 14, 22, 7, 7, 1, 1, 0, 0, 1, 1, 8}, 1, 1, 8, 8},
        {"GroupedHaloG4Cpg16Kpg32Strided", {1, 64, 128, 15, 63, 3, 3, 2, 2, 1, 1, 1, 1, 4}, 7, 7, 60, 60},
        {"GroupedHaloG8Cpg16Strided", {1, 128, 256, 7, 31, 3, 3, 2, 2, 1, 1, 1, 1, 8}, 7, 7, 60, 60},
    };
    return s_graphs;
}
// clang-format on

/// gfx942AotGraphs() in @p dtype, with that dtype's selected counts; a graph the dtype
/// selects nothing for is left out.
std::vector<Variant> gfx942Graphs(DataType dtype)
{
    std::vector<Variant> variants;
    for(const auto& graph : gfx942AotGraphs())
    {
        const bool half = dtype == DataType::HALF;
        const auto direct = half ? graph.directFp16 : graph.directBf16;
        const auto implicit = half ? graph.implicitFp16 : graph.implicitBf16;
        if(direct + implicit == 0)
        {
            continue;
        }
        variants.push_back(
            {graph.name + dtypeSuffix(dtype), dtype, 0, graph.problem, direct, implicit});
    }
    return variants;
}

/// gfx942AotGraphs() in both dtypes.
std::vector<Variant> gfx942Variants()
{
    auto variants = gfx942Graphs(DataType::HALF);
    const auto bf16 = gfx942Graphs(DataType::BFLOAT16);
    variants.insert(variants.end(), bf16.begin(), bf16.end());
    return variants;
}

/// One parameter per dtype for the whole-catalog walk; its problem is unused.
std::vector<Variant> gfx942Dtypes()
{
    return {{std::string("Catalog") + dtypeSuffix(DataType::HALF), DataType::HALF, 0},
            {std::string("Catalog") + dtypeSuffix(DataType::BFLOAT16), DataType::BFLOAT16, 0}};
}

} // namespace

class IntegrationGpuGfx942ConvFwdAot : public IntegrationGpuConvFwdAotCatalog
{
protected:
    IntegrationGpuGfx942ConvFwdAot()
        : IntegrationGpuConvFwdAotCatalog(GFX942_TARGET)
    {
    }
};

TEST_P(IntegrationGpuGfx942ConvFwdAot, UnbenchmarkedPlanServesFromTheWholeCatalog)
{
    unbenchmarkedPlanServesFromTheWholeCatalog();
}

TEST_P(IntegrationGpuGfx942ConvFwdAot, SampledSelectedInstancesMatchCpuReference)
{
    sampledSelectedInstancesMatchCpuReference();
}

TEST_P(IntegrationGpuGfx942ConvFwdAot, CappedBenchmarkMatchesCpuReference)
{
    cappedBenchmarkMatchesCpuReference();
}

INSTANTIATE_TEST_SUITE_P(AotCatalog,
                         IntegrationGpuGfx942ConvFwdAot,
                         ::testing::ValuesIn(gfx942Variants()),
                         [](const auto& info) { return info.param.name; });

class IntegrationGpuGfx942ConvFwdAotCatalog : public IntegrationGpuConvFwdAotCatalog
{
protected:
    IntegrationGpuGfx942ConvFwdAotCatalog()
        : IntegrationGpuConvFwdAotCatalog(GFX942_TARGET)
    {
    }
};

TEST_P(IntegrationGpuGfx942ConvFwdAotCatalog, EveryInstanceMatchesCpuReference)
{
    everyInstanceMatchesCpuReference(gfx942Graphs(GetParam().dtype));
}

INSTANTIATE_TEST_SUITE_P(Dtype,
                         IntegrationGpuGfx942ConvFwdAotCatalog,
                         ::testing::ValuesIn(gfx942Dtypes()),
                         [](const auto& info) { return info.param.name; });

// Per dtype: every native NCHW instance (single-launch and split-C) pinned by its knobs on
// NCHW graphs of its own geometry, X and Y NCHW with W stored KCYX and then KYXC, until one
// serves it: the engine must select exactly that instance and its Y must match the
// reference. Every native instance must serve at least once. A dtype without native
// instances skips. The Standard prefix keeps it out of the quick tier.
class IntegrationGpuGfx942ConvFwdAotNative : public IntegrationGpuGfx942ConvFwdAotCatalog
{
protected:
    /// The pinned plan of @p graph, or the error text of the first failing stage.
    std::string tryBuild(Graph& graph, const std::vector<KnobSetting>& knobs)
    {
        auto result = graph.build_operation_graph(_handle);
        if(result.code == ErrorCode::OK)
        {
            std::vector<int64_t> engineIds;
            result = graph.get_ranked_engine_ids(engineIds);
            if(result.code == ErrorCode::OK
               && std::find(engineIds.begin(), engineIds.end(), engineId()) == engineIds.end())
            {
                return "the plugin did not offer the engine";
            }
        }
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
        int64_t workspaceSize = -1;
        if(result.code == ErrorCode::OK)
        {
            result = graph.get_workspace_size(workspaceSize);
        }
        if(result.code != ErrorCode::OK)
        {
            return result.err_msg.empty() ? std::string("plan build failed") : result.err_msg;
        }
        _workspaceSize = workspaceSize;
        return {};
    }
};

TEST_P(IntegrationGpuGfx942ConvFwdAotNative, EveryNativeNchwInstanceMatchesCpuReference)
{
    const auto dtype = GetParam().dtype;
    const auto& catalog = conv_dgrad_aot_test::readShippedCatalog(GFX942_TARGET.descriptorPrefix);
    ASSERT_FALSE(catalog.kernels.empty()) << "the shipped forward bundle was not found";
    const std::string token = dtype == DataType::HALF ? "fp16" : "bf16";
    std::vector<const conv_dgrad_aot_test::CatalogKernel*> natives;
    for(const auto& kernel : catalog.kernels)
    {
        if(kernel.dtype == token && kernel.name.find("_nchw_native_") != std::string::npos)
        {
            natives.push_back(&kernel);
        }
    }
    if(natives.empty())
    {
        GTEST_SKIP() << "no native NCHW instance of " << token;
    }

    // Channel classes (C, K, groups) the native kernels specialise for: dense, grouped and
    // depthwise, channel counts a multiple of the chunk, of 8 only or of neither, and deep
    // ones for split-C; input widths a multiple of 8 or not (the forward kernels' W tail).
    const std::vector<std::array<int64_t, 3>> channels{
        {64, 64, 1},   {64, 40, 1},   {48, 36, 1},   {32, 24, 1},   {3, 16, 1},  {256, 64, 1},
        {512, 64, 1},  {64, 256, 1},  {64, 64, 2},   {64, 64, 4},   {48, 48, 2}, {128, 128, 2},
        {256, 256, 2}, {512, 512, 2}, {128, 128, 1}, {256, 256, 1}, {36, 64, 1}, {20, 64, 1},
        {12, 32, 1},   {64, 64, 64},  {32, 32, 32}};
    const std::array<int64_t, 2> widths{32, 30};
    const std::array<NchwOperands, 2> storages{
        {NchwOperands{true, true, true}, NchwOperands{true, false, true}}};
    // The input extent whose output extent is @p out.
    const auto extent
        = [](int64_t out, int64_t filter, int64_t stride, int64_t pad, int64_t dilation) {
              return (out - 1) * stride + dilation * (filter - 1) + 1 - 2 * pad;
          };
    const ScopedPluginLogCapture capture(this);
    auto& recorder = capture.recorder();
    std::vector<std::string> never;
    size_t served = 0;
    unsigned int seed = 131;
    for(const auto* kernel : natives)
    {
        SCOPED_TRACE(kernel->name);
        bool ran = false;
        for(size_t i = 0; i < channels.size() * widths.size() * storages.size() && !ran; ++i)
        {
            const auto& [c, k, groups] = channels[i / (widths.size() * storages.size())];
            if((kernel->cpg != 0 && kernel->cpg != c / groups)
               || (kernel->kpg != 0 && kernel->kpg != k / groups))
            {
                continue;
            }
            const auto wi = widths[(i / storages.size()) % widths.size()];
            const auto& storage = storages[i % storages.size()];
            const ConvProblem problem{
                2,
                c,
                k,
                extent(12, kernel->filterH, kernel->strideH, kernel->padH, kernel->dilationH),
                wi,
                kernel->filterH,
                kernel->filterW,
                kernel->strideH,
                kernel->strideW,
                kernel->padH,
                kernel->padW,
                kernel->dilationH,
                kernel->dilationW,
                groups};
            if(problem.hi < 1
               || problem.wi + 2 * problem.padW < problem.dilationW * (problem.x - 1) + 1)
            {
                continue;
            }
            recorder.clearLogs();
            const auto graph = buildGraph(dtype, problem, storage);
            auto knobs = kernel->knobs;
            knobs.push_back(disableBenchmarkingKnob());
            const auto error = tryBuild(*graph, knobs);
            // A graph no engine serves, or whose candidates carry other knob values, refuses
            // the pin.
            if(!error.empty())
            {
                if(!conv_dgrad_aot_test::knobsUnsatisfiable(error, recorder)
                   && error.find("No engine configurations available") == std::string::npos
                   && error.find("did not offer") == std::string::npos)
                {
                    ADD_FAILURE() << error << "\n" << recorder.getRecordedLogsAsString();
                }
                continue;
            }
            ASSERT_EQ(conv_dgrad_aot_test::selectedKernel(recorder), kernel->id)
                << recorder.getRecordedLogsAsString();
            ASSERT_NO_FATAL_FAILURE(executeAndVerifyStorage(*graph, dtype, seed++));
            ran = true;
            ++served;
        }
        if(!ran)
        {
            never.push_back(kernel->name);
        }
    }
    std::string unserved;
    for(const auto& name : never)
    {
        unserved += "\n  " + name;
    }
    EXPECT_TRUE(never.empty()) << never.size() << " native instance(s) never served:" << unserved;
    std::cout << "[ conv fwd ] " << token << ": " << served << " of " << natives.size()
              << " native NCHW instances checked against the CPU reference\n";
}

INSTANTIATE_TEST_SUITE_P(StandardDtype,
                         IntegrationGpuGfx942ConvFwdAotNative,
                         ::testing::ValuesIn(gfx942Dtypes()),
                         [](const auto& info) { return info.param.name; });

// The NCHW checks are device tests over every graph: an instantiation under the Standard
// prefix keeps them out of the quick tier.
class IntegrationGpuGfx942ConvFwdAotNchw : public IntegrationGpuGfx942ConvFwdAot
{
};

// NCHW operands through NHWC copies in the workspace, checked against the reference
// (IntegrationGpuConvFwdAotBase::nchwOperandsMatchCpuReference).
TEST_P(IntegrationGpuGfx942ConvFwdAotNchw, OperandsMatchCpuReference)
{
    nchwOperandsMatchCpuReference();
}

// A plan that copies an NCHW operand refuses a missing, misaligned or overlapping
// workspace before any kernel runs
// (IntegrationGpuConvFwdAotBase::nchwOperandsRefuseAMissingMisalignedOrOverlappingWorkspace).
TEST_P(IntegrationGpuGfx942ConvFwdAotNchw, OperandsRefuseAMissingMisalignedOrOverlappingWorkspace)
{
    nchwOperandsRefuseAMissingMisalignedOrOverlappingWorkspace();
}

INSTANTIATE_TEST_SUITE_P(StandardAotCatalog,
                         IntegrationGpuGfx942ConvFwdAotNchw,
                         ::testing::ValuesIn(gfx942Variants()),
                         [](const auto& info) { return info.param.name; });

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HKP_TEST_GFX942_CONV_FWD_AOT
