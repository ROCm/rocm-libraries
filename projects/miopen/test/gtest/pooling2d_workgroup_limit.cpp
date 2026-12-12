// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <half/half.hpp>
#include <miopen/db_disable.hpp>
#include <miopen/find_solution.hpp>
#include <miopen/generic_search.hpp>
#include <miopen/pooling/invoke_params.hpp>
#include <miopen/pooling/solvers.hpp>
#include <miopen/temp_file.hpp>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#if MIOPEN_BACKEND_HIP
#include <hip/hip_runtime_api.h>
#endif
#include <vector>
#include "pooling2d_common.hpp"

// On gfx12 the Y and Z workgroup IDs are only 16 bits wide, so a launch with more than 65536
// workgroups in either dimension wraps blockIdx. The 2D pooling kernels map N*C to Z and the
// vertical tiles to Y; only when that grid exceeds the architecture's limit do the solvers select
// the kernel variant that linearizes all workgroups into X (otherwise the original launch is
// used). The cases cover the Z-workgroup limit of the gfx120X family (65536), larger Z grids, and
// a grid that exceeds the limit only in Y. They are valid problems on every architecture. A 32-bit
// index type is used so that the image index mode (wsidx = 1) fits for every shape.

namespace {

std::vector<pooling2d_gtest::PoolingTestCase>
GetPoolingWorkgroupLimit2dTestCases(bool control_and_large_nc)
{
    using pooling2d_gtest::PoolingTestCase;

    struct Config
    {
        miopenPoolingMode_t mode;
        int wsidx;
    };
    const std::vector<Config> all_configs    = {{miopenPoolingMax, 0},
                                                {miopenPoolingMax, 1},
                                                {miopenPoolingAverage, 0},
                                                {miopenPoolingAverageInclusive, 0}};
    const std::vector<Config> few_configs    = {{miopenPoolingMax, 0}, {miopenPoolingAverage, 0}};
    const std::vector<Config> average_config = {{miopenPoolingAverage, 0}};

    struct Problem
    {
        std::vector<int> in_shape;
        std::vector<int> lens;
        std::vector<int> pads;
        const std::vector<Config>& configs;
    };
    std::vector<Problem> problems = {
        {{512, 256, 20, 14}, {2, 2}, {0, 0}, all_configs}}; // N*C = 131072
    if(control_and_large_nc)
    {
        problems.push_back({{256, 256, 14, 20}, {2, 2}, {0, 0}, few_configs}); // N*C = 65536
        problems.push_back({{70000, 1, 28, 20}, {3, 3}, {1, 1}, all_configs}); // N*C = 70000

        // With the default config, forward tile height is (8 / 1) * 1 = 8, so
        // ceil(524289 / 8) = 65537 Y groups. Backward uses the input height and a
        // 4 * 1 tile: ceil(1048578 / 4) = 262145 Y groups. N*C = 1, so only Y exceeds the limit.
        problems.push_back({{1, 1, 1048578, 2}, {2, 2}, {0, 0}, average_config});
    }

    std::vector<PoolingTestCase> test_cases;
    for(const auto& problem : problems)
    {
        for(const auto& config : problem.configs)
        {
            test_cases.push_back({problem.in_shape,
                                  problem.lens,
                                  problem.pads,
                                  {2, 2},
                                  miopenIndexUint32,
                                  config.mode,
                                  config.wsidx,
                                  "NCHW",
                                  "NCHW"});
        }
    }
    return test_cases;
}

} // namespace

class GPU_PoolingWorkgroupLimit2d_FP32 : public pooling2d_gtest::Pooling2dCommon<float>
{
};

class GPU_PoolingWorkgroupLimit2d_FP16 : public pooling2d_gtest::Pooling2dCommon<half_float::half>
{
};

TEST_P(GPU_PoolingWorkgroupLimit2d_FP32, FloatTest_pooling2d_workgroup_limit) { RunTest(); }

TEST_P(GPU_PoolingWorkgroupLimit2d_FP16, HalfTest_pooling2d_workgroup_limit) { RunTest(); }

INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_PoolingWorkgroupLimit2d_FP32,
                         testing::ValuesIn(GetPoolingWorkgroupLimit2dTestCases(true)),
                         pooling2d_gtest::GetPoolingTestCaseName);

INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_PoolingWorkgroupLimit2d_FP16,
                         testing::ValuesIn(GetPoolingWorkgroupLimit2dTestCases(false)),
                         pooling2d_gtest::GetPoolingTestCaseName);

#if MIOPEN_BACKEND_HIP
namespace {
using namespace miopen;
using namespace miopen::solver;
using namespace miopen::solver::pooling;
using miopen::pooling::ProblemDescription;

constexpr size_t exact_nc = size_t{1} << 27;
constexpr size_t x_limit  = size_t{1} << 32;
const PoolingDescriptor average{miopenPoolingAverage, miopenPaddingDefault, {1, 1}, {1, 1}, {0, 0}};

TensorDescriptor Shape(size_t n, size_t c = 1, size_t h = 1)
{
    return {miopenHalf, std::vector<size_t>{n, c, h, 1}};
}

template <class Solver>
constexpr bool IsForward = std::is_same_v<Solver, PoolingForward2d>;

template <class Solver>
ProblemDescription Identity(const TensorDescriptor& t, const PoolingDescriptor& pool = average)
{
    if constexpr(IsForward<Solver>)
        return {pool, t, t, false};
    else
        return {pool, t, t, t, t};
}

size_t FoldThreshold(const Handle& handle)
{
    const auto arch = handle.GetDeviceName();
    if(arch.compare(0, 6, "gfx120") == 0)
        return 65536;
    if(arch.compare(0, 6, "gfx125") == 0)
        return 65535;
    return std::numeric_limits<size_t>::max();
}

template <class Solver>
void CheckGrid(const ConvSolution& solution,
               const std::vector<size_t>& local,
               const std::vector<size_t>& global,
               bool folded)
{
    ASSERT_TRUE(solution.Succeeded());
    ASSERT_EQ(solution.construction_params.size(), 1);
    const auto& kernel = solution.construction_params.front();
    EXPECT_EQ(kernel.l_wk, local);
    EXPECT_EQ(kernel.g_wk, global);
    const auto* macro =
        IsForward<Solver> ? "MLO_POOLING_LINEAR_GRID=1" : "MLO_POOLBWD_LINEAR_GRID=1";
    EXPECT_EQ(kernel.comp_options.find(macro) != std::string::npos, folded);
}

template <class Solver>
void CheckBoundaries(const ExecutionContext& ctx, size_t threshold)
{
    const Solver solver;
    using Config = typename Solver::PerformanceConfigType;
    const Config wide{1, 1, 32, 8};
    const bool folds = threshold < exact_nc;
    for(const size_t nc : {exact_nc - 1, exact_nc, exact_nc + 1})
    {
        SCOPED_TRACE(nc);
        const auto problem = Identity<Solver>(nc == exact_nc ? Shape(32768, 4096) : Shape(nc));
        const bool legal   = !folds || nc < exact_nc;
        ASSERT_EQ(wide.IsValid(ctx, problem), legal);
        ASSERT_EQ(solver.IsValidPerformanceConfig(ctx, problem, wide), legal);
        const auto solution = solver.GetSolution(ctx, problem, wide);
        if(legal)
            CheckGrid<Solver>(solution,
                              {32, 8, 1},
                              folds ? std::vector<size_t>{nc * 32, 8, 1}
                                    : std::vector<size_t>{32, 8, nc},
                              folds);
        else
            EXPECT_FALSE(solution.Succeeded());
    }

    // Exercise both independent folding axes at the architecture's transition (or at the
    // gfx120X transition on unaffected hardware).
    const auto edge    = folds ? threshold : 65536;
    const size_t width = IsForward<Solver> ? 8 : 4;
    const Config narrow{1, 1, static_cast<int>(width), static_cast<int>(width)};
    for(const size_t groups : {edge, edge + 1})
    {
        for(const bool along_y : {false, true})
        {
            const auto problem =
                Identity<Solver>(along_y ? Shape(1, 1, groups * width) : Shape(groups));
            ASSERT_TRUE(solver.IsValidPerformanceConfig(ctx, problem, narrow));
            const bool folded = groups > threshold;
            CheckGrid<Solver>(solver.GetSolution(ctx, problem, narrow),
                              {width, width, 1},
                              {folded ? groups * width : width,
                               !folded && along_y ? groups * width : width,
                               !folded && !along_y ? groups : 1},
                              folded);
        }
    }

    const auto exact = Identity<Solver>(Shape(32768, 4096));
    ASSERT_TRUE(solver.IsValidPerformanceConfig(ctx, exact, narrow));
    CheckGrid<Solver>(solver.GetSolution(ctx, exact, narrow),
                      {width, width, 1},
                      {folds ? exact_nc * width : width, width, folds ? 1 : exact_nc},
                      folds);
    if(folds)
    {
        const Config normalized{1, 1, 32, 16};
        EXPECT_EQ(solver.IsValidPerformanceConfig(ctx, exact, normalized), IsForward<Solver>);
        if constexpr(IsForward<Solver>)
            CheckGrid<Solver>(solver.GetSolution(ctx, exact, normalized),
                              {16, 16, 1},
                              {size_t{1} << 31, 16, 1},
                              true);

        const ComputedContainer<Config, ExecutionContext, ProblemDescription> configs(ctx, exact);
        EXPECT_EQ(std::find(configs.begin(), configs.end(), wide), configs.end());
        EXPECT_NE(std::find(configs.begin(), configs.end(), narrow), configs.end());
    }
}

template <class Solver>
void RejectRank(const ExecutionContext& ctx, const ProblemDescription& problem)
{
    const Solver solver;
    const typename Solver::PerformanceConfigType config{1, 1, 8, 8};
    EXPECT_FALSE(solver.IsApplicable(ctx, problem));
    EXPECT_FALSE(config.IsValid(ctx, problem));
    EXPECT_FALSE(solver.IsValidPerformanceConfig(ctx, problem, config));
    EXPECT_FALSE(solver.GetSolution(ctx, problem, config).Succeeded());
}

template <class Candidates>
void CheckNoSolution(const ExecutionContext& ctx, const ProblemDescription& problem)
{
    const Candidates candidates;
    // Do not enter dispatch unless selection has already proven it cannot prepare an invoker.
    ASSERT_TRUE(candidates.SearchForSolutions(ctx, problem).empty());
    try
    {
        candidates.ExecutePrimitive(ctx, problem, AlgorithmName{"PoolingNoLegalConfig"}, {});
        ADD_FAILURE() << "Expected miopenStatusNotImplemented";
    }
    catch(const Exception& e)
    {
        EXPECT_EQ(e.status, miopenStatusNotImplemented) << e.what();
    }
}

// Observe the actual FindSolution load, not just a separate read-back of the seeded record.
struct ObservedPerfDb : PerformanceDb
{
    using PerformanceDb::PerformanceDb;
    bool loaded = false;

    template <class Config>
    bool Load(const ProblemDescription& problem, const std::string& id, Config& config)
    {
        const bool found = PerformanceDb::Load(problem, id, config);
        loaded |= found;
        return found;
    }
};

template <class Solver>
void RecoverWideRecord(const ExecutionContext& ctx,
                       const TensorDescriptor& tensor,
                       ConvSolution& result)
{
    const Solver solver;
    using Config = typename Solver::PerformanceConfigType;
    const Config wide{1, 1, 32, 8};
    const auto problem = Identity<Solver>(tensor);
    const TempFile temp{"pooling2d-perfdb"};
    ObservedPerfDb db{DbKinds::PerfDb, fs::path{}, temp.Path()};
    ASSERT_TRUE(db.Update(problem, solver.SolverDbId(), wide));
    ASSERT_TRUE(solver.IsApplicable(ctx, problem));
    FindOptions options;
    options.find_enforce = FindEnforce{FindEnforceAction::None};
    result               = FindSolution(solver, ctx, problem, db, {}, "", options);
    ASSERT_TRUE(db.loaded);
    ASSERT_FALSE(solver.IsValidPerformanceConfig(ctx, problem, wide));
    ASSERT_EQ(result.solver_id, solver.SolverDbId());
    const size_t width = IsForward<Solver> ? 8 : 4;
    CheckGrid<Solver>(result, {width, width, 1}, {exact_nc * width, width, 1}, true);
}

struct HipBufferDeleter
{
    void operator()(void* ptr) const { (void)hipFree(ptr); }
};

uint16_t Pattern(size_t index)
{
    // Exactly representable binary16 values in [1, 2); the period does not divide 65536.
    return static_cast<uint16_t>(0x3c00 + index % 1023);
}

template <class Solver>
void RunIdentity(const Handle& handle,
                 const TensorDescriptor& tensor,
                 const ConvSolution& solution,
                 void* input,
                 void* output)
{
    SCOPED_TRACE(solution.solver_id);
    ASSERT_TRUE(solution.invoker_factory);
    ASSERT_EQ(average.GetWorkSpaceSize(tensor), 0);
    const auto count = tensor.GetElementSize();
    std::vector<uint16_t> chunk(std::min(count, size_t{1} << 20));
    auto* in  = static_cast<uint16_t*>(input);
    auto* out = static_cast<uint16_t*>(output);
    for(size_t start = 0; start < count; start += chunk.size())
    {
        const auto length = std::min(chunk.size(), count - start);
        for(size_t i = 0; i < length; ++i)
            chunk[i] = Pattern(start + i);
        ASSERT_EQ(
            hipMemcpy(in + start, chunk.data(), length * sizeof(uint16_t), hipMemcpyHostToDevice),
            hipSuccess);
    }
    ASSERT_EQ(hipMemset(output, 0, count * sizeof(uint16_t)), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    const auto invoke =
        handle.PrepareInvoker(*solution.invoker_factory, solution.construction_params);
    if constexpr(IsForward<Solver>)
    {
        miopen::pooling::FwdInvokeParams params;
        params.type    = InvokeType::Run;
        params.pooling = average;
        params.xDesc = params.yDesc = tensor;
        params.x                    = input;
        params.y                    = output;
        ASSERT_NO_THROW(invoke(handle, params));
    }
    else
    {
        miopen::pooling::BwdInvokeParams params;
        params.type    = InvokeType::Run;
        params.pooling = average;
        params.dxDesc = params.dyDesc = tensor;
        params.dy                     = input;
        params.dx                     = output;
        ASSERT_NO_THROW(invoke(handle, params));
    }
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    for(size_t start = 0; start < count; start += chunk.size())
    {
        const auto length = std::min(chunk.size(), count - start);
        ASSERT_EQ(
            hipMemcpy(chunk.data(), out + start, length * sizeof(uint16_t), hipMemcpyDeviceToHost),
            hipSuccess);
        for(size_t i = 0; i < length; ++i)
        {
            if(chunk[i] != Pattern(start + i))
                FAIL() << "FP16 bits differ at element " << start + i << ": actual " << chunk[i]
                       << ", expected " << Pattern(start + i);
        }
    }
}

void RunBoth(const Handle& handle,
             const TensorDescriptor& tensor,
             const ConvSolution& fwd,
             const ConvSolution& bwd)
{
    const auto bytes = tensor.GetElementSize() * sizeof(uint16_t);
    void* raw        = nullptr;
    ASSERT_EQ(hipMalloc(&raw, bytes), hipSuccess);
    const std::unique_ptr<void, HipBufferDeleter> input(raw);
    raw = nullptr;
    ASSERT_EQ(hipMalloc(&raw, bytes), hipSuccess);
    const std::unique_ptr<void, HipBufferDeleter> output(raw);
    ASSERT_NO_FATAL_FAILURE(
        RunIdentity<PoolingForward2d>(handle, tensor, fwd, input.get(), output.get()));
    RunIdentity<PoolingBackward2d>(handle, tensor, bwd, input.get(), output.get());
}

template <class Solver>
void SelectSmall(const ExecutionContext& ctx, const TensorDescriptor& tensor, ConvSolution& result)
{
    const auto solutions =
        SolverContainer<Solver>{}.SearchForSolutions(ctx, Identity<Solver>(tensor));
    ASSERT_EQ(solutions.size(), 1);
    result = solutions.front();
    ASSERT_EQ(result.solver_id, Solver{}.SolverDbId());
    const auto nc     = tensor.GetElementSize();
    const bool folded = nc > FoldThreshold(ctx.GetStream());
    ASSERT_EQ(result.construction_params.size(), 1);
    const auto local = result.construction_params.front().l_wk;
    ASSERT_EQ(local.size(), 3);
    CheckGrid<Solver>(
        result, local, {folded ? nc * local[0] : local[0], local[1], folded ? 1 : nc}, folded);
}

} // namespace

using GPU_Pooling2dGeometry_FP16 = ::testing::TestWithParam<int>;

TEST_P(GPU_Pooling2dGeometry_FP16, FoldBoundaries)
{
    using namespace miopen;
    using namespace miopen::solver::pooling;

    const auto& handle = get_handle();
    const ExecutionContext ctx{&handle};
    const auto threshold = FoldThreshold(handle);
    CheckBoundaries<PoolingForward2d>(ctx, threshold);
    CheckBoundaries<PoolingBackward2d>(ctx, threshold);
}

TEST_P(GPU_Pooling2dGeometry_FP16, WrongRank)
{
    using namespace miopen;
    using namespace miopen::solver::pooling;

    const auto& handle = get_handle();
    const ExecutionContext ctx{&handle};
    const auto good = Shape(2);
    const TensorDescriptor bad{miopenHalf, std::vector<size_t>{2, 1, 1}};
    RejectRank<PoolingForward2d>(ctx, {average, bad, good, false});
    RejectRank<PoolingForward2d>(ctx, {average, good, bad, false});
    RejectRank<PoolingBackward2d>(ctx, {average, bad, good, good, good});
    RejectRank<PoolingBackward2d>(ctx, {average, good, bad, good, good});
    RejectRank<PoolingBackward2d>(ctx, {average, good, good, bad, good});
    RejectRank<PoolingBackward2d>(ctx, {average, good, good, good, bad});
}

TEST_P(GPU_Pooling2dGeometry_FP16, ForwardDefaultFallback)
{
    using namespace miopen;
    using namespace miopen::solver::pooling;

    const auto& handle = get_handle();
    if(FoldThreshold(handle) >= exact_nc)
        GTEST_SKIP() << "Requires folded grids";
    const ExecutionContext ctx{&handle};
    const PoolingForward2d solver;
    const auto problem = Identity<PoolingForward2d>(Shape(32768, 16384));
    ASSERT_FALSE(solver.IsValidPerformanceConfig(ctx, problem, {1, 1, 8, 8}));
    CheckGrid<PoolingForward2d>(solver.GetSolution(ctx, problem, {1, 1, 8, 64}),
                                {4, 64, 1},
                                {size_t{1} << 31, 64, 1},
                                true);
    ASSERT_TRUE(solver.IsApplicable(ctx, problem));
    const auto config = solver.GetDefaultPerformanceConfig(ctx, problem);
    ASSERT_TRUE(solver.IsValidPerformanceConfig(ctx, problem, config));
    const auto solution = solver.GetSolution(ctx, problem, config);
    ASSERT_TRUE(solution.Succeeded());
    ASSERT_EQ(solution.construction_params.size(), 1);
    EXPECT_LT(solution.construction_params.front().g_wk.at(0), x_limit);
}

TEST_P(GPU_Pooling2dGeometry_FP16, NoLegalConfig)
{
    using namespace miopen;
    using namespace miopen::solver;
    using namespace miopen::solver::pooling;

    Handle handle;
    if(FoldThreshold(handle) >= exact_nc)
        GTEST_SKIP() << "Requires folded grids";
    const ExecutionContext ctx{&handle};
    const PoolingForward2d forward;
    const auto edge = Identity<PoolingForward2d>(Shape((size_t{1} << 31) - 1));
    CheckGrid<PoolingForward2d>(
        forward.GetSolution(ctx, edge, {1, 1, 8, 128}), {2, 128, 1}, {x_limit - 2, 128, 1}, true);
    const auto fwd = Identity<PoolingForward2d>(Shape(65536, 32768));
    ASSERT_FALSE(forward.IsValidPerformanceConfig(ctx, fwd, {1, 1, 8, 128}));
    ASSERT_FALSE(forward.IsApplicable(ctx, fwd));
    // ForwardNaive is deliberately excluded: this is not an unfiltered forward result.
    CheckNoSolution<SolverContainer<PoolingForward2d>>(ctx, fwd);

    const PoolingDescriptor max_mask{
        miopenPoolingMax, miopenPaddingDefault, {1, 1}, {1, 1}, {0, 0}};
    const auto bwd = Identity<PoolingBackward2d>(Shape(32768, 32768), max_mask);
    const PoolingBackward2d backward;
    ASSERT_FALSE(backward.IsValidPerformanceConfig(ctx, bwd, {1, 1, 4, 4}));
    ASSERT_FALSE(backward.IsApplicable(ctx, bwd));
    CheckNoSolution<SolverContainer<PoolingBackward2d,
                                    PoolingBackwardNd,
                                    TransposedPoolingBwd2d,
                                    TransposedPoolingBwdNd>>(ctx, bwd);
}

TEST_P(GPU_Pooling2dGeometry_FP16, PerfDbWideRejection)
{
    using namespace miopen;
    using namespace miopen::solver;
    using namespace miopen::solver::pooling;

    if(IsUserDbDisabled())
        GTEST_SKIP() << "User PerfDb is disabled";
    Handle handle;
    if(FoldThreshold(handle) >= exact_nc)
        GTEST_SKIP() << "Requires folded grids";
    const ExecutionContext ctx{&handle};
    const auto tensor = Shape(32768, 4096);
    ConvSolution fwd, bwd;
    RecoverWideRecord<PoolingForward2d>(ctx, tensor, fwd);
    RecoverWideRecord<PoolingBackward2d>(ctx, tensor, bwd);
}

INSTANTIATE_TEST_SUITE_P(Quick, GPU_Pooling2dGeometry_FP16, ::testing::Values(0));

using GPU_Pooling2dIdentity_FP16 = ::testing::TestWithParam<int>;

TEST_P(GPU_Pooling2dIdentity_FP16, Small)
{
    using namespace miopen;
    using namespace miopen::solver;
    using namespace miopen::solver::pooling;

    Handle handle;
    ExecutionContext ctx{&handle};
    ctx.disable_perfdb_access = true;
    const auto tensor         = Shape(257, 256);
    ConvSolution fwd, bwd;
    ASSERT_NO_FATAL_FAILURE(SelectSmall<PoolingForward2d>(ctx, tensor, fwd));
    ASSERT_NO_FATAL_FAILURE(SelectSmall<PoolingBackward2d>(ctx, tensor, bwd));
    if(!HasFailure())
        RunBoth(handle, tensor, fwd, bwd);
}

// Disabled by default: explicitly select this test and pass --gtest_also_run_disabled_tests.
TEST_P(GPU_Pooling2dIdentity_FP16, DISABLED_ExactPerfDbRecovery)
{
    using namespace miopen;
    using namespace miopen::solver;
    using namespace miopen::solver::pooling;

    if(IsUserDbDisabled())
        GTEST_SKIP() << "Exact FP16 recovery not run: user PerfDb is disabled";
    Handle handle;
    if(FoldThreshold(handle) >= exact_nc)
        GTEST_SKIP() << "Requires folded grids";
    const ExecutionContext ctx{&handle};
    const auto tensor = Shape(32768, 4096);
    ConvSolution fwd, bwd;
    ASSERT_NO_FATAL_FAILURE(RecoverWideRecord<PoolingForward2d>(ctx, tensor, fwd));
    ASSERT_NO_FATAL_FAILURE(RecoverWideRecord<PoolingBackward2d>(ctx, tensor, bwd));
    // Check nonfatal geometry assertions too: never launch an inadmissible baseline solution.
    if(HasFailure())
        return;
    size_t free = 0, total = 0;
    ASSERT_EQ(hipMemGetInfo(&free, &total), hipSuccess);
    constexpr size_t headroom = size_t{128} << 20;
    if(free < 2 * exact_nc * sizeof(uint16_t) + headroom)
        GTEST_SKIP() << "Exact FP16 recovery not run: insufficient free device memory (" << free
                     << " of " << total << " bytes)";
    RunBoth(handle, tensor, fwd, bwd);
}

INSTANTIATE_TEST_SUITE_P(Standard, GPU_Pooling2dIdentity_FP16, ::testing::Values(0));
#endif
