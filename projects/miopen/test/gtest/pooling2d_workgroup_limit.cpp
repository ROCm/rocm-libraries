// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <half/half.hpp>
#include <miopen/db_disable.hpp>
#include <miopen/find_solution.hpp>
#include <miopen/generic_search.hpp>
#include <miopen/hipoc_kernel.hpp>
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
#include "gtest_common.hpp"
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

TensorDescriptor Shape(size_t n, size_t c = 1, size_t h = 1, size_t w = 1)
{
    return {miopenHalf, std::vector<size_t>{n, c, h, w}};
}

TensorDescriptor NhwcShape(size_t n, size_t c, size_t h, size_t w = 1)
{
    return {miopenHalf, miopenTensorNHWC, std::vector<size_t>{n, c, h, w}};
}

template <class Solver>
constexpr bool IsForward =
    std::is_same_v<Solver, PoolingForward2d> || std::is_same_v<Solver, TransposedPoolingFwd2d>;

template <class Solver>
ProblemDescription Identity(const TensorDescriptor& t, const PoolingDescriptor& pool = average)
{
    if constexpr(IsForward<Solver>)
        return {pool, t, t, false};
    else
        return {pool, t, t, t, t};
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
    const bool folded = nc > GetMaxWorkgroupsYZ(ctx.GetStream().GetDeviceName());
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
    const auto threshold = GetMaxWorkgroupsYZ(handle.GetDeviceName());
    CheckBoundaries<PoolingForward2d>(ctx, threshold);
    CheckBoundaries<PoolingBackward2d>(ctx, threshold);
}

TEST_P(GPU_Pooling2dGeometry_FP16, WrongRank)
{
    using namespace miopen;
    using namespace miopen::solver::pooling;

    const auto& handle = get_handle();
    const ExecutionContext ctx{&handle};
    const auto good  = Shape(2);
    const auto other = Shape(4);
    const TensorDescriptor bad{miopenHalf, std::vector<size_t>{2, 1, 1}};
    RejectRank<PoolingForward2d>(ctx, {average, bad, good, false});
    RejectRank<PoolingForward2d>(ctx, {average, good, bad, false});
    RejectRank<PoolingBackward2d>(ctx, {average, bad, good, good, good});
    RejectRank<PoolingBackward2d>(ctx, {average, good, bad, good, good});
    RejectRank<PoolingBackward2d>(ctx, {average, good, good, bad, good});
    RejectRank<PoolingBackward2d>(ctx, {average, good, good, good, bad});
    // 4D dx/dy logical length mismatch, 3D PoolingDescriptor, and non-positive stride.
    RejectRank<PoolingBackward2d>(ctx, {average, good, good, other, good});
    RejectRank<PoolingBackward2d>(ctx, {average, good, good, good, other});
    const PoolingDescriptor pool3d{
        miopenPoolingAverage, miopenPaddingDefault, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}};
    RejectRank<PoolingForward2d>(ctx, {pool3d, good, good, false});
    RejectRank<PoolingBackward2d>(ctx, {pool3d, good, good, good, good});
    const PoolingDescriptor bad_stride{
        miopenPoolingAverage, miopenPaddingDefault, {1, 1}, {0, 1}, {0, 0}};
    RejectRank<PoolingForward2d>(ctx, {bad_stride, good, good, false});
    RejectRank<PoolingBackward2d>(ctx, {bad_stride, good, good, good, good});
}

TEST_P(GPU_Pooling2dGeometry_FP16, ForwardDefaultFallback)
{
    using namespace miopen;
    using namespace miopen::solver::pooling;

    const auto& handle = get_handle();
    if(GetMaxWorkgroupsYZ(handle.GetDeviceName()) >= exact_nc)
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

TEST_P(GPU_Pooling2dGeometry_FP16, BackwardOffsetLimitAndNdFallback)
{
    using namespace miopen;
    using namespace miopen::solver::pooling;

    const auto& handle = get_handle();
    const ExecutionContext ctx{&handle};
    const PoolingBackward2d bwd2d;
    const PoolingBackwardNd bwd_nd;
    // N*C = 2^29, W = 5 (2.68 GiElements > INT_MAX): PoolingBackward2d must reject because
    // MIOpenPoolingBwd.cpp computes element offsets in signed 32-bit int, while PoolingBackwardNd
    // (unsigned 32-bit offsets, total_work = 2.68e9 <= UINT32_MAX - 65536) accepts it safely.
    const auto problem = Identity<PoolingBackward2d>(Shape(32768, 16384, 1, 5));
    EXPECT_FALSE(bwd2d.IsValidPerformanceConfig(ctx, problem, {1, 1, 4, 4}));
    EXPECT_FALSE(bwd2d.IsValidPerformanceConfig(ctx, problem, {2, 1, 4, 4}));
    EXPECT_FALSE(bwd2d.GetSolution(ctx, problem, {2, 1, 4, 4}).Succeeded());
    EXPECT_FALSE(bwd2d.IsApplicable(ctx, problem));

    EXPECT_TRUE(bwd_nd.IsApplicable(ctx, problem));
    const auto nd_cfg = bwd_nd.GetDefaultPerformanceConfig(ctx, problem);
    EXPECT_TRUE(bwd_nd.IsValidPerformanceConfig(ctx, problem, nd_cfg));
    const auto nd_sln = bwd_nd.GetSolution(ctx, problem, nd_cfg);
    ASSERT_TRUE(nd_sln.Succeeded());
    ASSERT_EQ(nd_sln.construction_params.size(), 1);
    EXPECT_EQ(nd_sln.construction_params.front().g_wk, (std::vector<size_t>{65536, 1, 1}));
}

TEST_P(GPU_Pooling2dGeometry_FP16, TransposedNhwc)
{
    using namespace miopen;
    using namespace miopen::solver;
    using namespace miopen::solver::pooling;

    const auto& handle = get_handle();
    const ExecutionContext ctx{&handle};
    const TransposedPoolingFwd2d fwd_solver;
    const TransposedPoolingBwd2d bwd_solver;

    // Unconditionally invalid on every architecture (N*C = 2^32): verifies TransposingSolver
    // propagates !sln.Succeeded() without dereferencing an empty invoker_factory.
    const auto huge_nhwc = NhwcShape(65536, 65536, 2, 1);
    const auto huge_fwd  = Identity<TransposedPoolingFwd2d>(huge_nhwc);
    const auto huge_bwd  = Identity<TransposedPoolingBwd2d>(huge_nhwc);
    EXPECT_FALSE(fwd_solver.IsApplicable(ctx, huge_fwd));
    EXPECT_FALSE(bwd_solver.IsApplicable(ctx, huge_bwd));
    EXPECT_FALSE(fwd_solver.GetSolution(ctx, huge_fwd, {1, 1, 8, 8}).Succeeded());
    EXPECT_FALSE(bwd_solver.GetSolution(ctx, huge_bwd, {1, 1, 4, 4}).Succeeded());

    // Valid non-NCHW / strided tensors whose untransposed strides exceed 32-bit inner limits
    // must be validated and tuned against the transposed packed NCHW/NCDHW descriptors.
    {
        const std::vector<size_t> lens4{2, 2, 2, 2};
        const std::vector<size_t> strides_2p31{size_t{1} << 31, 1, 4, 2};
        const TensorDescriptor strided_nhwc{miopenHalf, miopenTensorNHWC, lens4, strides_2p31};
        const auto sfwd = Identity<TransposedPoolingFwd2d>(strided_nhwc);
        const auto sbwd = Identity<TransposedPoolingBwd2d>(strided_nhwc);
        ASSERT_TRUE(fwd_solver.IsApplicable(ctx, sfwd));
        const auto sfwd_cfg = fwd_solver.GetDefaultPerformanceConfig(ctx, sfwd);
        EXPECT_TRUE(fwd_solver.IsValidPerformanceConfig(ctx, sfwd, sfwd_cfg));
        EXPECT_TRUE(fwd_solver.GetSolution(ctx, sfwd, sfwd_cfg).Succeeded());
        EXPECT_EQ(SolverContainer<TransposedPoolingFwd2d>{}.SearchForSolutions(ctx, sfwd).size(),
                  1u);

        ASSERT_TRUE(bwd_solver.IsApplicable(ctx, sbwd));
        const auto sbwd_cfg = bwd_solver.GetDefaultPerformanceConfig(ctx, sbwd);
        EXPECT_TRUE(bwd_solver.IsValidPerformanceConfig(ctx, sbwd, sbwd_cfg));
        EXPECT_TRUE(bwd_solver.GetSolution(ctx, sbwd, sbwd_cfg).Succeeded());

        // Packed CHWN tensors whose untransposed C/H strides are 2^31 while packed NCHW fits.
        const TensorDescriptor chwn_fwd{
            miopenHalf, miopenTensorCHWN, std::vector<size_t>{536870912, 1, 1, 4}};
        const auto cfwd = Identity<TransposedPoolingFwd2d>(chwn_fwd);
        ASSERT_TRUE(fwd_solver.IsApplicable(ctx, cfwd));
        const auto cfwd_cfg = fwd_solver.GetDefaultPerformanceConfig(ctx, cfwd);
        EXPECT_TRUE(fwd_solver.IsValidPerformanceConfig(ctx, cfwd, cfwd_cfg));

        const TensorDescriptor chwn_bwd{
            miopenHalf, miopenTensorCHWN, std::vector<size_t>{268435456, 1, 1, 8}};
        const auto cbwd = Identity<TransposedPoolingBwd2d>(chwn_bwd);
        ASSERT_TRUE(bwd_solver.IsApplicable(ctx, cbwd));
        const auto cbwd_cfg = bwd_solver.GetDefaultPerformanceConfig(ctx, cbwd);
        EXPECT_TRUE(bwd_solver.IsValidPerformanceConfig(ctx, cbwd, cbwd_cfg));

        // Mixed layout: x/dx already NCHW (not transposed at runtime) with stride_n >= 2^31
        // while y/dy is NHWC must still be rejected by TransposedPoolingBwd2d.
        const std::vector<size_t> nchw_big_strides{size_t{1} << 31, 4, 2, 1};
        const TensorDescriptor strided_nchw{miopenHalf, miopenTensorNCHW, lens4, nchw_big_strides};
        const TensorDescriptor packed_nhwc = NhwcShape(2, 2, 2, 2);
        EXPECT_FALSE(bwd_solver.IsApplicable(
            ctx, {average, strided_nchw, packed_nhwc, strided_nchw, packed_nhwc}));

        // Transposed ND solvers must also delegate config checks on the transposed descriptor.
        const TransposedPoolingFwdNd fwd_nd_solver;
        const TransposedPoolingBwdNd bwd_nd_solver;
        const PoolingDescriptor pool3d{
            miopenPoolingAverage, miopenPaddingDefault, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}};
        const std::vector<size_t> lens5{2, 2, 2, 2, 2};
        const std::vector<size_t> strides5_2p31{size_t{1} << 31, 1, 8, 4, 2};
        const TensorDescriptor strided_ndhwc{miopenHalf, miopenTensorNDHWC, lens5, strides5_2p31};
        const ProblemDescription p_fwd_nd{pool3d, strided_ndhwc, strided_ndhwc, false};
        ASSERT_TRUE(fwd_nd_solver.IsApplicable(ctx, p_fwd_nd));
        const auto fwd_nd_cfg = fwd_nd_solver.GetDefaultPerformanceConfig(ctx, p_fwd_nd);
        EXPECT_TRUE(fwd_nd_solver.IsValidPerformanceConfig(ctx, p_fwd_nd, fwd_nd_cfg));

        const std::vector<size_t> strides_2p32{size_t{1} << 32, 1, 4, 2};
        const TensorDescriptor strided_nhwc_u32{miopenHalf, miopenTensorNHWC, lens4, strides_2p32};
        const ProblemDescription p_bwd_nd{
            average, strided_nhwc_u32, strided_nhwc_u32, strided_nhwc_u32, strided_nhwc_u32};
        ASSERT_TRUE(bwd_nd_solver.IsApplicable(ctx, p_bwd_nd));
        const auto bwd_nd_cfg = bwd_nd_solver.GetDefaultPerformanceConfig(ctx, p_bwd_nd);
        EXPECT_TRUE(bwd_nd_solver.IsValidPerformanceConfig(ctx, p_bwd_nd, bwd_nd_cfg));
    }

    if(GetMaxWorkgroupsYZ(handle.GetDeviceName()) < exact_nc)
    {
        const auto exact_nhwc = NhwcShape(32768, 4096, 2, 1);
        const auto exact_fwd  = Identity<TransposedPoolingFwd2d>(exact_nhwc);
        const auto exact_bwd  = Identity<TransposedPoolingBwd2d>(exact_nhwc);
        EXPECT_FALSE(fwd_solver.IsValidPerformanceConfig(ctx, exact_fwd, {1, 1, 32, 8}));
        EXPECT_FALSE(fwd_solver.GetSolution(ctx, exact_fwd, {1, 1, 32, 8}).Succeeded());
        EXPECT_FALSE(bwd_solver.IsValidPerformanceConfig(ctx, exact_bwd, {1, 1, 32, 8}));
        EXPECT_FALSE(bwd_solver.GetSolution(ctx, exact_bwd, {1, 1, 32, 8}).Succeeded());
        EXPECT_TRUE(fwd_solver.IsApplicable(ctx, exact_fwd));
        EXPECT_TRUE(bwd_solver.IsApplicable(ctx, exact_bwd));

        const auto fb_fwd = Identity<TransposedPoolingFwd2d>(NhwcShape(32768, 16384, 2, 1));
        EXPECT_TRUE(fwd_solver.IsApplicable(ctx, fb_fwd));
        const auto fb_cfg = fwd_solver.GetDefaultPerformanceConfig(ctx, fb_fwd);
        EXPECT_TRUE(fwd_solver.IsValidPerformanceConfig(ctx, fb_fwd, fb_cfg));

        const PoolingDescriptor max_mask{
            miopenPoolingMax, miopenPaddingDefault, {1, 1}, {1, 1}, {0, 0}};
        const auto unlaunchable_bwd =
            Identity<TransposedPoolingBwd2d>(NhwcShape(32768, 32768, 2, 1), max_mask);
        EXPECT_FALSE(bwd_solver.IsApplicable(ctx, unlaunchable_bwd));
        CheckNoSolution<SolverContainer<PoolingBackward2d,
                                        PoolingBackwardNd,
                                        TransposedPoolingBwd2d,
                                        TransposedPoolingBwdNd>>(ctx, unlaunchable_bwd);
    }
}

TEST_P(GPU_Pooling2dGeometry_FP16, UnfoldedAndOverflowLimits)
{
    using namespace miopen;
    using namespace miopen::solver::pooling;

    const auto& handle = get_handle();
    const ExecutionContext ctx{&handle};
    const PoolingForward2d forward;
    const PoolingBackward2d backward;
    const auto threshold = GetMaxWorkgroupsYZ(handle.GetDeviceName());

    // N*C = 2^32 fails nc overflow on every architecture (folded or unfolded).
    const auto huge_nc = Shape(65536, 65536);
    EXPECT_FALSE(forward.IsApplicable(ctx, Identity<PoolingForward2d>(huge_nc)));
    EXPECT_FALSE(backward.IsApplicable(ctx, Identity<PoolingBackward2d>(huge_nc)));

    // Spatial dimensions > INT_MAX must be rejected by both 2D solvers before narrowing to signed
    // int kernel arguments (even if out_pix_tile > 1 would fit global_x/global_y < 2^32).
    for(const size_t dim : {size_t{1} << 31, size_t{1} << 32})
    {
        SCOPED_TRACE(dim);
        const auto wide_x = Shape(1, 1, 1, dim);
        EXPECT_FALSE(forward.IsApplicable(ctx, Identity<PoolingForward2d>(wide_x)));
        EXPECT_FALSE(backward.IsApplicable(ctx, Identity<PoolingBackward2d>(wide_x)));
        EXPECT_FALSE(backward.IsValidPerformanceConfig(
            ctx, Identity<PoolingBackward2d>(wide_x), {2, 1, 4, 4}));

        const auto tall_y = Shape(1, 1, dim, 1);
        EXPECT_FALSE(forward.IsApplicable(ctx, Identity<PoolingForward2d>(tall_y)));
        EXPECT_FALSE(forward.IsValidPerformanceConfig(
            ctx, Identity<PoolingForward2d>(tall_y), {1, 2, 8, 8}));
        EXPECT_FALSE(backward.IsApplicable(ctx, Identity<PoolingBackward2d>(tall_y)));
        EXPECT_FALSE(backward.IsValidPerformanceConfig(
            ctx, Identity<PoolingBackward2d>(tall_y), {1, 2, 4, 4}));
    }

    // Element space > UINT32_MAX (2^33 elements with all lengths/strides <= INT_MAX) and strides
    // > INT_MAX must be rejected by both 2D solvers.
    const auto over_u32_elems = Shape(65536, 32768, 1, 4);
    EXPECT_FALSE(forward.IsApplicable(ctx, Identity<PoolingForward2d>(over_u32_elems)));
    EXPECT_FALSE(backward.IsApplicable(ctx, Identity<PoolingBackward2d>(over_u32_elems)));

    const TensorDescriptor over_int_stride{
        miopenHalf, std::vector<size_t>{2, 1, 1, 1}, std::vector<size_t>{size_t{1} << 31, 1, 1, 1}};
    EXPECT_FALSE(forward.IsApplicable(ctx, Identity<PoolingForward2d>(over_int_stride)));
    EXPECT_FALSE(backward.IsApplicable(ctx, Identity<PoolingBackward2d>(over_int_stride)));

    // Element space in (INT_MAX, UINT32_MAX] is legal for forward (unsigned 32-bit offsets) but
    // rejected by backward (signed 32-bit offsets).
    const auto between_int_and_u32 = Shape(32768, 16384, 1, 5);
    EXPECT_TRUE(forward.IsApplicable(ctx, Identity<PoolingForward2d>(between_int_and_u32)));
    EXPECT_FALSE(backward.IsApplicable(ctx, Identity<PoolingBackward2d>(between_int_and_u32)));

    // tiles_x > INT_MAX rejected explicitly before narrowing to int kernel argument.
    const auto over_int_tiles =
        Shape(1, 1, 1, (static_cast<size_t>(std::numeric_limits<int>::max()) + 1) * 4);
    EXPECT_FALSE(backward.IsValidPerformanceConfig(
        ctx, Identity<PoolingBackward2d>(over_int_tiles), {1, 1, 4, 4}));

    if(threshold < std::numeric_limits<size_t>::max())
    {
        // Multi-tile folded global_x * tiles_y * nc >= 2^32 (tiles_y = 2, N*C = 2^26).
        const auto multi_tile = Shape(32768, 2048, 9, 1);
        EXPECT_FALSE(forward.IsValidPerformanceConfig(
            ctx, Identity<PoolingForward2d>(multi_tile), {1, 1, 32, 8}));
        EXPECT_TRUE(forward.IsValidPerformanceConfig(
            ctx, Identity<PoolingForward2d>(multi_tile), {1, 1, 8, 8}));
    }
}

TEST_P(GPU_Pooling2dGeometry_FP16, MockArchGfx125xAndFallbackSolvers)
{
    using namespace miopen;
    using namespace miopen::solver::pooling;

    // Exercise the gfx125X (65535) threshold directly through GetPooling2dLaunch on every runner.
    for(const char* arch : {"gfx1250", "gfx1250-strict"})
    {
        SCOPED_TRACE(arch);
        MockHandle mock(DevDescription{arch, 32, 32}, false);
        const ExecutionContext ctx{&mock};
        ASSERT_EQ(GetMaxWorkgroupsYZ(mock.GetDeviceName()), 65535u);
        CheckBoundaries<PoolingForward2d>(ctx, 65535u);
        CheckBoundaries<PoolingBackward2d>(ctx, 65535u);
    }

    // Verify PoolingForwardNaive enforces GetMaxWorkgroupsYZ on Y/Z and < 2^32 global sizes.
    const PoolingForwardNaive naive;
    {
        MockHandle mock1201(DevDescription{"gfx1201", 32, 32}, false);
        const ExecutionContext ctx1201{&mock1201};
        const auto c_65536 = Identity<PoolingForward2d>(Shape(1, 65536));
        EXPECT_TRUE(naive.IsApplicable(ctx1201, c_65536));
        EXPECT_EQ(naive.GetDefaultPerformanceConfig(ctx1201, c_65536),
                  (PerformanceConfigPoolingForwardNaive{1, 1, 1}));

        const auto c_65537 = Identity<PoolingForward2d>(Shape(32768, 65537));
        EXPECT_TRUE(naive.IsApplicable(ctx1201, c_65537));
        EXPECT_FALSE(naive.GetSolution(ctx1201, c_65537, {1, 1, 1}).Succeeded());
        const auto fallback = naive.GetDefaultPerformanceConfig(ctx1201, c_65537);
        EXPECT_GT(fallback.local_size1, 1);
        EXPECT_TRUE(naive.GetSolution(ctx1201, c_65537, fallback).Succeeded());

        const auto c_overflow = Identity<PoolingForward2d>(Shape(1, 64 * 65536 + 1));
        EXPECT_FALSE(naive.IsApplicable(ctx1201, c_overflow));
        EXPECT_FALSE(naive.IsValidPerformanceConfig(ctx1201, c_overflow, {1, 64, 1}));
        EXPECT_FALSE(naive.GetSolution(ctx1201, c_overflow, {1, 64, 1}).Succeeded());

        // Z-axis workgroup limit (H > 65536 on 2D) and 5D NCDHW bounds + IsValidPerformanceConfig.
        const auto h_65537 = Identity<PoolingForward2d>(Shape(1, 1, 65537, 1));
        EXPECT_FALSE(naive.GetSolution(ctx1201, h_65537, {1, 1, 1}).Succeeded());
        EXPECT_FALSE(naive.IsValidPerformanceConfig(ctx1201, h_65537, {64, 1, 1}));
        EXPECT_TRUE(naive.IsValidPerformanceConfig(ctx1201, h_65537, {1, 1, 64}));
        EXPECT_TRUE(naive.IsApplicable(ctx1201, h_65537));
        EXPECT_GT(naive.GetDefaultPerformanceConfig(ctx1201, h_65537).local_size2, 1);

        const PoolingDescriptor pool3d{
            miopenPoolingAverage, miopenPaddingDefault, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}};
        const TensorDescriptor t5d{miopenHalf, std::vector<size_t>{1, 1, 65537, 1, 1}};
        const ProblemDescription p5d_fwd{pool3d, t5d, t5d, false};
        EXPECT_FALSE(naive.IsValidPerformanceConfig(ctx1201, p5d_fwd, {64, 1, 1}));
        EXPECT_TRUE(naive.IsValidPerformanceConfig(ctx1201, p5d_fwd, {1, 1, 64}));
        EXPECT_TRUE(naive.IsApplicable(ctx1201, p5d_fwd));

        // Enforce 32-bit signed spatial dims, int_*start bounds, and 32-bit spatial/mask strides
        // so shapes rejected by PoolingForward2d/PoolingForwardNd do not fall through into OOB or
        // wrapped indexing in PoolingForwardNaive.
        const auto w_2p31 = Identity<PoolingForward2d>(Shape(1, 1, 1, size_t{1} << 31));
        EXPECT_FALSE(naive.IsApplicable(ctx1201, w_2p31));
        EXPECT_FALSE(naive.GetSolution(ctx1201, w_2p31, {1, 1, 1}).Succeeded());
        EXPECT_TRUE((SolverContainer<PoolingForward2d, PoolingForwardNd, PoolingForwardNaive>{}
                         .SearchForSolutions(ctx1201, w_2p31)
                         .empty()));

        const auto wrap_2d = Identity<PoolingForward2d>(Shape(1, 1, 65536, 65538));
        EXPECT_FALSE(naive.IsApplicable(ctx1201, wrap_2d));
        EXPECT_FALSE(naive.GetSolution(ctx1201, wrap_2d, {1, 1, 1}).Succeeded());
        EXPECT_TRUE((SolverContainer<PoolingForward2d, PoolingForwardNd, PoolingForwardNaive>{}
                         .SearchForSolutions(ctx1201, wrap_2d)
                         .empty()));

        // Exact 65536x65536 (max h*stride = 65535*65536 <= UINT32_MAX) fits average pooling,
        // while saving max indices overflows 32-bit mask_d_stride = top_w * top_h = 2^32.
        const auto exact_4g_t = Shape(1, 1, 65536, 65536);
        EXPECT_TRUE(naive.IsApplicable(ctx1201, Identity<PoolingForward2d>(exact_4g_t)));
        const PoolingDescriptor max_pool{
            miopenPoolingMax, miopenPaddingDefault, {1, 1}, {1, 1}, {0, 0}};
        EXPECT_FALSE(naive.IsApplicable(ctx1201, {max_pool, exact_4g_t, exact_4g_t, true}));

        const TensorDescriptor t5d_d_stride_wrap{miopenHalf,
                                                 std::vector<size_t>{1, 1, 2, 65536, 65537}};
        const ProblemDescription p5d_wrap{pool3d, t5d_d_stride_wrap, t5d_d_stride_wrap, false};
        EXPECT_FALSE(naive.IsApplicable(ctx1201, p5d_wrap));
        EXPECT_TRUE((SolverContainer<PoolingForward2d, PoolingForwardNd, PoolingForwardNaive>{}
                         .SearchForSolutions(ctx1201, p5d_wrap)
                         .empty()));

        const PoolingDescriptor huge_stride{
            miopenPoolingAverage, miopenPaddingDefault, {1, 1}, {1, 1 << 30}, {0, 0}};
        EXPECT_FALSE(naive.IsApplicable(
            ctx1201, {huge_stride, Shape(1, 1, 1, 4), Shape(1, 1, 1, 3), false}));
    }
    {
        MockHandle mock1250(DevDescription{"gfx1250", 32, 32}, false);
        const ExecutionContext ctx1250{&mock1250};
        // 65536 exceeds gfx1250's 65535 limit for unit local_size1 = 1.
        const auto c_65536 = Identity<PoolingForward2d>(Shape(1, 65536));
        EXPECT_FALSE(naive.GetSolution(ctx1250, c_65536, {1, 1, 1}).Succeeded());
        EXPECT_TRUE(naive.IsApplicable(ctx1250, c_65536));
        EXPECT_GT(naive.GetDefaultPerformanceConfig(ctx1250, c_65536).local_size1, 1);
    }

    // Verify PoolingBackwardNd and PoolingForwardNd launch bounds, config IsValid, fallback,
    // stride/dx-dy checks, and 5D NCDHW coverage.
    const PoolingBackwardNd bwd_nd;
    const PoolingForwardNd fwd_nd;
    const auto& handle = get_handle();
    const ExecutionContext ctx{&handle};
    const auto ok_2p31 = Identity<PoolingBackward2d>(Shape(65536, 32768));
    EXPECT_TRUE(bwd_nd.IsApplicable(ctx, ok_2p31));
    const auto ok_sol =
        bwd_nd.GetSolution(ctx, ok_2p31, bwd_nd.GetDefaultPerformanceConfig(ctx, ok_2p31));
    ASSERT_TRUE(ok_sol.Succeeded());
    EXPECT_EQ(ok_sol.construction_params.front().g_wk, (std::vector<size_t>{65536, 1, 1}));

    // Fallback when pix_w_per_work = 1 gives total_work = 2^32 > UINT32_MAX - 65536, while
    // pix_w_per_work = 2 halves total_work to 2^31 (fits). Also proves config.IsValid rejects
    // {1,1,1,1}.
    const auto bwd_fb = Identity<PoolingBackward2d>(Shape(65536, 32768, 1, 2));
    const PerformanceConfigPoolingNdBackward unit_bwd{1, 1, 1, 1};
    EXPECT_FALSE(unit_bwd.IsValid(ctx, bwd_fb));
    EXPECT_FALSE(bwd_nd.IsValidPerformanceConfig(ctx, bwd_fb, unit_bwd));
    EXPECT_TRUE(bwd_nd.IsApplicable(ctx, bwd_fb));
    const auto bwd_fb_cfg = bwd_nd.GetDefaultPerformanceConfig(ctx, bwd_fb);
    EXPECT_GT(bwd_fb_cfg.pix_w_per_work, 1);
    EXPECT_TRUE(bwd_nd.IsValidPerformanceConfig(ctx, bwd_fb, bwd_fb_cfg));

    const auto bad_near_u32 = Identity<PoolingBackward2d>(Shape(65536, 65535));
    EXPECT_FALSE(bwd_nd.IsApplicable(ctx, bad_near_u32));
    EXPECT_FALSE(unit_bwd.IsValid(ctx, bad_near_u32));
    EXPECT_FALSE(bwd_nd.GetSolution(ctx, bad_near_u32, unit_bwd).Succeeded());

    const auto bad_2p32 = Identity<PoolingBackward2d>(Shape(65536, 65536));
    EXPECT_FALSE(bwd_nd.IsApplicable(ctx, bad_2p32));
    EXPECT_FALSE(bwd_nd.GetSolution(ctx, bad_2p32, unit_bwd).Succeeded());

    // Element space > UINT32_MAX (2^33 elements with pix_w_per_work = 4) wraps unsigned 32-bit
    // offsets in MIOpenPoolingBwdND.cpp and must be rejected.
    const auto bwd_u32_wrap = Identity<PoolingBackward2d>(Shape(65536, 32768, 1, 4));
    const PerformanceConfigPoolingNdBackward wide_bwd{4, 1, 1, 1};
    EXPECT_FALSE(bwd_nd.IsApplicable(ctx, bwd_u32_wrap));
    EXPECT_FALSE(bwd_nd.IsValidPerformanceConfig(ctx, bwd_u32_wrap, wide_bwd));
    EXPECT_FALSE(bwd_nd.GetSolution(ctx, bwd_u32_wrap, wide_bwd).Succeeded());

    // Backward top spatial dims > INT_MAX narrow negative in MIOpenPoolingBwdND.cpp and must be
    // rejected.
    const auto small_bot = Shape(1, 1, 1, 1);
    const auto huge_top  = Shape(1, 1, 1, size_t{1} << 31);
    EXPECT_FALSE(bwd_nd.IsApplicable(ctx, {average, small_bot, huge_top, small_bot, huge_top}));

    // Zero stride and dx/dy length or datatype mismatch rejected by PoolingBackwardNd.
    const auto good  = Shape(2);
    const auto other = Shape(4);
    const TensorDescriptor good_fp32{miopenFloat, std::vector<size_t>{2, 1, 1, 1}};
    const PoolingDescriptor bad_stride{
        miopenPoolingAverage, miopenPaddingDefault, {1, 1}, {0, 1}, {0, 0}};
    EXPECT_FALSE(bwd_nd.IsApplicable(ctx, {bad_stride, good, good, good, good}));
    EXPECT_FALSE(bwd_nd.IsApplicable(ctx, {average, good, good, other, good}));
    EXPECT_FALSE(bwd_nd.IsApplicable(ctx, {average, good, good, good, other}));
    EXPECT_FALSE(bwd_nd.IsApplicable(ctx, {average, good, good, good_fp32, good}));
    EXPECT_FALSE(bwd_nd.IsApplicable(ctx, {average, good, good, good, good_fp32}));

    // Symmetric 5D NCDHW bounds and fallback for PoolingForwardNd and PoolingBackwardNd.
    const PoolingDescriptor pool3d{
        miopenPoolingAverage, miopenPaddingDefault, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}};
    const PerformanceConfigPoolingNdForward unit_fwd{1, 1, 1, 1};

    // MIOpenPoolingND.cpp computes bot_gbl_off in signed 32-bit int, so bot element space > INT_MAX
    // (2^32 elements) must be rejected even when pix_w_per_work = 2 keeps total_work = 2^31.
    const TensorDescriptor t5d_bot_over_int{miopenHalf, std::vector<size_t>{65536, 32768, 1, 1, 2}};
    EXPECT_FALSE(fwd_nd.IsApplicable(ctx, {pool3d, t5d_bot_over_int, t5d_bot_over_int, false}));
    EXPECT_FALSE(fwd_nd.IsValidPerformanceConfig(
        ctx, {pool3d, t5d_bot_over_int, t5d_bot_over_int, false}, {2, 1, 1, 1}));

    // Valid PoolingForwardNd fallback: bot has 2^31 elements (max offset == INT_MAX) and padded top
    // has 2^32 elements (max offset == UINT32_MAX), so unit_fwd overflows total_work while
    // pix_w_per_work = 2 succeeds and builds a valid solution.
    const PoolingDescriptor pool3d_pad{
        miopenPoolingAverage, miopenPaddingDefault, {1, 1, 1}, {1, 1, 1}, {0, 0, 1}};
    const TensorDescriptor t5d_bot_fb{miopenHalf, std::vector<size_t>{65536, 16384, 1, 1, 2}};
    const TensorDescriptor t5d_top_fb{miopenHalf, std::vector<size_t>{65536, 16384, 1, 1, 4}};
    const ProblemDescription p5d_fwd_fb{pool3d_pad, t5d_bot_fb, t5d_top_fb, false};
    EXPECT_FALSE(unit_fwd.IsValid(ctx, p5d_fwd_fb));
    EXPECT_FALSE(fwd_nd.IsValidPerformanceConfig(ctx, p5d_fwd_fb, unit_fwd));
    EXPECT_TRUE(fwd_nd.IsApplicable(ctx, p5d_fwd_fb));
    const auto fwd_fb_cfg = fwd_nd.GetDefaultPerformanceConfig(ctx, p5d_fwd_fb);
    EXPECT_GT(fwd_fb_cfg.pix_w_per_work, 1);
    const auto fwd_fb_sln = fwd_nd.GetSolution(ctx, p5d_fwd_fb, fwd_fb_cfg);
    ASSERT_TRUE(fwd_fb_sln.Succeeded());
    EXPECT_EQ(fwd_fb_sln.construction_params.front().g_wk, (std::vector<size_t>{65536, 1, 1}));

    // Forward bot spatial dim > INT_MAX rejected even when top is 1x1x1.
    const TensorDescriptor t5d_bot_big_d{miopenHalf,
                                         std::vector<size_t>{1, 1, size_t{1} << 31, 1, 1}};
    const TensorDescriptor t5d_top_unit{miopenHalf, std::vector<size_t>{1, 1, 1, 1, 1}};
    EXPECT_FALSE(fwd_nd.IsApplicable(ctx, {pool3d, t5d_bot_big_d, t5d_top_unit, false}));

    const TensorDescriptor t5d_bad{miopenHalf, std::vector<size_t>{65536, 65536, 1, 1, 1}};
    EXPECT_FALSE(fwd_nd.IsApplicable(ctx, {pool3d, t5d_bad, t5d_bad, false}));
    EXPECT_FALSE(bwd_nd.IsApplicable(ctx, {pool3d, t5d_bad, t5d_bad, t5d_bad, t5d_bad}));

    const TensorDescriptor t5d_u32_wrap{miopenHalf, std::vector<size_t>{65536, 32768, 1, 1, 4}};
    EXPECT_FALSE(
        bwd_nd.IsApplicable(ctx, {pool3d, t5d_u32_wrap, t5d_u32_wrap, t5d_u32_wrap, t5d_u32_wrap}));
}

TEST_P(GPU_Pooling2dGeometry_FP16, NoLegalConfig)
{
    using namespace miopen;
    using namespace miopen::solver;
    using namespace miopen::solver::pooling;

    const auto& handle = get_handle();
    if(GetMaxWorkgroupsYZ(handle.GetDeviceName()) >= exact_nc)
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
    const auto& handle = get_handle();
    if(GetMaxWorkgroupsYZ(handle.GetDeviceName()) >= exact_nc)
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

    const auto& handle = get_handle();
    ExecutionContext ctx{&handle};
    ctx.disable_perfdb_access = true;
    const auto tensor         = Shape(257, 256);
    ConvSolution fwd, bwd;
    ASSERT_NO_FATAL_FAILURE(SelectSmall<PoolingForward2d>(ctx, tensor, fwd));
    ASSERT_NO_FATAL_FAILURE(SelectSmall<PoolingBackward2d>(ctx, tensor, bwd));
    if(!HasFailure())
        RunBoth(handle, tensor, fwd, bwd);
}

TEST_P(GPU_Pooling2dIdentity_FP16, ExactPerfDbRecovery)
{
    using namespace miopen;
    using namespace miopen::solver;
    using namespace miopen::solver::pooling;

    if(IsUserDbDisabled())
        GTEST_SKIP() << "Exact FP16 recovery not run: user PerfDb is disabled";
    const auto& handle = get_handle();
    if(GetMaxWorkgroupsYZ(handle.GetDeviceName()) >= exact_nc)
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
