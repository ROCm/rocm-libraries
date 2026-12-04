// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only tests of the rocRoller-off walk over rocRoller's ranked tiles and
// of the checks that decide whether a checked-in kernel may serve a problem.
// The relative include avoids shadowing the clients' utility.hpp with the
// library's internal header of the same name.

#include "../../../library/src/amd_detail/rocblaslt/src/include/rocroller_buffer_limit.hpp"
#include "../../../library/src/amd_detail/rocblaslt/src/include/rocroller_kernel_fields.hpp"
#include "../../../library/src/amd_detail/rocblaslt/src/include/rocroller_kernel_select.hpp"
#include "../../../library/src/amd_detail/rocblaslt/src/include/rocroller_selected.hpp"
#include "../../../library/src/amd_detail/rocblaslt/src/rocroller/include/solution_selection.hpp"

#include <Tensile/AMDGPU.hpp>
#include <Tensile/AMDGPUPredicates.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/RocRollerStreamKKernargs.hpp>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace
{
    struct FakeProblem
    {
        int    id        = 0;
        size_t workspace = 0;
    };

    struct FakeHardware
    {
        int arch = 950;
    };

    struct FakeProblemPredicate
    {
        int  accepts;
        bool operator()(const FakeProblem& p) const
        {
            return p.id == accepts;
        }
    };

    struct FakeHardwarePredicate
    {
        int  arch;
        bool operator()(const FakeHardware& h) const
        {
            return h.arch == arch;
        }
    };

    struct FakeSolution
    {
        std::shared_ptr<FakeProblemPredicate>  problemPredicate;
        std::shared_ptr<FakeHardwarePredicate> hardwarePredicate;
        size_t                                 workspace = 0;

        size_t requiredWorkspaceSize(const FakeProblem&, const FakeHardware&) const
        {
            return workspace;
        }
    };

    // {tileM, tileN, tileK, unroll, workgroupMapping, streamK}
    constexpr RocRollerKernelFields k16{16, 16, 128, 2, false, false};
    constexpr RocRollerKernelFields k32{32, 32, 128, 2, false, false};
    constexpr RocRollerKernelFields k64sk{64, 64, 128, 2, false, true};
    constexpr RocRollerKernelFields k256{256, 256, 128, 2, false, false};

    // {m, n, k, workgroupMapping, streamK, nonTemporalA, nonTemporalB, unroll}
    constexpr RocRollerSelectedTile t16{16, 16, 128, false, false, false, false, 2};
    constexpr RocRollerSelectedTile t32{32, 32, 128, false, false, false, false, 2};
    constexpr RocRollerSelectedTile t64sk{64, 64, 128, false, true, false, false, 2};
    constexpr RocRollerSelectedTile t256{256, 256, 128, false, false, false, false, 2};
    constexpr RocRollerSelectedTile t48{48, 48, 128, false, false, false, false, 2};

    // The tile as recorded in unbuildable_configs.def.
    RocRollerSelectedTile unbuildable(RocRollerSelectedTile tile)
    {
        tile.unbuildable = true;
        return tile;
    }

    auto always = [](size_t) { return true; };
    auto never  = [](size_t) { return false; };

    RocRollerWalkResult walk(const std::vector<RocRollerSelectedTile>& ranked,
                             const std::vector<RocRollerKernelFields>& kernels,
                             int                                       count = -1,
                             size_t                                    m     = 1024,
                             size_t                                    n     = 1024,
                             size_t                                    k     = 1024)
    {
        return walkRocRollerTiles(ranked, m, n, k, kernels, count, always, never);
    }
}

TEST(HostUnitRocRollerKernelSelect, smoke_AcceptsRunsBothPredicates)
{
    FakeSolution solution;
    EXPECT_TRUE(rocRollerKernelAccepts(solution, FakeProblem{}, FakeHardware{}))
        << "a kernel without predicates accepts every problem";

    solution.problemPredicate = std::make_shared<FakeProblemPredicate>(FakeProblemPredicate{1});
    solution.hardwarePredicate
        = std::make_shared<FakeHardwarePredicate>(FakeHardwarePredicate{950});
    EXPECT_TRUE(rocRollerKernelAccepts(solution, FakeProblem{1}, FakeHardware{950}));
    EXPECT_FALSE(rocRollerKernelAccepts(solution, FakeProblem{2}, FakeHardware{950}))
        << "the problem predicate refuses";
    EXPECT_FALSE(rocRollerKernelAccepts(solution, FakeProblem{1}, FakeHardware{942}))
        << "the hardware predicate refuses";
}

TEST(HostUnitRocRollerKernelSelect, smoke_FitsWorkspaceIsInclusive)
{
    FakeSolution solution;
    solution.workspace = 4096;
    EXPECT_TRUE(rocRollerKernelFitsWorkspace(solution, FakeProblem{}, FakeHardware{}, 4096));
    EXPECT_TRUE(rocRollerKernelFitsWorkspace(solution, FakeProblem{}, FakeHardware{}, 8192));
    EXPECT_FALSE(rocRollerKernelFitsWorkspace(solution, FakeProblem{}, FakeHardware{}, 4095));
}

TEST(HostUnitRocRollerKernelSelect, smoke_KeepsTheKernelOfTheFirstTile)
{
    const auto r = walk({t32, t16}, {k16, k32}, 1);
    ASSERT_EQ(r.picks.size(), 1u);
    EXPECT_EQ(r.picks[0], 1u);
    EXPECT_EQ(r.stop, RocRollerWalkStop::CountReached);
    EXPECT_EQ(r.stopTile, 1u);
}

TEST(HostUnitRocRollerKernelSelect, smoke_KeepsRankOrder)
{
    const auto r = walk({t256, t16, t32}, {k16, k32, k256});
    EXPECT_EQ(r.picks, (std::vector<size_t>{2, 0, 1}));
    EXPECT_EQ(r.stop, RocRollerWalkStop::Exhausted);
    EXPECT_EQ(r.stopTile, 3u);
}

// rocRoller passes over a tile that does not divide the problem.
TEST(HostUnitRocRollerKernelSelect, smoke_PassesOverATileThatDoesNotDivide)
{
    const auto r = walk({t48, t32}, {k32}, 1);
    ASSERT_EQ(r.picks.size(), 1u);
    EXPECT_EQ(r.picks[0], 0u);

    const auto nOnly = walk({t256, t16}, {k16, k256}, 1, 1024, 48, 1024);
    ASSERT_EQ(nOnly.picks.size(), 1u);
    EXPECT_EQ(nOnly.picks[0], 0u) << "256 does not divide N = 48";

    const auto kNone = walk({t16}, {k16}, -1, 1024, 1024, 64);
    EXPECT_TRUE(kNone.picks.empty()) << "128 does not divide K = 64";
    EXPECT_EQ(kNone.stop, RocRollerWalkStop::Exhausted);
}

// When rocRoller's pick has no checked-in kernel the walk returns nothing,
// never the kernel of a tile rocRoller ranks lower.
TEST(HostUnitRocRollerKernelSelect, smoke_NoSubstituteForAMissingKernel)
{
    const auto r = walk({t256, t32}, {k32});
    EXPECT_TRUE(r.picks.empty());
    EXPECT_EQ(r.stop, RocRollerWalkStop::NoKernel);
    EXPECT_EQ(r.stopTile, 0u);
}

// The same holds further down: a later missing kernel ends the list there.
TEST(HostUnitRocRollerKernelSelect, smoke_AMissingKernelEndsTheList)
{
    const auto r = walk({t16, t256, t32}, {k16, k32});
    EXPECT_EQ(r.picks, (std::vector<size_t>{0}));
    EXPECT_EQ(r.stop, RocRollerWalkStop::NoKernel);
    EXPECT_EQ(r.stopTile, 1u);
}

TEST(HostUnitRocRollerKernelSelect, smoke_TwoKernelsForOneTileEndTheWalk)
{
    const auto r = walk({t16, t32}, {k32, k16, k16});
    EXPECT_TRUE(r.picks.empty());
    EXPECT_EQ(r.stop, RocRollerWalkStop::Ambiguous);
}

// rocRoller passes over a kernel that needs more workspace than the caller
// gives, so the walk does too.
TEST(HostUnitRocRollerKernelSelect, smoke_PassesOverAKernelOverTheWorkspaceBudget)
{
    const auto r = walkRocRollerTiles(
        {t64sk, t16}, 1024, 1024, 1024, {k16, k64sk}, -1, [](size_t i) { return i != 1; }, never);
    EXPECT_EQ(r.picks, (std::vector<size_t>{0}));
    EXPECT_EQ(r.stop, RocRollerWalkStop::Exhausted);
}

TEST(HostUnitRocRollerKernelSelect, smoke_AKernelThatRefusesTheLaunchEndsTheWalk)
{
    const auto r = walkRocRollerTiles(
        {t64sk, t16}, 1024, 1024, 1024, {k16, k64sk}, -1, always, [](size_t i) { return i == 1; });
    EXPECT_TRUE(r.picks.empty());
    EXPECT_EQ(r.stop, RocRollerWalkStop::KernelRefusesProblem);
    EXPECT_EQ(r.stopTile, 0u);
}

// Over the workspace budget is checked first: rocRoller passes over such a
// tile without asking whether it could launch.
TEST(HostUnitRocRollerKernelSelect, smoke_WorkspaceIsCheckedBeforeTheLaunch)
{
    const auto r = walkRocRollerTiles(
        {t64sk, t16},
        1024,
        1024,
        1024,
        {k16, k64sk},
        -1,
        [](size_t i) { return i != 1; },
        [](size_t i) { return i == 1; });
    EXPECT_EQ(r.picks, (std::vector<size_t>{0}));
}

// Tiles that differ only in non-temporal hints share one kernel, kept once.
TEST(HostUnitRocRollerKernelSelect, smoke_KeepsAKernelOnce)
{
    RocRollerSelectedTile t16nt = t16;
    t16nt.nonTemporalA          = true;
    const auto r                = walk({t16, t16nt, t32}, {k16, k32});
    EXPECT_EQ(r.picks, (std::vector<size_t>{0, 1}));
    EXPECT_EQ(r.stop, RocRollerWalkStop::Exhausted);
}

// The walk refuses a real rocRoller Stream-K kernel exactly where its launch
// would run data-parallel tiles: at two or more tiles per workgroup. With no
// occupancy recorded its grid is the CU count capped by smCountTarget.
TEST(HostUnitRocRollerKernelSelect, smoke_StreamKIsRefusedFromTwoTilesPerWorkgroup)
{
    auto kernel = [](TensileLite::ContractionSolution& solution,
                     TensileLite::CustomWorkspaceType  workspaceType) {
        solution.customKernel.name          = "rr_probe";
        solution.customKernel.macrotile     = TensileLite::dim3(128, 128, 128);
        solution.customKernel.unroll        = 2;
        solution.customKernel.workspaceType = workspaceType;
    };
    TensileLite::ContractionSolution streamK;
    kernel(streamK, TensileLite::CustomWorkspaceType::RocRollerStreamK);
    TensileLite::ContractionSolution plain;
    kernel(plain, TensileLite::CustomWorkspaceType::None);

    const TensileLite::AMDGPU       device(TensileLite::AMDGPU::Processor::gfx950, 256, "gfx950");
    constexpr RocRollerKernelFields k128sk{128, 128, 128, 2, false, true};
    constexpr RocRollerSelectedTile t128sk{128, 128, 128, false, true, false, false, 2};

    // 1024x1024 in 128x128 tiles is 64 tiles.
    struct Case
    {
        int  grid;
        bool served;
    };
    for(Case c : {Case{0, true}, // 64 tiles on 256 workgroups
                  Case{64, true}, // tiles == grid
                  Case{48, true}, // grid < tiles < 2 * grid
                  Case{33, true}, // just below 2 * grid
                  Case{32, false}, // tiles == 2 * grid
                  Case{8, false}})
    {
        auto problem = TensileLite::ContractionProblemGemm::GEMM(
            false, false, 1024, 1024, 1024, 1024, 1024, 1024, 1.0, false, 1);
        problem.setParams().setSmCountTarget(c.grid);

        const auto r
            = walkRocRollerTiles({t128sk}, 1024, 1024, 1024, {k128sk}, -1, always, [&](size_t) {
                  return rocRollerKernelLaunchHasDataParallelTiles(streamK, problem, device);
              });
        if(c.served)
        {
            EXPECT_EQ(r.picks, (std::vector<size_t>{0})) << "grid " << c.grid;
            EXPECT_EQ(r.stop, RocRollerWalkStop::Exhausted) << "grid " << c.grid;
        }
        else
        {
            EXPECT_TRUE(r.picks.empty()) << "grid " << c.grid;
            EXPECT_EQ(r.stop, RocRollerWalkStop::KernelRefusesProblem) << "grid " << c.grid;
            EXPECT_EQ(r.stopTile, 0u) << "grid " << c.grid;
        }

        EXPECT_FALSE(rocRollerKernelLaunchHasDataParallelTiles(plain, problem, device))
            << "a kernel that is not Stream-K is never refused; grid " << c.grid;
    }
}

// A checked-in rocRoller kernel carries RocRollerCaptures in its hardware
// predicate. Only the build without rocRoller marks its hardware, so the same
// kernel is a candidate there and refused by a rocRoller build's Tensile paths;
// a kernel without the term is accepted by both.
TEST(HostUnitRocRollerKernelSelect, smoke_OnlyTheRocRollerOffBuildAcceptsCaptures)
{
    using AMDGPUPredicate
        = std::shared_ptr<TensileLite::Predicates::Predicate<TensileLite::AMDGPU>>;
    auto onGfx950 = [](std::vector<AMDGPUPredicate> terms) {
        terms.insert(terms.begin(),
                     std::make_shared<TensileLite::Predicates::GPU::ProcessorEqual>(
                         TensileLite::AMDGPU::Processor::gfx950));
        return std::make_shared<
            TensileLite::Predicates::IsSubclass<TensileLite::Hardware, TensileLite::AMDGPU>>(
            std::make_shared<TensileLite::Predicates::And<TensileLite::AMDGPU>>(terms));
    };
    TensileLite::ContractionSolution capture;
    capture.hardwarePredicate
        = onGfx950({std::make_shared<TensileLite::Predicates::GPU::RocRollerCaptures>()});
    TensileLite::ContractionSolution other;
    other.hardwarePredicate = onGfx950({});

    const auto problem = TensileLite::ContractionProblemGemm::GEMM(
        true, false, 256, 256, 256, 256, 256, 256, 1.0, false, 1);
    TensileLite::AMDGPU device(TensileLite::AMDGPU::Processor::gfx950, 256, "gfx950");
    EXPECT_FALSE(device.rocRollerCaptures);
    EXPECT_FALSE(rocRollerKernelAccepts(capture, problem, device));
    EXPECT_TRUE(rocRollerKernelAccepts(other, problem, device));

    const TensileLite::AMDGPU unmarked = device;
    allowRocRollerCaptures(device);
#ifdef HIPBLASLT_USE_ROCROLLER
    EXPECT_FALSE(device.rocRollerCaptures);
    EXPECT_FALSE(rocRollerKernelAccepts(capture, problem, device));
    EXPECT_TRUE(unmarked == device);
#else
    EXPECT_TRUE(device.rocRollerCaptures);
    EXPECT_TRUE(rocRollerKernelAccepts(capture, problem, device));
    // Selection caches key on the AMDGPU, so marked and unmarked never share an entry.
    EXPECT_FALSE(unmarked == device);
#endif
    EXPECT_TRUE(rocRollerKernelAccepts(other, problem, device));

    // An index lookup treats a capture as absent only where the term alone
    // refuses it. A kernel for another processor is not a capture refusal.
    EXPECT_TRUE(refusedOnlyForRocRollerCaptures(capture, unmarked));
    EXPECT_FALSE(refusedOnlyForRocRollerCaptures(other, unmarked));
    TensileLite::AMDGPU gfx942(TensileLite::AMDGPU::Processor::gfx942, 304, "gfx942");
    EXPECT_FALSE(refusedOnlyForRocRollerCaptures(capture, gfx942));
    EXPECT_FALSE(refusedOnlyForRocRollerCaptures(other, gfx942));
#ifndef HIPBLASLT_USE_ROCROLLER
    EXPECT_FALSE(refusedOnlyForRocRollerCaptures(capture, device));
#endif
}

TEST(HostUnitRocRollerKernelSelect, smoke_NoTilesNoKernels)
{
    const auto r = walk({}, {k16});
    EXPECT_TRUE(r.picks.empty());
    EXPECT_EQ(r.stop, RocRollerWalkStop::Exhausted);

    const auto none = walk({t16}, {});
    EXPECT_TRUE(none.picks.empty());
    EXPECT_EQ(none.stop, RocRollerWalkStop::NoKernel);
}

TEST(HostUnitRocRollerKernelSelect, smoke_CountReachedOnTheLastTile)
{
    const auto r = walk({t16}, {k16}, 1);
    ASSERT_EQ(r.picks.size(), 1u);
    EXPECT_EQ(r.picks[0], 0u);
    EXPECT_EQ(r.stop, RocRollerWalkStop::CountReached);
    EXPECT_EQ(r.stopTile, 1u);
}

TEST(HostUnitRocRollerKernelSelect, smoke_LayoutRejectionCoversTheMatchingTile)
{
    EXPECT_TRUE(rocRollerLayoutRejectionCoversTile({k16}, t16));
    EXPECT_FALSE(rocRollerLayoutRejectionCoversTile({k32}, t16));
    EXPECT_FALSE(rocRollerLayoutRejectionCoversTile({}, t16));
}

TEST(HostUnitRocRollerKernelSelect, smoke_PreferredUnrollingIsFourOnlyForLargeFp4)
{
    const WorkGroupTileSize big{64, 64, 128};
    const WorkGroupTileSize small{32, 32, 128};
    EXPECT_EQ(preferredUnrolling(HIP_R_4F_E2M1, HIP_R_4F_E2M1, big, false, false), 4);
    EXPECT_EQ(preferredUnrolling(HIP_R_4F_E2M1, HIP_R_4F_E2M1, big, true, true), 2);
    EXPECT_EQ(preferredUnrolling(HIP_R_4F_E2M1, HIP_R_4F_E2M1, small, false, false), 2);
    EXPECT_EQ(preferredUnrolling(HIP_R_8F_E4M3, HIP_R_8F_E4M3, big, false, false), 2);
}

TEST(HostUnitRocRollerKernelSelect, smoke_FourGiBOperandExceedsTheBuffer)
{
    // FP32 is 4 bytes, so 65536 x 16384 is 4 GiB. One byte under that stays inside.
    EXPECT_TRUE(rocRollerOperandExceeds4GiB(
        HIP_R_8F_E4M3, HIP_R_8F_E4M3, HIP_R_32F, HIP_R_32F, 65536, 16384, 128));
    EXPECT_FALSE(rocRollerOperandExceeds4GiB(
        HIP_R_8F_E4M3, HIP_R_8F_E4M3, HIP_R_32F, HIP_R_32F, 65536, 16384 - 1, 128));
    EXPECT_FALSE(rocRollerOperandExceeds4GiB(
        HIP_R_8F_E4M3, HIP_R_8F_E4M3, HIP_R_16F, HIP_R_16F, 1024, 1024, 1024));
    // FP4 is 4 bits. 2^32 elements is 2 GiB; 2^33 elements is exactly 4 GiB.
    // B is the same width: K is B's long dimension, so a wider B would be the
    // tensor that crosses 4 GiB.
    EXPECT_FALSE(rocRollerOperandExceeds4GiB(
        HIP_R_4F_E2M1, HIP_R_4F_E2M1, HIP_R_16F, HIP_R_16F, 1, 1, size_t(1) << 32));
    EXPECT_TRUE(rocRollerOperandExceeds4GiB(
        HIP_R_4F_E2M1, HIP_R_4F_E2M1, HIP_R_16F, HIP_R_16F, 1, 1, size_t(1) << 33));
    // FP6 is 6 bits, four values in 3 bytes. 5726623060 values are 4 GiB - 1
    // byte. The next multiple of 4, 5726623064, is 4 GiB + 2 bytes. A count
    // that is not a multiple of 4 is not a packed FP6 buffer.
    EXPECT_FALSE(rocRollerOperandExceeds4GiB(
        HIP_R_6F_E2M3, HIP_R_6F_E2M3, HIP_R_16F, HIP_R_16F, 1, 1, 5726623060u));
    EXPECT_TRUE(rocRollerOperandExceeds4GiB(
        HIP_R_6F_E2M3, HIP_R_6F_E2M3, HIP_R_16F, HIP_R_16F, 1, 1, size_t(5726623064ull)));
}

TEST(HostUnitRocRollerKernelSelect, smoke_KernelFieldsReadTheSolution)
{
    TensileLite::ContractionSolution solution;
    solution.customKernel.macrotile     = TensileLite::dim3(64, 32, 128);
    solution.customKernel.unroll        = 4;
    solution.customKernel.workspaceType = TensileLite::CustomWorkspaceType::RocRollerStreamK;
    solution.customKernel.args.push_back(
        {TensileLite::CustomArgType::int32, TensileLite::CustomArgSemantic::RR_WorkgroupMapping});
    const auto fields = rocRollerKernelFields(solution);
    EXPECT_EQ(fields.tileM, 64);
    EXPECT_EQ(fields.tileN, 32);
    EXPECT_EQ(fields.tileK, 128);
    EXPECT_EQ(fields.unroll, 4);
    EXPECT_TRUE(fields.streamK);
    EXPECT_TRUE(fields.workgroupMapping);
}

TEST(HostUnitRocRollerKernelSelect, smoke_ZeroCountKeepsNothing)
{
    const auto r = walk({t16}, {k16}, 0);
    EXPECT_TRUE(r.picks.empty());
    EXPECT_EQ(r.stop, RocRollerWalkStop::CountReached);
}

namespace
{
    // A handwritten kernel with enough metadata for the uniform summation
    // order check: 128x128 tiles, so 1024x1024 is 64 tiles. With no occupancy
    // recorded a Stream-K grid is the CU count capped by smCountTarget.
    void configureRefusalProbe(TensileLite::ContractionSolution& solution, bool streamK)
    {
        solution.sizeMapping.macroTile           = TensileLite::dim3(128, 128, 1);
        solution.sizeMapping.depthU              = 64;
        solution.sizeMapping.workGroupMapping    = 1;
        solution.sizeMapping.workGroupMappingXCC = 1;
        solution.customKernel.name               = "rr_probe";
        solution.customKernel.macrotile          = TensileLite::dim3(128, 128, 128);
        solution.customKernel.threads            = TensileLite::dim3(256, 1, 1);
        solution.customKernel.unroll             = 2;
        if(streamK)
        {
            solution.customKernel.workspaceType
                = TensileLite::CustomWorkspaceType::RocRollerStreamK;
            solution.customKernel.grid = {TensileLite::CustomGridSize::RocRollerStreamKGrid,
                                          TensileLite::CustomGridSize::One,
                                          TensileLite::CustomGridSize::One};
        }
        else
            solution.customKernel.grid = {TensileLite::CustomGridSize::TilesX,
                                          TensileLite::CustomGridSize::TilesY,
                                          TensileLite::CustomGridSize::One};
    }

    TensileLite::ContractionProblemGemm refusalProblem(int smCountTarget, bool uniform)
    {
        auto problem = TensileLite::ContractionProblemGemm::GEMM(
            false, false, 1024, 1024, 1024, 1024, 1024, 1024, 1.0, false, 1);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        problem.setParams().setSmCountTarget(smCountTarget);
        problem.setParams().setUniformSummationOrder(uniform ? 1 : 0);
        return problem;
    }
}

// The walk's refuses(i) is rocRollerKernelRefusal. Under uniform summation
// order a Stream-K grid that divides the tiles launches and one that does not
// is refused. A grid that leaves data-parallel tiles is refused either way.
TEST(HostUnitRocRollerKernelSelect, smoke_RefusalRunsTheUniformSummationOrderCheck)
{
    EXPECT_FALSE(TensileLite::rocRollerStreamKSplitsTilesUnevenly(1024, 1024, 128, 128, 64));
    EXPECT_TRUE(TensileLite::rocRollerStreamKSplitsTilesUnevenly(1024, 1024, 128, 128, 48));
    EXPECT_FALSE(TensileLite::rocRollerStreamKSplitsTilesUnevenly(1024, 1024, 128, 128, 0));

    const TensileLite::AMDGPU        device(TensileLite::AMDGPU::Processor::gfx950, 256, "gfx950");
    TensileLite::ContractionSolution streamK;
    configureRefusalProbe(streamK, true);

    EXPECT_EQ(rocRollerKernelRefusal(streamK, refusalProblem(64, true), device),
              RocRollerRefusal::None)
        << "even grid";
    EXPECT_EQ(rocRollerKernelRefusal(streamK, refusalProblem(48, true), device),
              RocRollerRefusal::UniformSummationOrder)
        << "uneven grid";
    EXPECT_EQ(rocRollerKernelRefusal(streamK, refusalProblem(48, false), device),
              RocRollerRefusal::None)
        << "uneven grid, request off";
    EXPECT_EQ(rocRollerKernelRefusal(streamK, refusalProblem(32, true), device),
              RocRollerRefusal::DataParallelTiles)
        << "two tiles per workgroup";

    constexpr RocRollerKernelFields k128sk{128, 128, 128, 2, false, true};
    constexpr RocRollerSelectedTile t128sk{128, 128, 128, false, true, false, false, 2};
    for(int grid : {64, 48})
    {
        const auto problem = refusalProblem(grid, true);
        const auto r
            = walkRocRollerTiles({t128sk}, 1024, 1024, 1024, {k128sk}, -1, always, [&](size_t) {
                  return rocRollerKernelRefusal(streamK, problem, device) != RocRollerRefusal::None;
              });
        EXPECT_EQ(r.picks.empty(), grid == 48) << "grid " << grid;
    }
}

// Under uniform summation order rocRoller ranks no Stream-K tile, so the
// kernel the walk can refuse is a data-parallel one that does not declare
// uniformSummationOrder. The next tile's kernel is not substituted.
TEST(HostUnitRocRollerKernelSelect, smoke_KernelRefusingUniformSummationOrderIsNotReplaced)
{
    const TensileLite::AMDGPU        device(TensileLite::AMDGPU::Processor::gfx950, 256, "gfx950");
    TensileLite::ContractionSolution undeclared;
    configureRefusalProbe(undeclared, false);
    TensileLite::ContractionSolution declared;
    configureRefusalProbe(declared, false);
    declared.customKernel.uniformSummationOrder = true;
    const auto problem                          = refusalProblem(0, true);

    EXPECT_EQ(rocRollerKernelRefusal(undeclared, problem, device),
              RocRollerRefusal::UniformSummationOrder);
    EXPECT_EQ(rocRollerKernelRefusal(declared, problem, device), RocRollerRefusal::None);

    constexpr RocRollerKernelFields k128{128, 128, 128, 2, false, false};
    constexpr RocRollerSelectedTile t128{128, 128, 128, false, false, false, false, 2};
    using Solutions = std::vector<const TensileLite::ContractionSolution*>;
    auto refuses    = [&](const Solutions& solutions) {
        return [&solutions, &problem, &device](size_t i) {
            return rocRollerKernelRefusal(*solutions[i], problem, device) != RocRollerRefusal::None;
        };
    };

    const Solutions first{&undeclared, &declared};
    const auto      refused = walkRocRollerTiles(
        {t128, t16}, 1024, 1024, 1024, {k128, k16}, -1, always, refuses(first));
    EXPECT_TRUE(refused.picks.empty());
    EXPECT_EQ(refused.stop, RocRollerWalkStop::KernelRefusesProblem);
    EXPECT_EQ(refused.stopTile, 0u);

    const Solutions both{&declared, &declared};
    const auto      allowed
        = walkRocRollerTiles({t128, t16}, 1024, 1024, 1024, {k128, k16}, -1, always, refuses(both));
    EXPECT_EQ(allowed.picks, (std::vector<size_t>{0, 1}));
    EXPECT_EQ(allowed.stop, RocRollerWalkStop::Exhausted);
}

// The object API stores this problem and reads it again after create returns,
// from a copy of its TensileDataGemm. Ownership is a flag, so the copy reads
// its own scalars after the original is gone. deviceScalarAlpha still points
// alpha at a host buffer, and C == D must stay one pointer so the alias check
// does not change.
TEST(HostUnitRocRollerKernelSelect, smoke_StoredProblemOwnsScalarsAcrossACopy)
{
    float alpha = 2.f;
    float beta  = 3.f;
    char  a = 0, b = 0, cd = 0;
    RocblasltContractionProblem prob{};
    prob.alpha             = &alpha;
    prob.beta              = &beta;
    prob.A                 = &a;
    prob.B                 = &b;
    prob.C                 = &cd;
    prob.D                 = &cd;
    prob.deviceScalarAlpha = true;
    prob.stream            = reinterpret_cast<hipStream_t>(0x1);

    auto stored = std::make_unique<std::optional<RocRollerSelectionProblem>>(
        selectionProblemKeptFor(prob, sizeof(float)));
    ASSERT_TRUE(stored->has_value());
    EXPECT_TRUE((*stored)->alphaOwned);
    EXPECT_TRUE((*stored)->betaOwned);

    const std::optional<RocRollerSelectionProblem> copy = *stored;
    stored.reset();
    alpha = 0.f;
    beta  = 0.f;

    const RocblasltContractionProblem p = copy->get();
    EXPECT_EQ(p.alpha, static_cast<const void*>(copy->alpha.data()));
    EXPECT_EQ(p.beta, static_cast<const void*>(copy->beta.data()));
    EXPECT_EQ(*static_cast<const float*>(p.alpha), 2.f);
    EXPECT_EQ(*static_cast<const float*>(p.beta), 3.f);
    EXPECT_TRUE(p.deviceScalarAlpha);
    EXPECT_EQ(p.C, p.D);
    EXPECT_NE(p.C, static_cast<void*>(&cd));
    EXPECT_NE(p.A, static_cast<const void*>(&a));
    EXPECT_NE(p.B, static_cast<const void*>(&b));
    EXPECT_NE(p.A, p.B);
    EXPECT_EQ(p.stream, nullptr);
    EXPECT_EQ(p.workspace, nullptr);
}

// A scalar wider than the storage, or none, is not owned: the stored problem
// keeps the caller's pointer. C and D stay distinct when the caller's are.
TEST(HostUnitRocRollerKernelSelect, smoke_StoredProblemKeepsAScalarItCannotOwn)
{
    float                       alpha = 2.f;
    char                        c = 0, d = 0;
    RocblasltContractionProblem prob{};
    prob.alpha = &alpha;
    prob.C     = &c;
    prob.D     = &d;

    const auto wide = selectionProblemKeptFor(prob, 32);
    EXPECT_FALSE(wide.alphaOwned);
    EXPECT_FALSE(wide.betaOwned);
    const RocblasltContractionProblem p = wide.get();
    EXPECT_EQ(p.alpha, static_cast<const void*>(&alpha));
    EXPECT_EQ(p.beta, nullptr);
    EXPECT_NE(p.C, p.D);

    const auto narrow = selectionProblemKeptFor(prob, sizeof(float));
    EXPECT_TRUE(narrow.alphaOwned);
    EXPECT_FALSE(narrow.betaOwned);
    EXPECT_EQ(narrow.get().beta, nullptr);
}

// selectionProblem() overlays the tensile problem's uniform-summation request
// onto the stored problem. A request written after create has to win.
TEST(HostUnitRocRollerKernelSelect, smoke_SelectionProblemAppliesUniformSummationRequest)
{
    RocblasltContractionProblem prob{};
    prob.uniform_summation_order = 0;
    const RocRollerSelectionProblem stored = selectionProblemKeptFor(prob, sizeof(float));

    EXPECT_EQ(selectionProblemWithUniformSummation(stored, false).uniform_summation_order, 0);
    EXPECT_EQ(selectionProblemWithUniformSummation(stored, true).uniform_summation_order, 1);
    EXPECT_EQ(stored.get().uniform_summation_order, 0);
}

#ifndef _WIN32
// rocroller_pick_without_kernel_no_solution. The ranker reads device 0, the
// same call the heuristic makes. 1024x4096x512 TN bf6 x bf8, block-scaled,
// is the yaml problem. On gfx950 its first tile is 128x128x128, and that tile
// is in the unbuildable record, so the walk passes over it. The walk stops at
// the first tile that is not recorded and has no checked-in kernel.
TEST(HostUnitRocRollerKernelSelect, smoke_RoutedProblemRanks128x128x128)
{
    int device = 0;
    if(hipGetDevice(&device) != hipSuccess)
        GTEST_SKIP() << "the ranker reads a HIP device";
    hipDeviceProp_t props{};
    ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
    if(std::string(props.gcnArchName).find("gfx950") == std::string::npos)
        GTEST_SKIP() << "the yaml problem's tile is the gfx950 rank";

    RocblasltContractionProblem prob{};
    prob.trans_a      = HIPBLAS_OP_T;
    prob.trans_b      = HIPBLAS_OP_N;
    prob.m            = 1024;
    prob.n            = 4096;
    prob.k            = 512;
    prob.batch_count  = 1;
    prob.a_type       = static_cast<hipDataType>(HIP_R_6F_E3M2);
    prob.b_type       = HIP_R_8F_E5M2;
    prob.c_type       = HIP_R_16F;
    prob.d_type       = HIP_R_16F;
    prob.compute_type = rocblaslt_compute_f32;
    prob.scaleAType   = RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0;
    prob.scaleBType   = RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0;

    std::vector<RocRollerSelectedTile> tiles;
    ASSERT_EQ(rankRocRollerSelectedTiles(prob, tiles), rocblaslt_status_success);
    ASSERT_FALSE(tiles.empty());
    EXPECT_EQ(tiles.front().m, 128);
    EXPECT_EQ(tiles.front().n, 128);
    EXPECT_EQ(tiles.front().k, 128);
    EXPECT_TRUE(tiles.front().unbuildable);

    size_t firstOpen = 0;
    while(firstOpen < tiles.size() && tiles[firstOpen].unbuildable)
        ++firstOpen;
    ASSERT_LT(firstOpen, tiles.size());
    EXPECT_GT(firstOpen, 0u);

    const auto walked = walkRocRollerTiles(
        tiles, prob.m, prob.n, prob.k, {}, -1, always, never);
    EXPECT_TRUE(walked.picks.empty());
    EXPECT_EQ(walked.stop, RocRollerWalkStop::NoKernel);
    EXPECT_EQ(walked.stopTile, firstOpen);

    int bias = 1;
    prob.bias = &bias;
    EXPECT_EQ(rankRocRollerSelectedTiles(prob, tiles), rocblaslt_status_invalid_value);
}

// The ranker copies the checked-in record onto the tile. TN FP8 x FP8, bf16
// out, 96x32x2816 ranks 16x16x256 first, and that row is recorded.
TEST(HostUnitRocRollerKernelSelect, smoke_RankerMarksARecordedTileUnbuildable)
{
    int device = 0;
    if(hipGetDevice(&device) != hipSuccess)
        GTEST_SKIP() << "the ranker reads a HIP device";
    hipDeviceProp_t props{};
    ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
    if(std::string(props.gcnArchName).find("gfx950") == std::string::npos)
        GTEST_SKIP() << "the recorded tile is the gfx950 rank";

    RocblasltContractionProblem prob{};
    prob.trans_a      = HIPBLAS_OP_T;
    prob.trans_b      = HIPBLAS_OP_N;
    prob.m            = 96;
    prob.n            = 32;
    prob.k            = 2816;
    prob.batch_count  = 1;
    prob.a_type       = HIP_R_8F_E4M3;
    prob.b_type       = HIP_R_8F_E4M3;
    prob.c_type       = HIP_R_16BF;
    prob.d_type       = HIP_R_16BF;
    prob.compute_type = rocblaslt_compute_f32;
    prob.scaleAType   = RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0;
    prob.scaleBType   = RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0;

    std::vector<RocRollerSelectedTile> tiles;
    ASSERT_EQ(rankRocRollerSelectedTiles(prob, tiles), rocblaslt_status_success);
    ASSERT_FALSE(tiles.empty());
    EXPECT_EQ(tiles.front().m, 16);
    EXPECT_EQ(tiles.front().n, 16);
    EXPECT_EQ(tiles.front().k, 256);
    EXPECT_TRUE(tiles.front().unbuildable);
}

// 256x256x512 NT FP6 x FP8 ranks 16x16x128 first unless that tile is rejected.
// A neighbor, 32x32x128, stays. Removing the reject from selection puts
// 16x16x128 back.
TEST(HostUnitRocRollerKernelSelect, smoke_SelectionDropsTheWrongFp6Tile)
{
    int device = 0;
    if(hipGetDevice(&device) != hipSuccess)
        GTEST_SKIP() << "the ranker reads a HIP device";
    hipDeviceProp_t props{};
    ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
    if(std::string(props.gcnArchName).find("gfx950") == std::string::npos)
        GTEST_SKIP() << "the rejected tile is the gfx950 rank";

    RocblasltContractionProblem prob{};
    prob.trans_a      = HIPBLAS_OP_N;
    prob.trans_b      = HIPBLAS_OP_T;
    prob.m            = 256;
    prob.n            = 256;
    prob.k            = 512;
    prob.batch_count  = 1;
    prob.a_type       = HIP_R_6F_E2M3;
    prob.b_type       = HIP_R_8F_E4M3;
    prob.c_type       = HIP_R_32F;
    prob.d_type       = HIP_R_32F;
    prob.compute_type = rocblaslt_compute_f32;
    prob.scaleAType   = RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0;
    prob.scaleBType   = RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0;

    std::vector<RocRollerSelectedTile> tiles;
    ASSERT_EQ(rankRocRollerSelectedTiles(prob, tiles), rocblaslt_status_success);
    ASSERT_FALSE(tiles.empty());
    bool neighbor = false;
    for(const auto& tile : tiles)
    {
        EXPECT_FALSE(tile.m == 16 && tile.n == 16 && tile.k == 128);
        neighbor = neighbor || (tile.m == 32 && tile.n == 32 && tile.k == 128);
    }
    EXPECT_TRUE(neighbor);
}
#endif

// rocRoller passes over a tile it fails to build, so the walk passes over a
// recorded one and keeps the kernel of the next tile.
TEST(HostUnitRocRollerKernelSelect, smoke_PassesOverAnUnbuildableTile)
{
    const auto r = walk({unbuildable(t256), t16}, {k16});
    EXPECT_EQ(r.picks, (std::vector<size_t>{0}));
    EXPECT_EQ(r.stop, RocRollerWalkStop::Exhausted);
}

// rocRoller never runs a configuration it fails to build, so a checked-in
// kernel for a recorded tile is passed over too.
TEST(HostUnitRocRollerKernelSelect, smoke_AnUnbuildableTileIsPassedOverEvenWithAKernel)
{
    const auto r = walk({unbuildable(t16), t32}, {k16, k32}, 1);
    EXPECT_EQ(r.picks, (std::vector<size_t>{1}));
}

// A tile that is neither recorded nor checked in still ends the walk, after
// the recorded tiles before it.
TEST(HostUnitRocRollerKernelSelect, smoke_AnUnrecordedTileWithoutAKernelStillStops)
{
    const auto r = walk({unbuildable(t32), t256, t16}, {k16});
    EXPECT_TRUE(r.picks.empty());
    EXPECT_EQ(r.stop, RocRollerWalkStop::NoKernel);
    EXPECT_EQ(r.stopTile, 1u);
}

// A recorded tile keeps nothing, so it does not count toward the request.
TEST(HostUnitRocRollerKernelSelect, smoke_AnUnbuildableTileDoesNotCountTowardTheRequest)
{
    const auto r = walk({unbuildable(t256), t32, t16}, {k16, k32}, 1);
    EXPECT_EQ(r.picks, (std::vector<size_t>{1}));
    EXPECT_EQ(r.stop, RocRollerWalkStop::CountReached);
    EXPECT_EQ(r.stopTile, 2u);
}
