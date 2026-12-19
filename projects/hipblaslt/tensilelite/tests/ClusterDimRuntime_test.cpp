// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Runtime ClusterDim: the shape sets, the representative, and how a solution resolves the cluster
// shape of a launch. The sets must match CLUSTER_DIM_RUNTIME_SETS in tensilelite/Common/Utilities.py.
// No kernel is loaded and nothing is launched.

#include <gtest/gtest.h>

#include <Tensile/ClusterDimRuntime.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>

#include <algorithm>
#include <memory>
#include <set>
#include <utility>

using namespace TensileLite;

namespace
{
    std::set<std::pair<size_t, size_t>> shapeSet(int mode)
    {
        std::set<std::pair<size_t, size_t>> rv;
        for(auto const& s : ClusterDimRuntime::shapes(mode))
            rv.insert({s.x, s.y});
        return rv;
    }

    ContractionProblemGemm makeProblem()
    {
        return ContractionProblemGemm::GEMM(
            false, false, 4096, 4096, 4096, 4096, 4096, 4096, 0.0, false, 1);
    }

    std::shared_ptr<ContractionSolution> makeSolution(int mode)
    {
        auto solution                            = std::make_shared<ContractionSolution>();
        solution->kernelName                     = "ClusterDimRuntime_test";
        solution->sizeMapping.clusterDimRuntime = mode;
        solution->sizeMapping.clusterDim         = ClusterDimRuntime::representative(mode);
        return solution;
    }
}

TEST(ClusterDimRuntime, ShapeSets)
{
    using Set = std::set<std::pair<size_t, size_t>>;
    const Set thin{{1, 2}, {1, 4}, {1, 8}, {2, 1}, {4, 1}, {8, 1}};
    Set       all = thin;
    all.insert({{2, 2}, {2, 4}, {4, 2}, {4, 4}});

    EXPECT_TRUE(ClusterDimRuntime::shapes(0).empty());
    EXPECT_EQ(shapeSet(1), thin);
    EXPECT_EQ(shapeSet(2), all);
    EXPECT_EQ(shapeSet(3), (Set{{1, 2}, {2, 1}}));
    EXPECT_THROW(ClusterDimRuntime::shapes(4), std::invalid_argument);

    for(int mode : {1, 2, 3})
        for(auto const& s : ClusterDimRuntime::shapes(mode))
        {
            EXPECT_GT(s.x * s.y, 1u) << "1x1 is never in a set";
            EXPECT_LE(s.x * s.y, 16u);
            EXPECT_EQ(s.x & (s.x - 1), 0u);
            EXPECT_EQ(s.y & (s.y - 1), 0u);
        }
}

TEST(ClusterDimRuntime, RepresentativeIsLargestCkThenCs)
{
    auto expect = [](int mode, size_t x, size_t y) {
        auto r = ClusterDimRuntime::representative(mode);
        EXPECT_EQ(r.x, x) << "mode " << mode;
        EXPECT_EQ(r.y, y) << "mode " << mode;
    };
    expect(0, 1, 1);
    expect(1, 1, 8);
    expect(2, 1, 8);
    expect(3, 1, 2);
    EXPECT_TRUE(ClusterDimRuntime::supports(2, ClusterDimRuntime::representative(2)));
}

TEST(ClusterDimRuntime, MaxExtents)
{
    auto e = ClusterDimRuntime::maxExtents(2);
    EXPECT_EQ(e.x, 8u);
    EXPECT_EQ(e.y, 8u);
    e = ClusterDimRuntime::maxExtents(3);
    EXPECT_EQ(e.x, 2u);
    EXPECT_EQ(e.y, 2u);
}

TEST(ClusterDimRuntime, CompileTimeSolutionIgnoresRequest)
{
    auto solution                   = makeSolution(0);
    solution->sizeMapping.clusterDim = {2, 2, 1};
    auto problem                   = makeProblem();
    problem.setParams().setClusterDimRequest(1, 4);
    auto cd = solution->clusterDimFor(problem);
    EXPECT_EQ(cd.x, 2u);
    EXPECT_EQ(cd.y, 2u);
}

TEST(ClusterDimRuntime, DefaultLaunchIsRepresentative)
{
    // Without hardware, AutoClusterDim does not run: request/env empty → representative.
    auto solution = makeSolution(2);
    auto problem  = makeProblem();
    auto cd       = solution->clusterDimFor(problem);
    EXPECT_EQ(cd.x, 1u);
    EXPECT_EQ(cd.y, 8u);
}

TEST(ClusterDimRuntime, ModeAllCoversOrigamiNonUnitCandidates)
{
    // origami::select_cluster_dim ranks sides in GFX1250_CLUSTER_DIM_SIDES = {1, 2, 4}.
    // Every non-1x1 candidate must be launchable on a ClusterDim=[-1,-1] (mode 2) kernel.
    for(size_t cs : {1u, 2u, 4u})
        for(size_t ck : {1u, 2u, 4u})
        {
            if(cs == 1 && ck == 1)
                continue;
            EXPECT_TRUE(ClusterDimRuntime::supports(ClusterDimRuntime::ModeAll, dim3{cs, ck, 1}))
                << cs << "x" << ck;
        }
    // 1x1 is never in a runtime set (caller falls back to the representative).
    EXPECT_FALSE(ClusterDimRuntime::supports(ClusterDimRuntime::ModeAll, dim3{1, 1, 1}));
}

TEST(ClusterDimRuntime, RequestSelectsShape)
{
    auto solution = makeSolution(2);
    auto problem  = makeProblem();
    problem.setParams().setClusterDimRequest(4, 2);
    auto cd = solution->clusterDimFor(problem);
    EXPECT_EQ(cd.x, 4u);
    EXPECT_EQ(cd.y, 2u);

    // A request is not cleared by resetInternalArgs: it is not a tuning override.
    problem.setParams().resetInternalArgs();
    cd = solution->clusterDimFor(problem);
    EXPECT_EQ(cd.x, 4u);
    EXPECT_EQ(cd.y, 2u);
}

TEST(ClusterDimRuntime, ShapeOutsideTheSetThrows)
{
    auto problem = makeProblem();

    // 2x2 is in set 2 but not in set 3; 1x1 is in no set.
    problem.setParams().setClusterDimRequest(2, 2);
    EXPECT_NO_THROW(makeSolution(2)->clusterDimFor(problem));
    EXPECT_THROW(makeSolution(3)->clusterDimFor(problem), std::invalid_argument);

    problem.setParams().setClusterDimRequest(1, 1);
    EXPECT_THROW(makeSolution(2)->clusterDimFor(problem), std::invalid_argument);
}
