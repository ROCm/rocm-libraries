// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only tests that an algo chosen through an ExternalUID stub names the
// stub's target: the solution a stub leaf returns is the target itself, so the
// algo the library builds from it stores the target's index and SolutionUID,
// and getUidFromAlgo, which returns a stored UID, reports the target's UID.

#include "../../../library/src/amd_detail/rocblaslt/src/include/rocblaslt_algo_fields.hpp"

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/ExternalSolutionResolver.hpp>
#include <Tensile/Predicates.hpp>
#include <Tensile/SingleSolutionLibrary.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>

namespace
{
    using TensileLite::AMDGPU;
    using TensileLite::ContractionProblemGemm;
    using TensileLite::ContractionSolution;
    using Master = TensileLite::ExternalSolutionMaster<ContractionSolution>;
    using Leaf   = TensileLite::SingleSolutionLibrary<ContractionProblemGemm, ContractionSolution>;

    constexpr int      kStubIndex   = 1 << 20;
    constexpr int      kTargetIndex = 7;
    constexpr uint64_t kTargetUid   = 0x0123456789abcdefull;

    /**
     * A 75a3-class device: gfx950 with fewer compute units than the target's
     * file was tuned for.
     *
     * Args:
     *     cuCount: The device's compute units.
     *
     * Returns:
     *     AMDGPU. The device.
     *
     * Raises:
     *     None.
     */
    AMDGPU device(int cuCount)
    {
        return AMDGPU(AMDGPU::Processor::gfx950, cuCount, "gfx950", std::make_optional(0x75a3));
    }

    /**
     * The target: a solution of another file whose hardware predicate rejects
     * every device, as one tuned for another compute-unit count can.
     *
     * Args:
     *     None.
     *
     * Returns:
     *     std::shared_ptr<ContractionSolution>. The target.
     *
     * Raises:
     *     None.
     */
    std::shared_ptr<ContractionSolution> target()
    {
        auto solution         = std::make_shared<ContractionSolution>();
        solution->index       = kTargetIndex;
        solution->solutionUid = kTargetUid;
        solution->hardwarePredicate
            = std::make_shared<TensileLite::Predicates::False<TensileLite::Hardware>>();
        return solution;
    }

    TEST(HostUnitExternalUidAlgo, smoke_StubSelectedAlgoStoresTheTargetsUid)
    {
        auto solution = target();
        auto master   = std::make_shared<Master>([solution](int index) {
            return index == kTargetIndex ? solution : std::shared_ptr<ContractionSolution>();
        });
        auto resolver
            = std::make_shared<TensileLite::ExternalSolutionResolver<ContractionSolution>>();
        resolver->targets = {{kStubIndex, kTargetIndex}};
        resolver->master  = master;
        Leaf stub(kStubIndex, kTargetIndex, resolver);

        const auto selected = device(240);
        const auto problem  = ContractionProblemGemm::GEMM(
            false, false, 256, 256, 256, 256, 256, 256, 1.0, false, 1);
        EXPECT_FALSE(master->reached(kTargetIndex, selected));

        auto found = stub.findAllSolutions(
            problem, selected, TensileLite::SolutionLibrarySearchType::HARDWARE_ONLY);
        ASSERT_EQ(found.size(), 1u);
        auto chosen = *found.begin();
        ASSERT_EQ(chosen, solution) << "a stub returns its target, not a solution of its own";

        // How the library writes a heuristic result's algo from the solution.
        rocblaslt_matmul_algo algo{};
        rocblaslt::algo::setSolution(algo, chosen->index, chosen->solutionUid);
        EXPECT_EQ(rocblaslt::algo::buildIndex(algo), kTargetIndex) << "not the stub's index";
        EXPECT_TRUE(algo.data[rocblaslt::algo::c_flagsByte] & rocblaslt::algo::c_uidPresent);
        EXPECT_EQ(rocblaslt::algo::uid(algo), kTargetUid);

        // matmulIsAlgoSupported runs the algo on the device the stub chose
        // although the target's own hardware predicate rejects it, and on no
        // other device.
        EXPECT_TRUE(master->reached(kTargetIndex, selected));
        EXPECT_FALSE(master->reached(kTargetIndex, device(256)));
        EXPECT_FALSE(master->reached(kStubIndex, selected));
    }

    // A tree can outlive its master: the stub then finds no target rather
    // than calling into the destroyed master.
    TEST(HostUnitExternalUidAlgo, smoke_StubOfAGoneMasterMatchesNothing)
    {
        auto solution = target();
        auto master   = std::make_shared<Master>([solution](int) { return solution; });
        auto resolver
            = std::make_shared<TensileLite::ExternalSolutionResolver<ContractionSolution>>();
        resolver->targets = {{kStubIndex, kTargetIndex}};
        resolver->master  = master;
        Leaf stub(kStubIndex, kTargetIndex, resolver);

        const auto selected = device(240);
        const auto problem  = ContractionProblemGemm::GEMM(
            false, false, 256, 256, 256, 256, 256, 256, 1.0, false, 1);
        ASSERT_EQ(stub.getSolutionByIndex(problem, selected, kTargetIndex), solution);

        master.reset();
        EXPECT_EQ(stub.getSolutionByIndex(problem, selected, kTargetIndex), nullptr);
        EXPECT_TRUE(stub.findAllSolutions(problem,
                                          selected,
                                          TensileLite::SolutionLibrarySearchType::HARDWARE_ONLY)
                        .empty());
    }
} // namespace
