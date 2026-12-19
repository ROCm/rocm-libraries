// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only tests that an algo chosen through an ExternalUID stub names the
// stub's target: the solution a stub leaf returns is the target itself, so the
// algo the library builds from it stores the target's index and SolutionUID,
// and getUidFromAlgo, which returns a stored UID, reports the target's UID.

#include "../../../library/src/amd_detail/rocblaslt/src/include/rocblaslt_algo_fields.hpp"
#include "../../../library/src/amd_detail/rocblaslt/src/include/solution_hardware.hpp"

#include <Tensile/AMDGPU.hpp>
#include <Tensile/AMDGPUPredicates.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/ExactLogicLibrary.hpp>
#include <Tensile/ExternalSolutionResolver.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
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

        // The master records that the target may run on the device the stub
        // chose although the target's own hardware predicate rejects it, and
        // on no other device.
        EXPECT_TRUE(master->reached(kTargetIndex, selected));
        EXPECT_FALSE(master->reached(kTargetIndex, device(256)));
        EXPECT_FALSE(master->reached(kStubIndex, selected));
    }

    using MasterLibrary = TensileLite::MasterSolutionLibrary<ContractionProblemGemm>;

    /**
     * The problem the runsOnHardware tests run.
     *
     * Args:
     *     None.
     *
     * Returns:
     *     ContractionProblemGemm. The problem.
     *
     * Raises:
     *     None.
     */
    ContractionProblemGemm gemmProblem()
    {
        return ContractionProblemGemm::GEMM(
            false, false, 256, 256, 256, 256, 256, 256, 1.0, false, 1);
    }

    /**
     * Give `solution` the GEMM type of `problem`, so that a walk for that type
     * reaches it.
     *
     * Args:
     *     solution: The solution to change.
     *     problem: The problem whose type it takes.
     *
     * Returns:
     *     None.
     *
     * Raises:
     *     None.
     */
    void ofTheTypeOf(ContractionSolution& solution, ContractionProblemGemm const& problem)
    {
        auto& type        = solution.problemType;
        type.transA       = problem.transA();
        type.transB       = problem.transB();
        type.aType        = problem.a().dataType();
        type.bType        = problem.b().dataType();
        type.cType        = problem.c().dataType();
        type.dType        = problem.d().dataType();
        type.computeType  = problem.computeType();
        type.groupedGemm  = problem.groupedGemm();
        type.mxBlockA     = problem.mxBlockA();
        type.mxBlockB     = problem.mxBlockB();
        type.mxBlockFreeA = problem.mxBlockFreeA();
        type.mxBlockFreeB = problem.mxBlockFreeB();
        type.fusedA2A     = problem.fusedA2A();
    }

    /**
     * A master as the library loads one whose file was tuned for 240 compute
     * units: its tree selects that count and then reaches an ExternalUID stub,
     * and `solution`, whose own file is for other hardware, is the stub's
     * target.
     *
     * Args:
     *     solution: The target, at kTargetIndex.
     *     listed: Whether the master lists kTargetIndex among its stub targets,
     *         as it does when one of its files holds such a stub.
     *
     * Returns:
     *     std::shared_ptr<MasterLibrary>. The master, not yet queried.
     *
     * Raises:
     *     None.
     */
    std::shared_ptr<MasterLibrary> masterWithStub(std::shared_ptr<ContractionSolution> solution,
                                                  bool                                 listed)
    {
        auto library                       = std::make_shared<MasterLibrary>();
        library->solutions[kTargetIndex]   = solution;
        std::weak_ptr<MasterLibrary> owner = library;
        library->externalMaster            = std::make_shared<Master>([owner](int index) {
            auto master = owner.lock();
            return master ? master->resolveSolutionByIndex(index)
                                     : std::shared_ptr<ContractionSolution>();
        });
        if(listed)
            library->externalTargets = {kTargetIndex};

        auto resolver
            = std::make_shared<TensileLite::ExternalSolutionResolver<ContractionSolution>>();
        resolver->targets = {{kStubIndex, kTargetIndex}};
        resolver->master  = library->externalMaster;
        auto stub         = std::make_shared<Leaf>(kStubIndex, kTargetIndex, resolver);

        namespace Predicates = TensileLite::Predicates;
        TensileLite::HardwarePredicate cuCount(
            std::make_shared<Predicates::IsSubclass<TensileLite::Hardware, AMDGPU>>(
                std::make_shared<Predicates::GPU::CUCountEqual>(240)));
        using Selection
            = TensileLite::HardwareSelectionLibrary<ContractionProblemGemm, ContractionSolution>;
        library->library
            = std::make_shared<Selection>(std::vector<typename Selection::Row>{{cuCount, stub}});
        return library;
    }

    // matmulIsAlgoSupported, for a GEMM, a grouped GEMM and each GEMM of a
    // grouped one, accepts a solution through runsOnHardware. A stub's target
    // runs on the device its file was selected for, in a process that has made
    // no query yet, and on no other device.
    TEST(HostUnitExternalUidAlgo, smoke_AStubsTargetRunsOnlyOnTheDeviceItsFileWasSelectedFor)
    {
        const auto problem  = gemmProblem();
        auto       solution = target();
        ofTheTypeOf(*solution, problem);

        auto library = masterWithStub(solution, true);
        EXPECT_FALSE((*solution->hardwarePredicate)(device(240)));
        EXPECT_TRUE(rocblaslt::runsOnHardware(*library, *solution, problem, device(240)));
        EXPECT_FALSE(rocblaslt::runsOnHardware(*library, *solution, problem, device(256)));
    }

    // Without the master listing it as a stub target, the target's own
    // hardware predicate decides.
    TEST(HostUnitExternalUidAlgo, smoke_ASolutionNoStubNamesRunsWhereItsPredicateHolds)
    {
        const auto problem  = gemmProblem();
        auto       solution = target();
        ofTheTypeOf(*solution, problem);

        auto library = masterWithStub(solution, false);
        EXPECT_FALSE(rocblaslt::runsOnHardware(*library, *solution, problem, device(240)));

        solution->hardwarePredicate
            = std::make_shared<TensileLite::Predicates::True<TensileLite::Hardware>>();
        EXPECT_TRUE(rocblaslt::runsOnHardware(*library, *solution, problem, device(256)));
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
