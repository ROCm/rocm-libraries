// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Each test uses its own LocalKernelLibrary, not the process-wide instance.

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionProblemPredicates.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/LocalKernelIndex.hpp>
#include <Tensile/LocalKernelLibrary.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <origami/hardware.hpp>

using namespace TensileLite;

namespace
{
    using LocalLibrary = LocalKernelLibrary<ContractionProblemGemm, ContractionSolution>;
    using Master       = MasterSolutionLibrary<ContractionProblemGemm, ContractionSolution>;
    using SolutionPtr  = std::shared_ptr<ContractionSolution>;

    constexpr size_t kM = 128;
    constexpr size_t kN = 256;
    constexpr size_t kK = 64;

    // SolutionUIDs a payload's library file could give its solutions.
    constexpr uint64_t kUidA = 0x0123456789abcdefull;
    constexpr uint64_t kUidB = 0x0fedcba987654321ull;

    // Selection reads analytical hardware through hip::HipAMDGPU. The XCD count
    // is not a power of two, so a StreamK dynamic-queue kernel stays excluded.
    hip::HipAMDGPU makeGpu()
    {
        using arch_t = origami::hardware_t::architecture_t;
        hip::HipAMDGPU device{};
        device.processor        = AMDGPU::Processor::gfx950;
        device.computeUnitCount = 256;
        device.deviceName       = "gfx950";
        std::snprintf(device.properties.gcnArchName,
                      sizeof(device.properties.gcnArchName),
                      "gfx950:sramecc+:xnack-");
        // Analytical hardware with values selected for test purposes.
        device.analyticalHardware
            = std::make_shared<origami::hardware_t>(arch_t::gfx950,
                                                    /*N_CU=*/256,
                                                    /*lds_capacity=*/163840,
                                                    /*rf_capacity=*/262144,
                                                    /*NUM_XCD=*/6,
                                                    1.0,
                                                    1.0,
                                                    1.0,
                                                    /*L2_capacity=*/4000000,
                                                    /*compute_clock_ghz=*/1.2,
                                                    /*parallel_mi_cu=*/1,
                                                    std::make_tuple(0.0, 0.008, 0.0));
        return device;
    }

    // The class of makeGpu()'s device, which mappings in these tests are for.
    LocalDeviceClass testDevice()
    {
        return LocalDeviceClass::of(makeGpu());
    }

    ContractionProblemGemm
        makeProblem(size_t m = kM, size_t n = kN, size_t k = kK, bool transA = false)
    {
        const size_t lda = transA ? k : m;
        return ContractionProblemGemm::GEMM(transA, false, m, n, k, lda, k, m, 1.0, false, 1);
    }

    // Matches the problem type of `problem`; every predicate is True. It has no
    // index yet, as addSolutions requires.
    SolutionPtr makeSolution(ContractionProblemGemm const& problem)
    {
        auto solution              = std::make_shared<ContractionSolution>();
        solution->index            = -1;
        auto& pt                   = solution->problemType;
        pt.transA                  = problem.transA();
        pt.transB                  = problem.transB();
        pt.aType                   = problem.a().dataType();
        pt.bType                   = problem.b().dataType();
        pt.cType                   = problem.c().dataType();
        pt.dType                   = problem.d().dataType();
        pt.computeType             = problem.computeType();
        pt.highPrecisionAccumulate = problem.highPrecisionAccumulate();
        return solution;
    }

    void rejectEveryProblem(ContractionSolution& solution)
    {
        solution.problemPredicate = std::make_shared<Predicates::False<ContractionProblemGemm>>();
    }

    // The part of the problem predicate TensileLite generates from these
    // problem type fields.
    void predicateOnGroupedAndMXBlock(ContractionSolution& solution)
    {
        auto const& pt            = solution.problemType;
        solution.problemPredicate = std::make_shared<Predicates::And<ContractionProblemGemm>>(
            std::initializer_list<std::shared_ptr<Predicates::Predicate<ContractionProblemGemm>>>{
                std::make_shared<Predicates::Contraction::GroupedGemmEqual>(pt.groupedGemm),
                std::make_shared<Predicates::Contraction::MXBlockA>(pt.mxBlockA)});
    }

    /// Stands in for the shipped library under a master and records what it
    /// was asked for.
    struct StubLibrary : public SolutionLibrary<ContractionProblemGemm, ContractionSolution>
    {
        std::vector<SolutionPtr> shipped;
        mutable int              lastTopRequest = -1;

        std::shared_ptr<ContractionSolution> getSolutionByIndex(ContractionProblemGemm const&,
                                                                Hardware const&,
                                                                const int) const override
        {
            return nullptr;
        }

        std::shared_ptr<ContractionSolution> findBestSolution(ContractionProblemGemm const&,
                                                              Hardware const&,
                                                              double* fitness) const override
        {
            if(fitness)
                *fitness = 5.0;
            return shipped.empty() ? nullptr : shipped.front();
        }

        SolutionSet<ContractionSolution> findAllSolutions(ContractionProblemGemm const&,
                                                          Hardware const&,
                                                          SolutionLibrarySearchType) const override
        {
            return SolutionSet<ContractionSolution>(shipped.begin(), shipped.end());
        }

        SolutionSet<ContractionSolution>
            findAllSolutionsGroupedGemm(std::vector<ContractionProblemGemm> const&,
                                        Hardware const&,
                                        SolutionLibrarySearchType) const override
        {
            return {};
        }

        SolutionVector<ContractionSolution> findTopSolutions(ContractionProblemGemm const&,
                                                             Hardware const&,
                                                             int numSolutions) const override
        {
            lastTopRequest = numSolutions;
            const size_t n = std::min(shipped.size(), static_cast<size_t>(numSolutions));
            return SolutionVector<ContractionSolution>(shipped.begin(), shipped.begin() + n);
        }

        std::string type() const override
        {
            return "Stub";
        }
        std::string description() const override
        {
            return "Stub";
        }
    };

    /// A master over four shipped solutions, with its own local kernel library.
    struct MasterFixture
    {
        std::shared_ptr<StubLibrary>  stub  = std::make_shared<StubLibrary>();
        std::shared_ptr<LocalLibrary> local = std::make_shared<LocalLibrary>();
        Master                        master;

        explicit MasterFixture(ContractionProblemGemm const& problem)
        {
            for(int i = 0; i < 4; i++)
            {
                auto solution   = makeSolution(problem);
                solution->index = i;
                stub->shipped.push_back(solution);
            }
            master.library      = stub;
            master.localLibrary = local;
        }

        SolutionPtr registerAndMap(ContractionProblemGemm const& problem)
        {
            auto solution = makeSolution(problem);
            int  index    = local->addSolutions({solution}).at(0);
            EXPECT_TRUE(local->setExactMatch(localExactShapeFor(problem), index, testDevice()));
            return solution;
        }
    };
}

TEST(LocalKernelIndexSpace, smoke_PartitionBoundary)
{
    EXPECT_EQ(JitKernelIndexBase, 1 << 30);
    EXPECT_EQ(LocalKernelIndexBase, 3 << 29);

    EXPECT_FALSE(isJitKernelIndex(0));
    EXPECT_FALSE(isJitKernelIndex(JitKernelIndexBase - 1)) << "the last shipped index";
    EXPECT_TRUE(isJitKernelIndex(JitKernelIndexBase));
    EXPECT_TRUE(isJitKernelIndex(LocalKernelIndexBase - 1));
    EXPECT_FALSE(isJitKernelIndex(LocalKernelIndexBase)) << "the first local index";
    EXPECT_FALSE(isJitKernelIndex(INT32_MAX));

    EXPECT_FALSE(isLocalKernelIndex(0));
    EXPECT_FALSE(isLocalKernelIndex(JitKernelIndexBase - 1)) << "the last shipped index";
    EXPECT_FALSE(isLocalKernelIndex(JitKernelIndexBase)) << "the first JIT index";
    EXPECT_FALSE(isLocalKernelIndex(LocalKernelIndexBase - 1)) << "the last JIT index";

    EXPECT_TRUE(isLocalKernelIndex(LocalKernelIndexBase));
    EXPECT_TRUE(isLocalKernelIndex(INT32_MAX));
}

TEST(LocalKernelLibrary, smoke_GlobalInstanceIsShared)
{
    auto a = globalLocalKernelLibrary<ContractionProblemGemm, ContractionSolution>();
    auto b = globalLocalKernelLibrary<ContractionProblemGemm, ContractionSolution>();
    ASSERT_NE(a, nullptr);
    EXPECT_EQ(a, b);
    EXPECT_EQ(Master().localLibrary, a) << "a master should consult the process-wide library";
}

// Registration assigns local range indices and writes them back to the solution.
TEST(LocalKernelLibrary, smoke_AddSolutionsAssignsLocalIndices)
{
    auto         problem = makeProblem();
    LocalLibrary library;

    auto a        = makeSolution(problem);
    auto b        = makeSolution(problem);
    auto assigned = library.addSolutions({a, b});

    ASSERT_EQ(assigned.size(), 2u);
    EXPECT_EQ(assigned[0], LocalKernelIndexBase);
    EXPECT_EQ(assigned[1], LocalKernelIndexBase + 1);
    EXPECT_EQ(a->index, assigned[0]);
    EXPECT_EQ(b->index, assigned[1]);
    EXPECT_EQ(a->tag, ContractionSolution::MatchingTag::Equal);
    EXPECT_EQ(b->tag, ContractionSolution::MatchingTag::Equal);

    EXPECT_EQ(library.lookupIndex(assigned[0]), a);
    EXPECT_EQ(library.lookupIndex(assigned[1]), b);
    EXPECT_EQ(library.lookupIndex(7), nullptr) << "a shipped index is not a local kernel";
    EXPECT_EQ(library.registeredCount(), 2u);
    EXPECT_EQ(library.selectableCount(), 0u);
}

// A call with a null, repeated, or already registered solution registers
// nothing and leaves the solutions untouched.
TEST(LocalKernelLibrary, smoke_AddSolutionsRejectsRepeats)
{
    auto         problem = makeProblem();
    LocalLibrary library;

    auto a = makeSolution(problem);
    auto b = makeSolution(problem);
    EXPECT_TRUE(library.addSolutions({a, b, a}).empty());
    EXPECT_TRUE(library.addSolutions({a, nullptr}).empty());
    EXPECT_EQ(library.registeredCount(), 0u);
    EXPECT_EQ(a->index, -1);
    EXPECT_EQ(a->tag, ContractionSolution::MatchingTag::Others);

    int index = library.addSolutions({a}).at(0);
    EXPECT_TRUE(library.addSolutions({b, a}).empty());
    EXPECT_EQ(library.registeredCount(), 1u);
    EXPECT_EQ(a->index, index);
    EXPECT_EQ(b->index, -1);

    LocalLibrary other;
    EXPECT_TRUE(other.addSolutions({a}).empty()) << "registered with another library";
    EXPECT_EQ(a->index, index);
    EXPECT_EQ(library.addSolutions({b}).at(0), index + 1)
        << "a rejected call should not consume indices";
}

// A solution keeps the UID its library file gave it, and is found by it. One
// without a UID is found by index only.
TEST(LocalKernelLibrary, smoke_AddSolutionsKeepsAUniqueUid)
{
    auto         problem = makeProblem();
    LocalLibrary library;

    auto withUid = makeSolution(problem);
    auto without = makeSolution(problem);
    withUid->solutionUid = kUidA;
    auto assigned        = library.addSolutions({withUid, without});

    ASSERT_EQ(assigned.size(), 2u);
    EXPECT_EQ(withUid->solutionUid, kUidA);
    EXPECT_EQ(library.indexOfUid(kUidA), assigned[0]);
    EXPECT_EQ(without->solutionUid, 0u);
    EXPECT_EQ(library.indexOfUid(0), -1) << "zero is never a UID";
    EXPECT_EQ(library.indexOfUid(kUidB), -1);
}

// A UID that already names a solution, here or elsewhere, is not kept, so a
// UID names one solution. The first solution registered with it keeps it.
TEST(LocalKernelLibrary, smoke_AddSolutionsDropsAUidInUse)
{
    auto         problem = makeProblem();
    LocalLibrary library;

    auto first    = makeSolution(problem);
    auto sameCall = makeSolution(problem);
    first->solutionUid    = kUidA;
    sameCall->solutionUid = kUidA;
    auto assigned         = library.addSolutions({first, sameCall});
    ASSERT_EQ(assigned.size(), 2u);
    EXPECT_EQ(first->solutionUid, kUidA);
    EXPECT_EQ(sameCall->solutionUid, 0u) << "an earlier solution in the call has the UID";

    auto later         = makeSolution(problem);
    later->solutionUid = kUidA;
    ASSERT_EQ(library.addSolutions({later}).size(), 1u);
    EXPECT_EQ(later->solutionUid, 0u) << "a registered kernel has the UID";
    EXPECT_EQ(library.indexOfUid(kUidA), assigned[0]);

    auto elsewhere         = makeSolution(problem);
    auto noUid             = makeSolution(problem);
    elsewhere->solutionUid = kUidB;
    std::vector<uint64_t> asked;
    auto                  taken = [&](uint64_t uid) {
        asked.push_back(uid);
        return uid == kUidB;
    };
    ASSERT_EQ(library.addSolutions({elsewhere, noUid}, taken).size(), 2u);
    EXPECT_EQ(elsewhere->solutionUid, 0u) << "the shipped library has the UID";
    EXPECT_EQ(library.indexOfUid(kUidB), -1);
    EXPECT_EQ(asked, std::vector<uint64_t>{kUidB}) << "only a solution with a UID is asked about";
}

// A call that registers nothing changes no UID, so a retry can keep them.
TEST(LocalKernelLibrary, smoke_RejectedRegistrationKeepsUids)
{
    auto         problem = makeProblem();
    LocalLibrary library;

    auto a         = makeSolution(problem);
    a->solutionUid = kUidA;
    EXPECT_TRUE(library.addSolutions({a, a}).empty());
    EXPECT_EQ(a->solutionUid, kUidA);
    EXPECT_EQ(library.indexOfUid(kUidA), -1);

    const int index = library.addSolutions({a}).at(0);
    EXPECT_EQ(a->solutionUid, kUidA);
    EXPECT_EQ(library.indexOfUid(kUidA), index);
}

// A solution marked to reserve its UID keeps none, and no solution registered
// later keeps that UID, which names no kernel. A UID a kernel already kept
// stays with it.
TEST(LocalKernelLibrary, smoke_ReservedUidIsKeptByNone)
{
    auto         problem = makeProblem();
    LocalLibrary library;

    auto owner         = makeSolution(problem);
    owner->solutionUid = kUidA;
    ASSERT_EQ(library.addSolutions({owner}).size(), 1u);

    auto reserving       = makeSolution(problem);
    auto alreadyKept     = makeSolution(problem);
    reserving->solutionUid   = kUidB;
    alreadyKept->solutionUid = kUidA;
    ASSERT_EQ(library.addSolutions({reserving, alreadyKept}, {}, {true, true}).size(), 2u);
    EXPECT_EQ(reserving->solutionUid, 0u);
    EXPECT_EQ(alreadyKept->solutionUid, 0u);
    EXPECT_EQ(library.indexOfUid(kUidB), -1) << "a reserved UID names no kernel";
    EXPECT_EQ(library.indexOfUid(kUidA), owner->index) << "a kept UID stays with its kernel";

    auto later         = makeSolution(problem);
    later->solutionUid = kUidB;
    ASSERT_EQ(library.addSolutions({later}).size(), 1u);
    EXPECT_EQ(later->solutionUid, 0u) << "no later solution keeps a reserved UID";
    EXPECT_EQ(library.indexOfUid(kUidB), -1);
}

// A kernel that gives up its UID no longer has it, and the UID becomes
// reserved: it names no kernel, and no kernel registered later keeps it.
TEST(LocalKernelLibrary, smoke_ReserveKeptUidsTakesUidsBack)
{
    auto         problem = makeProblem();
    LocalLibrary library;

    auto a         = makeSolution(problem);
    auto b         = makeSolution(problem);
    a->solutionUid = kUidA;
    b->solutionUid = kUidB;
    auto assigned  = library.addSolutions({a, b});
    ASSERT_EQ(assigned.size(), 2u);
    EXPECT_EQ(library.uidOfIndex(assigned[0]), kUidA);

    library.reserveKeptUids({assigned[0]});
    EXPECT_EQ(library.uidOfIndex(assigned[0]), 0u);
    EXPECT_EQ(library.indexOfUid(kUidA), -1);
    EXPECT_EQ(library.uidOfIndex(assigned[1]), kUidB) << "other kernels keep their UIDs";

    auto later         = makeSolution(problem);
    later->solutionUid = kUidA;
    ASSERT_EQ(library.addSolutions({later}).size(), 1u);
    EXPECT_EQ(library.uidOfIndex(later->index), 0u) << "no later kernel keeps a reserved UID";
    EXPECT_EQ(library.indexOfUid(kUidA), -1);
}

// A registered kernel is enumerable, but not selectable until it is mapped.
TEST(LocalKernelLibrary, smoke_RegistrationDoesNotChangeSelection)
{
    auto         problem = makeProblem();
    auto         gpu     = makeGpu();
    LocalLibrary library;

    auto solution = makeSolution(problem);
    library.addSolutions({solution});

    EXPECT_EQ(library.findExact(problem, gpu), nullptr);
    EXPECT_EQ(library.findAll(problem, gpu).count(solution), 1u);
}

TEST(LocalKernelLibrary, smoke_SetExactMatchSelectsOnlyThatShape)
{
    auto         problem = makeProblem();
    auto         gpu     = makeGpu();
    LocalLibrary library;

    auto solution = makeSolution(problem);
    int  index    = library.addSolutions({solution}).at(0);

    EXPECT_FALSE(library.setExactMatch(localExactShapeFor(problem), index + 1, testDevice()))
        << "an unregistered index should be refused";
    ASSERT_TRUE(library.setExactMatch(localExactShapeFor(problem), index, testDevice()));
    EXPECT_EQ(library.selectableCount(), 1u);

    EXPECT_EQ(library.findExact(problem, gpu), solution);
    EXPECT_EQ(solution->tag, ContractionSolution::MatchingTag::Equal);

    EXPECT_EQ(library.findExact(makeProblem(kM, kN, kK * 2), gpu), nullptr)
        << "a different K should not match";
}

// A batch applies its mappings in order, as the same calls one at a time
// would, and skips an unregistered index.
TEST(LocalKernelLibrary, smoke_SetExactMatchesAppliesInOrder)
{
    auto         problem = makeProblem();
    auto         other   = makeProblem(kM, kN, kK * 2);
    auto         gpu     = makeGpu();
    LocalLibrary library;

    auto first  = makeSolution(problem);
    auto second = makeSolution(problem);
    auto added  = library.addSolutions({first, second});
    ASSERT_EQ(added.size(), 2u);

    const auto shape = localExactShapeFor(problem);
    EXPECT_EQ(library.setExactMatches({{shape, added[0]},
                                       {shape, added[1]},
                                       {shape, added[1] + 1},
                                       {localExactShapeFor(other), added[0]},
                                       {shape, added[0]}},
                                      testDevice()),
              4u);
    EXPECT_EQ(library.selectableCount(), 2u);
    EXPECT_EQ(library.findExact(problem, gpu), first) << "the last mapping of a key wins";
    EXPECT_EQ(library.findExact(other, gpu), first);

    EXPECT_EQ(library.setExactMatches({{shape, added[1] + 1}}, testDevice()), 0u);
    EXPECT_EQ(library.findExact(problem, gpu), first);
}

// Concurrent lookups share the selected solution, so selection must not write
// to it.
TEST(LocalKernelLibrary, smoke_SelectionDoesNotWriteToSolution)
{
    auto         problem = makeProblem();
    auto         gpu     = makeGpu();
    LocalLibrary library;

    auto solution = makeSolution(problem);
    int  index    = library.addSolutions({solution}).at(0);
    ASSERT_TRUE(library.setExactMatch(localExactShapeFor(problem), index, testDevice()));

    solution->tag = ContractionSolution::MatchingTag::Others;
    ASSERT_EQ(library.findExact(problem, gpu), solution);
    EXPECT_EQ(solution->tag, ContractionSolution::MatchingTag::Others);
}

// A kernel is mapped under its own problem type, so it must not serve a
// problem of another type with the same shape.
TEST(LocalKernelLibrary, smoke_ExactMatchRejectsOtherProblemType)
{
    auto         problem = makeProblem();
    auto         gpu     = makeGpu();
    LocalLibrary library;

    auto solution                = makeSolution(problem);
    solution->problemType.transA = !problem.transA();
    int index                    = library.addSolutions({solution}).at(0);
    ASSERT_TRUE(library.setExactMatch(localExactShapeFor(problem), index, testDevice()));

    EXPECT_EQ(library.findExact(problem, gpu), nullptr);
    EXPECT_TRUE(library.findAll(problem, gpu).empty());
}

TEST(LocalKernelLibrary, smoke_KeyIncludesTransposesAndTypes)
{
    auto problem = makeProblem();
    auto key     = localExactKeyFor(problem, testDevice());
    EXPECT_EQ(key,
              localExactKeyFor(
                  localExactShapeFor(problem), makeSolution(problem)->problemType, testDevice()))
        << "a problem is looked up under the key its kernel is mapped under";

    auto other   = key;
    other.transB = !other.transB;
    EXPECT_NE(other, key);
    other       = key;
    other.dType = rocisa::DataType::BFloat16;
    EXPECT_NE(other, key);
    other             = key;
    other.computeType = rocisa::DataType::Double;
    EXPECT_NE(other, key);
}

// Kernels for two transposes mapped to one shape are both selectable.
TEST(LocalKernelLibrary, smoke_TwoTransposesAtOneShape)
{
    auto         gpu = makeGpu();
    auto         nn  = makeProblem(kM, kN, kK, false);
    auto         tn  = makeProblem(kM, kN, kK, true);
    LocalLibrary library;
    ASSERT_EQ(localExactShapeFor(nn), localExactShapeFor(tn));

    auto forNN = makeSolution(nn);
    auto forTN = makeSolution(tn);
    auto added = library.addSolutions({forNN, forTN});
    ASSERT_TRUE(library.setExactMatch(localExactShapeFor(nn), added[0], testDevice()));
    ASSERT_TRUE(library.setExactMatch(localExactShapeFor(tn), added[1], testDevice()));

    EXPECT_EQ(library.findExact(nn, gpu), forNN);
    EXPECT_EQ(library.findExact(tn, gpu), forTN);
    EXPECT_EQ(library.selectableCount(), 2u);
}

// Kernels for two data types mapped to one shape are both selectable.
TEST(LocalKernelLibrary, smoke_TwoDataTypesAtOneShape)
{
    auto         gpu      = makeGpu();
    auto         f32      = makeProblem();
    const auto   bf16Type = rocisa::DataType::BFloat16;
    auto         bf16     = ContractionProblemGemm::GEMM_Strides(false,
                                                     false,
                                                     bf16Type,
                                                     bf16Type,
                                                     bf16Type,
                                                     bf16Type,
                                                     kM,
                                                     kN,
                                                     kK,
                                                     1,
                                                     kM,
                                                     kM * kK,
                                                     kK,
                                                     kK * kN,
                                                     kM,
                                                     kM * kN,
                                                     kM,
                                                     kM * kN,
                                                     1.0);
    LocalLibrary library;
    ASSERT_EQ(localExactShapeFor(f32), localExactShapeFor(bf16));

    auto forF32  = makeSolution(f32);
    auto forBF16 = makeSolution(bf16);
    auto added   = library.addSolutions({forF32, forBF16});
    ASSERT_TRUE(library.setExactMatch(localExactShapeFor(f32), added[0], testDevice()));
    ASSERT_TRUE(library.setExactMatch(localExactShapeFor(bf16), added[1], testDevice()));

    EXPECT_EQ(library.findExact(f32, gpu), forF32);
    EXPECT_EQ(library.findExact(bf16, gpu), forBF16);
    EXPECT_EQ(library.selectableCount(), 2u);
}

// Kernels that differ only outside the key, here in grouped GEMM and the MX
// block size, share a key; each kernel's own problem predicate picks the one
// that serves a problem, so all stay selectable.
TEST(LocalKernelLibrary, smoke_FieldsOutsideTheKeyAreChecked)
{
    auto gpu     = makeGpu();
    auto plain   = makeProblem();
    auto grouped = makeProblem();
    grouped.setGroupedGemm(true);
    auto mx = makeProblem();
    mx.setMXScaleA(rocisa::DataType::E8, 32);
    LocalLibrary library;
    ASSERT_EQ(localExactKeyFor(plain, testDevice()), localExactKeyFor(grouped, testDevice()));
    ASSERT_EQ(localExactKeyFor(plain, testDevice()), localExactKeyFor(mx, testDevice()));

    auto forPlain                       = makeSolution(plain);
    auto forGrouped                     = makeSolution(grouped);
    forGrouped->problemType.groupedGemm = true;
    auto forMX                          = makeSolution(mx);
    forMX->problemType.mxBlockA         = 32;
    for(auto const& solution : {forPlain, forGrouped, forMX})
        predicateOnGroupedAndMXBlock(*solution);

    auto added = library.addSolutions({forPlain, forGrouped, forMX});
    for(int index : added)
        ASSERT_TRUE(library.setExactMatch(localExactShapeFor(plain), index, testDevice()));
    EXPECT_EQ(library.selectableCount(), 1u);

    EXPECT_EQ(library.findExact(plain, gpu), forPlain);
    EXPECT_EQ(library.findExact(grouped, gpu), forGrouped);
    EXPECT_EQ(library.findExact(mx, gpu), forMX);
}

// The newest mapping that can serve the problem wins; mapping again restores
// an earlier one.
TEST(LocalKernelLibrary, smoke_NewestMappingWins)
{
    auto         problem = makeProblem();
    auto         gpu     = makeGpu();
    auto         shape   = localExactShapeFor(problem);
    LocalLibrary library;

    auto first  = makeSolution(problem);
    auto second = makeSolution(problem);
    auto added  = library.addSolutions({first, second});

    ASSERT_TRUE(library.setExactMatch(shape, added[0], testDevice()));
    EXPECT_EQ(library.findExact(problem, gpu), first);

    ASSERT_TRUE(library.setExactMatch(shape, added[1], testDevice()));
    EXPECT_EQ(library.findExact(problem, gpu), second);

    ASSERT_TRUE(library.setExactMatch(shape, added[0], testDevice()));
    EXPECT_EQ(library.findExact(problem, gpu), first);
}

// A newer kernel that cannot serve the problem does not hide an older one that
// can.
TEST(LocalKernelLibrary, smoke_FallsBackToOlderMapping)
{
    auto         problem = makeProblem();
    auto         gpu     = makeGpu();
    auto         shape   = localExactShapeFor(problem);
    LocalLibrary library;

    auto older = makeSolution(problem);
    auto newer = makeSolution(problem);
    rejectEveryProblem(*newer);
    auto added = library.addSolutions({older, newer});
    ASSERT_TRUE(library.setExactMatch(shape, added[0], testDevice()));
    ASSERT_TRUE(library.setExactMatch(shape, added[1], testDevice()));

    EXPECT_EQ(library.findExact(problem, gpu), older);
}

TEST(LocalKernelLibrary, smoke_FindAllHonoursSearchType)
{
    auto         problem = makeProblem();
    auto         gpu     = makeGpu();
    LocalLibrary library;

    auto serves  = makeSolution(problem);
    auto rejects = makeSolution(problem);
    rejectEveryProblem(*rejects);
    auto otherType                = makeSolution(problem);
    otherType->problemType.transA = !problem.transA();
    library.addSolutions({serves, rejects, otherType});

    EXPECT_EQ(library.findAll(problem, gpu, SolutionLibrarySearchType::DEFAULT),
              SolutionSet<ContractionSolution>({serves}));
    EXPECT_EQ(library.findAll(problem, gpu, SolutionLibrarySearchType::GEMM_TYPE_ONLY),
              SolutionSet<ContractionSolution>({serves, rejects}));
    EXPECT_EQ(library.findAll(problem, gpu, SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING),
              SolutionSet<ContractionSolution>({serves, rejects}));
    EXPECT_EQ(library.findAll(problem, gpu, SolutionLibrarySearchType::HARDWARE_ONLY).size(), 3u);
}

// The DEFAULT search applies the software predicate the shipped libraries do,
// which drops StreamK dynamic-queue kernels when the XCD count is not a power
// of two. makeGpu() reports six XCDs.
TEST(LocalKernelLibrary, smoke_FindAllAppliesSoftwarePredicate)
{
    auto         problem = makeProblem();
    auto         gpu     = makeGpu();
    LocalLibrary library;

    auto plain                                       = makeSolution(problem);
    auto dynamicQueue                                = makeSolution(problem);
    dynamicQueue->sizeMapping.tileProcessingStrategy = TileProcessingStrategy::StreamK;
    dynamicQueue->sizeMapping.workAssignment         = StreamK::WorkAssignment::DynamicWorkQueue;
    library.addSolutions({plain, dynamicQueue});

    EXPECT_EQ(library.findAll(problem, gpu, SolutionLibrarySearchType::DEFAULT),
              SolutionSet<ContractionSolution>({plain}));
    EXPECT_EQ(library.findAll(problem, gpu, SolutionLibrarySearchType::GEMM_TYPE_ONLY),
              SolutionSet<ContractionSolution>({plain, dynamicQueue}));
}

// A kernel pinned to one architecture is never selected on another, which is
// what keeps the process-wide library per architecture on a mixed node.
TEST(LocalKernelLibrary, smoke_PinnedKernelServesOnlyItsProcessor)
{
    auto         problem = makeProblem();
    auto         gfx950  = makeGpu();
    AMDGPU       gfx942(AMDGPU::Processor::gfx942, 304, "gfx942");
    LocalLibrary library;

    auto solution = makeSolution(problem);
    ASSERT_TRUE(pinToProcessor(*solution, AMDGPU::Processor::gfx950));
    int index = library.addSolutions({solution}).at(0);
    ASSERT_TRUE(library.setExactMatch(localExactShapeFor(problem), index, testDevice()));
    // Mapped for gfx942 too, so only the pin keeps it from serving there.
    ASSERT_TRUE(
        library.setExactMatch(localExactShapeFor(problem), index, LocalDeviceClass::of(gfx942)));

    EXPECT_EQ(library.findExact(problem, gfx950), solution);
    EXPECT_EQ(library.findExact(problem, gfx942), nullptr);
    EXPECT_TRUE(library.findAll(problem, gfx942).empty());
    EXPECT_TRUE(library.findAll(problem, gfx942, SolutionLibrarySearchType::HARDWARE_ONLY).empty());
}

// A mapping is for one device class: a device of the same architecture with
// another compute unit count or chip ID does not take it, though the kernel
// could run there.
TEST(LocalKernelLibrary, smoke_MappingIsForOneDeviceClass)
{
    auto   problem  = makeProblem();
    auto   mapped   = makeGpu();
    auto   fewerCUs = makeGpu();
    AMDGPU otherChip(AMDGPU::Processor::gfx950, mapped.computeUnitCount, "gfx950", 0x75a3);
    fewerCUs.computeUnitCount = 128;
    LocalLibrary library;

    auto solution = makeSolution(problem);
    int  index    = library.addSolutions({solution}).at(0);
    ASSERT_TRUE(
        library.setExactMatch(localExactShapeFor(problem), index, LocalDeviceClass::of(mapped)));

    EXPECT_EQ(library.findExact(problem, mapped), solution);
    EXPECT_EQ(library.findExact(problem, fewerCUs), nullptr);
    EXPECT_EQ(library.findExact(problem, otherChip), nullptr);
    EXPECT_EQ(library.findAll(problem, fewerCUs, SolutionLibrarySearchType::HARDWARE_ONLY)
                  .count(solution),
              1u)
        << "it is still registered for every device it can run on";
    EXPECT_EQ(LocalDeviceClass::of(mapped).target, "gfx950") << "target features are dropped";
}

// gfx1250-strict is a target of its own, though Processor folds it into
// gfx1250, and does not take a mapping made on a gfx1250. The target is the
// reported name alone, so the ASIC revision does not split gfx1250.
TEST(LocalKernelLibrary, smoke_DeviceClassTellsGfx1250TargetsApart)
{
    hip::HipAMDGPU first{}, later{}, strict{};
    for(auto [gpu, name, revision] : {std::make_tuple(&first, "gfx1250", 0),
                                      std::make_tuple(&later, "gfx1250:xnack-", 1),
                                      std::make_tuple(&strict, "gfx1250-strict", 0)})
    {
        gpu->processor               = AMDGPU::Processor::gfx1250;
        gpu->computeUnitCount        = 128;
        gpu->properties.asicRevision = revision;
        std::snprintf(gpu->properties.gcnArchName, sizeof(gpu->properties.gcnArchName), "%s", name);
    }
    EXPECT_EQ(LocalDeviceClass::of(first).target, "gfx1250");
    EXPECT_TRUE(LocalDeviceClass::of(first) == LocalDeviceClass::of(later))
        << "one class across revisions";
    EXPECT_EQ(LocalDeviceClass::of(strict).target, "gfx1250-strict");

    auto         problem = makeProblem();
    LocalLibrary library;
    int          index = library.addSolutions({makeSolution(problem)}).at(0);
    ASSERT_TRUE(
        library.setExactMatch(localExactShapeFor(problem), index, LocalDeviceClass::of(later)));
    EXPECT_EQ(library.findExact(problem, strict), nullptr);
}

TEST(LocalKernelLibrary, smoke_PinToProcessorKeepsTheAMDGPURoot)
{
    using AMDGPUPredicate = std::shared_ptr<Predicates::Predicate<AMDGPU>>;
    using IsAMDGPU        = Predicates::IsSubclass<Hardware, AMDGPU>;
    auto   problem        = makeProblem();
    auto   gfx950         = makeGpu();
    AMDGPU gfx950Other(AMDGPU::Processor::gfx950, 128, "gfx950");
    AMDGPU gfx942(AMDGPU::Processor::gfx942, 256, "gfx942");

    // Already pinned to this processor: left as built.
    auto pinned               = makeSolution(problem);
    pinned->hardwarePredicate = std::make_shared<IsAMDGPU>(
        AMDGPUPredicate(std::make_shared<Predicates::And<AMDGPU>>(std::vector<AMDGPUPredicate>{
            std::make_shared<Predicates::GPU::ProcessorEqual>(AMDGPU::Processor::gfx950),
            std::make_shared<Predicates::GPU::CUCountEqual>(256)})));
    auto before = pinned->hardwarePredicate;
    ASSERT_TRUE(pinToProcessor(*pinned, AMDGPU::Processor::gfx950));
    EXPECT_EQ(pinned->hardwarePredicate, before);

    // Constrained, but not by processor: keeps its constraint and gains one.
    auto unpinned               = makeSolution(problem);
    unpinned->hardwarePredicate = std::make_shared<IsAMDGPU>(
        AMDGPUPredicate(std::make_shared<Predicates::GPU::CUCountEqual>(256)));
    ASSERT_TRUE(pinToProcessor(*unpinned, AMDGPU::Processor::gfx950));
    ASSERT_NE(std::dynamic_pointer_cast<IsAMDGPU>(unpinned->hardwarePredicate), nullptr);
    EXPECT_TRUE((*unpinned->hardwarePredicate)(gfx950));
    EXPECT_FALSE((*unpinned->hardwarePredicate)(gfx950Other)) << "the CU count still applies";
    EXPECT_FALSE((*unpinned->hardwarePredicate)(gfx942));

    // Unconstrained: gains the AMDGPU root.
    auto open = makeSolution(problem);
    ASSERT_TRUE(pinToProcessor(*open, AMDGPU::Processor::gfx950));
    ASSERT_NE(std::dynamic_pointer_cast<IsAMDGPU>(open->hardwarePredicate), nullptr);
    EXPECT_TRUE((*open->hardwarePredicate)(gfx950Other));
    EXPECT_FALSE((*open->hardwarePredicate)(gfx942));

    // A root of any other form is refused and left alone.
    auto other               = makeSolution(problem);
    other->hardwarePredicate = std::make_shared<Predicates::False<Hardware>>();
    before                   = other->hardwarePredicate;
    EXPECT_FALSE(pinToProcessor(*other, AMDGPU::Processor::gfx950));
    EXPECT_EQ(other->hardwarePredicate, before);
}

// Readers run while kernels are registered and mapped.
TEST(LocalKernelLibrary, smoke_ConcurrentReadersAndWriter)
{
    auto         problem = makeProblem();
    auto         gpu     = makeGpu();
    LocalLibrary library;

    std::atomic<bool>        done{false};
    std::vector<std::thread> readers;
    struct JoinReaders
    {
        std::atomic<bool>&        done;
        std::vector<std::thread>& readers;

        ~JoinReaders()
        {
            done.store(true);
            for(auto& reader : readers)
                reader.join();
        }
    } joinReaders{done, readers};

    for(int t = 0; t < 4; t++)
    {
        readers.emplace_back([&]() {
            while(!done.load())
            {
                auto found = library.findExact(problem, gpu);
                if(found)
                    EXPECT_TRUE(isLocalKernelIndex(found->index));
                library.findAll(problem, gpu);
            }
        });
    }

    for(int i = 0; i < 200; i++)
    {
        int index = library.addSolutions({makeSolution(problem)}).at(0);
        ASSERT_TRUE(library.setExactMatch(localExactShapeFor(problem), index, testDevice()));
    }
    EXPECT_EQ(library.registeredCount(), 200u);
    auto found = library.findExact(problem, gpu);
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->index, LocalKernelIndexBase + 199);
}

// The master puts the mapped kernel first and asks the shipped library for one
// fewer, so the kernel appears once however many shipped rows match.
TEST(LocalKernelMaster, smoke_TopSolutionsPrependMappedKernelOnce)
{
    auto          problem = makeProblem();
    auto          gpu     = makeGpu();
    MasterFixture f(problem);
    auto          local = f.registerAndMap(problem);

    auto top = f.master.findTopSolutions(problem, gpu, 4);
    ASSERT_EQ(top.size(), 4u);
    EXPECT_EQ(top[0], local);
    EXPECT_EQ(f.stub->lastTopRequest, 3);
    for(int i = 1; i < 4; i++)
        EXPECT_EQ(top[i], f.stub->shipped[i - 1]) << "shipped order should be kept";
}

// Registering a solution the shipped library holds is rejected, so it keeps
// its shipped index and tag.
TEST(LocalKernelMaster, smoke_ShippedSolutionsAreNotRegistered)
{
    auto          problem = makeProblem();
    MasterFixture f(problem);

    for(auto const& shipped : f.stub->shipped)
    {
        const int index = shipped->index;
        EXPECT_TRUE(f.local->addSolutions({makeSolution(problem), shipped}).empty());
        EXPECT_EQ(shipped->index, index);
        EXPECT_EQ(shipped->tag, ContractionSolution::MatchingTag::Others);
    }
    EXPECT_EQ(f.local->registeredCount(), 0u);
}

TEST(LocalKernelMaster, smoke_TopOneSkipsShippedLibrary)
{
    auto          problem = makeProblem();
    auto          gpu     = makeGpu();
    MasterFixture f(problem);
    auto          local = f.registerAndMap(problem);

    auto top = f.master.findTopSolutions(problem, gpu, 1);
    ASSERT_EQ(top.size(), 1u);
    EXPECT_EQ(top[0], local);
    EXPECT_EQ(f.stub->lastTopRequest, -1);
}

TEST(LocalKernelMaster, smoke_UnmappedShapeUsesShippedLibrary)
{
    auto          problem = makeProblem();
    auto          gpu     = makeGpu();
    MasterFixture f(problem);
    f.registerAndMap(makeProblem(kM, kN, kK * 2));

    auto top = f.master.findTopSolutions(problem, gpu, 4);
    EXPECT_EQ(top, f.stub->shipped);
    EXPECT_EQ(f.stub->lastTopRequest, 4);

    double fitness = 0.0;
    EXPECT_EQ(f.master.findBestSolution(problem, gpu, &fitness), f.stub->shipped[0]);
    EXPECT_EQ(fitness, 5.0);
}

TEST(LocalKernelMaster, smoke_BestSolutionIsMappedKernel)
{
    auto          problem = makeProblem();
    auto          gpu     = makeGpu();
    MasterFixture f(problem);
    auto          local = f.registerAndMap(problem);

    double fitness = 1.0;
    EXPECT_EQ(f.master.findBestSolution(problem, gpu, &fitness), local);
    EXPECT_EQ(fitness, 0.0);
    EXPECT_EQ(local->tag, ContractionSolution::MatchingTag::Equal);
}

TEST(LocalKernelMaster, smoke_FindAllIsUnion)
{
    auto          problem = makeProblem();
    auto          gpu     = makeGpu();
    MasterFixture f(problem);
    auto          mapped   = f.registerAndMap(problem);
    auto          unmapped = makeSolution(problem);
    f.local->addSolutions({unmapped});

    auto all = f.master.findAllSolutions(problem, gpu);
    EXPECT_EQ(all.size(), 6u);
    EXPECT_EQ(all.count(mapped), 1u);
    EXPECT_EQ(all.count(unmapped), 1u);
}

TEST(LocalKernelMaster, smoke_ResolveLocalIndex)
{
    auto          problem = makeProblem();
    MasterFixture f(problem);
    auto          local = f.registerAndMap(problem);

    EXPECT_EQ(f.master.resolveSolutionByIndex(local->index), local);
    EXPECT_EQ(f.master.resolveSolutionByIndex(local->index + 1), nullptr);
}

// A local kernel is never recorded in resolvedSolutions, so every call returns
// it through `owner`.
TEST(LocalKernelMaster, smoke_SolutionForCallOwnsLocalIndex)
{
    auto          problem = makeProblem();
    auto          gpu     = makeGpu();
    MasterFixture f(problem);
    auto          local = f.registerAndMap(problem);

    local->requiredHostWorkspaceSizePerProblem = 0;

    for(int call = 0; call < 2; call++)
    {
        SolutionPtr owner;
        EXPECT_EQ(f.master.getSolutionByIndexForCall(problem, gpu, local->index, owner),
                  local.get());
        EXPECT_EQ(owner, local);
    }
    EXPECT_EQ(f.master.resolvedSolutions.find(local->index), nullptr);
}

// The index-based calls, hipblasLtMatmul among them, find a local kernel only on
// the processor it is pinned to, as selection does.
TEST(LocalKernelMaster, smoke_IndexServesOnlyItsProcessor)
{
    auto          problem = makeProblem();
    auto          gfx950  = makeGpu();
    AMDGPU        gfx942(AMDGPU::Processor::gfx942, 304, "gfx942");
    MasterFixture f(problem);

    auto solution = makeSolution(problem);
    ASSERT_TRUE(pinToProcessor(*solution, AMDGPU::Processor::gfx950));
    solution->requiredHostWorkspaceSizePerProblem = 0;

    int index = f.local->addSolutions({solution}).at(0);

    EXPECT_EQ(f.master.getSolutionByIndex(problem, gfx950, index), solution);
    EXPECT_EQ(f.master.getSolutionByIndex(gfx950, index), solution);
    EXPECT_EQ(f.master.getSolutionByIndex(problem, gfx942, index), nullptr);
    EXPECT_EQ(f.master.getSolutionByIndex(gfx942, index), nullptr);
}

// getAlgosFromUid's lookup finds a local kernel by the UID it kept, like the
// index-based calls, only on the processor it is pinned to.
TEST(LocalKernelMaster, smoke_UidFindsLocalKernelOnItsProcessor)
{
    auto          problem = makeProblem();
    auto          gfx950  = makeGpu();
    AMDGPU        gfx942(AMDGPU::Processor::gfx942, 304, "gfx942");
    MasterFixture f(problem);

    auto solution         = makeSolution(problem);
    solution->solutionUid = kUidA;
    ASSERT_TRUE(pinToProcessor(*solution, AMDGPU::Processor::gfx950));
    solution->requiredHostWorkspaceSizePerProblem = 0;
    ASSERT_EQ(f.local->addSolutions({solution}).size(), 1u);

    EXPECT_EQ(f.master.getSolutionByUid(problem, gfx950, kUidA), solution);
    EXPECT_EQ(f.master.getSolutionByUid(gfx950, kUidA), solution);
    EXPECT_EQ(f.master.getSolutionByUid(problem, gfx942, kUidA), nullptr);
    EXPECT_EQ(f.master.getSolutionByUid(gfx942, kUidA), nullptr);
    EXPECT_EQ(f.master.getSolutionByUid(gfx950, kUidB), nullptr) << "an unknown UID";
}
