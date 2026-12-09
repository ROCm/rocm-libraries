// Copyright (C) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionLibrary.hpp>
#include <Tensile/ContractionProblemPredicates.hpp>
#include <Tensile/ContractionProblemProperties.hpp>
#include <Tensile/Debug.hpp>
#include <Tensile/ExactLogicLibrary.hpp>

#include "FallbackTestUtils.hpp"

using namespace TensileLite;
using namespace TensileLite::testing;

namespace
{
    class StubTopLibrary : public ContractionLibrary
    {
    public:
        explicit StubTopLibrary(std::shared_ptr<ContractionSolution> solution)
            : m_solution(std::move(solution))
        {
        }

        std::shared_ptr<ContractionSolution> getSolutionByIndex(ContractionProblemGemm const&,
                                                                  Hardware const&,
                                                                  int) const override
        {
            return {};
        }

        std::shared_ptr<ContractionSolution> findBestSolution(ContractionProblemGemm const&,
                                                              Hardware const&,
                                                              double* = nullptr) const override
        {
            return m_solution;
        }

        SolutionSet<ContractionSolution> findAllSolutions(ContractionProblemGemm const&,
                                                          Hardware const&,
                                                          SolutionLibrarySearchType
                                                          = SolutionLibrarySearchType::DEFAULT) const override
        {
            return m_solution ? SolutionSet<ContractionSolution>({m_solution})
                              : SolutionSet<ContractionSolution>();
        }

        SolutionSet<ContractionSolution>
            findAllSolutionsGroupedGemm(std::vector<ContractionProblemGemm> const&,
                                        Hardware const&,
                                        SolutionLibrarySearchType
                                        = SolutionLibrarySearchType::DEFAULT) const override
        {
            return {};
        }

        std::string type() const override
        {
            return "StubTop";
        }

        std::string description() const override
        {
            return "StubTop";
        }

        SolutionVector<ContractionSolution> findTopSolutions(ContractionProblemGemm const&,
                                                             Hardware const&,
                                                             int) const override
        {
            return m_solution ? SolutionVector<ContractionSolution>({m_solution})
                              : SolutionVector<ContractionSolution>();
        }

    private:
        std::shared_ptr<ContractionSolution> m_solution;
    };

    class ScopedStreamK5ForceMode
    {
    public:
        explicit ScopedStreamK5ForceMode(std::optional<std::string> value)
        {
            m_previous = std::getenv("TENSILE_STREAMK5_FORCE_MODE");
            if(m_previous)
                m_previousValue = m_previous;

            if(value)
                setenv("TENSILE_STREAMK5_FORCE_MODE", value->c_str(), 1);
            else
                unsetenv("TENSILE_STREAMK5_FORCE_MODE");

            Debug::Instance().reloadDebugBitsForTest();
        }

        ~ScopedStreamK5ForceMode()
        {
            if(m_previous)
                setenv("TENSILE_STREAMK5_FORCE_MODE", m_previousValue.c_str(), 1);
            else
                unsetenv("TENSILE_STREAMK5_FORCE_MODE");

            Debug::Instance().reloadDebugBitsForTest();
        }

    private:
        const char* m_previous = nullptr;
        std::string m_previousValue;
    };

    class ScopedMeshBasedLib
    {
    public:
        explicit ScopedMeshBasedLib(std::optional<std::string> value)
        {
            m_previous = std::getenv("TENSILE_USE_MESHBASED");
            if(m_previous)
                m_previousValue = m_previous;

            if(value)
                setenv("TENSILE_USE_MESHBASED", value->c_str(), 1);
            else
                unsetenv("TENSILE_USE_MESHBASED");

            Debug::Instance().reloadDebugBitsForTest();
        }

        ~ScopedMeshBasedLib()
        {
            if(m_previous)
                setenv("TENSILE_USE_MESHBASED", m_previousValue.c_str(), 1);
            else
                unsetenv("TENSILE_USE_MESHBASED");

            Debug::Instance().reloadDebugBitsForTest();
        }

    private:
        const char* m_previous = nullptr;
        std::string m_previousValue;
    };

    ContractionProblemPredicate makeRowPredicate(
        std::shared_ptr<Predicates::Predicate<ContractionProblemGemm>> predicate)
    {
        return ContractionProblemPredicate(std::move(predicate));
    }

    std::shared_ptr<ContractionProblemSelectionLibrary> buildMatchingRowsLibrary()
    {
        auto lib = std::make_shared<ContractionProblemSelectionLibrary>();

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::EqualityMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("equality", 1))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::RangeMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("range", 2))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::PredictionMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("prediction", 3))));

        return lib;
    }

    // Stub that records the SolutionLibrarySearchType it was handed, so a test can
    // check both the row set ExactLogicLibrary searched and what it forwarded down.
    class RecordingLibrary : public ContractionLibrary
    {
    public:
        explicit RecordingLibrary(std::shared_ptr<ContractionSolution> solution)
            : m_solution(std::move(solution))
        {
        }

        std::shared_ptr<ContractionSolution>
            getSolutionByIndex(ContractionProblemGemm const&, Hardware const&, int) const override
        {
            return {};
        }

        std::shared_ptr<ContractionSolution> findBestSolution(ContractionProblemGemm const&,
                                                              Hardware const&,
                                                              double* = nullptr) const override
        {
            return m_solution;
        }

        SolutionSet<ContractionSolution>
            findAllSolutions(ContractionProblemGemm const&,
                             Hardware const&,
                             SolutionLibrarySearchType searchType
                             = SolutionLibrarySearchType::DEFAULT) const override
        {
            m_lastSearchType = searchType;
            return m_solution ? SolutionSet<ContractionSolution>({m_solution})
                              : SolutionSet<ContractionSolution>();
        }

        SolutionSet<ContractionSolution>
            findAllSolutionsGroupedGemm(std::vector<ContractionProblemGemm> const&,
                                        Hardware const&,
                                        SolutionLibrarySearchType searchType
                                        = SolutionLibrarySearchType::DEFAULT) const override
        {
            m_lastSearchType = searchType;
            return {};
        }

        std::string type() const override
        {
            return "Recording";
        }

        std::string description() const override
        {
            return "Recording";
        }

        SolutionVector<ContractionSolution>
            findTopSolutions(ContractionProblemGemm const&, Hardware const&, int) const override
        {
            return m_solution ? SolutionVector<ContractionSolution>({m_solution})
                              : SolutionVector<ContractionSolution>();
        }

        SolutionLibrarySearchType lastSearchType() const
        {
            return m_lastSearchType;
        }

    private:
        std::shared_ptr<ContractionSolution>           m_solution;
        mutable SolutionLibrarySearchType m_lastSearchType = SolutionLibrarySearchType::COUNT;
    };

    // equality / gridbased / prediction rows, where the latter two are the
    // "ranking" matching libraries a no-ranking search must skip. Each call
    // builds its own solutions.
    std::shared_ptr<ContractionProblemSelectionLibrary> buildRankingRowsLibrary()
    {
        auto lib = std::make_shared<ContractionProblemSelectionLibrary>();

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::EqualityMatching>()),
            std::make_shared<RecordingLibrary>(makeSolution("equality", 1))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::GridBasedMatching>()),
            std::make_shared<RecordingLibrary>(makeSolution("gridbased", 2))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::PredictionMatching>()),
            std::make_shared<RecordingLibrary>(makeSolution("prediction", 3))));

        return lib;
    }

    std::shared_ptr<ContractionProblemSelectionLibrary> buildMatchingRowsWithMeshLibrary()
    {
        auto lib = std::make_shared<ContractionProblemSelectionLibrary>();

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::EqualityMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("equality", 1))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::PredictionMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("prediction", 2))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::MeshBasedMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("meshbased", 3))));

        return lib;
    }

    std::set<std::string> solutionNameSet(SolutionSet<ContractionSolution> const& solutions)
    {
        std::set<std::string> names;
        for(auto const& solution : solutions)
            names.insert(solution->solutionName);
        return names;
    }

    // gfx942 is the only processor in AMDGPU's StandardCUMap, so it is the only
    // way to build a device for which isStandardCU() is false.
    AMDGPU makeNonStandardCuDevice()
    {
        return AMDGPU(AMDGPU::Processor::gfx942, 38, "mi300x-cpx", std::nullopt);
    }

    std::vector<std::string> solutionNames(SolutionVector<ContractionSolution> const& solutions)
    {
        std::vector<std::string> names;
        names.reserve(solutions.size());
        for(auto const& solution : solutions)
            names.push_back(solution->solutionName);
        return names;
    }

    // A ranking row that returns its solutions best first, as many as asked.
    class ListTopLibrary : public StubTopLibrary
    {
    public:
        explicit ListTopLibrary(SolutionVector<ContractionSolution> solutions)
            : StubTopLibrary(solutions.empty() ? nullptr : solutions.front())
            , m_solutions(std::move(solutions))
        {
        }

        SolutionVector<ContractionSolution> findTopSolutions(ContractionProblemGemm const&,
                                                             Hardware const&,
                                                             int numSolutions) const override
        {
            const auto count = std::min<size_t>(m_solutions.size(), std::max(numSolutions, 0));
            return SolutionVector<ContractionSolution>(m_solutions.begin(),
                                                       m_solutions.begin() + count);
        }

    private:
        SolutionVector<ContractionSolution> m_solutions;
    };

    std::shared_ptr<ContractionProblemSelectionLibrary>
        oneRowLibrary(std::shared_ptr<Predicates::Predicate<ContractionProblemGemm>> predicate,
                      std::shared_ptr<ContractionLibrary>                            row)
    {
        auto lib = std::make_shared<ContractionProblemSelectionLibrary>();
        lib->rows.push_back(
            ContractionProblemSelectionLibrary::Row(makeRowPredicate(std::move(predicate)), row));
        return lib;
    }
} // namespace

// GEMM_TYPE_ONLY_NO_RANKING skips GridBasedMatching and PredictionMatching
// rows on a standard-CU device. A full GEMM_TYPE_ONLY search on the same
// library still returns those rows.

TEST(ExactLogicLibraryTest, FindAllSolutionsGemmTypeOnlySearchesRankingRows)
{
    auto         lib     = buildRankingRowsLibrary();
    auto         problem = dummyProblem();
    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    ASSERT_TRUE(device.isStandardCU());

    EXPECT_EQ(solutionNameSet(lib->findAllSolutions(
                  problem, device, SolutionLibrarySearchType::GEMM_TYPE_ONLY)),
              (std::set<std::string>{"equality", "gridbased", "prediction"}));
}

TEST(ExactLogicLibraryTest, FindAllSolutionsNoRankingSkipsRankingRows)
{
    auto         lib     = buildRankingRowsLibrary();
    auto         problem = dummyProblem();
    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNameSet(lib->findAllSolutions(
                  problem, device, SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING)),
              (std::set<std::string>{"equality"}));
}

// The skip is suppressed on a non-standard-CU GPU, which still needs every row
// searched to find CU-fallback solutions.
TEST(ExactLogicLibraryTest, FindAllSolutionsNoRankingSearchesAllRowsOnNonStandardCuDevice)
{
    auto         lib     = buildRankingRowsLibrary();
    auto         problem = dummyProblem();
    const AMDGPU device  = makeNonStandardCuDevice();
    ASSERT_FALSE(device.isStandardCU());

    EXPECT_EQ(solutionNameSet(lib->findAllSolutions(
                  problem, device, SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING)),
              (std::set<std::string>{"equality", "gridbased", "prediction"}));
}

// The search type must reach the leaf library unchanged, so that the rows that
// are searched still apply the same "same GEMM type" filter GEMM_TYPE_ONLY does.
TEST(ExactLogicLibraryTest, FindAllSolutionsForwardsNoRankingSearchTypeToSubLibrary)
{
    auto         lib     = buildRankingRowsLibrary();
    auto         problem = dummyProblem();
    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    lib->findAllSolutions(problem, device, SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING);

    auto const& equalityRow = *static_cast<RecordingLibrary const*>(lib->rows[0].second.get());
    EXPECT_EQ(equalityRow.lastSearchType(), SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING);
    EXPECT_TRUE(isGemmTypeOnlySearch(equalityRow.lastSearchType()));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsIncludesEqualityAndRangeByDefault)
{
    auto        lib     = buildMatchingRowsLibrary();
    auto        problem = dummyProblem();
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"equality", "range", "prediction"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsSkipsEqualityAndRangeWhenStreamKSchedulingOn)
{
    auto lib     = buildMatchingRowsLibrary();
    auto problem = dummyProblem();
    problem.setParams().setStreamKTileSchedulingMode(1);
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"prediction"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsSkipsEqualityAndRangeWhenStreamKSchedulingAuto)
{
    auto lib     = buildMatchingRowsLibrary();
    auto problem = dummyProblem();
    problem.setParams().setStreamKTileSchedulingMode(2);
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"prediction"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsSkipsEqualityAndRangeWhenStreamK5ForceDynamic)
{
    ScopedStreamK5ForceMode forceDynamic("1");

    auto        lib     = buildMatchingRowsLibrary();
    auto        problem = dummyProblem();
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"prediction"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsForceStaticDoesNotSkipEqualityAndRange)
{
    ScopedStreamK5ForceMode forceStatic("0");

    auto        lib     = buildMatchingRowsLibrary();
    auto        problem = dummyProblem();
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"equality", "range", "prediction"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsForceStaticOverridesStreamKScheduling)
{
    ScopedStreamK5ForceMode forceStatic("0");

    auto lib     = buildMatchingRowsLibrary();
    auto problem = dummyProblem();
    problem.setParams().setStreamKTileSchedulingMode(1);
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"equality", "range", "prediction"}));
}

// A non-standard-CU device stays false while several threads publish the flag.
TEST(ExactLogicLibraryTest, IsStandardCUOnNonStandardDeviceStaysFalse)
{
    AMDGPU                   device = makeNonStandardCuDevice();
    std::atomic<int>         sawTrue{0};
    std::atomic<bool>        go{false};
    std::vector<std::thread> threads;
    for(int i = 0; i < 8; ++i)
    {
        threads.emplace_back([&] {
            while(!go.load(std::memory_order_acquire))
                ;
            for(int n = 0; n < 200; ++n)
            {
                if(device.isStandardCU())
                    sawTrue.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    go.store(true, std::memory_order_release);
    for(auto& th : threads)
        th.join();

    EXPECT_FALSE(device.isStandardCU());
    EXPECT_EQ(sawTrue.load(), 0);
}

TEST(ExactLogicLibraryTest, EqualityTableKeysOnWorld)
{
    using Key   = std::array<int64_t, 6>;
    using Table = Matching::DistanceMatchingTable<Key,
                                                  ContractionProblemGemm,
                                                  std::shared_ptr<ContractionLibrary>,
                                                  std::shared_ptr<ContractionSolution>,
                                                  Matching::Equality<Key>>;

    auto freeA   = std::make_shared<Contraction::FreeSizeA>();
    auto freeB   = std::make_shared<Contraction::FreeSizeB>();
    auto batch   = std::make_shared<Contraction::BatchSize>();
    auto bound   = std::make_shared<Contraction::BoundSize>();
    freeA->index = freeB->index = batch->index = bound->index = 0;

    auto table        = std::make_shared<Table>();
    table->properties = {freeA,
                         freeB,
                         batch,
                         bound,
                         std::make_shared<Contraction::World>(),
                         std::make_shared<Contraction::FusedA2AExtent>()};
    table->table.push_back({Key{3072, 512, 1, 2048, 2, 2048},
                            std::make_shared<StubTopLibrary>(makeSolution("world2", 1)),
                            0.0});
    table->table.push_back({Key{3072, 512, 1, 2048, 4, 2048},
                            std::make_shared<StubTopLibrary>(makeSolution("world4", 2)),
                            0.0});

    ContractionProblemMatchingLibrary lib;
    lib.table = table;

    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    auto         problem = ContractionProblemGemm::GEMM(
        true, false, 3072, 512, 2048, 2048, 2048, 3072, 0.0, false, 1);
    problem.setFusedA2A(FusedA2A::GemmA2A);
    problem.setFusedA2AExtent(2048);

    problem.setWorld(2);
    auto solution = lib.findBestSolution(problem, device);
    ASSERT_TRUE(solution);
    EXPECT_EQ(solution->solutionName, "world2");

    problem.setWorld(4);
    solution = lib.findBestSolution(problem, device);
    ASSERT_TRUE(solution);
    EXPECT_EQ(solution->solutionName, "world4");

    problem.setWorld(8);
    EXPECT_FALSE(lib.findBestSolution(problem, device));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsSkipsPredictionWhenMeshBasedEnabled)
{
    ScopedMeshBasedLib meshOn("1");

    auto        lib     = buildMatchingRowsWithMeshLibrary();
    auto        problem = dummyProblem();
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    auto names = solutionNames(lib->findTopSolutions(problem, device, 3));
    EXPECT_EQ(names, (std::vector<std::string>{"equality", "meshbased"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsSkipsMeshBasedWhenDisabled)
{
    ScopedMeshBasedLib meshOff(std::nullopt);

    auto        lib     = buildMatchingRowsWithMeshLibrary();
    auto        problem = dummyProblem();
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"equality", "prediction"}));
}

TEST(ExactLogicLibraryTest, FindBestSolutionTagsMeshBased)
{
    ScopedMeshBasedLib meshOn("1");

    auto lib = std::make_shared<ContractionProblemSelectionLibrary>();
    lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
        makeRowPredicate(std::make_shared<Predicates::Contraction::MeshBasedMatching>()),
        std::make_shared<StubTopLibrary>(makeSolution("meshbased", 1))));

    auto         problem  = dummyProblem();
    const AMDGPU device   = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    auto         solution = lib->findBestSolution(problem, device);

    ASSERT_NE(solution, nullptr);
    EXPECT_EQ(solution->solutionName, "meshbased");
    EXPECT_EQ(solution->tag, ContractionSolution::MatchingTag::MeshBased);
}

// An Equality row and a ranking row can return the same solution, as an
// ExternalUID stub row and a ranking row that names its target do. A request
// for two solutions gets two different ones.
TEST(ExactLogicLibraryTest, FindTopSolutionsReturnsDistinctSolutions)
{
    auto target = makeSolution("target", 1);
    auto other  = makeSolution("other", 2);

    auto lib = std::make_shared<ContractionProblemSelectionLibrary>();
    lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
        makeRowPredicate(std::make_shared<Predicates::Contraction::EqualityMatching>()),
        std::make_shared<StubTopLibrary>(target)));
    lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
        makeRowPredicate(std::make_shared<Predicates::Contraction::GridBasedMatching>()),
        std::make_shared<ListTopLibrary>(SolutionVector<ContractionSolution>{target, other})));

    auto         problem = dummyProblem();
    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 2)),
              (std::vector<std::string>{"target", "other"}));
    EXPECT_EQ(target->tag, ContractionSolution::MatchingTag::Equal)
        << "the ranking row's copy of the target is dropped, not retagged";
    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"target", "other"}))
        << "with no third solution, the request is not padded";
}

// The tag is on the solution, which two files share when a stub names it. A
// query that finds it through a ranking row must not read as tuned because an
// earlier query found it through an Equality row.
TEST(ExactLogicLibraryTest, EachQueryTagsHowItMatched)
{
    auto target   = makeSolution("target", 1);
    auto equality = oneRowLibrary(std::make_shared<Predicates::Contraction::EqualityMatching>(),
                                  std::make_shared<StubTopLibrary>(target));
    auto ranking  = oneRowLibrary(std::make_shared<Predicates::Contraction::GridBasedMatching>(),
                                 std::make_shared<StubTopLibrary>(target));

    auto         problem = dummyProblem();
    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    ASSERT_EQ(solutionNames(equality->findTopSolutions(problem, device, 1)),
              (std::vector<std::string>{"target"}));
    EXPECT_EQ(target->tag, ContractionSolution::MatchingTag::Equal);
    ASSERT_EQ(solutionNames(ranking->findTopSolutions(problem, device, 1)),
              (std::vector<std::string>{"target"}));
    EXPECT_EQ(target->tag, ContractionSolution::MatchingTag::GridBased);

    ASSERT_EQ(equality->findBestSolution(problem, device), target);
    EXPECT_EQ(target->tag, ContractionSolution::MatchingTag::Equal);
    ASSERT_EQ(ranking->findBestSolution(problem, device), target);
    EXPECT_EQ(target->tag, ContractionSolution::MatchingTag::GridBased);
}
