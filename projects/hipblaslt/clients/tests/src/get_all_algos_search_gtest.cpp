// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// getAllAlgos() searches the solution library with GEMM_TYPE_ONLY, a search that ignores the
// problem size. A Matching table lists a solution once for every benchmarked size it won, and the
// loader builds a separate leaf for each entry, so that search used to visit each solution tens of
// times per table. On gfx942 that made every getAllAlgos() call cost 0.3 to 0.8 s whatever it
// returned (ROCM-35853), and grouped getAllAlgos() the same (ROCM-35888). These tests count the
// leaf searches a Matching table makes, so the cost cannot come back without a test failing. They
// are host-only.
//
// The test names carry the "smoke" token so PR CI (--gtest_filter=*smoke*) runs them.

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionLibrary.hpp>
#include <Tensile/ContractionProblemProperties.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/MatchingLibrary.hpp>
#include <Tensile/PropertyMatching.hpp>
#include <Tensile/SingleSolutionLibrary.hpp>
#include <Tensile/SolutionBlobCache.hpp>

using namespace TensileLite;

namespace
{
    using Key   = std::array<int64_t, 4>;
    using Table = Matching::DistanceMatchingTable<Key,
                                                  ContractionProblemGemm,
                                                  std::shared_ptr<ContractionLibrary>,
                                                  std::shared_ptr<ContractionSolution>,
                                                  Matching::Equality<Key>>;

    struct GetAllCountingTable : public Table
    {
        mutable std::atomic<int> getAllCalls{0};

        std::vector<std::shared_ptr<ContractionLibrary>> GetAll() const override
        {
            ++getAllCalls;
            return Table::GetAll();
        }
    };

    using SearchCounts = std::map<int, std::atomic<int>>;

    // A leaf for one solution, as the loader builds one per table entry. Leaves for the same
    // index share one solution object, as they do when loaded. Counts its searches per index.
    struct CountingSingleLibrary : public SingleContractionLibrary
    {
        CountingSingleLibrary(std::shared_ptr<ContractionSolution> solution, SearchCounts& searches)
            : SingleContractionLibrary(std::move(solution))
            , searches(searches)
        {
        }

        SearchCounts& searches;

        SolutionSet<ContractionSolution> findAllSolutions(ContractionProblemGemm const&,
                                                          Hardware const&,
                                                          SolutionLibrarySearchType) const override
        {
            ++searches.at(solution->index);
            return {solution};
        }

        SolutionSet<ContractionSolution>
            findAllSolutionsGroupedGemm(std::vector<ContractionProblemGemm> const&,
                                        Hardware const&,
                                        SolutionLibrarySearchType) const override
        {
            ++searches.at(solution->index);
            return {solution};
        }
    };

    // A table with one entry per listed solution index, at sizes 64, 128, 256 and so on.
    struct CountingTable
    {
        explicit CountingTable(std::vector<int> const& indices)
        {
            auto freeA   = std::make_shared<Contraction::FreeSizeA>();
            auto freeB   = std::make_shared<Contraction::FreeSizeB>();
            auto batch   = std::make_shared<Contraction::BatchSize>();
            auto bound   = std::make_shared<Contraction::BoundSize>();
            freeA->index = freeB->index = batch->index = bound->index = 0;

            table             = std::make_shared<GetAllCountingTable>();
            table->properties = {freeA, freeB, batch, bound};
            int64_t size      = 64;
            for(int index : indices)
            {
                auto& solution = solutions[index];
                if(!solution)
                {
                    solution        = std::make_shared<ContractionSolution>();
                    solution->index = index;
                    searches[index] = 0;
                }
                table->table.push_back({Key{size, size, 1, size},
                                        std::make_shared<CountingSingleLibrary>(solution, searches),
                                        0.0});
                size *= 2;
            }
        }

        // The search count of each index searched at least once.
        std::map<int, int> counts() const
        {
            std::map<int, int> rv;
            for(auto const& [index, count] : searches)
                if(count > 0)
                    rv[index] = count;
            return rv;
        }

        void resetCounts()
        {
            for(auto& entry : searches)
                entry.second = 0;
        }

        std::shared_ptr<GetAllCountingTable>                table;
        std::map<int, std::shared_ptr<ContractionSolution>> solutions;
        SearchCounts                                        searches;
    };

    ContractionProblemGemm makeProblem(size_t size)
    {
        auto problem = ContractionProblemGemm::GEMM_Strides(false,
                                                            false,
                                                            rocisa::DataType::Half,
                                                            rocisa::DataType::Half,
                                                            rocisa::DataType::Half,
                                                            rocisa::DataType::Half,
                                                            size,
                                                            size,
                                                            size,
                                                            1,
                                                            size,
                                                            size * size,
                                                            size,
                                                            size * size,
                                                            size,
                                                            size * size,
                                                            size,
                                                            size * size,
                                                            0.0);
        problem.setComputeInputTypeA(rocisa::DataType::Half);
        problem.setComputeInputTypeB(rocisa::DataType::Half);
        return problem;
    }

    AMDGPU makeGpu()
    {
        return AMDGPU(AMDGPU::Processor::gfx942, 304, "gfx942");
    }

    std::set<std::shared_ptr<ContractionSolution>> solutionsOf(CountingTable const&    t,
                                                               std::vector<int> const& indices)
    {
        std::set<std::shared_ptr<ContractionSolution>> rv;
        for(int index : indices)
            rv.insert(t.solutions.at(index));
        return rv;
    }

    const SolutionLibrarySearchType kSizeIndependentSearches[]
        = {SolutionLibrarySearchType::GEMM_TYPE_ONLY,
           SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING,
           SolutionLibrarySearchType::HARDWARE_ONLY};
}

// Solution 7 won three sizes and solution 9 two. A search that ignores the size returns both
// solutions and searches each once, on the first search and on later ones.
TEST(GetAllAlgosSearch, smoke_SizeIndependentSearchVisitsEachSolutionOnce)
{
    CountingTable                     t({7, 9, 7, 7, 9});
    ContractionProblemMatchingLibrary library;
    library.table = t.table;

    for(auto searchType : kSizeIndependentSearches)
    {
        for(int repeat = 0; repeat < 2; ++repeat)
        {
            t.resetCounts();
            auto solutions = library.findAllSolutions(makeProblem(1), makeGpu(), searchType);
            EXPECT_EQ(solutions, solutionsOf(t, {7, 9}));
            EXPECT_EQ(t.counts(), (std::map<int, int>{{7, 1}, {9, 1}}))
                << "search type " << static_cast<int>(searchType) << ", search " << repeat;
        }
    }
}

// The DEFAULT search depends on the problem size, so it still searches every entry the table
// returns for that size, in the table's order, and merges nothing.
TEST(GetAllAlgosSearch, smoke_DefaultSearchSearchesEveryMatchedEntry)
{
    CountingTable                     t({7, 9, 7, 7, 9});
    ContractionProblemMatchingLibrary library;
    library.table = t.table;

    // A size-independent search first, so the DEFAULT search runs after the rows are kept.
    library.findAllSolutions(makeProblem(1), makeGpu(), SolutionLibrarySearchType::GEMM_TYPE_ONLY);
    t.resetCounts();

    auto solutions
        = library.findAllSolutions(makeProblem(128), makeGpu(), SolutionLibrarySearchType::DEFAULT);
    EXPECT_EQ(solutions, solutionsOf(t, {7, 9}));
    EXPECT_EQ(t.counts(), (std::map<int, int>{{7, 3}, {9, 2}}));
}

// The grouped search that ignores the size, as grouped getAllAlgos() runs it, also returns both
// solutions and searches each once.
TEST(GetAllAlgosSearch, smoke_GroupedSizeIndependentSearchVisitsEachSolutionOnce)
{
    CountingTable                     t({7, 9, 7, 7, 9});
    ContractionProblemMatchingLibrary library;
    library.table = t.table;
    std::vector<ContractionProblemGemm> problems{makeProblem(1), makeProblem(1)};

    for(auto searchType : kSizeIndependentSearches)
    {
        for(int repeat = 0; repeat < 2; ++repeat)
        {
            t.resetCounts();
            auto solutions = library.findAllSolutionsGroupedGemm(problems, makeGpu(), searchType);
            EXPECT_EQ(solutions, solutionsOf(t, {7, 9}));
            EXPECT_EQ(t.counts(), (std::map<int, int>{{7, 1}, {9, 1}}))
                << "search type " << static_cast<int>(searchType) << ", search " << repeat;
        }
    }
}

// The grouped DEFAULT search matches on the first problem's size and still searches every entry
// the table returns for it.
TEST(GetAllAlgosSearch, smoke_GroupedDefaultSearchSearchesEveryMatchedEntry)
{
    CountingTable                     t({7, 9, 7, 7, 9});
    ContractionProblemMatchingLibrary library;
    library.table = t.table;

    library.findAllSolutionsGroupedGemm(
        {makeProblem(1)}, makeGpu(), SolutionLibrarySearchType::GEMM_TYPE_ONLY);
    t.resetCounts();

    auto solutions = library.findAllSolutionsGroupedGemm(
        {makeProblem(128), makeProblem(64)}, makeGpu(), SolutionLibrarySearchType::DEFAULT);
    EXPECT_EQ(solutions, solutionsOf(t, {7, 9}));
    EXPECT_EQ(t.counts(), (std::map<int, int>{{7, 3}, {9, 2}}));
}

// A library given a different table searches that table, not the rows it kept for the old one.
TEST(GetAllAlgosSearch, smoke_ReplacedTableIsSearched)
{
    CountingTable                     first({7, 9, 7});
    CountingTable                     second({11, 11});
    ContractionProblemMatchingLibrary library;
    library.table = first.table;
    library.findAllSolutions(makeProblem(1), makeGpu(), SolutionLibrarySearchType::GEMM_TYPE_ONLY);

    library.table  = second.table;
    auto solutions = library.findAllSolutions(
        makeProblem(1), makeGpu(), SolutionLibrarySearchType::GEMM_TYPE_ONLY);
    EXPECT_EQ(solutions, solutionsOf(second, {11}));
    EXPECT_EQ(second.counts(), (std::map<int, int>{{11, 1}}));
}

// Searches that start together on a new library build the kept rows once between them, and each
// still searches each solution once.
TEST(GetAllAlgosSearch, smoke_ConcurrentSearchesEachVisitEachSolutionOnce)
{
    CountingTable                     t({7, 9, 7, 7, 9});
    ContractionProblemMatchingLibrary library;
    library.table = t.table;

    constexpr int                                 threads = 8;
    std::vector<SolutionSet<ContractionSolution>> results(threads);
    std::vector<std::thread>                      workers;
    std::atomic<int>                              ready{0};
    for(int i = 0; i < threads; ++i)
        workers.emplace_back([&, i] {
            // Start every search only once all threads are running.
            ++ready;
            while(ready.load() < threads)
                std::this_thread::yield();
            results[i] = library.findAllSolutions(
                makeProblem(1), makeGpu(), SolutionLibrarySearchType::GEMM_TYPE_ONLY);
        });
    for(auto& worker : workers)
        worker.join();

    for(auto const& solutions : results)
        EXPECT_EQ(solutions, solutionsOf(t, {7, 9}));
    EXPECT_EQ(t.counts(), (std::map<int, int>{{7, threads}, {9, threads}}));
    EXPECT_EQ(t.table->getAllCalls.load(), 1);
}

// Distinct solutions that happen to share an index (including the default index 0, or lazy leaves
// backed by different blob caches) must all be returned; lazy leaves backed by the same blob cache
// and index are deduplicated without re-parsing.
TEST(GetAllAlgosSearch, smoke_DeduplicatesByResolvedTargetNotBareIndex)
{
    using Cache = SolutionBlobCache<ContractionSolution>;

    auto makeTable = [](std::vector<std::shared_ptr<ContractionLibrary>> leaves) {
        auto freeA   = std::make_shared<Contraction::FreeSizeA>();
        auto freeB   = std::make_shared<Contraction::FreeSizeB>();
        auto batch   = std::make_shared<Contraction::BatchSize>();
        auto bound   = std::make_shared<Contraction::BoundSize>();
        freeA->index = freeB->index = batch->index = bound->index = 0;

        auto table        = std::make_shared<Table>();
        table->properties = {freeA, freeB, batch, bound};
        int64_t size      = 64;
        for(auto& leaf : leaves)
        {
            table->table.push_back({Key{size, size, 1, size}, std::move(leaf), 0.0});
            size *= 2;
        }
        return table;
    };

    // Two distinct eager solutions with default index 0.
    {
        auto solA = std::make_shared<ContractionSolution>();
        auto solB = std::make_shared<ContractionSolution>();
        ASSERT_EQ(solA->index, 0);
        ASSERT_EQ(solB->index, 0);

        ContractionProblemMatchingLibrary library;
        library.table = makeTable({std::make_shared<SingleContractionLibrary>(solA),
                                   std::make_shared<SingleContractionLibrary>(solB),
                                   std::make_shared<SingleContractionLibrary>(solA)});

        auto solutions = library.findAllSolutions(
            makeProblem(1), makeGpu(), SolutionLibrarySearchType::HARDWARE_ONLY);
        EXPECT_EQ(solutions, (SolutionSet<ContractionSolution>{solA, solB}));
    }

    // Two lazy leaves with the same index from distinct blob caches, plus duplicates within one
    // cache.
    {
        auto solA   = std::make_shared<ContractionSolution>();
        solA->index = 0;
        auto solB   = std::make_shared<ContractionSolution>();
        solB->index = 0;
        auto solC   = std::make_shared<ContractionSolution>();
        solC->index = 5;
        auto solE   = std::make_shared<ContractionSolution>();
        solE->index = 0;

        std::atomic<int> parsesA{0};
        auto             cacheA = std::make_shared<Cache>(
            std::vector<uint8_t>{0, 5},
            std::unordered_map<int, Cache::Slice>{{0, {0, 1}}, {5, {1, 1}}},
            [&](const uint8_t* data, size_t) {
                ++parsesA;
                return *data == 0 ? solA : solC;
            });
        auto cacheB = std::make_shared<Cache>(std::vector<uint8_t>{0},
                                              std::unordered_map<int, Cache::Slice>{{0, {0, 1}}},
                                              [&](const uint8_t*, size_t) { return solB; });

        struct CountingLazyLibrary : public SingleContractionLibrary
        {
            CountingLazyLibrary(int index, std::shared_ptr<Cache> cache, std::atomic<int>& visits)
                : SingleContractionLibrary(index, std::move(cache))
                , visits(visits)
            {
            }

            std::atomic<int>& visits;

            SolutionSet<ContractionSolution>
                findAllSolutions(ContractionProblemGemm const& problem,
                                 Hardware const&               hardware,
                                 SolutionLibrarySearchType     searchType) const override
            {
                ++visits;
                return SingleContractionLibrary::findAllSolutions(problem, hardware, searchType);
            }
        };

        std::atomic<int>                  visitsA{0};
        std::atomic<int>                  visitsB{0};
        ContractionProblemMatchingLibrary library;
        library.table = makeTable({std::make_shared<CountingLazyLibrary>(0, cacheA, visitsA),
                                   std::make_shared<CountingLazyLibrary>(0, cacheB, visitsB),
                                   std::make_shared<CountingLazyLibrary>(0, cacheA, visitsA),
                                   std::make_shared<CountingLazyLibrary>(5, cacheA, visitsA),
                                   std::make_shared<CountingLazyLibrary>(5, cacheA, visitsA),
                                   std::make_shared<SingleContractionLibrary>(solE)});

        auto solutions = library.findAllSolutions(
            makeProblem(1), makeGpu(), SolutionLibrarySearchType::HARDWARE_ONLY);
        EXPECT_EQ(solutions, (SolutionSet<ContractionSolution>{solA, solB, solC, solE}));
        EXPECT_EQ(visitsA.load(), 2);
        EXPECT_EQ(visitsB.load(), 1);
        EXPECT_EQ(parsesA.load(), 2);
        EXPECT_EQ(cacheA->materializedCount(), 2u);
    }
}

// Copies keep independent row caches instead of thrashing each other, and a moved-from library
// remains usable when given a new table.
TEST(GetAllAlgosSearch, smoke_CopiedAndMovedLibrariesKeepIndependentCaches)
{
    CountingTable                     first({7, 7});
    CountingTable                     second({11, 11});
    ContractionProblemMatchingLibrary a;
    a.table = first.table;

    ContractionProblemMatchingLibrary b = a;
    b.table                             = second.table;
    for(int i = 0; i < 3; ++i)
    {
        EXPECT_EQ(a.findAllSolutions(
                      makeProblem(1), makeGpu(), SolutionLibrarySearchType::GEMM_TYPE_ONLY),
                  solutionsOf(first, {7}));
        EXPECT_EQ(b.findAllSolutions(
                      makeProblem(1), makeGpu(), SolutionLibrarySearchType::GEMM_TYPE_ONLY),
                  solutionsOf(second, {11}));
    }
    EXPECT_EQ(first.table->getAllCalls.load(), 1);
    EXPECT_EQ(second.table->getAllCalls.load(), 1);

    ContractionProblemMatchingLibrary c = std::move(a);
    EXPECT_EQ(
        c.findAllSolutions(makeProblem(1), makeGpu(), SolutionLibrarySearchType::GEMM_TYPE_ONLY),
        solutionsOf(first, {7}));
    a.table = second.table;
    EXPECT_EQ(
        a.findAllSolutions(makeProblem(1), makeGpu(), SolutionLibrarySearchType::GEMM_TYPE_ONLY),
        solutionsOf(second, {11}));

    b       = std::move(c);
    c.table = first.table;
    EXPECT_EQ(
        c.findAllSolutions(makeProblem(1), makeGpu(), SolutionLibrarySearchType::GEMM_TYPE_ONLY),
        solutionsOf(first, {7}));
}

// Replacing library.table releases the old table immediately instead of pinning it in the cache.
TEST(GetAllAlgosSearch, smoke_ReplacedTableIsNotPinnedByCache)
{
    CountingTable                     first({7, 9, 7});
    CountingTable                     second({11, 11});
    std::weak_ptr<Table>              oldTable = first.table;
    ContractionProblemMatchingLibrary library;
    library.table = first.table;
    library.findAllSolutions(makeProblem(1), makeGpu(), SolutionLibrarySearchType::GEMM_TYPE_ONLY);

    first.table.reset();
    library.table = second.table;
    EXPECT_TRUE(oldTable.expired());

    auto solutions = library.findAllSolutions(
        makeProblem(1), makeGpu(), SolutionLibrarySearchType::GEMM_TYPE_ONLY);
    EXPECT_EQ(solutions, solutionsOf(second, {11}));
    EXPECT_EQ(second.counts(), (std::map<int, int>{{11, 1}}));
}
