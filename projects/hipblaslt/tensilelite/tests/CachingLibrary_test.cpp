// Copyright (C) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/CachingLibrary.hpp>
#include <Tensile/ContractionLibrary.hpp>

#include "FallbackTestUtils.hpp"

using namespace TensileLite;
using namespace TensileLite::testing;

namespace
{
    // A sub-library that hands back a brand-new, uniquely-named solution on
    // every findBestSolution() call and records how many times it was hit.
    // Because each call yields a distinct solution, we can tell from the
    // returned solution (and the call count) whether CachingLibrary served a
    // cached entry or delegated to the sub-library for a fresh lookup.
    class CountingSubLibrary : public ContractionLibrary
    {
    public:
        mutable std::atomic<int> callCount{0};

        std::shared_ptr<ContractionSolution> getSolutionByIndex(ContractionProblemGemm const&,
                                                                 Hardware const&,
                                                                 int) const override
        {
            return {};
        }

        std::shared_ptr<ContractionSolution> findBestSolution(ContractionProblemGemm const&,
                                                              Hardware const&,
                                                              double* fitness = nullptr) const override
        {
            int index = ++callCount;
            if(fitness)
                *fitness = static_cast<double>(index);
            return makeSolution("sol_" + std::to_string(index), index);
        }

        SolutionSet<ContractionSolution> findAllSolutions(ContractionProblemGemm const&,
                                                          Hardware const&,
                                                          SolutionLibrarySearchType
                                                          = SolutionLibrarySearchType::DEFAULT) const override
        {
            return {};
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
            return "CountingSub";
        }

        std::string description() const override
        {
            return "CountingSub";
        }
    };

    ContractionProblemGemm problemWithSmCountTarget(int smCountTarget)
    {
        auto problem = dummyProblem();
        problem.setParams().setSmCountTarget(smCountTarget);
        return problem;
    }

    ContractionProblemGemm problemWithSchedulingMode(int schedulingMode)
    {
        auto problem = dummyProblem();
        problem.setParams().setStreamKTileSchedulingMode(schedulingMode);
        return problem;
    }
} // namespace

// Same problem type and size but different smCountTarget values must produce
// distinct cache entries: the second lookup cannot be served from the entry
// cached for the first, and both entries coexist afterwards.
TEST(CachingLibraryTest, DifferentSmCountTargetCreatesDistinctCacheEntries)
{
    auto sub     = std::make_shared<CountingSubLibrary>();
    auto caching = std::make_shared<CachingLibrary<ContractionProblemGemm>>(sub);

    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    auto problem64  = problemWithSmCountTarget(64);
    auto problem128 = problemWithSmCountTarget(128);

    auto first  = caching->findBestSolution(problem64, device);
    auto second = caching->findBestSolution(problem128, device);

    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);

    // Two separate lookups reached the sub-library -> two distinct entries.
    EXPECT_EQ(sub->callCount.load(), 2)
        << "smCountTarget must be part of the cache key; the second problem "
           "should not reuse the entry cached for the first";
    EXPECT_NE(first->solutionName, second->solutionName)
        << "Distinct smCountTarget values must not collapse to the same entry";

    // Each smCountTarget resolves to its own cached solution.
    auto cached64  = caching->findSolutionInCache(problem64, device);
    auto cached128 = caching->findSolutionInCache(problem128, device);

    ASSERT_NE(cached64, nullptr);
    ASSERT_NE(cached128, nullptr);
    EXPECT_EQ(cached64->solutionName, first->solutionName);
    EXPECT_EQ(cached128->solutionName, second->solutionName);
    EXPECT_NE(cached64->solutionName, cached128->solutionName);
}

TEST(CachingLibraryTest, DeviceScalarAlphaCreatesDistinctCacheEntries)
{
    auto sub = std::make_shared<CountingSubLibrary>();
    auto caching = std::make_shared<CachingLibrary<ContractionProblemGemm>>(sub);
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    auto vectorProblem = dummyProblem();
    vectorProblem.setUseScaleAlphaVec(1);
    auto scalarProblem = vectorProblem;
    scalarProblem.setParams().setDeviceScalarAlpha(true);

    auto vectorSolution = caching->findBestSolution(vectorProblem, device);
    auto scalarSolution = caching->findBestSolution(scalarProblem, device);
    ASSERT_NE(vectorSolution, nullptr);
    ASSERT_NE(scalarSolution, nullptr);
    EXPECT_EQ(sub->callCount.load(), 2);
    EXPECT_NE(vectorSolution, scalarSolution);
    EXPECT_EQ(caching->findBestSolution(vectorProblem, device), vectorSolution);
    EXPECT_EQ(caching->findBestSolution(scalarProblem, device), scalarSolution);
    EXPECT_EQ(sub->callCount.load(), 2);
}

// A dense and a sparse problem of the same shape and types must not share an
// entry. normalizeSparse writes only the COMPRESSED and METADATA tensors, never
// A or B, and the key holds neither -- so without sparse() in the key the two
// compare equal and the Sparse predicate is never evaluated for the second.
TEST(CachingLibraryTest, SparseCreatesDistinctCacheEntriesFromDense)
{
    auto         sub     = std::make_shared<CountingSubLibrary>();
    auto         caching = std::make_shared<CachingLibrary<ContractionProblemGemm>>(sub);
    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    auto dense  = dummyProblem();
    auto sparse = dummyProblem();
    sparse.setSparse(2, 0);

    auto denseSolution  = caching->findBestSolution(dense, device);
    auto sparseSolution = caching->findBestSolution(sparse, device);
    ASSERT_NE(denseSolution, nullptr);
    ASSERT_NE(sparseSolution, nullptr);
    EXPECT_EQ(sub->callCount.load(), 2)
        << "sparse must be part of the cache key; the sparse problem must not "
           "reuse the entry cached for the dense one";
    EXPECT_NE(denseSolution, sparseSolution);
    EXPECT_EQ(caching->findBestSolution(dense, device), denseSolution);
    EXPECT_EQ(caching->findBestSolution(sparse, device), sparseSolution);
    EXPECT_EQ(sub->callCount.load(), 2);
}

// Two sparse problems differing only in metadata layout must not share an entry.
// metadataLayout changes no tensor in the key -- normalizeSparse only swaps the
// metadata sizes, and metadata() is not part of the key -- so without it an ML0
// and an ML1 problem of the same shape and types hash and compare identically.
// The second lookup would then be served the first's kernel from the cache, and
// the MetadataLayout predicate would never be evaluated.
TEST(CachingLibraryTest, MetadataLayoutCreatesDistinctCacheEntries)
{
    auto         sub     = std::make_shared<CountingSubLibrary>();
    auto         caching = std::make_shared<CachingLibrary<ContractionProblemGemm>>(sub);
    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    auto unrollMajor = dummyProblem();
    unrollMajor.setSparse(2, 0);
    auto tileMajor = dummyProblem();
    tileMajor.setSparse(2, 1);

    auto unrollSolution = caching->findBestSolution(unrollMajor, device);
    auto tileSolution   = caching->findBestSolution(tileMajor, device);
    ASSERT_NE(unrollSolution, nullptr);
    ASSERT_NE(tileSolution, nullptr);
    EXPECT_EQ(sub->callCount.load(), 2)
        << "metadataLayout must be part of the cache key; the tile-major problem "
           "must not reuse the entry cached for the unroll-major one";
    EXPECT_NE(unrollSolution, tileSolution);
    EXPECT_EQ(caching->findBestSolution(unrollMajor, device), unrollSolution);
    EXPECT_EQ(caching->findBestSolution(tileMajor, device), tileSolution);
    EXPECT_EQ(sub->callCount.load(), 2);
}

// Re-running an identical problem (same size AND same smCountTarget) must hit
// the existing cache entry rather than create a new one.
TEST(CachingLibraryTest, SameSmCountTargetReusesCacheEntry)
{
    auto sub     = std::make_shared<CountingSubLibrary>();
    auto caching = std::make_shared<CachingLibrary<ContractionProblemGemm>>(sub);

    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    auto problem = problemWithSmCountTarget(64);

    auto first  = caching->findBestSolution(problem, device);
    auto second = caching->findBestSolution(problem, device);

    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);

    EXPECT_EQ(sub->callCount.load(), 1)
        << "Identical problem (same size and smCountTarget) must be served from cache";
    EXPECT_EQ(first->solutionName, second->solutionName);
}

// Same problem type and size but different streamKTileSchedulingMode values
// must produce distinct cache entries: the scheduling mode changes solution
// selection, so it cannot be collapsed onto a single cached entry.
TEST(CachingLibraryTest, DifferentSchedulingModeCreatesDistinctCacheEntries)
{
    auto sub     = std::make_shared<CountingSubLibrary>();
    auto caching = std::make_shared<CachingLibrary<ContractionProblemGemm>>(sub);

    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    auto problemOff = problemWithSchedulingMode(0);
    auto problemOn  = problemWithSchedulingMode(1);

    auto first  = caching->findBestSolution(problemOff, device);
    auto second = caching->findBestSolution(problemOn, device);

    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);

    // Two separate lookups reached the sub-library -> two distinct entries.
    EXPECT_EQ(sub->callCount.load(), 2)
        << "streamKTileSchedulingMode must be part of the cache key; the second "
           "problem should not reuse the entry cached for the first";
    EXPECT_NE(first->solutionName, second->solutionName)
        << "Distinct streamKTileSchedulingMode values must not collapse to the same entry";

    // Each scheduling mode resolves to its own cached solution.
    auto cachedOff = caching->findSolutionInCache(problemOff, device);
    auto cachedOn  = caching->findSolutionInCache(problemOn, device);

    ASSERT_NE(cachedOff, nullptr);
    ASSERT_NE(cachedOn, nullptr);
    EXPECT_EQ(cachedOff->solutionName, first->solutionName);
    EXPECT_EQ(cachedOn->solutionName, second->solutionName);
    EXPECT_NE(cachedOff->solutionName, cachedOn->solutionName);
}

// Re-running an identical problem (same size AND same scheduling mode) must
// hit the existing cache entry rather than create a new one.
TEST(CachingLibraryTest, SameSchedulingModeReusesCacheEntry)
{
    auto sub     = std::make_shared<CountingSubLibrary>();
    auto caching = std::make_shared<CachingLibrary<ContractionProblemGemm>>(sub);

    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    auto problem = problemWithSchedulingMode(1);

    auto first  = caching->findBestSolution(problem, device);
    auto second = caching->findBestSolution(problem, device);

    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);

    EXPECT_EQ(sub->callCount.load(), 1)
        << "Identical problem (same size and scheduling mode) must be served from cache";
    EXPECT_EQ(first->solutionName, second->solutionName);
}

namespace
{
    // Models the production pattern: findTopSolutions() decides whether it
    // returned everything it has, and that answer must travel with the result.
    // This sub-library holds up to 10 solutions for smCountTarget==64 ("A") and
    // 1 for smCountTarget==128 ("B"). The only synchronisation added is a gate
    // that holds thread A inside findTopSolutions, after its answer is computed,
    // until thread B's whole CachingLibrary::findTopSolutions() has returned.
    // That is the window in which the old shared flag was overwritten. The wait
    // is bounded and only thread A ever waits, so the gate cannot deadlock.
    class FlagSubLibrary : public ContractionLibrary
    {
    public:
        mutable std::mutex              m;
        mutable std::condition_variable cv;
        mutable bool                    gateArmed = false;
        mutable bool                    aComputed = false;
        mutable bool                    bDone     = false;

        std::shared_ptr<ContractionSolution> getSolutionByIndex(ContractionProblemGemm const&,
                                                                 Hardware const&,
                                                                 int) const override
        {
            return {};
        }
        std::shared_ptr<ContractionSolution>
            findBestSolution(ContractionProblemGemm const&, Hardware const&, double*) const override
        {
            return {};
        }
        SolutionSet<ContractionSolution>
            findAllSolutions(ContractionProblemGemm const&,
                             Hardware const&,
                             SolutionLibrarySearchType = SolutionLibrarySearchType::DEFAULT) const override
        {
            return {};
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
            return "FlagSub";
        }
        std::string description() const override
        {
            return "FlagSub";
        }

        void markBDone() const
        {
            std::lock_guard<std::mutex> lk(m);
            bDone = true;
            cv.notify_all();
        }

        static bool isA(ContractionProblemGemm const& p)
        {
            return p.getParams().smCountTarget() == 64;
        }

        SolutionVector<ContractionSolution>
            findTopSolutions(ContractionProblemGemm const& problem,
                             Hardware const&,
                             int numSolutions) const override
        {
            int available = isA(problem) ? 10 : 1;
            int n         = std::min(available, numSolutions);
            SolutionVector<ContractionSolution> out;
            for(int i = 0; i < n; i++)
                out.push_back(makeSolution("sol_" + std::to_string(i), i));

            if(isA(problem))
            {
                std::unique_lock<std::mutex> lk(m);
                if(gateArmed)
                {
                    // A's answer is computed. Let B's whole call run before A
                    // returns, so any state shared between calls gets overwritten.
                    aComputed = true;
                    cv.notify_all();
                    cv.wait_for(lk, std::chrono::seconds(5), [&] { return bDone; });
                }
            }
            return out;
        }
    };
} // namespace

// Two problems share one CachingLibrary. Thread B's findTopSolutions runs
// while thread A is still inside its own call. A's later request for every
// solution must still return all of them.
TEST(CachingLibraryTest, ConcurrentFindTopSolutionsDoesNotPoisonAlreadyRetAllCache)
{
    auto sub     = std::make_shared<FlagSubLibrary>();
    auto caching = std::make_shared<CachingLibrary<ContractionProblemGemm>>(sub);

    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    auto problemA = problemWithSmCountTarget(64);
    auto problemB = problemWithSmCountTarget(128);

    sub->gateArmed = true;

    size_t aFirst = 0;
    std::thread tA([&] { aFirst = caching->findTopSolutions(problemA, device, 5).size(); });

    // Releases A and joins it on every exit path, so a failed ASSERT does not
    // leave a joinable thread behind.
    struct Join
    {
        FlagSubLibrary* sub;
        std::thread*    thread;
        ~Join()
        {
            sub->markBDone();
            if(thread->joinable())
                thread->join();
        }
    } join{sub.get(), &tA};

    // Start B only after A has computed its (correct, false) answer.
    {
        std::unique_lock<std::mutex> lk(sub->m);
        ASSERT_TRUE(
            sub->cv.wait_for(lk, std::chrono::seconds(5), [&] { return sub->aComputed; }));
    }
    size_t bSize = caching->findTopSolutions(problemB, device, 5).size();
    sub->markBDone();
    tA.join();
    sub->gateArmed = false;

    EXPECT_EQ(aFirst, 5u);
    EXPECT_EQ(bSize, 1u);

    // Same problem A, now asking for everything it has.
    auto again = caching->findTopSolutions(problemA, device, 10);
    EXPECT_EQ(again.size(), 10u)
        << "thread A's cache entry was marked already-returned-all using thread B's "
           "already-returned-all bit; A got fewer solutions than it asked for";
}

namespace
{
    // Holds 10 solutions for every problem. findTopSolutions(n) returns the
    // first min(n, 10) of them.
    class TenSolutionSubLibrary : public ContractionLibrary
    {
    public:
        static constexpr int available = 10;

        std::shared_ptr<ContractionSolution> getSolutionByIndex(ContractionProblemGemm const&,
                                                                 Hardware const&,
                                                                 int) const override
        {
            return {};
        }
        std::shared_ptr<ContractionSolution>
            findBestSolution(ContractionProblemGemm const&, Hardware const&, double*) const override
        {
            return {};
        }
        SolutionSet<ContractionSolution>
            findAllSolutions(ContractionProblemGemm const&,
                             Hardware const&,
                             SolutionLibrarySearchType = SolutionLibrarySearchType::DEFAULT) const override
        {
            return {};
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
            return "TenSolutionSub";
        }
        std::string description() const override
        {
            return "TenSolutionSub";
        }

        mutable std::atomic<int> calls{0};

        SolutionVector<ContractionSolution>
            findTopSolutions(ContractionProblemGemm const&,
                             Hardware const&,
                             int numSolutions) const override
        {
            calls.fetch_add(1, std::memory_order_relaxed);
            const int                           n = std::min(available, numSolutions);
            SolutionVector<ContractionSolution> out;
            for(int i = 0; i < n; i++)
                out.push_back(makeSolution("sol_" + std::to_string(i), i));
            return out;
        }
    };
} // namespace

// Same problem, two request sizes. A result with fewer solutions than were
// asked for must hold every solution. A shorter list must not replace a longer
// cached list, so the later request for every solution is served from the cache.
TEST(CachingLibraryTest, ConcurrentFindTopSolutionsSameProblemKeepsSolutionsAndFlagTogether)
{
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    auto         problem = problemWithSmCountTarget(64);

    constexpr int iterations      = 4000;
    constexpr int threadsPerGroup = 2;
    constexpr int fewSolutions    = 3;
    constexpr int manySolutions   = 20;
    const size_t  all             = TenSolutionSubLibrary::available;

    std::atomic<int> splitPairs{0};
    std::atomic<int> finalMismatches{0};

    for(int it = 0; it < iterations; it++)
    {
        auto sub     = std::make_shared<TenSolutionSubLibrary>();
        auto caching = std::make_shared<CachingLibrary<ContractionProblemGemm>>(sub);

        std::atomic<bool>        go{false};
        std::vector<std::thread> threads;
        for(int t = 0; t < 2 * threadsPerGroup; t++)
        {
            const int numSolutions = (t % 2 == 0) ? fewSolutions : manySolutions;
            threads.emplace_back([&, numSolutions] {
                while(!go.load(std::memory_order_acquire))
                    ;
                auto r = caching->findTopSolutions(problem, device, numSolutions);
                // Fewer than requested means the library had nothing more.
                if(r.size() < static_cast<size_t>(numSolutions) && r.size() != all)
                    splitPairs++;
            });
        }
        go.store(true, std::memory_order_release);
        for(auto& th : threads)
            th.join();

        const int callsAfterJoin = sub->calls.load();
        auto again = caching->findTopSolutions(problem, device, static_cast<int>(all));
        if(again.size() != all)
            finalMismatches++;
        if(sub->calls.load() != callsAfterJoin)
            finalMismatches++;
    }

    EXPECT_EQ(splitPairs.load(), 0)
        << "a cached entry paired one request's solutions with another request's "
           "already-returned-all bit";
    EXPECT_EQ(finalMismatches.load(), 0)
        << "a later request for all solutions was answered with a truncated cached list";
}

namespace
{
    // Holds N solutions. Asking for N and then N+1 returns the same N, but only
    // the second call shows that the library has nothing more.
    class ExactNThenTopUpSubLibrary : public ContractionLibrary
    {
    public:
        static constexpr int available = 5;

        std::shared_ptr<ContractionSolution> getSolutionByIndex(ContractionProblemGemm const&,
                                                                 Hardware const&,
                                                                 int) const override
        {
            return {};
        }
        std::shared_ptr<ContractionSolution>
            findBestSolution(ContractionProblemGemm const&, Hardware const&, double*) const override
        {
            return {};
        }
        SolutionSet<ContractionSolution>
            findAllSolutions(ContractionProblemGemm const&,
                             Hardware const&,
                             SolutionLibrarySearchType = SolutionLibrarySearchType::DEFAULT) const override
        {
            return {};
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
            return "ExactNThenTopUpSub";
        }
        std::string description() const override
        {
            return "ExactNThenTopUpSub";
        }

        mutable std::atomic<int> calls{0};

        SolutionVector<ContractionSolution>
            findTopSolutions(ContractionProblemGemm const&, Hardware const&, int numSolutions) const override
        {
            calls.fetch_add(1, std::memory_order_relaxed);
            const int                           n = std::min(available, numSolutions);
            SolutionVector<ContractionSolution> out;
            for(int i = 0; i < n; i++)
                out.push_back(makeSolution("sol_" + std::to_string(i), i));
            return out;
        }
    };
} // namespace

// Two same-size results where only the second was shorter than its request:
// the cache keeps the second, so repeating that request does not rescan.
TEST(CachingLibraryTest, TopUpUpgradesAlreadyRetAllForEqualSizedResult)
{
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    auto         problem = problemWithSmCountTarget(64);

    auto sub     = std::make_shared<ExactNThenTopUpSubLibrary>();
    auto caching = std::make_shared<CachingLibrary<ContractionProblemGemm>>(sub);

    auto exact = caching->findTopSolutions(problem, device, ExactNThenTopUpSubLibrary::available);
    EXPECT_EQ(exact.size(), static_cast<size_t>(ExactNThenTopUpSubLibrary::available));

    auto topUp = caching->findTopSolutions(problem, device, ExactNThenTopUpSubLibrary::available + 1);
    EXPECT_EQ(topUp.size(), static_cast<size_t>(ExactNThenTopUpSubLibrary::available));

    const int callsAfterTopUp = sub->calls.load();
    auto repeatTopUp
        = caching->findTopSolutions(problem, device, ExactNThenTopUpSubLibrary::available + 1);
    EXPECT_EQ(repeatTopUp.size(), static_cast<size_t>(ExactNThenTopUpSubLibrary::available));
    EXPECT_EQ(sub->calls.load(), callsAfterTopUp)
        << "repeating N+1 should reuse upgraded cache entry instead of rescanning sub-library";
}

TEST(CacheMapLruTest, ParseMaxCacheEntries)
{
    constexpr size_t kDefault = 4096;
    EXPECT_EQ(parseMaxCacheEntries(nullptr, kDefault), kDefault);
    EXPECT_EQ(parseMaxCacheEntries("", kDefault), kDefault);
    EXPECT_EQ(parseMaxCacheEntries("   ", kDefault), kDefault);
    EXPECT_EQ(parseMaxCacheEntries("0", kDefault), 0u);
    EXPECT_EQ(parseMaxCacheEntries("128", kDefault), 128u);
    EXPECT_EQ(parseMaxCacheEntries("  256", kDefault), 256u);
    EXPECT_EQ(parseMaxCacheEntries("-1", kDefault), kDefault);
    EXPECT_EQ(parseMaxCacheEntries(" -5", kDefault), kDefault);
    EXPECT_EQ(parseMaxCacheEntries("abc", kDefault), kDefault);
    EXPECT_EQ(parseMaxCacheEntries("128x", kDefault), kDefault);
    EXPECT_EQ(parseMaxCacheEntries("999999999999999999999999999999", kDefault), kDefault);
}

TEST(CacheMapLruTest, HitsAndEvictsLeastRecentlyUsed)
{
    CacheMap<int, int, std::string> cache(-1, /*maxEntries=*/2);

    cache.add(10, "A", 1);
    cache.add(20, "B", 1);
    EXPECT_EQ(cache.size(), 2u);

    // Touch A so B becomes least recently used.
    EXPECT_EQ(cache.find("A", 1), 10);

    // Inserting C should evict B, keeping A and C.
    cache.add(30, "C", 1);
    EXPECT_EQ(cache.size(), 2u);
    EXPECT_EQ(cache.find("B", 1), -1);
    EXPECT_EQ(cache.find("A", 1), 10);
    EXPECT_EQ(cache.find("C", 1), 30);
}

TEST(CacheMapLruTest, SingleEntrySameOuterKeyEviction)
{
    CacheMap<int, int, std::string> cache(-1, /*maxEntries=*/1);

    cache.add(100, "A", 1);
    EXPECT_EQ(cache.size(), 1u);
    EXPECT_EQ(cache.find("A", 1), 100);

    // Replacing with a different inner key under the same outer key must not
    // leave a dangling outer-map iterator after pruning the old entry.
    cache.add(200, "A", 2);
    EXPECT_EQ(cache.size(), 1u);
    EXPECT_EQ(cache.find("A", 1), -1);
    EXPECT_EQ(cache.find("A", 2), 200);
}

TEST(CacheMapLruTest, UpdateExistingEntryRefreshesLruWithoutEvicting)
{
    CacheMap<int, int, std::string> cache(-1, /*maxEntries=*/2);

    cache.add(10, "A", 1);
    cache.add(20, "B", 1);

    // Updating A refreshes it to MRU without changing size.
    cache.add(11, "A", 1);
    EXPECT_EQ(cache.size(), 2u);

    cache.add(30, "C", 1);
    EXPECT_EQ(cache.size(), 2u);
    EXPECT_EQ(cache.find("B", 1), -1);
    EXPECT_EQ(cache.find("A", 1), 11);
    EXPECT_EQ(cache.find("C", 1), 30);
}

TEST(CacheMapLruTest, ZeroMaxEntriesDisablesCaching)
{
    CacheMap<int, int, std::string> cache(-1, /*maxEntries=*/0);
    EXPECT_EQ(cache.maxEntries(), 0u);

    cache.add(42, "A", 1);
    EXPECT_EQ(cache.size(), 0u);
    EXPECT_EQ(cache.find("A", 1), -1);

    cache.addIfPreferred(
        42, [](int existing, int incoming) { return incoming > existing; }, "A", 1);
    EXPECT_EQ(cache.size(), 0u);
    EXPECT_EQ(cache.find("A", 1), -1);
}

TEST(CacheMapLruTest, AddIfPreferredEnforcesLimitAndLru)
{
    CacheMap<int, int, std::string> cache(-1, /*maxEntries=*/2);
    auto preferLarger = [](int existing, int incoming) { return incoming > existing; };

    cache.addIfPreferred(10, preferLarger, "A", 1);
    cache.addIfPreferred(20, preferLarger, "B", 1);
    // Lower incoming value is ignored, but A is still touched to MRU.
    cache.addIfPreferred(5, preferLarger, "A", 1);
    EXPECT_EQ(cache.find("A", 1), 10);

    // Inserting C should evict B.
    cache.addIfPreferred(30, preferLarger, "C", 1);
    EXPECT_EQ(cache.size(), 2u);
    EXPECT_EQ(cache.find("B", 1), -1);
    EXPECT_EQ(cache.find("A", 1), 10);
    EXPECT_EQ(cache.find("C", 1), 30);
}

TEST(CacheMapLruTest, EvictionAcrossRehash)
{
    constexpr size_t                kCap = 4096;
    CacheMap<int, int, std::string> cache(-1, kCap);

    // Insert well past the cap to force multiple unordered_map rehashes before
    // and during eviction (catches iterator invalidation under _GLIBCXX_DEBUG).
    for(int i = 0; i < 10000; ++i)
    {
        cache.add(i, "k_" + std::to_string(i), 1);
    }

    EXPECT_EQ(cache.size(), kCap);
    EXPECT_EQ(cache.find("k_0", 1), -1);
    EXPECT_EQ(cache.find("k_9999", 1), 9999);
}

TEST(CacheMapLruTest, ConcurrentReadsAndWritesStayBounded)
{
    constexpr size_t                kCap = 16;
    CacheMap<int, int, std::string> cache(-1, kCap);

    std::vector<std::thread> threads;
    for(int t = 0; t < 4; ++t)
    {
        threads.emplace_back([&, t] {
            for(int i = 0; i < 500; ++i)
            {
                std::string key = "k_" + std::to_string((t * 17 + i) % 64);
                cache.add(i, key, 1);
                (void)cache.find(key, 1);
            }
        });
    }
    for(auto& th : threads)
        th.join();

    EXPECT_LE(cache.size(), kCap);
}

TEST(CachingLibraryTest, BoundedCacheEvictsLeastRecentlyUsedProblem)
{
    auto sub     = std::make_shared<CountingSubLibrary>();
    auto caching = std::make_shared<CachingLibrary<ContractionProblemGemm>>(sub, /*maxCacheEntries=*/2);

    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    auto p1 = problemWithSmCountTarget(1);
    auto p2 = problemWithSmCountTarget(2);
    auto p3 = problemWithSmCountTarget(3);

    auto s1 = caching->findBestSolution(p1, device);
    auto s2 = caching->findBestSolution(p2, device);
    EXPECT_EQ(sub->callCount.load(), 2);

    // Touch p1 so p2 becomes least recently used.
    EXPECT_EQ(caching->findBestSolution(p1, device), s1);
    EXPECT_EQ(sub->callCount.load(), 2);

    // Adding p3 evicts p2; p1 remains cached.
    auto s3 = caching->findBestSolution(p3, device);
    EXPECT_EQ(sub->callCount.load(), 3);
    EXPECT_NE(s3, nullptr);
    EXPECT_NE(caching->findSolutionInCache(p1, device), nullptr);
    EXPECT_EQ(caching->findSolutionInCache(p2, device), nullptr);
    EXPECT_NE(caching->findSolutionInCache(p3, device), nullptr);

    // Re-querying evicted p2 hits the sub-library again.
    auto s2Again = caching->findBestSolution(p2, device);
    EXPECT_EQ(sub->callCount.load(), 4);
    EXPECT_NE(s2Again->solutionName, s2->solutionName);
}
